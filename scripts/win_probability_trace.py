"""Graph a JAX policy's team-win head on a doubles Slippi replay.

Uses the recorded controllers, checkpoint name embeddings and observation
filter, and the actor's delay. Output times are decision times: the observation
is delay frames older. The two teams' independently predicted probabilities
are not normalized to sum to one. CSV output retains unsmoothed predictions.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import unicodedata

from flax import nnx
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import melee
import numpy as np
import peppi_py

from slippi_ai import data, nametags, observations, types
from slippi_ai.jax import jax_utils, saving, win_probability
from slippi_db import parse_peppi, preprocessing


def finalized_indices(frame_ids):
  """Keep the last recorded version of each frame on the completed timeline."""
  _, reverse_indices = np.unique(frame_ids[::-1], return_index=True)
  indices = len(frame_ids) - 1 - reverse_indices
  indices = indices[frame_ids[indices] <= frame_ids[-1]]
  if not np.all(np.diff(frame_ids[indices]) == 1):
    raise ValueError('Replay has missing frames on its finalized timeline')
  return indices


def make_inputs(game, teams, name_codes, delay, observation_config):
  if delay < 0 or delay >= len(game.stage):
    raise ValueError('Delay must be nonnegative and shorter than the replay')
  count = len(game.stage) - delay
  perspectives = []
  for main in range(4):
    teammate, = [i for i in range(4) if i != main and teams[i] == teams[main]]
    opponents = tuple(i for i in range(4) if teams[i] != teams[main])
    info = data.ReplayInfo('', main, teammate, '', opponent_order=opponents)
    reordered = data.swap_players(game, info)
    filtered = observations.build_observation_filter(observation_config).filter_time(reordered)
    perspectives.append(data.StateAction(
        state=jax.tree.map(lambda x: x[:count], filtered),
        action=jax.tree.map(lambda x: x[delay:], reordered.p0.controller),
        name=np.full(count, name_codes[main], np.int32)))
  return jax.tree.map(lambda *xs: np.stack(xs, axis=1), *perspectives)


def predict(policy, inputs, chunk_size=256):
  if chunk_size < 1:
    raise ValueError('chunk_size must be positive')
  inputs = policy.network.encode(inputs)
  count, batch_size = inputs.name.shape
  state = policy.initial_state(batch_size)

  @nnx.jit
  def unroll(model, frames, resets, carry):
    features, carry = model.network.unroll(frames, resets, carry)
    return jax.nn.sigmoid(win_probability.logits(
        model.win_head, features, game=frames.state)), carry

  predictions = []
  for start in range(0, count, chunk_size):
    size = min(chunk_size, count - start)
    def chunk(x):
      sliced = x[start:start + size]
      return np.pad(sliced, ((0, chunk_size - size),) + ((0, 0),) * (x.ndim - 1), mode='edge')
    frames = jax.tree.map(chunk, inputs)
    resets = np.zeros((chunk_size, batch_size), bool)
    resets[0] = start == 0
    probabilities, state = unroll(policy, frames, resets, state)
    predictions.append(np.asarray(probabilities[:size], np.float32))
  result = np.concatenate(predictions)
  if not np.isfinite(result).all() or not np.all((result >= 0) & (result <= 1)):
    raise ValueError('Win head produced invalid probabilities')
  return result


def trailing_mean(values, window=60):
  sums = np.concatenate([np.zeros((1,) + values.shape[1:]), np.cumsum(values, axis=0)], axis=0)
  end = np.arange(1, len(values) + 1)
  start = np.maximum(0, end - window)
  return (sums[end] - sums[start]) / (end - start).reshape((-1,) + (1,) * (values.ndim - 1))


def plot_trace(frame_ids, probabilities, stocks, players, team_ids, winner, title, output_dir):
  visible = frame_ids >= 0
  seconds = frame_ids[visible] / 60
  smooth = trailing_mean(probabilities)[visible] * 100
  stock_counts = stocks[visible]
  colors = {0: '#c44d49', 1: '#3478ae', 2: '#328568'}
  fig, axes = plt.subplots(3, 1, figsize=(14, 9.5), sharex=True,
                           gridspec_kw={'height_ratios': [2, 2, 1.05]})
  fig.patch.set_facecolor('#fafbfc')
  for ax in axes:
    ax.set_facecolor('white')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e4e8ed', linewidth=.7)
    ax.set_axisbelow(True)
  for ax, team in zip(axes[:2], team_ids):
    indices = [i for i, p in enumerate(players) if p['team'] == team]
    color = colors[team]
    labels = [f"{players[i]['name']} ({players[i]['character']})" for i in indices]
    for index, style, label in zip(indices, ('--', ':'), labels):
      ax.plot(seconds, smooth[:, index], color=color, alpha=.45, linestyle=style,
              linewidth=1, label=label)
    low, high = smooth[:, indices].min(axis=1), smooth[:, indices].max(axis=1)
    ax.fill_between(seconds, low, high, color=color, alpha=.09)
    ax.plot(seconds, smooth[:, indices].mean(axis=1), color=color, linewidth=2,
            label='Team mean')
    ax.axhline(50, color='#88929d', linestyle='--', linewidth=.8)
    result = 'won' if winner == team else 'lost' if winner is not None else 'result unknown'
    ax.set_title(f"{' + '.join(labels)}  —  {result}", loc='left', fontsize=12, fontweight='bold', pad=10)
    ax.set_ylabel('Predicted win probability')
    ax.set_ylim(-2, 102)
    ax.set_yticks([0, 25, 50, 75, 100], labels=['0%', '25%', '50%', '75%', '100%'])
    ax.legend(loc='lower left', ncol=3, framealpha=.95, fontsize=9)
    total_stocks = stock_counts[:, indices].sum(axis=1)
    axes[2].step(seconds, total_stocks, where='post', color=color, linewidth=1.8,
                 label=' + '.join(p['name'] for p in players if p['team'] == team))
    for event in np.flatnonzero(np.diff(total_stocks) < 0) + 1:
      ax.axvline(seconds[event], color=color, alpha=.14, linewidth=.8)
  axes[2].set_ylabel('Team stocks')
  axes[2].set_yticks([0, 2, 4, 6, 8])
  axes[2].set_ylim(-.2, 8.5)
  axes[2].legend(loc='upper right', framealpha=.95, fontsize=9)
  axes[2].set_xlabel('Game time (minutes:seconds)')
  axes[2].xaxis.set_major_locator(MultipleLocator(30))
  axes[2].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{int(x)//60}:{int(x)%60:02d}'))
  axes[2].set_xlim(0, seconds[-1])
  fig.suptitle(title, fontsize=16, fontweight='bold', x=.07, ha='left', y=.985)
  aliases = '; '.join(f"{p['name']} = {p['replay_name']}" for p in players
                      if p.get('replay_name', p['name']) != p['name'])
  fig.text(.07, .025,
           'Lines: 1-second trailing average. Thin lines: individual player perspectives; thick line: their mean.\n'
           'Dashed 50% line: even odds. Vertical markers: that team loses a stock. Team forecasts are independent.'
           + ('\nReplay aliases: ' + aliases if aliases else ''),
           fontsize=9, color='#53606e', linespacing=1.6)
  fig.tight_layout(rect=(.015, .075, .99, .955), h_pad=1.5)
  fig.savefig(output_dir / 'win_probability.png', dpi=180, facecolor=fig.get_facecolor())
  fig.savefig(output_dir / 'win_probability.svg', facecolor=fig.get_facecolor())
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model_path', required=True)
  parser.add_argument('--replay_path', required=True)
  parser.add_argument('--output_dir', required=True)
  parser.add_argument('--chunk_size', type=int, default=256)
  args = parser.parse_args()
  output_dir = Path(args.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  saved = saving.load_imitation_state_from_disk(args.model_path)
  policy = saving.load_policy_from_state(saved)
  if not hasattr(policy, 'win_head'):
    raise ValueError('Checkpoint has no policy win-probability head')
  bf16 = saved['config']['learner'].get('bf16', False)
  if bf16:
    policy = jax_utils.cast_params_to_dtype(policy, jnp.bfloat16)
  raw = peppi_py.read_slippi(args.replay_path)
  metadata = preprocessing.get_metadata(raw)
  if not data.is_supported_replay_layout(metadata) or not metadata['is_teams']:
    raise ValueError('Replay must be a two-team doubles game')
  raw_frame_ids = raw.frames.id.to_numpy(zero_copy_only=False)
  indices = finalized_indices(raw_frame_ids)
  frame_ids = raw_frame_ids[indices]
  game = types.game_array_to_nt(parse_peppi.from_peppi(raw))
  game = jax.tree.map(lambda x: x[indices], game)
  teams = [int(p['team']) for p in metadata['players']]
  team_ids = sorted(set(teams))
  encode_name = nametags.name_encoder(saved['name_map'])
  identities = [nametags.name_from_metadata(p, raw='') for p in metadata['players']]
  codes = [encode_name(name) for name in identities]
  inputs = make_inputs(game, teams, codes, policy.delay,
                       observations.config_from_checkpoint(saved['config']))
  print(f'Tracing {len(inputs.name)} finalized frames, 4 perspectives, checkpoint step {saved["step"]}', flush=True)
  probabilities = predict(policy, inputs, args.chunk_size)
  stocks = np.stack([getattr(game, f'p{i}').stocks_left for i in range(4)], axis=1)[policy.delay:]
  frame_ids = frame_ids[policy.delay:]
  players = []
  for i, p in enumerate(metadata['players']):
    netplay = p.get('netplay') or {}
    name = netplay.get('name') or p.get('name_tag') or f'P{int(p["port"]) + 1}'
    players.append(dict(port=int(p['port']) + 1, team=teams[i],
        name=nametags.normalize_name(identities[i]) or unicodedata.normalize('NFKC', name),
        replay_name=unicodedata.normalize('NFKC', name),
        character=melee.Character(int(p['character'])).name.title(),
        conditioning_identity=identities[i], name_code=codes[i]))
  team_probabilities = np.stack([probabilities[:, np.array(teams) == t].mean(axis=1) for t in team_ids], axis=1)
  with (output_dir / 'win_probability.csv').open('w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['frame', 'seconds'] + [f'p{p["port"]}_win_probability' for p in players]
                    + [f'team_{t}_mean_probability' for t in team_ids]
                    + [f'p{p["port"]}_stocks' for p in players])
    writer.writerows(zip(frame_ids, frame_ids / 60, *probabilities.T, *team_probabilities.T, *stocks.T))
  stage = melee.Stage(int(game.stage[0])).name.replace('_', ' ').title()
  title = f'Team win-probability trace  |  {stage}  |  checkpoint {saved["step"]:,}'
  plot_trace(frame_ids, probabilities, stocks, players, team_ids, metadata['winner'], title, output_dir)
  result = dict(checkpoint=args.model_path, checkpoint_step=saved['step'],
      replay=args.replay_path, replay_md5=hashlib.md5(Path(args.replay_path).read_bytes()).hexdigest(),
      stage=stage, start_at=metadata.get('startAt'), winner=metadata['winner'], players=players,
      delay_frames=policy.delay, time_axis='decision time; observations are delay_frames older',
      bf16_compute=bf16, raw_frames=len(raw_frame_ids), finalized_frames=len(indices),
      discarded_rollback_rows=len(raw_frame_ids) - len(indices),
      aggregation='Arithmetic mean of both teammate perspective forecasts; teams not normalized',
      ending_probabilities={str(t): float(team_probabilities[-1, j]) for j, t in enumerate(team_ids)})
  (output_dir / 'trace.json').write_text(json.dumps(result, indent=2))
  print(json.dumps(result), flush=True)


if __name__ == '__main__':
  main()
