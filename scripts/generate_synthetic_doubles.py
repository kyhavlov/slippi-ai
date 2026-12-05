"""Generate full native doubles games with Arrow action targets on actor-controlled ports."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import monotonic

import melee
import numpy as np


def load_checkpoint(path):
  from slippi_ai import eval_lib

  with path.open('rb') as stream:
    sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
  state = eval_lib.load_state(path=str(path))
  return dict(state, state={'policy': state['state']['policy']}), {
      'path': str(path), 'sha256': sha256, 'step': state.get('step'),
  }


def run(args):
  import jax
  from slippi_ai import controller_nerfs, dolphin, eval_lib
  from slippi_ai.jax.jax_utils import fast_map, slice_map
  from slippi_ai.sim_env import env as sim_env, multiprocess_env
  from slippi_ai.sim_env.matchmaking import checkpoint_names
  from slippi_ai.sim_env.observations import TEAM_IDS
  from slippi_ai.sim_env.scenarios import CHARACTERS
  from slippi_db.full_game_capture import CaptureConfig

  start = monotonic()
  paths = [args.actor] if args.opponent is None else [args.actor, args.opponent]
  models, provenance = zip(*(load_checkpoint(path) for path in paths))
  rng = np.random.default_rng(args.seed)
  lanes = args.lanes
  chars = np.array(CHARACTERS)
  stages = sim_env.DOUBLES_STAGES
  teams = np.array(TEAM_IDS[4])
  teacher = np.full(lanes, -1) if len(models) == 1 else (np.arange(lanes) // args.shard) % 2
  roster = np.empty((lanes, 4), dtype=chars.dtype)
  stage_ids = np.empty(lanes, dtype=int)
  # Balance each physical port independently within both team assignments.
  for team in np.unique(teacher):
    mask = teacher == team
    order = np.arange(mask.sum())
    roster[mask] = np.stack([chars[rng.permutation(order % len(chars))]
                             for _ in range(4)], axis=1)
    stage_ids[mask] = rng.permutation(order % len(stages))
  owner = np.zeros((lanes, 4), dtype=np.int8)
  if len(models) == 2:
    owner[:] = (teams[None, :] != teacher[:, None])
  names = np.empty(roster.shape, dtype=object)
  for i, state in enumerate(models):
    proposed, _ = checkpoint_names(rng, state, roster, 'Master Player')
    names[owner == i] = proposed[owner == i]

  flat_owner = owner.T.reshape(-1)
  flat_names = names.T.reshape(-1)
  agents = []
  configs = []
  for i, state in enumerate(models):
    indexes = np.flatnonzero(flat_owner == i)
    if not len(indexes):
      raise ValueError('Matched play requires lanes for each team assignment')
    codes = np.array([eval_lib.get_name_code(state, name) for name in flat_names[indexes]])
    agent = eval_lib.JaxDelayedAgent(state, len(indexes), batch_steps=args.batch_steps,
                                      jax_param_dtype='float16', name_code=codes,
                                      seed=args.seed + i)
    agents.append((slice(None) if len(models) == 1 else indexes, agent))
    configs.append(controller_nerfs.config_from_checkpoint(state['config']))
  delay = min(agent.delay for _, agent in agents)
  required = args.batch_steps - 1
  if delay < required:
    raise ValueError(f'Checkpoint delay {delay} cannot support {args.batch_steps} inference steps')
  runahead = min(delay - required, max(1, delay - (2 * args.batch_steps - 1)))
  players = [{p + 1: dolphin.AI(melee.Character(int(character))) for p, character in enumerate(row)}
             for row in roster]
  output = args.output
  output.mkdir(parents=True, exist_ok=False)
  (output / 'manifests').mkdir()
  run_settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
  (output / 'run.json').write_text(json.dumps(dict(
      run_settings, checkpoints=provenance, delays=[agent.delay for _, agent in agents],
      runahead=runahead, inference_dtype='float16', supervision='actor'), indent=2) + '\n')
  capture = CaptureConfig(str(output), args.games, lanes, args.max_frame,
                          tuple(int(t) for t in teacher), tuple(tuple(row) for row in names))
  execution = [{p + 1: configs[i] for p, i in enumerate(row)} for row in owner]
  env = multiprocess_env.MultiprocessSimEnvironment(
      num_envs=lanes, inner_batch_size=args.shard, players=players,
      stage=[stages[s] for s in stage_ids], frame_buffer_length=max(runahead + 2, 16),
      runahead=runahead, seed_offset=args.seed, max_frame_id=args.max_frame,
      action_delay=delay, controller_nerfs=execution,
      game_capture=None if args.no_capture else capture)

  controllers = sim_env.neutral_controllers(4 * lanes)

  def push():
    outputs = jax.device_get([agent.pop().controller_state for _, agent in agents])
    if len(agents) == 1:
      env.push(agents[0][1].embed_controller.decode(outputs[0]))
    else:
      for (idx, agent), code in zip(agents, outputs):
        decoded = agent.embed_controller.decode(code)
        fast_map(lambda dst, src: dst.__setitem__(idx, src), controllers, decoded)
      env.push(controllers)

  completed = {}
  ticks = 0
  warmup = None
  loop_start = monotonic()
  try:
    for _ in range(runahead):
      push()
    while (ticks < args.benchmark_frames if args.benchmark_frames else len(completed) < args.games):
      obs = env.pop()
      for game in env.pop_completed_games():
        case = game['episode_id'] * lanes + game['env_id']
        if case < args.games:
          if case in completed:
            raise ValueError(f'Duplicate native game {case}')
          completed[case] = dict(game, case_id=case)
      for idx, agent in agents:
        selected = obs if isinstance(idx, slice) else slice_map(idx, obs)
        agent.push(selected.game, selected.needs_reset)
      push()
      ticks += 1
      if ticks == 160:
        warmup = monotonic()
      if ticks in (160, 800) or ticks % 1600 == 0:
        seconds = monotonic() - loop_start
        print(json.dumps(dict(ticks=ticks, completed=len(completed), seconds=round(seconds, 2),
                              fps=round(ticks * lanes / seconds))), flush=True)
    loop_end = monotonic()
  finally:
    env.stop()

  stored = {}
  for path in sorted((output / 'manifests').glob('*.jsonl')):
    with path.open() as stream:
      for line in stream:
        row = json.loads(line)
        if row['case_id'] in stored:
          raise ValueError(f'Duplicate export for case {row["case_id"]}')
        stored[row['case_id']] = row
  if not args.no_capture:
    expected = completed.keys()
    if not expected <= stored.keys() or (not args.benchmark_frames and expected != stored.keys()):
      raise ValueError(f'Export mismatch: stored={len(stored)}, expected={len(expected)}, '
                       f'missing={sorted(expected - stored.keys())[:8]}')
  with (output / 'games.jsonl').open('w') as stream:
    for case in sorted(completed):
      row = completed[case]
      stream.write(json.dumps(row, separators=(',', ':')) + '\n')
  elapsed = monotonic() - start
  report = dict(
      games=len(completed), stored=len(stored), ties=sum(r['winner_team'] is None for r in completed.values()),
      timeouts=sum(r['max_frame_reached'] for r in completed.values()),
      stockouts=sum(r['stockout'] for r in completed.values()),
      frames=sum(r['arrow_frames'] for r in stored.values()),
      supervised_frames=sum(sum(r['target_counts']) for r in stored.values()),
      simulated_frames=ticks * lanes, seconds=elapsed, loop_seconds=loop_end - loop_start,
      env_fps=ticks * lanes / (loop_end - loop_start),
      steady_fps=(ticks - 160) * lanes / (loop_end - warmup) if warmup and ticks > 160 else None,
      stored_frames_per_second=sum(r['arrow_frames'] for r in stored.values()) / elapsed,
      bytes=sum(p.stat().st_size for p in (output / 'arrow').glob('*.arrow')),
      shards=len(list((output / 'arrow').glob('*.arrow'))),
      winner_teams=dict(Counter(str(r['winner_team']) for r in completed.values())),
      stages=dict(Counter(r['stage'] for r in stored.values())),
      devices=[str(device) for device in jax.devices()],
  )
  (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
  print(json.dumps(report), flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--actor', type=Path, required=True)
  parser.add_argument('--opponent', type=Path, help='Omit for self-play')
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--games', type=int, required=True)
  parser.add_argument('--seed', type=int, required=True)
  parser.add_argument('--lanes', type=int, default=1024)
  parser.add_argument('--shard', type=int, default=32)
  parser.add_argument('--batch-steps', type=int, default=8)
  parser.add_argument('--max-frame', type=int, default=28800)
  parser.add_argument('--benchmark-frames', type=int, default=0)
  parser.add_argument('--no-capture', action='store_true', help='Rollout-only benchmark')
  args = parser.parse_args()
  if min(args.lanes, args.shard, args.games, args.batch_steps, args.max_frame) <= 0 or args.lanes % args.shard:
    parser.error('Positive counts required and lanes must be divisible by the worker shard size')
  if args.opponent and (args.lanes // args.shard) % 2:
    parser.error('Matched play requires an even number of worker shards')
  run(args)


if __name__ == '__main__':
  main()
