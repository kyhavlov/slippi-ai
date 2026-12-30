"""Evaluate 18/6 checkpoints on the same validated openings against fixed opponents."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import jax
import melee
import numpy as np

from slippi_ai import controller_nerfs, dolphin, eval_lib, jax_cache
from slippi_ai.jax import tf_checkpoint
from slippi_ai.jax.jax_utils import slice_map
from slippi_ai.sim_env.endgames import REPLAY_DTYPE, encode_selected, replay_inputs
from slippi_ai.sim_env.env import SimBatchedEnvironment
from slippi_ai.sim_env.matchmaking import allowed_names
from slippi_ai.sim_env.observations import TEAM_IDS, validate_checkpoint_observations
from slippi_ai.sim_env.replay_bank import Bank, RecordedBlock
from slippi_ai.sim_env.replay_scores import SINGLES, DOUBLES
from slippi_ai.sim_env.replay_follow import MAX_LIVE
from slippi_ai.sim_env.scenarios import Scenario


def load(path):
  state = eval_lib.load_state(path=str(path))
  validate_checkpoint_observations(state['config'])
  state = dict(state, state={'policy': state['state']['policy']})
  policy = tf_checkpoint.load_policy_from_tf_state(state, param_dtype='float16')
  if (policy.delay, policy.frame_skip) != (18, 6):
    raise ValueError('Matched replay evaluation requires 18/6 checkpoints')
  if policy.teammate_name_conditioning or policy.offline_rl.return_conditioning:
    raise ValueError('This protocol does not supply teammate tags or return targets')
  return state, policy


def make_agent(model, tags, seed):
  state, policy = model
  codes = {name: eval_lib.get_name_code(state, name) for name in set(tags)}
  return eval_lib.JaxDelayedAgent(
    state,
    len(tags),
    policy=policy,
    name_code=[codes[n] for n in tags],
    batch_steps=0,
    jax_param_dtype='float16',
    seed=seed,
  )


def assign(characters, allowlist, seed):
  """Alternate Mixed and character specialists where available."""
  rng = np.random.default_rng(seed)
  chars = sorted(set(characters))
  groups = allowed_names(allowlist, chars, ['Mixed'])
  tags = np.empty(len(characters), object)
  for c, options in zip(chars, groups):
    indices = rng.permutation(np.flatnonzero(characters == c))
    specialists = [n for n in options if n != 'Mixed']
    if 'Mixed' in options:
      tags[indices] = 'Mixed'
      indices = indices[1::2]
    if specialists:
      rng.shuffle(specialists)
      tags[indices] = np.resize(specialists, len(indices))
  return tags


def batch(models, defender, spec, offset, batch_size, count, allowlist, seed, sim_window=1):
  n = spec.num_players
  ports = np.arange(batch_size * n).reshape(n, batch_size)
  team = np.array(TEAM_IDS[n])
  own = ports[team == 1].ravel()
  other = ports[team == 0].ravel()
  merge = np.argsort(np.concatenate([own, other]))
  players = {i + 1: dolphin.AI(melee.Character.FOX) for i in range(n)}
  sdi = controller_nerfs.Config(
    enabled=True,
    shared_delay_probability=0.0,
    independent_delay_probability=0.0,
    placement_units=0,
    sdi_repeat_frames=6,
  )
  raw = np.zeros(batch_size * n, REPLAY_DTYPE)
  with ExitStack() as stack:
    jobs = {}
    for label, model in models.items():
      env = SimBatchedEnvironment(
        batch_size,
        players=players,
        scenario=spec,
        action_delay=18,
        frame_buffer_length=8,
        stop_after_game=True,
        controller_nerfs={i + 1: sdi for i in range(n)},
        seed_offset=offset,
      )
      stack.callback(env.stop)
      starts = env._scenario.rows
      if not jobs:
        reference = starts
        names = assign(env._scenario.characters.T.ravel(), allowlist, seed + 2)
      if reference != starts:
        raise RuntimeError('Paired environments disagree on opening selection')
      jobs[label] = (
        env,
        [
          (make_agent(model, names[own], seed + 7), own, RecordedBlock(len(own))),
          (make_agent(defender, names[other], seed + 8), other, RecordedBlock(len(other))),
        ],
        set(),
      )

    windows = {}
    if sim_window > 1:
      from slippi_ai.sim_env.temporal import ReplayStepper, TemporalSteps
      for env, actors, _ in jobs.values():
        if TemporalSteps.supports(env):
          windows[env] = ReplayStepper(env, [(a, ix) for a, ix, _ in actors], sim_window)
    prefix = env._scenario.PREFIX
    for t in range(prefix + MAX_LIVE + 1):
      active = []
      reset = np.full(batch_size, t == 0)
      for label, (env, agents, seen) in jobs.items():
        if len(seen) == batch_size:
          continue
        for event in env.pop_completed_games():
          i = event['env_id']
          if (
            i in seen
            or event['case'] != reference[i]['id']
            or event['frames'] != t - prefix
          ):
            raise RuntimeError('Replay event out of sync')
          seen.add(i)
          if i < count:
            row = reference[i]
            yield dict(
              event,
              model=label,
              game=row.get('game'),
              stage=row['stage'],
              chars=row['chars'],
              tags=names[ports[:, i]].tolist(),
              offset=row['offset'],
              human_hit=row.get('hit'),
              **({'level': row['level'], 'motion': row['motion']}
                 if spec.type == 'puff_wake' else {}),
            )
        if len(seen) == batch_size:
          continue
        active.append((env, agents))
        b = env.game_batch_buffers
        env.write_current_game(b, reset)
        if t == prefix:
          np.testing.assert_array_equal(b.game.p0.character, env._scenario.characters.T.ravel())
          np.testing.assert_array_equal(
            env._observation_frame['frame_id'], [r['fork'] for r in reference]
          )
        env.write_replay_inputs(replay_inputs(raw), None)
        for agent, idx, hist in agents:
          startup = None
          if t == 0:
            h = replay_inputs(raw[idx])
            startup = (
              encode_selected(agent.embed_controller, h.previous, h.previous_forced),
              h.previous_forced,
            )
          block = hist.step(raw[idx], b.needs_reset[idx], agent)
          agent.push(
            slice_map(idx, b.game), b.needs_reset[idx], startup=startup, replay_block=block
          )
      if not active:
        return
      for env, agents in active:
        if env in windows:
          windows[env].step()
          continue
        actions = [
          a.embed_controller.decode(jax.device_get(a.pop().controller_state)) for a, _, _ in agents
        ]
        env.advance(jax.tree.map(lambda x, y: np.concatenate((x, y))[merge], *actions))
    raise RuntimeError('Unfinished practice starts')


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('bank', type=Path)
  p.add_argument('out', type=Path)
  p.add_argument('--model', action='append', type=Path, required=True)
  p.add_argument('--opponent', type=Path, required=True)
  p.add_argument('--tasks', nargs='+', choices=(*SINGLES, *DOUBLES), default=(*SINGLES, *DOUBLES))
  p.add_argument('--sim-window', type=int, default=1, choices=range(1, 9),
                 help='Group committed inputs in live replay intervals with known stop bounds')
  p.add_argument('--batch', type=int, default=256, help='Starts per checkpoint')
  p.add_argument('--limit', type=int, help='Limit starts per format for testing')
  p.add_argument('--seed', type=int, default=325133)
  p.add_argument(
    '--names', help='Shared allowlist. Defaults to the first RL checkpoint, else Mixed.'
  )
  args = p.parse_args()
  if args.batch < 1 or (args.limit is not None and args.limit < 1):
    p.error('Batch size and limit must be positive')
  jax_cache.configure()
  all_models = {path: load(path) for path in dict.fromkeys([*args.model, args.opponent])}
  models = {str(path): all_models[path] for path in args.model}
  allowlist = args.names
  if allowlist is None:
    allowlist = next(
      (
        s['rl_config']['agent']['name_allowlist']
        for s, _ in models.values()
        if s.get('rl_config', {}).get('agent', {}).get('name_allowlist')
      ),
      '',
    )
  starts = Bank.list_starts(args.bank)
  formats = [('replay_1v1', SINGLES), ('replay_2v2', DOUBLES)]
  if starts and starts[0].get('generated') == 'puff_wake':
    if 'rest' not in args.tasks:
      p.error('A generated Puff wake bank only supports the rest task')
    formats = [('puff_wake', ('rest',))]
  with args.out.open('x', buffering=1) as out:
    for kind, tasks in formats:
      selected = tuple(k for k in tasks if k in args.tasks)
      if not selected:
        continue
      spec = Scenario(type=kind, bank=str(args.bank), tasks=() if kind == 'puff_wake' else selected)
      n = sum(r['name'] in selected and r['partition'] == 'evaluation' for r in starts)
      n = min(n, args.limit or n)
      if not n:
        raise ValueError(f'No evaluation starts for {selected}')
      size = min(n, args.batch)
      for i in range(0, n, size):
        for row in batch(
          models,
          all_models[args.opponent],
          spec,
          i,
          size,
          min(size, n - i),
          allowlist,
          args.seed + i + spec.num_players,
          args.sim_window,
        ):
          out.write(json.dumps(row) + '\n')
        print(kind, min(n, i + size), '/', n, flush=True)


if __name__ == '__main__':
  main()
