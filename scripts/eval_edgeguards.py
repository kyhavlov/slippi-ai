"""Review random native edgeguard starts with a real policy and exact traces."""

import argparse
import dataclasses
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import melee
import numpy as np
import tensorflow as tf

from slippi_ai.msl import EnvBatch, dtypes, trace, _native
from slippi_ai import controller_nerfs, dolphin, eval_lib
from slippi_ai.sim_env import SUPPORTED_STAGES, DOUBLES_STAGES
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.matchmaking import checkpoint_names
from slippi_ai.sim_env.practice import verify_trace
from slippi_ai.sim_env.scenarios import CHARACTERS, Edgeguard, Scenario, serialize


@jax.jit
def finite_logits(logits):
  return jnp.all(jnp.stack([jnp.isfinite(x).all() for x in jax.tree.leaves(logits)]))


def summarize(rows):
  reasons = Counter(row['end_reason'] for row in rows)
  return dict(attempts=len(rows), endings=dict(reasons),
      ko_rate=reasons['ko'] / len(rows),
      recovery_rate=sum(reasons[x] for x in ('ledge_escape', 'ground_escape', 'air_escape')) / len(rows),
      mean_seconds=float(np.mean([r['frames'] for r in rows])) / 60,
      mean_damage=float(np.mean([r['added_damage'] for r in rows])),
      attacker_stock_losses=sum(r['attacker_stock_losses'] for r in rows),
      untouched_remote_kos=sum(r['ko'] and not r['reached_ledge_region'] and r['damage_after_launch'] < .01 for r in rows),
      early_endings=sum(r['frames'] <= r['action_delay'] for r in rows))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model_path', required=True)
  parser.add_argument('--output', required=True)
  parser.add_argument('--frames', type=int, default=1840)
  parser.add_argument('--cases', type=int, default=128)
  parser.add_argument('--attempts', type=int, default=0,
                      help='Continue until at least this many completed attempts; retain suspect late traces too.')
  parser.add_argument('--seed', type=int, default=9282026)
  parser.add_argument('--opponent_path', help='Frozen policy for the non-learning role.')
  parser.add_argument('--learning_role', choices=('attackers', 'defender'), default='attackers')
  parser.add_argument('--character', choices=[melee.Character(c).name.lower() for c in CHARACTERS])
  parser.add_argument('--name', help='Fixed conditioning name for both policies.')
  parser.add_argument('--controller_nerfs', choices=('checkpoint', 'on', 'off'), default='checkpoint')
  parser.add_argument('--balanced_formats', action='store_true')
  parser.add_argument('--episodes_per_lane', type=int, default=0,
                      help="Score this many attempts from every lane, excluding faster lanes’ extras.")
  args = parser.parse_args()
  if args.frames < 80 or args.frames % 80:
    parser.error('--frames must be a positive multiple of 80')
  if args.cases < 8 or args.cases % 8:
    parser.error('--cases must be a positive multiple of eight')
  if args.attempts < 0:
    parser.error('--attempts must be nonnegative')
  if args.episodes_per_lane < 0 or (args.episodes_per_lane and args.attempts):
    parser.error('Use either nonnegative --episodes_per_lane or --attempts')
  if args.balanced_formats and args.cases % 16:
    parser.error('--balanced_formats requires a multiple of 16 cases')
  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=False)
  tf.config.set_visible_devices([], 'GPU')
  wall_start = time.monotonic()
  state = eval_lib.load_state(path=args.model_path)
  opponent_state = eval_lib.load_state(path=args.opponent_path) if args.opponent_path else None
  if args.controller_nerfs != 'checkpoint':
    override = controller_nerfs.Override(enabled=args.controller_nerfs == 'on')
    state = controller_nerfs.configure_training(state, override)
    if opponent_state:
      opponent_state = controller_nerfs.configure_training(opponent_state, override)
  print(f'Loaded {args.model_path}', flush=True)
  specs, kwargs, names, rosters = [], [], [], []
  name_rules = None
  rng = np.random.default_rng(args.seed)
  # One eight-lane process per draw of the format. Characters, stage and native
  # start family are independently sampled; every lane's first attempt is kept.
  for batch in range(args.cases // 8):
    count = 2 + batch % 2 if args.balanced_formats else int(rng.integers(2, 4))
    roles = (['opponent'] + ['main']*(count-1) if args.learning_role == 'attackers'
             else ['main'] + ['opponent']*(count-1)) if opponent_state else ['main']*count
    stages = SUPPORTED_STAGES if count == 2 else DOUBLES_STAGES
    spec = Scenario(type=f'edgeguard_{count-1}v1', name=f'{count-1}v1_sample_{batch:02}',
        policies=tuple(roles), edgeguard=Edgeguard(defenders=(), attackers=()))
    specs.append(spec)
    characters = (melee.Character[args.character.upper()].value,) if args.character else CHARACTERS
    roster = rng.choice(characters, size=(8, count))
    if args.name:
      eval_lib.get_name_code(state, args.name)
      if opponent_state:
        eval_lib.get_name_code(opponent_state, args.name)
      assigned = np.full((8, count), args.name, object)
      name_rules = {'fixed': args.name}
    else:
      if opponent_state:
        parser.error('--opponent_path requires --name to fix conditioning across comparisons')
      assigned, name_rules = checkpoint_names(rng, state, roster, ['Master Player'])
    names.extend(assigned.T.reshape(-1).tolist())
    rosters.append(roster)
    for characters in roster:
      kwargs.append(dict(players={p+1:dolphin.AI(melee.Character(c)) for p,c in enumerate(characters)},
          stage=stages[int(rng.integers(len(stages)))], infinite_time=True))
  layout = Layout(specs, [8]*len(specs))
  with open(args.model_path, 'rb') as model, open(os.environ['MSL_CORE_LIBRARY'], 'rb') as native:
    model_sha256 = hashlib.file_digest(model, 'sha256').hexdigest()
    native_sha256 = hashlib.file_digest(native, 'sha256').hexdigest()
  metadata = dict(model=str(Path(args.model_path).resolve()),
      model_sha256=model_sha256, native_library=os.environ['MSL_CORE_LIBRARY'],
      native_sha256=native_sha256,
      created_at=datetime.now(timezone.utc).isoformat(), seed=args.seed,
      frames_per_lane=args.frames, environments=layout.num_envs,
      scenarios=json.loads(serialize(specs)), name_rules=name_rules,
      compute_dtype='float16', controller_nerfs=state['config'].get('controller_nerfs'),
      case_rosters={s.name:r.tolist() for s,r in zip(specs,rosters)},
      case_names={g.name:names[g.player_slice] for g in layout.groups})
  if args.opponent_path:
    with open(args.opponent_path, 'rb') as model:
      metadata.update(opponent=str(Path(args.opponent_path).resolve()),
                      opponent_sha256=hashlib.file_digest(model, 'sha256').hexdigest(),
                      learning_role=args.learning_role)
  metadata['episodes_per_lane'] = args.episodes_per_lane
  (output/'manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
  owners = layout.agent_indices
  policy_states = {'main': state, 'opponent': opponent_state}
  role_ids = {'main': 1, 'opponent': 2}
  agent_kwargs = {role_ids[role]:dict(state=policy_states[role], name=[names[i] for i in rows],
      platform='jax', jax_param_dtype='float16', batch_steps=4, seed=args.seed + role_ids[role] - 1)
      for role, rows in owners.items()}
  worker = JaxSimRolloutWorker(
      agent_kwargs=agent_kwargs,
      agent_indices={role_ids[role]:rows for role,rows in owners.items()}, dolphin_kwargs=kwargs,
      num_envs=layout.num_envs, rollout_length=80, async_envs=True, inner_batch_size=8,
      layout=layout, scenario_log_dir=output/'scenarios', seed=args.seed,
      collect_combat_stats=True)
  metadata['action_delay'] = worker._agents[0].agent.delay
  metadata['controller_nerfs'] = dataclasses.asdict(worker._env_kwargs['controller_nerfs'][0][1])
  (output/'manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
  all_rows = []
  completed_lanes = set()
  lane_episodes = Counter()
  rollout_start = time.monotonic()
  with (output/'attempts.jsonl').open('w') as stream, worker.run():
    for frame in range(80, args.frames+1, 80):
      trajectories, stats = worker.rollout(80)
      for trajectory in trajectories.values():
        if not bool(finite_logits(trajectory.actions.logits)):
          raise RuntimeError('Nonfinite model logits')
        for field in ('x', 'y', 'percent'):
          if not np.isfinite(trajectory.reward_data['players'][field]).all():
            raise RuntimeError(f'Nonfinite native {field}')
      rows = stats['completed_games']
      for row in rows:
        stream.write(json.dumps(row)+'\n')
      stream.flush()
      all_rows.extend(rows)
      completed_lanes.update((r['scenario'], r['env_id']) for r in rows)
      lane_episodes.update((r['scenario'], r['env_id']) for r in rows)
      if frame % 400 == 0 or frame == args.frames:
        print(json.dumps(dict(frames_per_lane=frame, completed=len(all_rows),
            elapsed_seconds=round(time.monotonic()-rollout_start,2),
            endings=dict(Counter(r['end_reason'] for r in all_rows)))), flush=True)
      if (len(all_rows) >= args.attempts and len(completed_lanes) == args.cases and
          (not args.episodes_per_lane or min(lane_episodes.values()) >= args.episodes_per_lane)):
        break
  rollout_seconds = time.monotonic()-rollout_start
  if not all_rows:
    raise RuntimeError('No completed edgeguards')
  traces_dir = output/'traces'
  traces_dir.mkdir()
  trace_index = []
  # Retain shared immutable game data while replaying each saved native trace.
  with EnvBatch(1):
    for directory in sorted((output/'scenarios').glob('*/traces/attempt_*')):
      info = verify_trace(directory)
      scenario = directory.parent.parent.name
      group = next(g for g in layout.groups if g.name == scenario)
      assigned_names = [names[group.player_start + p*8 + info['env_id']] for p in range(info['num_players'])]
      label = f'{scenario}_{directory.name}'
      with np.load(directory/'frames.npz', allow_pickle=False) as data:
        controls = data['executed']
        raw = np.zeros(len(controls)+1, dtypes.input_dtype())
        _native.check(_native.library().msl_python_controller_inputs(
            _native.pointer(controls), controls.strides[0], _native.pointer(raw[1:]),
            raw.strides[0], len(controls)), 'convert trace controllers')
        trace.write(traces_dir/f'{label}.msltrace.json', data['observations'], raw,
            metadata=dict(attempt=info, model=Path(args.model_path).name, names=assigned_names),
            producer_version=metadata['native_sha256'])
      trace_index.append(dict(file=f'{label}.msltrace.json', names=assigned_names,
                              **dict(info, scenario=f"{info['num_players']-1}v1_{info['start']}", capture_group=scenario)))
  sample_rows = [r for r in trace_index if r['review_sample']]
  if (len(sample_rows) != args.cases or len(all_rows) < args.attempts or
      (args.episodes_per_lane and min(lane_episodes.values()) < args.episodes_per_lane)):
    raise RuntimeError('Not all requested initial/total attempts completed; extend --frames')
  groups = defaultdict(list)
  reporting_rows = ([r for r in all_rows if r['episode_id'] < args.episodes_per_lane]
                    if args.episodes_per_lane else all_rows if args.attempts else sample_rows)
  for row in reporting_rows:
    key = f"{row['num_players']-1}v1_{row['start']}"
    groups[key].append(row)
    groups[key+'/'+melee.Character(row['defender']).name.lower()].append(row)
  summaries = {key:summarize(rows) for key,rows in groups.items()}
  summary = dict(overall=summarize(reporting_rows), groups=summaries,
      all_completed=summarize(all_rows),
      rollout_seconds=rollout_seconds, wall_seconds=time.monotonic()-wall_start,
      frames_per_lane=frame, physical_frames=layout.num_envs*frame,
      environment_fps=layout.num_envs*frame/rollout_seconds,
      verified_traces=len(trace_index),
      completed_lanes={s.name:sum(name == s.name for name, _ in completed_lanes) for s in specs})
  (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
  (traces_dir/'index.json').write_text(json.dumps(trace_index,indent=2)+'\n')
  print(json.dumps(summary), flush=True)
  if summary['overall']['early_endings']:
    raise RuntimeError('At least one scenario ended before its first controllable frame; inspect attempts.jsonl')


if __name__ == '__main__':
  main()
