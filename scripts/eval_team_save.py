"""Evaluate checkpoints as the saver in native team-save practice.

One inference process. Each tested checkpoint controls the saver (player 3)
in its own team_save scenario group; one reference checkpoint controls the
recoverer and both opponents everywhere. The recoverer's committed recovery
and the hogger's (Fox's) ledge stalls are scripted natively until the
recoverer is hit. Every lane has a seeded random roster and stage, shared
across tested checkpoints so lanes pair up. A save is an attempt the
recoverer escapes (edgeguard escape rules); a KO is a failure. Verified traces
of saves are written for the viewer.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import melee
import melee_sim
import numpy as np
import tensorflow as tf

from melee_sim import EnvBatch, dtypes, trace, _native
from slippi_ai import dolphin, eval_lib
from slippi_ai.sim_env import DOUBLES_STAGES
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.matchmaking import checkpoint_names
from slippi_ai.sim_env.practice import verify_trace
from slippi_ai.sim_env.scenarios import (
    CHARACTERS, TEAM_SAVE_RECOVERERS, Scenario, TeamSave, serialize)

SAVED = ('ledge_escape', 'ground_escape', 'air_escape')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--models', nargs='+', required=True, help='key=path, one group each')
  parser.add_argument('--reference', required=True, help='recoverer and opponents')
  parser.add_argument('--output', required=True)
  parser.add_argument('--lanes', type=int, default=32, help='per model, multiple of 8')
  parser.add_argument('--frames', type=int, default=960)
  parser.add_argument('--seed', type=int, default=2026100700)
  args = parser.parse_args()
  if args.lanes % 8 or args.frames % 80:
    parser.error('--lanes must be a multiple of 8 and --frames a multiple of 80')
  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=False)
  tf.config.set_visible_devices([], 'GPU')
  models = dict(m.split('=', 1) for m in args.models)
  # Empty pools keep each lane's sampled roster for the whole evaluation.
  team_save = TeamSave(recoverers=(), others=())
  rng = np.random.default_rng(args.seed)
  roster = np.stack([rng.choice(TEAM_SAVE_RECOVERERS, args.lanes),
                     np.full(args.lanes, melee.Character.FOX.value),
                     rng.choice(CHARACTERS, args.lanes), rng.choice(CHARACTERS, args.lanes)], axis=1)
  stages = [DOUBLES_STAGES[i] for i in rng.integers(len(DOUBLES_STAGES), size=args.lanes)]
  specs = [Scenario(type='team_save', name=f'team_save_{key}',
                    policies=('opponent', 'opponent', 'opponent', 'main'), team_save=team_save)
           for key in models]
  layout = Layout(specs, [args.lanes] * len(specs))
  states = {key: eval_lib.load_state(path=path) for key, path in models.items()}
  reference = eval_lib.load_state(path=args.reference)
  # Each checkpoint conditions on names its own training rules pair with the character.
  reference_names, _ = checkpoint_names(rng, reference, roster, ['Master Player'])
  saver_names = {key: checkpoint_names(rng, state, roster, ['Master Player'])[0][:, 3]
                 for key, state in states.items()}
  # Player-major rows within each group: row = player_start + player * lanes + env.
  agent_rows = {key: [] for key in models}
  reference_rows = []
  names = [None] * layout.num_players
  for key, group in zip(models, layout.groups):
    for player in range(4):
      rows = list(range(group.player_start + player * group.num_envs,
                        group.player_start + (player + 1) * group.num_envs))
      (agent_rows[key] if player == 3 else reference_rows).extend(rows)
      for lane, row in enumerate(rows):
        names[row] = saver_names[key][lane] if player == 3 else reference_names[lane, player]
  agent_ids = {key: i + 1 for i, key in enumerate(models)}
  ref_id = len(models) + 1
  agent_kwargs = {agent_ids[key]: dict(state=states[key], name=[names[r] for r in agent_rows[key]],
                                       platform='jax', jax_param_dtype='float16', batch_steps=4,
                                       seed=args.seed + agent_ids[key])
                  for key in models}
  agent_kwargs[ref_id] = dict(state=reference, name=[names[r] for r in reference_rows],
                              platform='jax', jax_param_dtype='float16', batch_steps=4,
                              seed=args.seed + ref_id)
  agent_indices = {agent_ids[key]: np.asarray(rows) for key, rows in agent_rows.items()}
  agent_indices[ref_id] = np.asarray(reference_rows)
  kwargs = [dict(players={p + 1: dolphin.AI(melee.Character(int(c))) for p, c in enumerate(roster[lane])},
                 stage=stages[lane], infinite_time=True)
            for _ in models for lane in range(args.lanes)]
  with open(os.environ['MSL_CORE_LIBRARY'], 'rb') as native:
    native_sha256 = hashlib.file_digest(native, 'sha256').hexdigest()
  manifest = dict(models=models, reference=args.reference, lanes_per_model=args.lanes,
                  frames_per_lane=args.frames, seed=args.seed, scenarios=json.loads(serialize(specs)),
                  roles=['recoverer (reference, scripted until hit)', 'hogger (reference, stalls until hit)',
                         'free opponent (reference)', 'saver (tested model)'],
                  lane_rosters=roster.tolist(), lane_stages=[s.value for s in stages],
                  names={g.name: names[g.player_slice] for g in layout.groups}, native_library=os.environ['MSL_CORE_LIBRARY'],
                  native_sha256=native_sha256, created_at=datetime.now(timezone.utc).isoformat())
  (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
  worker = JaxSimRolloutWorker(
      agent_kwargs=agent_kwargs, agent_indices=agent_indices, dolphin_kwargs=kwargs,
      num_envs=layout.num_envs, rollout_length=80, async_envs=True, inner_batch_size=8,
      layout=layout, scenario_log_dir=output / 'scenarios', seed=args.seed,
      collect_combat_stats=True)
  # Reference columns that are recoverers, by group, to audit escape-reward marks.
  recoverer_columns = {key: [i for i, row in enumerate(reference_rows)
                             if group.player_start <= row < group.player_start + group.num_envs]
                       for key, group in zip(models, layout.groups)}
  escape_marks = Counter()
  # The simulator runs ahead of the policy: an attempt can complete before its
  # final frame reaches a returned trajectory, so compare per rollout.
  audit = {key: [] for key in models}
  rows = []
  start = time.monotonic()
  with (output / 'attempts.jsonl').open('w') as stream, worker.run():
    for frame in range(80, args.frames + 1, 80):
      trajectories, stats = worker.rollout(80)
      marks = trajectories[ref_id].reward_data['practice_escape'][1:]
      for key, columns in recoverer_columns.items():
        escape_marks[key] += int(np.sum(marks[:, columns] == 1))
        audit[key].append((escape_marks[key], sum(
            r['end_reason'] in SAVED for r in rows + stats['completed_games']
            if r['scenario'] == f'team_save_{key}')))
      for row in stats['completed_games']:
        stream.write(json.dumps(row) + '\n')
      rows.extend(stats['completed_games'])
      print(json.dumps(dict(frames_per_lane=frame, completed=len(rows),
                            seconds=round(time.monotonic() - start, 1))), flush=True)
  summary = {}
  for key in models:
    mine = [r for r in rows if r['scenario'] == f'team_save_{key}']
    reasons = Counter(r['end_reason'] for r in mine)
    saved = sum(reasons[x] for x in SAVED)
    by = {}
    for field, label in (('defender', lambda v: melee.Character(v).name.lower()),
                         ('stage', lambda v: melee_sim.Stage(v).name.lower())):
      groups = {}
      for r in mine:
        groups.setdefault(label(r[field]), []).append(r['end_reason'] in SAVED)
      by[field] = {k: dict(attempts=len(v), saved=int(sum(v))) for k, v in sorted(groups.items())}
    summary[key] = dict(attempts=len(mine), saved=saved,
                        save_rate=saved / len(mine) if mine else None, endings=dict(reasons),
                        by_recoverer=by['defender'], by_stage=by['stage'],
                        escape_reward_marks=escape_marks[key],
                        cumulative_marks_and_escapes=audit[key])
  traces_dir = output / 'traces'
  traces_dir.mkdir()
  index = []
  with EnvBatch(1):
    for directory in sorted((output / 'scenarios').glob('*/traces/attempt_*')):
      info = verify_trace(directory)
      label = f'{directory.parent.parent.name}_{directory.name}'
      with np.load(directory / 'frames.npz', allow_pickle=False) as data:
        controls = data['executed']
        raw = np.zeros(len(controls) + 1, dtypes.input_dtype())
        _native.check(_native.library().msl_python_controller_inputs(
            _native.pointer(controls), controls.strides[0], _native.pointer(raw[1:]),
            raw.strides[0], len(controls)), 'convert trace controllers')
        trace.write(traces_dir / f'{label}.msltrace.json', data['observations'], raw,
                    metadata=dict(attempt=info, roles=manifest['roles']),
                    producer_version=native_sha256)
      index.append(dict(file=f'{label}.msltrace.json', scenario=directory.parent.parent.name,
                        end_reason=info['end_reason'], frames=info['frames'],
                        saved=info['end_reason'] in SAVED))
  (traces_dir / 'index.json').write_text(json.dumps(index, indent=2) + '\n')
  summary['verified_traces'] = len(index)
  summary['rollout_seconds'] = time.monotonic() - start
  (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
  print(json.dumps(summary), flush=True)


if __name__ == '__main__':
  main()
