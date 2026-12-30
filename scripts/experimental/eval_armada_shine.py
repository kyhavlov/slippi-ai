"""Batched evaluation of one Fox policy on fixed native Armada shine starts."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

import jax
from slippi_ai.msl import scenarios as native_scenarios, trace
import melee
import numpy as np

from slippi_ai import controller_nerfs, eval_lib, jax_cache
from slippi_ai.jax import tf_checkpoint
from slippi_ai.sim_env.env import SimBatchedEnvironment, neutral_controllers
from slippi_ai.sim_env.observations import (
  OUTCOME_DTYPE,
  _SIM_TO_MELEE_STAGE,
  validate_checkpoint_observations,
)
from slippi_ai.sim_env.scenarios import Scenario


def evaluate(checkpoint, name, starts, seed, output, max_clips):
  state = eval_lib.load_state(path=str(checkpoint))
  validate_checkpoint_observations(state['config'])
  policy = tf_checkpoint.load_policy_from_tf_state(state, param_dtype='float16')
  delay = policy.delay
  codes = [eval_lib.get_name_code(state, row.get('name', name)) for row in starts]
  n = len(starts)
  agent = eval_lib.JaxDelayedAgent(
    state, n, name_code=codes, policy=policy, jax_param_dtype='float16', seed=seed
  )
  execution = controller_nerfs.config_from_checkpoint(state['config'])
  stages = [melee.Stage(_SIM_TO_MELEE_STAGE[row['stage']]) for row in starts]
  seeds = np.asarray([row['seed'] for row in starts], dtype=np.uint32)
  neutral = neutral_controllers(n)
  results = {}
  with ExitStack() as cleanup:
    env = SimBatchedEnvironment(
      n,
      stage=stages,
      frame_buffer_length=240,
      scenario=Scenario(type='armada_shine'),
      action_delay=delay,
      controller_nerfs={2: execution},
      stop_after_game=True,
    )
    cleanup.callback(env.stop)
    native = env._env
    native.match_config_view['random_seed'] = seeds
    native_scenarios.configure(
      native, kind=native_scenarios.ARMADA_SHINE, seed=seeds, input_delay=delay
    )
    native.reset_all()
    env._scenario.start(np.arange(n))
    env._assignments['character'] = native.current_frame['slots'][:, :2]['char_id']
    env._refresh_observation()
    for i, row in enumerate(starts):
      if 'initial' in row:
        slots = native.current_frame['slots'][i, :2]
        assert all(
          abs(slots[p][k] - expected) < 1e-4
          for p, player in enumerate(row['initial'])
          for k, expected in player.items()
        ), row
    outcome = np.zeros((2, n), dtype=OUTCOME_DTYPE)
    for frame in range(240):
      obs = env.current_state(np.full(n, frame == 0))
      prediction = agent.step(obs.gamestates[2], obs.needs_reset)
      action = agent.embed_controller.decode(jax.device_get(prediction.controller_state))
      env.advance({1: neutral, 2: action})
      completed = env.pop_completed_games()
      if completed:
        env.write_outcomes(outcome, np.zeros(n, dtype=bool))
        for row in completed:
          lane = row['env_id']
          if lane in results:
            continue
          if (
            not outcome[1, lane]['terminal'] or bool(outcome[1, lane]['result']) != row['shine_ko']
          ):
            raise RuntimeError(f'Practice outcome disagrees with shine scoring in lane {lane}')
          results[lane] = row
      if len(results) == n:
        break
    if len(results) != n:
      raise RuntimeError(f'{n - len(results)} starts did not terminate')
    frames = native.gamestate_view[: native.t + 1]
    ordered = [
      dict(results[i], **{'case_seed': int(seeds[i]), 'name': starts[i].get('name', name)})
      for i in range(n)
    ]
    outcomes = Counter()
    for i, row in enumerate(ordered):
      attempt = frames[: row['frames'] + 1, i]
      row['attempted_shine'] = bool(np.isin(attempt['slots'][:, 1]['action_id'], (360, 365)).any())
      outcome = (
        'shine-ko'
        if row['shine_ko']
        else 'wall-tech'
        if row['wall_tech']
        else 'shine-hit'
        if row['shine_hit']
        else row['end_reason'].replace('_', '-')
      )
      if outcomes[outcome] < max_clips:
        count = outcomes[outcome] + 1
        path = output / f'{outcome}-{count:02}.msltrace.json'
        trace.write(path, attempt, metadata={'Armada shine': outcome, **row})
        row['clip'] = path.name
      outcomes[outcome] += 1
  (output / 'attempts.json').write_text(json.dumps(ordered, indent=2) + '\n')
  totals = {
    key: sum(r[key] for r in ordered)
    for key in ('attempted_shine', 'shine_hit', 'shine_ko', 'wall_tech', 'ko', 'attacker_deaths')
  }
  summary = dict(
    checkpoint=str(checkpoint),
    step=state.get('step'),
    attempts=n,
    delay=delay,
    frame_skip=policy.frame_skip,
    outcomes=outcomes,
    **totals,
  )
  (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
  return summary


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('checkpoint', type=Path)
  parser.add_argument('starts', type=Path, help='JSON rows with native stage and scenario seed')
  parser.add_argument('output', type=Path)
  parser.add_argument('--name', required=True, help='Fox conditioning name in the checkpoint')
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--clips-per-result', type=int, default=2)
  parser.add_argument('--batch-size', type=int, default=128)
  parser.add_argument('--limit', type=int)
  parser.add_argument('--clips', type=int, default=12)
  parser.add_argument(
    '--recorded-attacker',
    action='store_true',
    help='Use the human attacker inputs to test the adaptive defense',
  )
  args = parser.parse_args()
  jax_cache.configure()
  if args.starts.suffix == '.zip':
    from scripts.experimental.armada_shine_bank_eval import evaluate as evaluate_bank

    checkpoint = None if args.recorded_attacker else args.checkpoint
    print(
      json.dumps(
        evaluate_bank(
          checkpoint,
          args.name,
          args.starts,
          args.output,
          args.batch_size,
          args.limit,
          args.clips,
          args.seed,
        ),
        indent=2,
      ),
      flush=True,
    )
    return
  if args.recorded_attacker:
    parser.error('--recorded-attacker requires a replay start bank')
  starts = json.loads(args.starts.read_text())
  args.output.mkdir(parents=True, exist_ok=False)
  print(
    json.dumps(
      evaluate(args.checkpoint, args.name, starts, args.seed, args.output, args.clips_per_result),
      indent=2,
    ),
    flush=True,
  )


if __name__ == '__main__':
  main()
