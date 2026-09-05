import argparse
import json
import multiprocessing as mp
import time
import traceback
from collections import Counter, defaultdict, deque
from pathlib import Path

import jax
import melee
import melee_sim
import numpy as np
from flax import nnx

from slippi_ai.jax.rl import build as rl_build
from slippi_ai.sim_env import jax_rollout
from slippi_ai.sim_env import multiprocess_env
from slippi_ai import dolphin
from slippi_ai import eval_lib
from slippi_ai import sim_env
from slippi_ai import utils
from slippi_ai.jax import agents as jax_agents
from slippi_ai.jax import tf_checkpoint
from slippi_ai.types import Buttons, Controller


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--model-a', required=True)
  parser.add_argument('--model-b', required=True)
  parser.add_argument('--workers', type=int, default=8)
  parser.add_argument('--batch-size', type=int, default=256)
  parser.add_argument(
      '--games', type=int, default=250,
      help='Recorded games per assignment (doubled only with --swap-sides).')
  parser.add_argument('--length', type=int, default=128)
  parser.add_argument('--max-game-frames', type=int, default=28800)
  parser.add_argument(
      '--num-players', type=int, choices=(2, 4), default=2,
      help='Use 4 for doubles teams (ports 1/4 versus ports 2/3).')
  parser.add_argument(
      '--swap-sides', action='store_true',
      help='Run a second round with the models assigned to opposite teams.')
  parser.add_argument(
      '--character-pool',
      default='')
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--sample-temperature', type=float, default=1.0)
  parser.add_argument('--learner-param-dtype', choices=('float32', 'bfloat16'),
                      default='float32')
  parser.add_argument('--barrier-timeout', type=float, default=900.0)
  parser.add_argument('--print-every', type=int, default=100)
  parser.add_argument('--output-json', default='')
  args = parser.parse_args()
  if args.workers <= 0 or args.batch_size <= 0 or args.games <= 0:
    raise ValueError('--workers, --batch-size, and --games must be positive')
  if not args.character_pool:
    args.character_pool = (
        'fox,falco' if args.num_players == 2
        else 'fox,falco,cptfalcon,marth,sheik')

  model_a = eval_lib.load_state(path=args.model_a)
  model_b = eval_lib.load_state(path=args.model_b)
  spacing = multiprocess_env.default_controller_spacing(model_a)
  if spacing != multiprocess_env.default_controller_spacing(model_b):
    raise ValueError('model controller embeddings use different spacing')

  summaries = []
  for a_team in ((0, 1) if args.swap_sides else (0,)):
    summaries.append(_run_round(
        args=args,
        model_a=model_a,
        model_b=model_b,
        controller_spacing=spacing,
        a_team=a_team,
    ))

  game_records = []
  for round_index, summary in enumerate(summaries):
    for record in summary.pop('game_records'):
      record['game_id'] = len(game_records)
      record['round'] = round_index
      game_records.append(record)

  result = {
      'model_a': args.model_a,
      'model_b': args.model_b,
      'character_pool': args.character_pool,
      'num_players': args.num_players,
      'games_per_assignment': args.games,
      'swap_sides': args.swap_sides,
      'rounds': summaries,
      'aggregate': _aggregate_rounds(summaries),
      'games': game_records,
  }
  if args.output_json:
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True))
  print(json.dumps(result, indent=2, sort_keys=True))


def _run_round(
    *,
    args,
    model_a: dict,
    model_b: dict,
    controller_spacing: tuple[int, int],
    a_team: int,
) -> dict:
  total_batch = args.workers * args.batch_size
  total_players = total_batch * args.num_players
  model_batch = total_players // 2
  ctx = mp.get_context('spawn')

  obs_owner = multiprocess_env.SharedArrayOwner()
  game_batch = sim_env.make_game_batch_buffers(
      total_batch,
      num_players=args.num_players,
      array_factory=obs_owner.array)
  action_owner = multiprocess_env.SharedArrayOwner()
  action = multiprocess_env.shared_action_buffer(total_players, action_owner.array)

  obs_barrier = ctx.Barrier(args.workers + 1)
  action_barrier = ctx.Barrier(args.workers + 1)
  stop_event = ctx.Event()
  step_counters = ctx.Array('i', args.workers * 4, lock=False)
  result_queue = ctx.Queue()
  processes = []

  try:
    for worker_id in range(args.workers):
      offset = worker_id * args.batch_size
      process = ctx.Process(
          target=_worker_main,
          args=(
              worker_id,
              args.batch_size,
              total_batch,
              offset,
              args.length,
              args.max_game_frames,
              args.num_players,
              args.character_pool,
              args.seed,
              args.games // args.workers + (worker_id < args.games % args.workers),
              obs_owner.specs,
              action_owner.specs,
              controller_spacing,
              obs_barrier,
              action_barrier,
              stop_event,
              step_counters,
              args.barrier_timeout,
              result_queue,
          ),
      )
      process.start()
      processes.append(process)

    agent_a = _build_agent(
        model_a, model_batch, args.sample_temperature,
        args.learner_param_dtype, seed=0)
    agent_b = _build_agent(
        model_b, model_batch, args.sample_temperature,
        args.learner_param_dtype, seed=1)
    action_queue_a = _action_delay_queue(agent_a)
    action_queue_b = _action_delay_queue(agent_b)
    multiprocess_env.barrier_wait(
        obs_barrier, args.barrier_timeout, 'initial observations')

    a_slice, b_slice = _model_slices(
        a_team, total_batch, args.num_players)
    completed_games = 0
    step = 0
    start = time.perf_counter()
    timings = defaultdict(float)
    counters = defaultdict(int)

    while completed_games < args.games:
      policy_start = time.perf_counter()
      reset_a = np.asarray(game_batch.needs_reset[a_slice], dtype=np.bool_)
      reset_b = np.asarray(game_batch.needs_reset[b_slice], dtype=np.bool_)
      _reset_action_delay_queue(action_queue_a, agent_a, reset_a)
      _reset_action_delay_queue(action_queue_b, agent_b, reset_b)
      ctrl_a = agent_a.step_controller_state(
          _slice_tree(game_batch.game, a_slice),
          reset_a)
      ctrl_b = agent_b.step_controller_state(
          _slice_tree(game_batch.game, b_slice),
          reset_b)
      ctrl_a = _delay_action(action_queue_a, ctrl_a)
      ctrl_b = _delay_action(action_queue_b, ctrl_b)
      policy_done = time.perf_counter()

      invalid = 0
      invalid += _copy_controller_slice(action, ctrl_a, a_slice, controller_spacing)
      invalid += _copy_controller_slice(action, ctrl_b, b_slice, controller_spacing)
      action_done = time.perf_counter()
      multiprocess_env.barrier_wait(
          action_barrier, args.barrier_timeout, 'action release')
      release_done = time.perf_counter()
      multiprocess_env.barrier_wait(
          obs_barrier, args.barrier_timeout, 'observation wait')
      obs_done = time.perf_counter()

      done, stockout, timeout, max_frame = multiprocess_env.sum_step_counters(
          step_counters, args.workers)
      completed_games += done
      counters['done'] += done
      counters['stockout'] += stockout
      counters['timeout'] += timeout
      counters['max_frame_reached'] += max_frame
      counters['invalid_actions'] += invalid
      timings['policy_s'] += policy_done - policy_start
      timings['action_copy_s'] += action_done - policy_done
      timings['action_release_s'] += release_done - action_done
      timings['obs_wait_s'] += obs_done - release_done
      step += 1

      if args.print_every and step % args.print_every == 0:
        elapsed = time.perf_counter() - start
        print(
            f'round_a_team={a_team} steps={step} games={completed_games} '
            f'env_steps_per_sec={total_batch * step / max(elapsed, 1e-9):.1f}',
            flush=True,
        )

    stop_event.set()
    action_barrier.abort()
    worker_results = [result_queue.get(timeout=30.0) for _ in processes]
    for process in processes:
      process.join(timeout=10.0)
      if process.exitcode != 0:
        raise RuntimeError(f'worker {process.pid} exited with {process.exitcode}')

    elapsed = time.perf_counter() - start
    game_records = []
    for result in worker_results:
      for record in result.pop('game_records', []):
        record['model_a_team'] = a_team
        record['model_b_team'] = 1 - a_team
        record['model_a_ports'] = [
            port for port, team in enumerate(_team_ids(args.num_players), start=1)
            if team == a_team
        ]
        record['model_b_ports'] = [
            port for port, team in enumerate(_team_ids(args.num_players), start=1)
            if team != a_team
        ]
        record['model_a_characters'] = record[f'team{a_team}_characters']
        record['model_b_characters'] = record[f'team{1 - a_team}_characters']
        winner_team = record['winner_team']
        record['winner_model'] = (
            'tie' if winner_team is None
            else 'model_a' if winner_team == a_team
            else 'model_b'
        )
        game_records.append(record)
    game_records.sort(key=lambda item: (
        item['worker_id'], item['lane_id'], item['episode']))
    team_stats = _combine_worker_stats(worker_results)
    model_stats = _map_team_stats_to_models(team_stats, a_team)
    return {
        'a_team': a_team,
        'elapsed_sec': elapsed,
        'steps': step,
        'env_steps_per_sec': total_batch * step / max(elapsed, 1e-9),
        'main_timings_sec': dict(timings),
        'main_counters': dict(counters),
        'team_stats': team_stats,
        'model_stats': model_stats,
        'worker_results': worker_results,
        'game_records': game_records,
    }
  finally:
    for process in processes:
      if process.is_alive():
        process.terminate()
      process.join(timeout=1.0)
    obs_owner.close()
    action_owner.close()
    obs_owner.unlink()
    action_owner.unlink()


def _worker_main(
    worker_id: int,
    batch_size: int,
    total_batch: int,
    offset: int,
    length: int,
    max_game_frames: int,
    num_players: int,
    character_pool: str,
    random_seed: int,
    game_quota: int,
    obs_specs: list[multiprocess_env.SharedArraySpec],
    action_specs: list[multiprocess_env.SharedArraySpec],
    controller_spacing: tuple[int, int],
    obs_barrier,
    action_barrier,
    stop_event,
    step_counters,
    barrier_timeout: float,
    result_queue,
):
  obs_attacher = multiprocess_env.SharedArrayAttacher(obs_specs)
  action_attacher = multiprocess_env.SharedArrayAttacher(action_specs)
  env = None
  try:
    game_batch = sim_env.make_game_batch_buffers(
        total_batch,
        num_players=num_players,
        array_factory=obs_attacher.array,
    )
    action = multiprocess_env.shared_action_buffer(
        total_batch * num_players, action_attacher.array)
    first_assignment = sim_env.character_assignments_for_pool(
        character_pool, 1, offset, num_players=num_players)[0]
    env = sim_env.SimBatchedEnvironment(
        num_envs=batch_size,
        players={
            port: dolphin.AI(character)
            for port, character in enumerate(first_assignment, start=1)
        },
        length=length,
        stage=multiprocess_env.cycle_stages(batch_size, offset),
        character_pool=character_pool,
        max_frame_id=max_game_frames - 123,
        random_seed=random_seed + offset,
    )
    env_slice = slice(offset, offset + batch_size)
    post_step_frame = np.empty_like(env.buffers.gamestate_view[env.cursor])
    game_batch.fill_slice(
        env.buffers.gamestate_view[env.cursor],
        np.ones(batch_size, dtype=np.bool_),
        env_slice,
        env._last_controllers,
        controller_slice=slice(None),
    )
    multiprocess_env.barrier_wait(
        obs_barrier, barrier_timeout, f'worker {worker_id} initial observations')

    stats = _empty_team_stats()
    current_characters = np.asarray([
        [int(character.value) for character in assignment]
        for assignment in env._character_assignments
    ], dtype=np.uint8)
    current_frame_seeds = env._frame_seeds.copy()
    episode_indices = np.zeros(batch_size, dtype=np.int64)
    game_records = []
    lane_quotas = np.full(
        batch_size, game_quota // batch_size, dtype=np.int64)
    lane_quotas[:game_quota % batch_size] += 1
    timings = defaultdict(float)
    counters = defaultdict(int)
    while not stop_event.is_set():
      try:
        multiprocess_env.barrier_wait(
            action_barrier, barrier_timeout, f'worker {worker_id} action wait')
      except RuntimeError:
        if stop_event.is_set():
          break
        raise
      if stop_event.is_set():
        break

      step_start = time.perf_counter()
      needs_reset, terminal = multiprocess_env.step_worker_with_shared_actions(
          env,
          action,
          total_batch=total_batch,
          offset=offset,
          batch_size=batch_size,
          max_frame_id=max_game_frames - 123,
          controller_spacing=controller_spacing,
          post_step_frame_out=post_step_frame,
      )
      step_done = time.perf_counter()
      recorded_reset = np.logical_and(needs_reset, lane_quotas > 0)
      _record_done_stats(
          post_step_frame,
          recorded_reset,
          terminal,
          stats,
          num_players,
          current_characters,
          current_frame_seeds,
          episode_indices,
          worker_id,
          offset,
          game_records,
      )
      lane_quotas[recorded_reset] -= 1
      for env_id in np.flatnonzero(needs_reset):
        current_characters[env_id] = [
            int(character.value)
            for character in env._character_assignments[env_id]
        ]
        current_frame_seeds[env_id] = env._frame_seeds[env_id]
      episode_indices[needs_reset] += 1
      game_batch.fill_slice(
          env.buffers.gamestate_view[env.cursor],
          needs_reset,
          env_slice,
          env._last_controllers,
          controller_slice=slice(None),
      )
      fill_done = time.perf_counter()
      done_count = int(recorded_reset.sum())
      stockout_count = int(terminal['stockout'][recorded_reset].sum())
      timeout_count = int(
          terminal['max_frame_reached'][recorded_reset].sum())
      multiprocess_env.write_step_counters(
          step_counters,
          worker_id,
          done_count,
          stockout_count,
          timeout_count,
          timeout_count,
      )
      multiprocess_env.barrier_wait(
          obs_barrier, barrier_timeout, f'worker {worker_id} observation release')
      obs_done = time.perf_counter()
      timings['step_s'] += step_done - step_start
      timings['fill_s'] += fill_done - step_done
      timings['obs_release_s'] += obs_done - fill_done
      counters['done'] += done_count
      counters['stockout'] += stockout_count
      counters['timeout'] += timeout_count

    result_queue.put({
        'worker_id': worker_id,
        'batch_size': batch_size,
        'timings_sec': dict(timings),
        'counters': dict(counters),
        'stats': _jsonable_team_stats(stats),
        'game_records': game_records,
    })
  except BaseException:
    result_queue.put({
        'worker_id': worker_id,
        'error': traceback.format_exc(),
    })
    raise
  finally:
    if env is not None:
      env.stop()
    obs_attacher.close()
    action_attacher.close()


def _build_agent(
    state: dict,
    batch_size: int,
    sample_temperature: float,
    param_dtype: str,
    seed: int,
):
  policy = tf_checkpoint.load_policy_from_tf_state(state, param_dtype=param_dtype)
  name_code = rl_build.name_code_from_state(state, batch_size)
  return jax_agents.BasicAgent(
      policy,
      batch_size=batch_size,
      name_code=name_code,
      rngs=nnx.Rngs(seed),
      sample_kwargs=dict(temperature=sample_temperature),
      compile=True,
      pack_args=True,
  )


def _action_delay_queue(agent: jax_agents.BasicAgent) -> deque:
  return deque([
      agent._policy.controller_head.dummy_controller([agent._batch_size])
      for _ in range(agent._policy.delay)
  ])


def _delay_action(action_queue: deque, controller_state: Controller) -> Controller:
  if not action_queue:
    return controller_state
  action_queue.append(controller_state)
  return action_queue.popleft()


def _reset_action_delay_queue(
    action_queue: deque,
    agent: jax_agents.BasicAgent,
    reset_mask: np.ndarray,
):
  if not np.any(reset_mask):
    return
  jax_rollout.reset_delay_queue_lanes(
      action_queue,
      agent._policy.controller_head.dummy_controller([agent._batch_size]),
      reset_mask,
  )


def _model_slices(
    a_team: int,
    total_batch: int,
    num_players: int,
) -> tuple[np.ndarray, np.ndarray]:
  team_sources = ((0,), (1,)) if num_players == 2 else ((0, 3), (1, 2))

  def indices(team: int) -> np.ndarray:
    return np.concatenate([
        np.arange(source * total_batch, (source + 1) * total_batch)
        for source in team_sources[team]
    ])

  return indices(a_team), indices(1 - a_team)


def _team_ids(num_players: int) -> tuple[int, ...]:
  return (0, 1) if num_players == 2 else (0, 1, 1, 0)


def _slice_tree(tree, item):
  return utils.map_single_structure(lambda x: np.asarray(x)[item], tree)


def _copy_controller_slice(
    dst: Controller,
    src: Controller,
    dst_slice,
    spacing: tuple[int, int],
) -> int:
  invalid = 0
  axis_spacing, shoulder_spacing = spacing
  for dst_arr, src_arr, limit in (
      (dst.main_stick.x, src.main_stick.x, axis_spacing),
      (dst.main_stick.y, src.main_stick.y, axis_spacing),
      (dst.c_stick.x, src.c_stick.x, axis_spacing),
      (dst.c_stick.y, src.c_stick.y, axis_spacing),
      (dst.shoulder, src.shoulder, shoulder_spacing),
  ):
    values = np.asarray(src_arr)
    invalid += int((values < 0).sum() + (values > limit).sum())
    dst_arr[dst_slice] = values
  for name in Buttons._fields:
    getattr(dst.buttons, name)[dst_slice] = np.asarray(getattr(src.buttons, name))
  return invalid


def _empty_team_stats() -> dict:
  return {
      'games': 0,
      'team0_wins': 0,
      'team1_wins': 0,
      'ties': 0,
      'stock_decisions': 0,
      'percent_decisions': 0,
      'team0_percent_sum': 0.0,
      'team1_percent_sum': 0.0,
      'frame_sum': 0.0,
      'stage_counts': Counter(),
      'character_matchups': defaultdict(Counter),
      'terminal_alive_counts': Counter(),
      'terminal_team_stock_counts': Counter(),
  }


def _record_done_stats(
    post_step_frame: np.ndarray,
    needs_reset: np.ndarray,
    terminal: np.ndarray,
    stats: dict,
    num_players: int,
    characters: np.ndarray,
    frame_seeds: np.ndarray,
    episode_indices: np.ndarray,
    worker_id: int,
    offset: int,
    game_records: list[dict],
):
  done_ids = np.flatnonzero(needs_reset)
  if done_ids.size == 0:
    return
  players = [
      _source_slot(post_step_frame, source)
      for source in range(num_players)
  ]
  team_sources = ((0,), (1,)) if num_players == 2 else ((0, 3), (1, 2))
  team_stocks = [
      sum((players[source]['stocks'][done_ids] for source in sources),
          start=np.zeros(done_ids.size, dtype=np.uint8))
      for sources in team_sources
  ]
  team_percents = [
      sum((players[source]['percent'][done_ids] for source in sources),
          start=np.zeros(done_ids.size, dtype=np.float32))
      for sources in team_sources
  ]
  terminal_done = terminal[done_ids]
  team0_stock_win = team_stocks[0] > team_stocks[1]
  team1_stock_win = team_stocks[1] > team_stocks[0]
  equal_stocks = team_stocks[0] == team_stocks[1]
  team0_percent_win = np.logical_and(
      equal_stocks, team_percents[0] < team_percents[1])
  team1_percent_win = np.logical_and(
      equal_stocks, team_percents[1] < team_percents[0])
  team0_wins = np.logical_or(team0_stock_win, team0_percent_win)
  team1_wins = np.logical_or(team1_stock_win, team1_percent_win)
  ties = np.logical_not(np.logical_or(team0_wins, team1_wins))
  stats['games'] += int(done_ids.size)
  stats['team0_wins'] += int(team0_wins.sum())
  stats['team1_wins'] += int(team1_wins.sum())
  stats['ties'] += int(ties.sum())
  stats['stock_decisions'] += int(np.logical_not(equal_stocks).sum())
  stats['percent_decisions'] += int(
      np.logical_or(team0_percent_win, team1_percent_win).sum())
  stats['team0_percent_sum'] += float(np.sum(team_percents[0]))
  stats['team1_percent_sum'] += float(np.sum(team_percents[1]))
  stats['frame_sum'] += float(
      np.sum(terminal['frame_id'][done_ids] + 123))
  stats['stage_counts'].update(map(int, post_step_frame['stage_id'][done_ids]))
  for result_index, done_id in enumerate(done_ids):
    matchup = tuple(
        tuple(sorted(int(characters[done_id, source]) for source in sources))
        for sources in team_sources
    )
    outcomes = stats['character_matchups'][matchup]
    outcomes['games'] += 1
    if team0_wins[result_index]:
      outcomes['team0_wins'] += 1
    elif team1_wins[result_index]:
      outcomes['team1_wins'] += 1
    else:
      outcomes['ties'] += 1
    initial_character_ids = [
        int(characters[done_id, source]) for source in range(num_players)
    ]
    initial_characters = [
        _character_name(character_id)
        for character_id in initial_character_ids
    ]
    final_stocks = [
        int(players[source]['stocks'][done_id])
        for source in range(num_players)
    ]
    final_percents = [
        float(players[source]['percent'][done_id])
        for source in range(num_players)
    ]
    terminal_row = terminal_done[result_index]
    winner_team = (
        0 if team0_wins[result_index]
        else 1 if team1_wins[result_index]
        else None
    )
    decision = (
        'stocks' if not equal_stocks[result_index]
        else 'percent' if not ties[result_index]
        else 'tie'
    )
    finish_reason = (
        'timeout' if terminal_row['max_frame_reached']
        else 'stockout' if terminal_row['stockout']
        else 'match_end' if terminal_row['match_ended']
        else 'other'
    )
    game_records.append({
        'pair_id': f'{worker_id}:{offset + int(done_id)}:'
                   f'{int(episode_indices[done_id])}',
        'worker_id': worker_id,
        'lane_id': offset + int(done_id),
        'episode': int(episode_indices[done_id]),
        'frame_pre_random_seed': int(frame_seeds[done_id]),
        'stage_id': int(post_step_frame['stage_id'][done_id]),
        'stage': _stage_name(post_step_frame['stage_id'][done_id]),
        'initial_character_ids': initial_character_ids,
        'initial_characters': initial_characters,
        'team0_characters': [
            initial_characters[source] for source in team_sources[0]
        ],
        'team1_characters': [
            initial_characters[source] for source in team_sources[1]
        ],
        'winner_team': winner_team,
        'decision': decision,
        'finish_reason': finish_reason,
        'game_length_frames': int(terminal_row['frame_id']) + 123,
        'terminal_frame_id': int(terminal_row['frame_id']),
        'final_stocks': final_stocks,
        'final_percents': final_percents,
        'team_final_stocks': [
            int(team_stocks[0][result_index]),
            int(team_stocks[1][result_index]),
        ],
        'team_final_percents': [
            float(team_percents[0][result_index]),
            float(team_percents[1][result_index]),
        ],
        'alive_count': int(terminal_row['alive_count']),
        'alive_team_count': int(terminal_row['alive_team_count']),
    })
  stats['terminal_alive_counts'].update(map(int, terminal_done['alive_count']))
  stats['terminal_team_stock_counts'].update(
      (int(a), int(b)) for a, b in zip(*team_stocks))


def _source_slot(frame: np.ndarray, source_player: int) -> np.ndarray:
  slots = frame['slots']
  for slot_index in range(slots.shape[1]):
    slot = slots[:, slot_index]
    if np.any(slot['present']) and np.all(slot['source_player'] == source_player):
      return slot
  raise RuntimeError(f'missing source player {source_player}')


def _character_name(character_id: int) -> str:
  try:
    return melee.Character(int(character_id)).name.lower()
  except ValueError:
    return f'unknown_{int(character_id)}'


def _stage_name(stage_id: int) -> str:
  try:
    return melee_sim.Stage(int(stage_id)).name.lower()
  except ValueError:
    return f'unknown_{int(stage_id)}'


def _jsonable_team_stats(stats: dict) -> dict:
  games = max(1, int(stats['games']))
  return {
      'games': int(stats['games']),
      'team0_wins': int(stats['team0_wins']),
      'team1_wins': int(stats['team1_wins']),
      'ties': int(stats['ties']),
      'stock_decisions': int(stats['stock_decisions']),
      'percent_decisions': int(stats['percent_decisions']),
      'team0_avg_end_percent': stats['team0_percent_sum'] / games,
      'team1_avg_end_percent': stats['team1_percent_sum'] / games,
      'avg_game_length_frames': stats['frame_sum'] / games,
      'stage_counts': {str(k): int(v) for k, v in stats['stage_counts'].items()},
      'character_matchups': {
          f'{"+".join(map(str, matchup[0]))}|'
          f'{"+".join(map(str, matchup[1]))}': {
              name: int(outcomes[name])
              for name in ('games', 'team0_wins', 'team1_wins', 'ties')
          }
          for matchup, outcomes in stats['character_matchups'].items()
      },
      'terminal_alive_counts': {
          str(k): int(v) for k, v in stats['terminal_alive_counts'].items()
      },
      'terminal_team_stock_counts': {
          f'{k[0]}:{k[1]}': int(v)
          for k, v in stats['terminal_team_stock_counts'].items()
      },
  }


def _combine_worker_stats(worker_results: list[dict]) -> dict:
  combined = _empty_team_stats()
  for result in worker_results:
    if 'error' in result:
      raise RuntimeError(result['error'])
    stats = result['stats']
    combined['games'] += stats['games']
    combined['team0_wins'] += stats['team0_wins']
    combined['team1_wins'] += stats['team1_wins']
    combined['ties'] += stats['ties']
    combined['stock_decisions'] += stats['stock_decisions']
    combined['percent_decisions'] += stats['percent_decisions']
    combined['team0_percent_sum'] += (
        stats['team0_avg_end_percent'] * max(1, stats['games']))
    combined['team1_percent_sum'] += (
        stats['team1_avg_end_percent'] * max(1, stats['games']))
    combined['frame_sum'] += stats['avg_game_length_frames'] * max(1, stats['games'])
    combined['stage_counts'].update({int(k): v for k, v in stats['stage_counts'].items()})
    for key, outcomes in stats['character_matchups'].items():
      team0, team1 = key.split('|')
      matchup = (
          tuple(map(int, team0.split('+'))),
          tuple(map(int, team1.split('+'))),
      )
      combined['character_matchups'][matchup].update(outcomes)
    combined['terminal_alive_counts'].update({
        int(k): v for k, v in stats.get('terminal_alive_counts', {}).items()})
    for key, value in stats.get('terminal_team_stock_counts', {}).items():
      a, b = key.split(':')
      combined['terminal_team_stock_counts'][(int(a), int(b))] += value
  return _jsonable_team_stats(combined)


def _map_team_stats_to_models(team_stats: dict, a_team: int) -> dict:
  if a_team == 0:
    a_wins = team_stats['team0_wins']
    b_wins = team_stats['team1_wins']
    a_percent = team_stats['team0_avg_end_percent']
    b_percent = team_stats['team1_avg_end_percent']
  else:
    a_wins = team_stats['team1_wins']
    b_wins = team_stats['team0_wins']
    a_percent = team_stats['team1_avg_end_percent']
    b_percent = team_stats['team0_avg_end_percent']
  games = max(1, team_stats['games'])
  character_matchups = {}
  for matchup, outcomes in team_stats['character_matchups'].items():
    team0, team1 = matchup.split('|')
    model_matchup = matchup if a_team == 0 else f'{team1}|{team0}'
    character_matchups[model_matchup] = {
        'games': outcomes['games'],
        'model_a_wins': outcomes[f'team{a_team}_wins'],
        'model_b_wins': outcomes[f'team{1 - a_team}_wins'],
        'ties': outcomes['ties'],
    }
  return {
      'model_a_wins': a_wins,
      'model_b_wins': b_wins,
      'ties': team_stats['ties'],
      'stock_decisions': team_stats['stock_decisions'],
      'percent_decisions': team_stats['percent_decisions'],
      'model_a_winrate': a_wins / games,
      'model_b_winrate': b_wins / games,
      'model_a_avg_end_percent': a_percent,
      'model_b_avg_end_percent': b_percent,
      'character_matchups': character_matchups,
  }


def _aggregate_rounds(rounds: list[dict]) -> dict:
  games = 0
  a_wins = 0
  b_wins = 0
  ties = 0
  stock_decisions = 0
  percent_decisions = 0
  timeouts = 0
  character_matchups = defaultdict(Counter)
  for item in rounds:
    stats = item['model_stats']
    games += item['team_stats']['games']
    a_wins += stats['model_a_wins']
    b_wins += stats['model_b_wins']
    ties += stats['ties']
    stock_decisions += stats['stock_decisions']
    percent_decisions += stats['percent_decisions']
    timeouts += item['main_counters']['timeout']
    for matchup, outcomes in stats['character_matchups'].items():
      character_matchups[matchup].update(outcomes)
  denom = max(1, games)
  return {
      'games': games,
      'model_a_wins': a_wins,
      'model_b_wins': b_wins,
      'ties': ties,
      'stock_decisions': stock_decisions,
      'percent_decisions': percent_decisions,
      'timeouts': timeouts,
      'model_a_winrate': a_wins / denom,
      'model_b_winrate': b_wins / denom,
      'character_matchups': {
          matchup: {
              name: int(outcomes[name])
              for name in ('games', 'model_a_wins', 'model_b_wins', 'ties')
          }
          for matchup, outcomes in character_matchups.items()
      },
  }


if __name__ == '__main__':
  main()
