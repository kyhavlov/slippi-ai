# Make sure not to import things unless we're the main module.
# This allows child processes to avoid importing tensorflow,
# which uses a lot of memory.
import math
import json
import time
from pathlib import Path


def win_rate_interval(wins, games):
  """Wilson 95% interval, counting ties as non-wins."""
  if games <= 0:
    raise ValueError('At least one completed game is required')
  rate = wins / games
  z2 = 1.96 ** 2
  center = (rate + z2 / (2 * games)) / (1 + z2 / games)
  radius = 1.96 * math.sqrt(rate * (1 - rate) / games + z2 / (4 * games ** 2)) / (1 + z2 / games)
  return [max(0, center - radius), min(1, center + radius)]

if __name__ == '__main__':
  # https://github.com/python/cpython/issues/87115
  __spec__ = None

  from absl import app, flags
  import fancyflags as ff

  from slippi_ai import eval_lib, dolphin, utils, evaluators, flag_utils

  default_dolphin_config = dolphin.DolphinConfig(
      infinite_time=False,
      headless=True,
  )
  DOLPHIN = ff.DEFINE_dict(
      'dolphin', **flag_utils.get_flags_from_default(default_dolphin_config))

  ROLLOUT_LENGTH = flags.DEFINE_integer(
      'rollout_length', 60 * 60, 'number of steps per rollout')
  NUM_ENVS = flags.DEFINE_integer('num_envs', 1, 'Number of environments.')

  FAKE_ENVS = flags.DEFINE_boolean('fake_envs', False, 'Use fake environments.')
  ASYNC_ENVS = flags.DEFINE_boolean('async_envs', False, 'Use async environments.')
  SIM_ENVS = flags.DEFINE_boolean('sim_envs', False, 'Use the decomp simulator.')
  NUM_PLAYERS = flags.DEFINE_integer('num_players', 2, 'Two players or four doubles players.')
  CHARACTER_POOL = flags.DEFINE_string('character_pool', 'fox,falco', 'Sim character pool.')
  NUM_GAMES = flags.DEFINE_integer('num_games', 128, 'Total recorded sim games across assignments.')
  SWAP_SIDES = flags.DEFINE_boolean('swap_sides', True, 'Evaluate both model/team assignments.')
  SEED = flags.DEFINE_integer('seed', 0, 'Matchup and native simulator seed.')
  MAX_GAME_FRAMES = flags.DEFINE_integer('max_game_frames', 28800, 'Last sim game frame; the countdown starts at -123.')
  OUTPUT_JSON = flags.DEFINE_string('output_json', None, 'Write sim evaluation results and game records.')
  NUM_ENV_STEPS = flags.DEFINE_integer(
      'num_env_steps', 0, 'Number of environment steps to batch.')
  INNER_BATCH_SIZE = flags.DEFINE_integer(
      'inner_batch_size', 1, 'Number of environments to run sequentially.')

  USE_GPU = flags.DEFINE_boolean('use_gpu', False, 'Use GPU for inference.')
  NUM_AGENT_STEPS = flags.DEFINE_integer(
      'num_agent_steps', 0, 'Number of agent steps to batch.')

  agent_flags = eval_lib.BATCH_AGENT_FLAGS.copy()
  agent_flags['jit_compile'] = ff.Boolean(True)
  AGENT = ff.DEFINE_dict('agent', **agent_flags)

  SELF_PLAY = flags.DEFINE_boolean('self_play', False, 'Self play.')
  OPPONENT = ff.DEFINE_dict('opponent', **eval_lib.BATCH_PLAYER_FLAGS)

  NUM_WORKERS = flags.DEFINE_integer('num_workers', 0, 'Number of rollout workers.')

  def main(_):
    if SIM_ENVS.value:
      return run_sim_evaluation()
    p1_agent_kwargs: dict = AGENT.value.copy()
    state = eval_lib.load_state(
        path=p1_agent_kwargs.pop('path'),
        tag=p1_agent_kwargs.pop('tag'))
    p1_agent_kwargs.update(
        state=state,
        batch_steps=NUM_AGENT_STEPS.value,
    )

    agent_kwargs = {1: p1_agent_kwargs}

    if SELF_PLAY.value:
      p2 = dolphin.AI()
      agent_kwargs[2] = p1_agent_kwargs
    else:
      p2 = eval_lib.get_player(**OPPONENT.value)

      if isinstance(p2, dolphin.AI):
        p2_agent_kwargs: dict = OPPONENT.value['ai']
        p2_state = eval_lib.load_state(
            path=p2_agent_kwargs.pop('path'),
            tag=p2_agent_kwargs.pop('tag'))
        p2_agent_kwargs.update(
            state=p2_state,
            batch_steps=NUM_AGENT_STEPS.value,
        )
        agent_kwargs[2] = p2_agent_kwargs

    players = {1: dolphin.AI(), 2: p2}
    dolphin_kwargs = dolphin.DolphinConfig.kwargs_from_flags(DOLPHIN.value)
    dolphin_kwargs.update(players=players)

    env_kwargs = {}
    if ASYNC_ENVS.value:
      env_kwargs.update(
          num_steps=NUM_ENV_STEPS.value,
          inner_batch_size=INNER_BATCH_SIZE.value,
      )

    evaluator_kwargs = dict(
        agent_kwargs=agent_kwargs,
        dolphin_kwargs=dolphin_kwargs,
        num_envs=NUM_ENVS.value,
        async_envs=ASYNC_ENVS.value,
        env_kwargs=env_kwargs,
        use_gpu=USE_GPU.value,
        use_fake_envs=FAKE_ENVS.value,
        damage_ratio=0,
    )

    if NUM_WORKERS.value == 0:
      evaluator = evaluators.Evaluator(**evaluator_kwargs)
    else:
      evaluator = evaluators.RayEvaluator(
          num_workers=NUM_WORKERS.value, **evaluator_kwargs)

    with evaluator.run():
      # burnin
      batch_steps = NUM_AGENT_STEPS.value or 1
      burnin_steps = math.ceil(32 / batch_steps) * batch_steps
      evaluator.rollout(burnin_steps)

      timer = utils.Profiler(burnin=0)
      with timer:
        stats, metrics = evaluator.rollout(ROLLOUT_LENGTH.value)

    num_frames = NUM_ENVS.value * ROLLOUT_LENGTH.value
    num_minutes = num_frames / (60 * 60)
    kdpm = stats[1].reward / num_minutes
    print('ko diff per minute:', kdpm)

    timings = metrics['timing']
    print('timings:', utils.map_single_structure(lambda f: f'{f:.3f}', timings))

    sps = ROLLOUT_LENGTH.value / timer.cumtime
    fps = sps * NUM_ENVS.value
    print(f'fps: {fps:.2f}, sps: {sps:.2f}')

  def run_sim_evaluation():
    import numpy as np
    import melee
    from slippi_ai.sim_env import env as sim_env
    from slippi_ai.sim_env import jax_rollout
    from slippi_ai.sim_env.observations import TEAM_IDS

    num_players = NUM_PLAYERS.value
    if num_players not in TEAM_IDS:
      raise ValueError('--num_players must be 2 or 4')
    rounds = 2 if SWAP_SIDES.value else 1
    games_per_round, remainder = divmod(NUM_GAMES.value, rounds)
    if remainder or games_per_round <= 0:
      raise ValueError('--num_games must be positive and divisible by the number of assignments')
    num_envs = min(NUM_ENVS.value, games_per_round)
    if num_envs <= 0 or ROLLOUT_LENGTH.value <= 0:
      raise ValueError('--num_envs and --rollout_length must be positive')
    pool = tuple(melee.Character[name.strip().upper()]
                 for name in CHARACTER_POOL.value.split(','))
    if any(character not in sim_env.SUPPORTED_CHARACTERS for character in pool):
      raise ValueError('Unsupported simulator character in --character_pool')
    configs = [AGENT.value.copy(), (AGENT.value if SELF_PLAY.value
                                  else OPPONENT.value['ai']).copy()]
    model_paths = []
    for kwargs in configs:
      path, tag = kwargs.pop('path'), kwargs.pop('tag')
      model_paths.append(path or tag)
      kwargs['state'] = eval_lib.load_state(path=path, tag=tag)
      kwargs['batch_steps'] = NUM_AGENT_STEPS.value
    rng = np.random.default_rng(SEED.value)
    assignments = rng.integers(len(pool), size=(num_envs, num_players))
    dolphin_kwargs = dolphin.DolphinConfig.kwargs_from_flags(DOLPHIN.value)
    dolphin_kwargs['infinite_time'] = False
    environments = [dict(dolphin_kwargs, players={
        port: dolphin.AI(pool[index]) for port, index in enumerate(assignment, 1)
    }) for assignment in assignments]
    team_ports = [tuple(port for port, team in enumerate(TEAM_IDS[num_players], 1)
                        if team == target) for target in (0, 1)]
    records = []
    round_summaries = []
    for model_a_team in range(rounds):
      agent_kwargs = {}
      for team in (0, 1):
        kwargs = configs[0 if team == model_a_team else 1].copy()
        kwargs['seed'] = SEED.value + team
        agent_kwargs[team_ports[team]] = kwargs
      evaluator = jax_rollout.JaxSimRolloutWorker(
          agent_kwargs=agent_kwargs, dolphin_kwargs=environments,
          num_envs=num_envs, rollout_length=ROLLOUT_LENGTH.value,
          async_envs=ASYNC_ENVS.value, inner_batch_size=INNER_BATCH_SIZE.value,
          keep_agent_outputs_on_device=False, seed=SEED.value,
          max_game_frames=MAX_GAME_FRAMES.value)
      quotas = np.full(num_envs, games_per_round // num_envs, dtype=np.int64)
      quotas[:games_per_round % num_envs] += 1
      seen = set()
      steps = 0
      started = time.perf_counter()
      first_rollout_s = None
      with evaluator.run():
        while np.any(quotas):
          _, metrics = evaluator.rollout(ROLLOUT_LENGTH.value)
          steps += ROLLOUT_LENGTH.value
          if first_rollout_s is None:
            first_rollout_s = time.perf_counter() - started
          for game in metrics['completed_games']:
            lane = game['env_id']
            key = (lane, game['episode_id'])
            if key in seen or quotas[lane] == 0:
              continue
            seen.add(key)
            quotas[lane] -= 1
            winner = game['winner_team']
            records.append(dict(
                game, round=model_a_team, model_a_team=model_a_team,
                winner_model=('tie' if winner is None else
                              'model_a' if winner == model_a_team else 'model_b')))
          print(f'assignment={model_a_team} recorded={games_per_round - int(quotas.sum())}'
                f'/{games_per_round} frames={steps}', flush=True)
      elapsed = time.perf_counter() - started
      round_summaries.append(dict(model_a_team=model_a_team, seconds=elapsed,
                                  first_rollout_seconds=first_rollout_s,
                                  env_frames=steps * num_envs, env_fps=steps * num_envs / elapsed))
    wins = sum(game['winner_model'] == 'model_a' for game in records)
    losses = sum(game['winner_model'] == 'model_b' for game in records)
    ties = len(records) - wins - losses
    result = dict(
        model_a=model_paths[0], model_b=model_paths[1], num_players=num_players,
        character_pool=CHARACTER_POOL.value, seed=SEED.value,
        max_game_frames=MAX_GAME_FRAMES.value, swap_sides=SWAP_SIDES.value,
        games=len(records), wins=wins, losses=losses, ties=ties,
        win_rate=wins / len(records), win_rate_95_ci=win_rate_interval(wins, len(records)),
        score_rate=(wins + 0.5 * ties) / len(records),
        timeouts=sum(game['max_frame_reached'] for game in records),
        mean_game_frames=float(np.mean([game['frames'] for game in records])),
        rounds=round_summaries, game_records=records)
    if OUTPUT_JSON.value:
      path = Path(OUTPUT_JSON.value)
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'game_records'},
                     indent=2, allow_nan=False))

  app.run(main)
