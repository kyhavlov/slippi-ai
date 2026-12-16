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


def balanced_assignments(rng, choices, num_envs, num_players):
  """Shuffle an approximately equal number of each choice into every port."""
  import numpy as np
  choices = np.asarray(choices)
  if choices.size == 0:
    raise ValueError('Assignment pool must not be empty')
  return np.column_stack([
      choices[rng.permutation(np.arange(num_envs) % len(choices))]
      for _ in range(num_players)])


def team_pool_assignments(rng, teams, pool, num_envs, states=()):
  """Sample whole teams independently, with teammates shuffled over their ports."""
  import numpy as np
  import melee
  from slippi_ai import nametags
  from slippi_ai.sim_env.matchmaking import checkpoint_names

  if not teams or any(len(team) != 2 for team in teams):
    raise ValueError('Team pool must contain two-player teams')
  resolved = [[(melee.Character[character.upper()], nametags.normalize_name(name))
               for character, name in team] for team in teams]
  for team in resolved:
    for character, name in team:
      if character not in pool or not name:
        raise ValueError('Team pool contains an unsupported character or empty name')
      for state in states:
        if name not in state.get('name_map', {}):
          raise ValueError(f'Team name missing from checkpoint: {name}')
  # Validate every pool entry, including teams not drawn in this particular batch.
  characters = np.array([[c.value for c, _ in team] for team in resolved])
  for state in states:
    if state.get('rl_config') or state.get('agent_config'):
      _, rules = checkpoint_names(np.random.default_rng(0), state, characters, 'Master Player')
      if any(name not in rules[c.name.lower()] for team in resolved for c, name in team):
        raise ValueError('Team pool includes pairs outside checkpoint training rules')
  assignments = np.empty((num_envs, 4), int)
  names = np.empty((num_envs, 4), object)
  for lane in range(num_envs):
    for ports in ((0, 3), (1, 2)):
      team = resolved[int(rng.integers(len(resolved)))]
      for port, member in zip(ports, rng.permutation(2)):
        character, name = team[member]
        assignments[lane, port] = pool.index(character)
        names[lane, port] = name
  return assignments, names


def names_for_ports(assignments, ports):
  """Agent batches concatenate all environments for each physical port."""
  return assignments[:, [port - 1 for port in ports]].T.reshape(-1).tolist()


def side_indices(team_ids, model_a_teams):
  """Partition the port-major player batch between the two checkpoint policies."""
  import numpy as np
  owners = np.repeat(team_ids, len(model_a_teams)) == np.tile(model_a_teams, len(team_ids))
  return {1: np.flatnonzero(owners), 2: np.flatnonzero(~owners)}


if __name__ == '__main__':
  # https://github.com/python/cpython/issues/87115
  __spec__ = None

  from absl import app, flags
  import fancyflags as ff

  from slippi_ai import eval_lib, dolphin, utils, evaluators, flag_utils, jax_cache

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
  STAGE_POOL = flags.DEFINE_string('stage_pool', '', 'Comma-separated sim stages; empty uses dolphin.stage.')
  NAME_POOL = flags.DEFINE_string('name_pool', '', 'Balanced shuffled names per port; empty uses agent.name.')
  TRAINED_NAMES = flags.DEFINE_boolean('trained_names', False, 'Use each checkpoint\'s trained character/name rules.')
  NAME_ALLOWLIST = flags.DEFINE_string('name_allowlist', '', 'Restrict both checkpoints to these legal character/name pairs.')
  TEAM_POOL = flags.DEFINE_string('team_pool', '', 'JSON file of explicit two-player character/name teams.')
  NUM_GAMES = flags.DEFINE_integer('num_games', 128, 'Total recorded sim games across assignments.')
  SWAP_SIDES = flags.DEFINE_boolean('swap_sides', True, 'Evaluate both model/team assignments.')
  PARALLEL_SIDES = flags.DEFINE_boolean('parallel_sides', False, 'Batch both model/team assignments in one pass.')
  SEED = flags.DEFINE_integer('seed', 0, 'Matchup and native simulator seed.')
  MAX_GAME_FRAMES = flags.DEFINE_integer('max_game_frames', 28800, 'Last sim game frame; 28800 gives eight minutes after negative startup frames.')
  OUTPUT_JSON = flags.DEFINE_string('output_json', None, 'Write sim evaluation results and game records.')
  COMBAT_STATS = flags.DEFINE_boolean('combat_stats', False, 'Record native punish and handoff statistics.')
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
    jax_cache.configure()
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
    parallel_sides = PARALLEL_SIDES.value and SWAP_SIDES.value
    num_envs = min(NUM_ENVS.value, NUM_GAMES.value if parallel_sides else games_per_round)
    if parallel_sides and num_envs % 2:
      raise ValueError('--parallel_sides requires an even number of environments')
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
    layout_count = num_envs // 2 if parallel_sides else num_envs
    assignments = balanced_assignments(rng, range(len(pool)), layout_count, num_players)
    name_assignments = None
    model_names = None
    name_rules = None
    team_pool = json.loads(Path(TEAM_POOL.value).read_text()) if TEAM_POOL.value else None
    if sum(bool(x) for x in (TRAINED_NAMES.value, NAME_POOL.value, NAME_ALLOWLIST.value, TEAM_POOL.value)) > 1:
      raise ValueError('Choose only one name mode or --team_pool')
    if TEAM_POOL.value:
      if num_players != 4:
        raise ValueError('--team_pool requires doubles')
      assignments, name_assignments = team_pool_assignments(
          rng, team_pool, pool, layout_count, [kwargs['state'] for kwargs in configs])
    if TRAINED_NAMES.value or NAME_ALLOWLIST.value:
      from slippi_ai.sim_env.matchmaking import checkpoint_names
      rosters = np.asarray([c.value for c in pool])[assignments]
      sampled = [checkpoint_names(rng, kwargs['state'], rosters, kwargs['name'],
                                  allowlist=NAME_ALLOWLIST.value or None) for kwargs in configs]
      model_names = [names for names, _ in sampled]
      name_rules = [rules for _, rules in sampled]
    if NAME_POOL.value:
      names = tuple(name.strip() for name in NAME_POOL.value.split(','))
      if not all(names) or len(set(names)) != len(names):
        raise ValueError('--name_pool must contain distinct nonempty names')
      name_assignments = balanced_assignments(rng, names, layout_count, num_players)
    dolphin_kwargs = dolphin.DolphinConfig.kwargs_from_flags(DOLPHIN.value)
    dolphin_kwargs['infinite_time'] = False
    stages = (tuple(melee.Stage[name.strip().upper()] for name in STAGE_POOL.value.split(','))
              if STAGE_POOL.value else (dolphin_kwargs['stage'],))
    if any(stage not in sim_env.SUPPORTED_STAGES for stage in stages):
      raise ValueError('Unsupported simulator stage in --stage_pool')
    stage_indices = rng.permutation(np.arange(layout_count) % len(stages))
    if parallel_sides:
      assignments = np.concatenate([assignments, assignments])
      stage_indices = np.tile(stage_indices, 2)
      if name_assignments is not None:
        name_assignments = np.concatenate([name_assignments, name_assignments])
      if model_names is not None:
        model_names = [np.concatenate([names, names]) for names in model_names]
    environments = [dict(dolphin_kwargs, stage=stages[stage_index], players={
        port: dolphin.AI(pool[index]) for port, index in enumerate(assignment, 1)
    }) for assignment, stage_index in zip(assignments, stage_indices)]
    team_ports = [tuple(port for port, team in enumerate(TEAM_IDS[num_players], 1)
                        if team == target) for target in (0, 1)]
    records = []
    round_summaries = []
    for model_a_team in range(1 if parallel_sides else rounds):
      lane_teams = (np.repeat([0, 1], num_envs // 2) if parallel_sides
                    else np.full(num_envs, model_a_team))
      if model_names is not None:
        owner_is_a = np.asarray(TEAM_IDS[num_players])[None, :] == lane_teams[:, None]
        name_assignments = np.where(owner_is_a, model_names[0], model_names[1])
      indices = side_indices(TEAM_IDS[num_players], lane_teams) if parallel_sides else None
      agent_kwargs = {}
      for team in (0, 1):
        kwargs = configs[team if parallel_sides else 0 if team == model_a_team else 1].copy()
        kwargs['seed'] = SEED.value + team
        if name_assignments is not None:
          kwargs['name'] = (name_assignments.T.reshape(-1)[indices[team + 1]].tolist()
                            if parallel_sides else names_for_ports(name_assignments, team_ports[team]))
        agent_kwargs[team + 1 if parallel_sides else team_ports[team]] = kwargs
      evaluator = jax_rollout.JaxSimRolloutWorker(
          agent_kwargs=agent_kwargs, dolphin_kwargs=environments,
          num_envs=num_envs, rollout_length=ROLLOUT_LENGTH.value,
          async_envs=ASYNC_ENVS.value, inner_batch_size=INNER_BATCH_SIZE.value,
          keep_agent_outputs_on_device=False, seed=SEED.value,
          max_game_frames=MAX_GAME_FRAMES.value,
          agent_indices=indices,
          collect_combat_stats=COMBAT_STATS.value)
      target_games = NUM_GAMES.value if parallel_sides else games_per_round
      if parallel_sides:
        half_quotas = np.full(layout_count, games_per_round // layout_count, dtype=np.int64)
        half_quotas[:games_per_round % layout_count] += 1
        quotas = np.tile(half_quotas, 2)
      else:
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
            game_model_a_team = int(lane_teams[lane])
            records.append(dict(
                game, round=game_model_a_team, model_a_team=game_model_a_team,
                names=(name_assignments[lane].tolist() if name_assignments is not None else None),
                winner_model=('tie' if winner is None else
                              'model_a' if winner == game_model_a_team else 'model_b')))
          print(f'assignment={"both" if parallel_sides else model_a_team} recorded={target_games - int(quotas.sum())}'
                f'/{target_games} frames={steps}', flush=True)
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
        stage_pool=STAGE_POOL.value,
        name_pool=NAME_POOL.value,
        trained_names=TRAINED_NAMES.value,
        name_allowlist=NAME_ALLOWLIST.value,
        name_rules=name_rules, team_pool=team_pool,
        max_game_frames=MAX_GAME_FRAMES.value, swap_sides=SWAP_SIDES.value,
        parallel_sides=parallel_sides,
        games=len(records), wins=wins, losses=losses, ties=ties,
        win_rate=wins / len(records), win_rate_95_ci=win_rate_interval(wins, len(records)),
        score_rate=(wins + 0.5 * ties) / len(records),
        timeouts=sum(game['max_frame_reached'] for game in records),
        mean_game_frames=float(np.mean([game['frames'] for game in records])),
        rounds=round_summaries, game_records=records)
    if OUTPUT_JSON.value:
      path = Path(OUTPUT_JSON.value)
      path.parent.mkdir(parents=True, exist_ok=True)
      temporary = path.with_suffix('.tmp')
      temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
      temporary.replace(path)
    print(json.dumps({key: value for key, value in result.items() if key != 'game_records'},
                     indent=2, allow_nan=False))

  app.run(main)
