"""Run local doubles in Slippi Dolphin.

For a human and three bots, see scripts/play_doubles.sh.
Ports 1 and 4 play against 2 and 3. Use --helpfull for per-port options.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import statistics
import time

from absl import app
from absl import flags
import fancyflags as ff
import melee
import numpy as np

from slippi_ai import eval_lib, flag_utils, jax_cache, utils
from slippi_ai import dolphin as dolphin_lib
from slippi_ai.controller_lib import ControllerSender
from slippi_ai.input_delivery import InputDelivery
from slippi_db.parse_libmelee import get_game

PORTS = (1, 2, 3, 4)

player_flags = utils.map_nt(lambda x: x, eval_lib.PLAYER_FLAGS)
player_flags['ai']['async_inference'] = ff.Boolean(True)
player_flags['ai']['use_ema'] = ff.Boolean(
    True, 'Prefer actor EMA weights when available. Set false to use the saved policy.')
player_flags['ai']['movement_profile'] = ff.String(
    None, 'For movement-guided models, select Generalist or Doubles Specialist per port.')
player_flags['ai']['return_target'] = ff.String(
    None, 'Override the checkpoint return target with a number or "absent".')

PLAYERS = {p: ff.DEFINE_dict(f"p{p}", **player_flags) for p in PORTS}

dolphin_config = dolphin_lib.DolphinConfig(
    headless=True,
    infinite_time=False,
    path=os.environ.get('DOLPHIN_PATH'),
    iso=os.environ.get('ISO_PATH'),
    save_replays=True,
    disable_audio=False,
    blocking_input=True,
    #slippi_port=51441,
)
DOLPHIN = ff.DEFINE_dict(
    'dolphin', **flag_utils.get_flags_from_default(dolphin_config))

FLAGS = flags.FLAGS

USE_GPU = flags.DEFINE_bool(
    'use_gpu',
    os.environ.get('SLIPPI_AI_EVAL_USE_GPU') == '1',
    'Use GPU for model inference. By default local eval preserves historical CPU-only behavior.')

FUSE_AI_INFERENCE = flags.DEFINE_bool(
    'fuse_ai_inference',
    False,
    'Run all local AI ports that share a checkpoint through one batched inference worker.')


def _doubles_player_order(port: int, teammate_port: int) -> tuple[int, ...]:
  order = (port, teammate_port)
  return order + tuple(p for p in PORTS if p not in order)


def _reorder_game_players(game, player_order: tuple[int, ...]):
  players_by_port = dict(zip(PORTS, (game.p0, game.p1, game.p2, game.p3)))
  return game._replace(**{
      f'p{index}': players_by_port[port]
      for index, port in enumerate(player_order)
  })


def _as_bool(value) -> bool:
  return bool(np.asarray(value).reshape(-1)[0])


def _is_game_over(game, gamestate) -> bool:
  left_team_out = _as_bool(game.p0.stocks_left == 0) and _as_bool(game.p1.stocks_left == 0)
  right_team_out = _as_bool(game.p2.stocks_left == 0) and _as_bool(game.p3.stocks_left == 0)
  return left_team_out or right_team_out or gamestate.frame >= 28799


def _fused_agent_key(agent_config: dict) -> tuple[tuple[str, str], ...]:
  ignored = {'async_inference', 'name', 'name_change_mode', 'movement_profile'}
  return tuple(
      sorted(
          (key, repr(value))
          for key, value in agent_config.items()
          if key not in ignored
      ))


def _group_ai_ports(ai_ports: list[int]) -> list[list[int]]:
  groups_by_key: dict[tuple[tuple[str, str], ...], list[int]] = {}
  for port in ai_ports:
    key = _fused_agent_key(dict(PLAYERS[port].value['ai']))
    groups_by_key.setdefault(key, []).append(port)
  return list(groups_by_key.values())


def _load_agent_config(ports: list[int]) -> dict:
  config = dict(PLAYERS[ports[0]].value['ai'])
  path = config.pop('path', None)
  tag = config.pop('tag', None)
  use_ema = config.pop('use_ema', True)
  state = eval_lib.load_state(path=path, tag=tag)
  weights = 'saved policy'
  if state['state'].get('actor_ema') is not None:
    if use_ema:
      from slippi_ai.jax.experimental.looped import ema_checkpoint
      state = ema_checkpoint(state)
      weights = 'actor EMA'
    else:
      weights = 'raw policy'
  logging.info('Local eval ports=%s checkpoint=%s step=%s weights=%s',
               ports, path or tag, state.get('step', 'unknown'), weights)
  return dict(config, state=state)


def _check_controller_logits(logits, ports, frame):
  # NaNs can sample the neutral command indefinitely without an exception.
  def check(x):
    if np.isnan(np.asarray(x)).any():
      flags = ' '.join(f'--p{p}.ai.jax_param_dtype=bfloat16' for p in ports)
      raise FloatingPointError(
          f'NaN controller logits on ports {ports} at frame {frame}. '
          f'For FP16 JAX actors, retry with {flags}')
  utils.map_single_structure(check, logits)


class _QueuedInference:
  """A prediction from observation t is needed only on t + agent.delay."""

  def __init__(self, agent):
    self.agent = agent
    self.pending = deque()
    self.waits = 0
    self.wait_seconds = 0.

  def pop(self, new_game):
    if new_game:
      # The local game resets every port together. Finish the previous
      # history in order and discard its outstanding inputs on rematch.
      while self.pending:
        self.pending.popleft().result()
    if len(self.pending) < self.agent.delay:
      return self.agent.dummy_sample_outputs
    due = self.pending.popleft()
    if due.done():
      return due.result()
    start = time.perf_counter()
    result = due.result()
    self.waits += 1
    self.wait_seconds += time.perf_counter() - start
    return result

  def submit(self, worker, game, reset):
    # This FIFO owns the delay. Only the worker touches observation history,
    # model state and device outputs. Even logits are on the host when due.
    self.pending.append(worker.submit(self.agent.step_undelayed, game, reset))


def _p95(samples):
  # This runs before the next controller flush. NumPy's first percentile
  # call can take more than a frame on Windows. Keep its linear interpolation.
  return statistics.quantiles(samples, n=20, method='inclusive')[-1]


def _report_timing(gaps, responses, queues, slow_windows):
  elapsed = sum(gaps)
  fps = len(gaps) / elapsed
  waits = sum(q.waits for q in queues)
  blocked = sum(q.wait_seconds for q in queues)
  blocked_ms = 1000 * blocked / len(gaps)
  logging.info(
      'Dolphin %.1f fps, frame gap p95 %.1f ms, controller response '
      'mean %.1f ms p95 %.1f ms, inference waits %d (%.2f ms/frame)',
      fps, 1000 * _p95(gaps), 1000 * statistics.fmean(responses),
      1000 * _p95(responses), waits, blocked_ms)
  # Require repeated misses and enough time actually blocked on due inputs
  # to explain at least half the slowdown. Ignore pauses and isolated hitches.
  if fps >= 59 or waits < 5 or blocked < (elapsed - len(gaps) / 60) / 2:
    return 0
  if slow_windows == 1:
    logging.warning(
        'Bot inference is too slow for 60 FPS. Dolphin averaged %.1f FPS '
        'and waited %.2f ms/frame for inputs. Try a different inference device '
        'or close other demanding applications.', fps, blocked_ms)
  return slow_windows + 1


def _run_fused_loop(players: dict[int, dolphin_lib.Player]):
  ai_ports = [
      port for port in PORTS
      if isinstance(players[port], dolphin_lib.AI)
  ]
  if not ai_ports:
    raise ValueError('No AI ports were provided for fused inference.')

  teammate_ports = dict(zip(PORTS, reversed(PORTS)))
  agent_groups = []
  for group_ports in _group_ai_ports(ai_ports):
    agent_config = _load_agent_config(group_ports)
    agent_config.pop('name', None)
    profiles = [PLAYERS[p].value['ai']['movement_profile'] for p in group_ports]
    agent_config['movement_profile'] = profiles if any(p is not None for p in profiles) else None
    agent_config.pop('name_change_mode', None)
    legacy_observation_compat = agent_config.pop('legacy_observation_compat', True)

    requested_async_inference = agent_config.pop('async_inference', False)
    state = agent_config['state']
    if eval_lib.requires_item_motion(state['config']):
      legacy_observation_compat = False
    agent_config['platform'] = eval_lib.resolve_platform(
        state, agent_config.get('platform', 'auto'))
    threaded_inference = agent_config['platform'] == 'tf'
    if requested_async_inference:
      logging.info(
          'Fused local eval uses one shared delayed inference worker; '
          '--p*.ai.async_inference does not create per-port workers.')

    names = [
        PLAYERS[port].value['ai']['name']
        for port in group_ports
    ]
    agent = eval_lib.build_delayed_agent(
        batch_size=len(group_ports),
        console_delay=DOLPHIN.value['online_delay'],
        name=names,
        teammate_name=[
            PLAYERS[teammate_ports[port]].value['ai']['name'] or ''
            if teammate_ports[port] in ai_ports else '' for port in group_ports
        ],
        async_inference=False,
        threaded_inference=threaded_inference,
        **agent_config,
    )
    if agent_config['movement_profile'] is not None:
      logging.info('Movement profiles by port %s', dict(zip(group_ports, agent.movement_profiles)))
    if agent.batch_steps > agent.delay + 1:
      raise ValueError(
          f'agent.batch_steps={agent.batch_steps} exceeds delay slack '
          f'for policy delay={agent.delay} after console delay.')

    for port in group_ports:
      eval_lib.update_character(players[port], state['config'])

    overlap = (isinstance(agent, eval_lib.JaxDelayedAgent)
               and agent.delay > 0 and agent.policy.frame_skip > 1)
    logging.info(
        'Fused local eval group ports=%s batch_size=%d '
        'jit_compile=%s threaded_inference=%s overlap=%s',
        group_ports, len(group_ports),
        agent_config.get('jit_compile'), threaded_inference, overlap)
    senders = {p: ControllerSender.from_checkpoint(state['config'], port=p) for p in group_ports}
    agent_groups.append(dict(ports=group_ports, agent=agent, senders=senders,
                             queue=_QueuedInference(agent) if overlap else None,
                             legacy_observation_compat=legacy_observation_compat))

  run_fused(players, agent_groups, dolphin_lib.DolphinConfig.kwargs_from_flags(DOLPHIN.value))


def run_fused(players, agent_groups, dolphin_options, *, on_ready=None, team_colors=(0, 1),
              monitor_delivery=False):
  """Shared local Dolphin loop for checkpoint-backed and standalone actors."""
  ai_ports = [p for group in agent_groups for p in group['ports']]
  teammate_ports = dict(zip(PORTS, reversed(PORTS)))
  left, right = team_colors
  if left == right or not {left, right} <= {0, 1, 2}:
    raise ValueError('Pick two distinct team colors')
  dolphin = dolphin_lib.Dolphin(
      players=players,
      desired_teams={1: left, 2: right, 3: right, 4: left},
      **dolphin_options,
  )

  player_orders = {
      port: _doubles_player_order(port, teammate_ports[port])
      for port in ai_ports
  }
  dead_frames = {port: 0 for port in ai_ports}
  pressed_start = {port: False for port in ai_ports}
  # One ordered worker for both teams. Only the main thread touches Dolphin.
  worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='DoublesInference')
  queues = [g['queue'] for g in agent_groups if g['queue'] is not None]
  delivery = InputDelivery() if monitor_delivery and ai_ports else None
  previous = None
  gaps = []
  slow_windows = 0
  responses = []

  import traceback

  try:
    if on_ready is not None:
      if any(dolphin.controllers[p].pipe is None for p in ai_ports):
        raise ConnectionError('Cannot open the controller pipes. Close other Slippi windows and retry.')
      on_ready()
    for group in agent_groups:
      group['agent'].start()
    while True:
      gamestate = dolphin.step()
      received = time.perf_counter()
      new_game = gamestate.frame == -123
      if delivery is not None:
        delivery.observe(gamestate)
      # A stall on the shared delivery thread also delays later groups.
      waited = False
      if gamestate.frame == 0 and ai_ports and dolphin_options.get('local_config'):
        missing = [p for p in PORTS if getattr(gamestate.players.get(p), 'stored', None) is None]
        if missing:
          logging.warning('Missing fighter-specific data for ports %s. Check your Slippi Dolphin '
                          'version and game codes.', missing)
        else:
          logging.info('Received fighter-specific data on all four ports.')
      # Exclude menu and pregame frames, including first-use compilation.
      if new_game or gamestate.frame == 0:
        for queue in queues:
          queue.waits = 0
          queue.wait_seconds = 0.
        slow_windows = 0
        gaps.clear()
        responses.clear()
      if gamestate.frame > 0 and previous is not None:
        gaps.append(received - previous)
      previous = received
      observations = []
      canonical_games = {
          compat: get_game(gamestate, ports=PORTS, legacy_observation_compat=compat)
          for compat in {g['legacy_observation_compat'] for g in agent_groups}
      }

      for group in agent_groups:
        group_ports = group['ports']
        agent = group['agent']
        canonical_game = canonical_games[group['legacy_observation_compat']]
        games = []
        for port in group_ports:
          games.append(
              _reorder_game_players(canonical_game, player_orders[port]))

        # Fixed-width ONNX groups may have unused lanes. Only physical
        # group_ports are decoded into controller writes below.
        width = group.get('batch_size', len(group_ports))
        if width > len(games):
          games.extend([games[-1]] * (width - len(games)))
        batched_game = utils.batch_nest_nt(games)
        needs_reset = np.full([len(games)], new_game, dtype=np.bool_)

        queue = group['queue']
        if queue is not None:
          before = queue.waits
          sample_outputs = queue.pop(new_game)
          waited |= queue.waits != before
          observations.append((queue, batched_game, needs_reset))
        else:
          sample_outputs = agent.step(batched_game, needs_reset)
        # Check the first delayed prediction and periodically during play.
        if gamestate.frame == -123 + agent.delay or gamestate.frame % 300 == 0:
          _check_controller_logits(sample_outputs.logits, group_ports, gamestate.frame)
        # Decode and select ports on the host before sending scalars to Dolphin.
        controller_state = utils.map_single_structure(
            np.asarray, sample_outputs.controller_state)
        decoded = agent.embed_controller.decode(
            controller_state)

        for index, port in enumerate(group_ports):
          controller = dolphin.controllers[port]
          game = games[index]
          if _is_game_over(game, gamestate):
            controller.release_all()
            continue

          action = utils.map_single_structure(lambda x: x[index], decoded)
          executed = group['senders'][port].send(controller, action, gamestate.frame)
          if delivery is not None:
            delivery.sent(gamestate, port, executed, waited)

          teammate_port = teammate_ports[port]
          if _as_bool(game.p0.is_dead):
            dead_frames[port] += 1
            teammate_has_stock = (
                teammate_port in gamestate.players and
                gamestate.players[teammate_port].stock > 1)
            if (
                not pressed_start[port] and dead_frames[port] >= 120
                and teammate_has_stock):
              logging.info(
                  'p%s is dead, stock stealing from %d', port, teammate_port)
              controller.press_button(melee.Button.BUTTON_START)
              pressed_start[port] = True
            elif pressed_start[port]:
              controller.release_button(melee.Button.BUTTON_START)
              pressed_start[port] = False
          else:
            dead_frames[port] = 0

      # The next dolphin.step() flushes all four queued controllers. Run
      # predictions for future inputs concurrently with waiting for its POST.
      for queue, game, reset in observations:
        queue.submit(worker, game, reset)
      if gamestate.frame > 0:
        responses.append(time.perf_counter() - received)
      if len(gaps) == 300:
        slow_windows = _report_timing(gaps, responses, queues, slow_windows)
        if delivery is not None:
          delivery.report()
        for queue in queues:
          queue.waits = 0
          queue.wait_seconds = 0.
        gaps.clear()
        responses.clear()
  except FloatingPointError:
    raise
  except BaseException as e:
    if on_ready is not None:
      raise
    print(f"exception: {repr(e)}\n{traceback.format_exc()}")
  finally:
    worker.shutdown(wait=True)
    if delivery is not None:
      delivery.report()
    for group in agent_groups:
      group['agent'].stop()
    dolphin.stop()


def _run_unfused_loop(players: dict[int, dolphin_lib.Player]):
  agents: list[eval_lib.Agent] = []

  for port, teammate_port in zip(PORTS, reversed(PORTS)):
    player = players[port]
    if isinstance(player, dolphin_lib.AI):
      teammate_name = ''
      if isinstance(players[teammate_port], dolphin_lib.AI):
        teammate_config = PLAYERS[teammate_port].value['ai']
        if teammate_config['name_change_mode'] == eval_lib.NameChangeMode.FIXED:
          teammate_name = teammate_config['name'] or ''
      agent = eval_lib.build_agent(
          port=port,
          teammate_port=teammate_port,
          opponent_port=2 if port == 1 or port == 4 else 1,
          console_delay=DOLPHIN.value['online_delay'],
          teammate_name=teammate_name,
          **_load_agent_config([port]),
      )
      agent.start()
      agents.append(agent)

      eval_lib.update_character(player, agent.config)

  dolphin = dolphin_lib.Dolphin(
      players=players,
      desired_teams={1: 0, 2: 1, 3: 1, 4: 0},
      #dolphin_home_path="/tmp/legacydubstest",
      #tmp_home_directory=False,
      **dolphin_lib.DolphinConfig.kwargs_from_flags(DOLPHIN.value),
  )

  for agent in agents:
    agent.set_controller(dolphin.controllers[agent._port])

  step_timer = utils.Profiler()

  import traceback

  # Main loop
  try:
    while True:
      # "step" to the next frame
      gamestate = dolphin.step()

      # if gamestate.frame == -123: # initial frame
      #   controller.release_all()

      with step_timer:
        for agent in agents:
          agent.step(gamestate)

      if gamestate.frame > 0 and gamestate.frame % (5 * 60) == 0:
        logging.info(f'step_time: {step_timer.mean_time():.3f}')
        #for i, player in gamestate.players:
        #  logging.info(f'gamestate: {pformat(player)}')
        #for port, player in gamestate.players.items():
        #  logging.info(f'port {port} x: {player.position.x} y: {player.position.y}')

  except BaseException as e:
    print(f"exception: {repr(e)}\n{traceback.format_exc()}")
  finally:
    for agent in agents:
      agent.stop()
    dolphin.stop()


def main(_):
  jax_cache.configure()
  if not USE_GPU.value:
    eval_lib.disable_gpus()

  players = {
      port: eval_lib.get_player(**player.value)
      for port, player in PLAYERS.items()
  }

  ai_count = sum(isinstance(player, dolphin_lib.AI) for player in players.values())
  if FUSE_AI_INFERENCE.value and ai_count > 1:
    _run_fused_loop(players)
  else:
    _run_unfused_loop(players)

if __name__ == '__main__':
  # https://github.com/python/cpython/issues/87115
  __spec__ = None
  app.run(main)
