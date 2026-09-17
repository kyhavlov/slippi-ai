import collections
import contextlib
import copy
import logging
import multiprocessing as mp
from multiprocessing.connection import Connection
import random
import socket
import traceback
import typing as tp
from typing import Mapping, Optional
import time

import numpy as np

from melee.slippstream import EnetDisconnected
from melee import GameState, Stage, enums

from slippi_ai import controller_nerfs as execution_lib
from slippi_ai import dolphin, utils
from slippi_ai.controller_lib import ControllerSender
from slippi_ai.types import Controller, Game
from slippi_ai import data
from slippi_db.parse_libmelee import get_game
from slippi_ai import match_reporting
from slippi_ai.rl.character_scheduler import AssignmentStatus, Assignment
from slippi_ai.shm_numpy import ShmArraySpec, ShmNumpyBuffer
import signal

Port = int
Controllers = Mapping[Port, Controller]

DOUBLES_PORT_MAPPINGS: Mapping[int, list[int]] = {
    1: (1, 4, 2, 3),
    2: (2, 3, 1, 4),
    3: (3, 2, 4, 1),
    4: (4, 1, 3, 2),
}

SINGLES_PORT_MAPPINGS: Mapping[int, list[int]] = {
    1: (1, 2),
    2: (2, 1),
    3: (1, 2),
    4: (2, 1),
}

SINGLES_VIEWPOINTS: Mapping[int, tuple[int, int]] = {
    1: (1, 2),
    2: (2, 1),
}

def is_initial_frame(gamestate: GameState) -> bool:
  return gamestate.frame == -123

class EnvOutput(tp.NamedTuple):
  gamestates: Mapping[int, Game]
  needs_reset: bool

def timeout(func, args=(), kwargs={}, timeout_duration=1, default=None):
  def handler(signum, frame):
    raise TimeoutError()

  # set the timeout handler
  signal.signal(signal.SIGALRM, handler) 
  signal.alarm(timeout_duration)
  try:
    result = func(*args, **kwargs)
  except TimeoutError as exc:
    result = default
  finally:
    signal.alarm(0)

  return result

class Environment:
  """Wraps dolphin to provide an RL interface."""

  def __init__(
      self,
      dolphin_kwargs: dict,
      agent_names: tuple[str, ...] = (),
      swap_ports: bool = False,
      check_controller_outputs: bool = False,
      enable_singles: bool = False,
      include_controller_state: bool = True,
      legacy_observation_compat: bool = True,
      env_id: Optional[int] = None,
      scheduler = None,
      controller_nerfs=None,
  ):
    players: dict[Port, dolphin.Player] = dolphin_kwargs['players']
    if len(players) not in (2, 3, 4):
      raise ValueError('Environment requires 2 (singles), 3 (2v1), or 4 (doubles) players.')

    print("Creating environment on", socket.gethostname(), "with slippi_port:", dolphin_kwargs.get('slippi_port'))
    self._agent_names = agent_names
    print("agent_names in base env: ", self._agent_names)
    self._enable_singles = enable_singles
    self._is_singles = len(players) == 2
    self._include_controller_state = include_controller_state
    self._legacy_observation_compat = legacy_observation_compat
    self._env_port = dolphin_kwargs.get('slippi_port')
    self._env_id = env_id
    self._scheduler = scheduler
    self._active_assignment: Optional[Assignment] = None
    self._prefetched_assignment: Optional[Assignment] = None
    self._logical_ports = sorted(players.keys())
    self._players = players
    execution_configs = controller_nerfs or {}
    self._controller_senders = {p: ControllerSender(
        execution_configs.get(p, execution_lib.Config()), port=p, seed_offset=env_id or 0) for p in players}

    if enable_singles and not self._is_singles:
      raise ValueError('enable_singles=True requires dolphin_kwargs.players to have exactly 2 ports.')

    if self._scheduler is not None:
      if self._env_id is None:
        raise ValueError('env_id must be provided when scheduler is enabled.')
      for port in self._logical_ports:
        if not isinstance(players[port], dolphin.ScheduledAI):
          raise TypeError('Scheduler requires dolphin.ScheduledAI players.')

    ports = list(players)
    actual_ports = list(reversed(ports)) if swap_ports else ports
    self.port_to_actual = dict(zip(ports, actual_ports))
    self.port_from_actual = dict(zip(actual_ports, ports))
    self._current_characters = []

    actual_players = {
        actual_port: players[port]
        for port, actual_port in self.port_to_actual.items()
    }

    #print("actual_ports: ", actual_ports)
    #print("actual_players: ", actual_players)
    '''import random
    self.test_freeze = False
    if random.random() < 0.5:
      self.test_freeze = True
      print("test_freeze: ", self.test_freeze)'''

    dolphin_args = dict(dolphin_kwargs, players=actual_players)
    if not self._is_singles:
      canonical_teams = {1: 0, 2: 1, 3: 1, 4: 0}
      dolphin_args['desired_teams'] = {
          port: canonical_teams[port] for port in actual_players}
    dolphin_args.pop('slippi_port2', None)
    self._dolphin_kwargs = dolphin_args
    self._dolphin = dolphin.Dolphin(**self._dolphin_kwargs)

    self._dead_frame = {port: 0 for port in ports}

    self._prev_state: Optional[GameState] = None

    self._ensure_assignment()

  def _frame_timeout_s(self) -> int:
    timeout_s = int(self._dolphin_kwargs.get('console_timeout') or 10)
    return max(timeout_s, 10)

  def stop(self):
    self.abort_active_assignment(request_next=False)
    self._dolphin.stop()

  def start(self):
    self._dolphin = dolphin.Dolphin(**self._dolphin_kwargs)

  def current_state(self) -> EnvOutput:
    if self._prev_state is None:
      # Important: during env (re)startup, Dolphin can fail to produce even the
      # initial gamestate (e.g. CPU starvation, hung dolphin, bad pipe). If we
      # block forever here, the parent process will hang waiting for the initial
      # state from the env worker. Use a watchdog and let SafeEnvironment handle
      # the reset/retry.
      timeout_s = self._frame_timeout_s()
      state = timeout(self._dolphin.step, timeout_duration=timeout_s, default=None)
      if state is None:
        raise TimeoutError(
            f'current_state timed out for {timeout_s}s, frame: -200, stage: unknown, characters: []')
      self._prev_state = state

    needs_reset = is_initial_frame(self._prev_state)

    games = {}
    
    # return one game per port in DOUBLES_PORT_MAPPINGS
    if not self._is_singles:
      for port, ports in DOUBLES_PORT_MAPPINGS.items():
        games[port] = get_game(
            self._prev_state,
            ports,
            include_controller_state=self._include_controller_state,
            legacy_observation_compat=self._legacy_observation_compat,
        )
    else:
      for port, ports in SINGLES_VIEWPOINTS.items():
        games[port] = get_game(
            self._prev_state,
            ports,
            include_controller_state=self._include_controller_state,
            legacy_observation_compat=self._legacy_observation_compat,
        )

    #print("current_state keys: ", self._enable_singles, games.keys())

    return EnvOutput(games, needs_reset)

  def multi_current_state(self) -> list[EnvOutput]:
    return [self.current_state()]
  
  def _step(self, controllers: Controllers) -> EnvOutput:
    """Send controllers for each AI. Return the next state."""
    # Make sure the scheduled-character queue is primed before Dolphin hits the
    # character select screen. We occasionally saw long‑running jobs crash
    # because ScheduledAI._next_character had been cleared but no new
    # assignment was pushed (e.g. after an aborted game or env restart). If
    # that happens, reapply the current assignment so shuffle_character() has
    # something to consume.
    if self._scheduler is not None:
      if self._active_assignment is None:
        self._ensure_assignment()
      if self._active_assignment is not None:
        for idx, port in enumerate(self._logical_ports):
          player = self._players[port]
          if isinstance(player, dolphin.ScheduledAI) and getattr(player, '_next_character', None) is None:
            player.set_next_character(self._active_assignment.characters[idx])

    for port, controller in controllers.items():
      actual_port = self.port_to_actual[port]
      self._controller_senders[port].send(
          self._dolphin.controllers[actual_port], controller,
          -123 if self._prev_state is None else self._prev_state.frame)

    game_was_over = False if self._prev_state is None else match_reporting.match_is_over(self._prev_state)

    # TODO: compute reward?
    self._prev_state = self._dolphin.step()

    if self._prev_state.frame == 1:
      self._current_characters = [player.character for player in self._prev_state.players.values()]
      
    if not game_was_over and match_reporting.match_is_over(self._prev_state):
      self._finalize_assignment(AssignmentStatus.COMPLETE)
      if not self._is_singles:
        if len(self._agent_names) == 4 and len(self._current_characters) == 4:
          match_reporting.submit_match(self._prev_state, self._agent_names, self._current_characters)

    # stock stealing hack
    if not self._is_singles:
      for port, controller in controllers.items():
        player_port = port
        teammate_port = DOUBLES_PORT_MAPPINGS[port][1]

        if player_port not in self._prev_state.players or self._prev_state.players[player_port].stock == 0:
          self._dead_frame[port] += 1
          if self._dead_frame[port] >= 120 and teammate_port in self._prev_state.players and self._prev_state.players[teammate_port].stock > 1:
            logging.info("port %d is dead, stock stealing from %d, %s", player_port, teammate_port, self._prev_state.players)
            logging.info("pressing start")
            self._dolphin.controllers[player_port].press_button(enums.Button.BUTTON_START)
        else:
          self._dolphin.controllers[player_port].release_button(enums.Button.BUTTON_START)
          self._dead_frame[port] = 0

    return self.current_state()

  def step(
    self,
    controllers: Controllers,
  ) -> EnvOutput:
    # After a reset/restart, make sure we have an initial state before trying
    # to advance the environment with actions.
    if self._prev_state is None:
      self.current_state()

    timeout_s = self._frame_timeout_s()
    state = timeout(
        self._step,
        args=(controllers,),
        timeout_duration=timeout_s,
        default=None,
    )

    # reset env if step timed out
    if state is None:
      frame = -200
      stage = "unknown"
      characters = []
      if self._prev_state is not None:
        frame = self._prev_state.frame
        stage = self._prev_state.stage
        characters = [player.character for player in self._prev_state.players.values()]
      raise TimeoutError(
          "step timed out for " + str(timeout_s) + "s, frame: " + str(frame)
          + ", stage: " + str(stage) + ", characters: " + str(characters))

    return state

  def multi_step(
    self,
    controllers: list[Controllers],
  ) -> list[EnvOutput]:
    """Batched step to reduce communication overhead."""
    return [self.step(c) for c in controllers]

  def abort_active_assignment(self, request_next: bool = True):
    self._finalize_assignment(AssignmentStatus.ABORTED, request_next=request_next)

  def _ensure_assignment(self):
    if self._scheduler is None:
      return
    if self._active_assignment is None:
      if self._prefetched_assignment is not None:
        self._set_active_from_prefetch()
      else:
        assignment = self._scheduler.request_assignment(self._env_id)
        self._set_active_assignment(assignment)

  def _set_active_assignment(self, assignment: Assignment):
    self._active_assignment = assignment
    for idx, port in enumerate(self._logical_ports):
      player = self._players[port]
      if isinstance(player, dolphin.ScheduledAI):
        player.set_next_character(assignment.characters[idx])

  def _prefetch_next(self):
    if self._scheduler is None or self._prefetched_assignment is not None:
      return
    self._prefetched_assignment = self._scheduler.request_assignment(self._env_id)

  def _set_active_from_prefetch(self):
    if self._prefetched_assignment is None:
      self._active_assignment = None
      return
    assignment = self._prefetched_assignment
    self._prefetched_assignment = None
    self._set_active_assignment(assignment)

  def _finalize_assignment(self, status: AssignmentStatus, *, request_next: bool = True):
    if self._scheduler is None or self._active_assignment is None:
      return

    self._scheduler.report_outcome(
        self._env_id,
        self._active_assignment.assignment_id,
        status,
    )
    self._active_assignment = None

    if status is AssignmentStatus.ABORTED and self._prefetched_assignment is not None:
      self._scheduler.report_outcome(
          self._env_id,
          self._prefetched_assignment.assignment_id,
          AssignmentStatus.ABORTED,
      )
      self._prefetched_assignment = None

    # Get the next assignment.
    if self._prefetched_assignment is not None:
      self._set_active_from_prefetch()
    elif request_next:
      assignment = self._scheduler.request_assignment(self._env_id)
      self._set_active_assignment(assignment)
    
    # Prefetch the one after that.
    if request_next:
      self._prefetch_next()

T = tp.TypeVar('T')


class SafeEnvironment:
  """Wraps an environment with retries on disconnect."""

  def __init__(self, dolphin_kwargs: dict, num_retries: int = 4, agent_names: tuple[str, str] = [], env_id: Optional[int] = None, scheduler = None, **env_kwargs):
    self._dolphin_kwargs = dolphin_kwargs.copy()
    self._num_retries = num_retries
    self._env_kwargs = env_kwargs
    self._agent_names = agent_names
    self._env_id = env_id
    self._scheduler = scheduler
    self._build_environment()

  def _reset_port(self):
    old_port = self._dolphin_kwargs['slippi_port']
    new_port = utils.find_open_udp_port()
    logging.warning('Switching from port %d to port %d.', old_port, new_port)
    self._dolphin_kwargs['slippi_port'] = new_port

  def _build_environment(self):
    self._env = utils.retry(
        lambda: Environment(
            self._dolphin_kwargs,
            agent_names=self._agent_names,
            env_id=self._env_id,
            scheduler=self._scheduler,
            **self._env_kwargs,
        ),
        on_exception={dolphin.ConnectFailed: self._reset_port},
        num_retries=2)

  def _reset_env(self):
    self._env.abort_active_assignment()
    self._env.stop()  # closes associated dolphin instances, freeing up ports
    self._build_environment()

  # def _retry(self, method: str, *args):
  #   return retry(
  #       lambda: getattr(self._env, method)(*args),
  #       on_exception={dolphin.ConnectFailed: self._reset_env},
  #       num_retries=self._num_retries)

  def _retry(self, f: tp.Callable[[], T]) -> T:
    return utils.retry(
        f,
        on_exception={
            EnetDisconnected: self._reset_env,
            TimeoutError: self._reset_env,
        },
        num_retries=self._num_retries)

  def current_state(self) -> EnvOutput:
    return self._retry(lambda: self._env.current_state())

  def multi_current_state(self) -> list[EnvOutput]:
    return self._retry(lambda: self._env.multi_current_state())

  def step(
    self,
    controllers: Controllers,
  ) -> EnvOutput:
    return self._retry(lambda: self._env.step(controllers))

  def multi_step(
    self,
    controllers: list[Controllers],
  ) -> list[EnvOutput]:
    return self._retry(lambda: self._env.multi_step(controllers))

  def stop(self):
    self._env.stop()


class BatchedEnvironment:
  """A set of synchronous environments with batched input/output."""

  def __init__(
      self,
      num_envs: int,
      dolphin_kwargs: dict,
      slippi_ports: Optional[list[int]] = None,
      num_retries: int = 4,
      agent_names: list[tuple[str, str]] = [],
      swap_ports: bool = True,  # Swap ports on half of the environments.
      enable_singles: bool = False,  # Enable singles mode for half the envs
      include_controller_state: bool = True,
      legacy_observation_compat: bool = True,
      env_ids: Optional[list[int]] = None,
      scheduler = None,
      controller_nerfs=None,
  ):
    self._dolphin_kwargs = dolphin_kwargs
    slippi_ports = slippi_ports or utils.find_open_udp_ports(num_envs)
    env_ids = env_ids or list(range(num_envs))

    if swap_ports and num_envs % 2 != 0:
      raise ValueError('swap_ports=True requires an even number of environments.')
    
    print("batched env, enable_singles: ", enable_singles, "slippi_ports: ", slippi_ports)

    envs: list[SafeEnvironment] = []
    base_players = dolphin_kwargs.get('players', {})
    for i in range(num_envs):
      dolphin_kwargs_i = dolphin_kwargs.copy()
      if base_players:
        dolphin_kwargs_i['players'] = _clone_players(base_players)
      dolphin_kwargs_i.update(slippi_port=slippi_ports[i])
      env = SafeEnvironment(
          dolphin_kwargs_i,
          num_retries=num_retries,
          agent_names=agent_names[i],
          env_id=env_ids[i],
          scheduler=scheduler,
          swap_ports=swap_ports and i >= num_envs // 2,
          enable_singles=enable_singles,
          include_controller_state=include_controller_state,
          legacy_observation_compat=legacy_observation_compat,
          controller_nerfs=controller_nerfs,
      )
      envs.append(env)

    self._envs = envs

    # Optional "async" interface for compatibility with the Async* Envs.
    self._output_queue = collections.deque()
    self._output_queue.appendleft(self.current_state())

  @property
  def num_steps(self) -> int:
    return 1

  def stop(self):
    for env in self._envs:
      env.stop()

  @contextlib.contextmanager
  def run(self):
    try:
      yield self
    finally:
      self.stop()

  def current_state(self) -> EnvOutput:
    current_states = [env.current_state() for env in self._envs]
    return utils.batch_nest_nt(current_states)

  def multi_current_state(self) -> list[EnvOutput]:
    return [self.current_state()]

  def step(
    self,
    controllers: Controllers,
  ) -> EnvOutput:
    get_action = lambda i: utils.map_single_structure(
        lambda x: x[i], controllers)

    results = [
        env.step(get_action(i))
        for i, env in enumerate(self._envs)
    ]
    return utils.batch_nest_nt(results)

  def multi_step(
    self,
    controllers: list[Controllers],
  ) -> list[EnvOutput]:
    """Batched step to reduce communication overhead."""
    return [self.step(c) for c in controllers]

  def push(self, controllers: Controllers):
    self._output_queue.appendleft(self.step(controllers))

  def pop(self) -> EnvOutput:
    return self._output_queue.pop()

  def peek(self) -> EnvOutput:
    return self._output_queue[-1]

def build_environment(
    num_envs: int,  # zero means unbatched env
    dolphin_kwargs: dict,
    slippi_ports: Optional[list[int]] = None,
    num_retries: int = 4,
    agent_names: list[tuple[str, str]] = [],
    env_ids: Optional[list[int]] = None,
    scheduler = None,
    **env_kwargs,
) -> tp.Union[SafeEnvironment, BatchedEnvironment]:
  if num_envs == 0:
    if slippi_ports:
      assert len(slippi_ports) == 1
      dolphin_kwargs = dolphin_kwargs.copy()
      dolphin_kwargs['slippi_port'] = slippi_ports[0]
    base_players = dolphin_kwargs.get('players', {})
    if base_players:
      dolphin_kwargs['players'] = _clone_players(base_players)
    env_id = env_ids[0] if env_ids else 0
    names = agent_names[0] if agent_names else tuple()
    return SafeEnvironment(
        dolphin_kwargs,
        num_retries=num_retries,
        agent_names=names,
        env_id=env_id,
        scheduler=scheduler,
        **env_kwargs,
    )

  # BatchedEnvironment uses SafeEnvironment internally
  return BatchedEnvironment(
      num_envs,
      dolphin_kwargs,
      slippi_ports,
      num_retries,
      agent_names,
      env_ids=env_ids,
      scheduler=scheduler,
      **env_kwargs,
  )

def _run_env(
    build_env_kwargs: dict,
    conn: Connection,
    # output_queue: mp.Queue,
    # stop: Event,
    batch_time: bool = False,
):
  send = conn.send
  # send = output_queue.put

  env = None
  try:
    env = build_environment(**build_env_kwargs)
    #env = FakeBatchedEnvironment(num_envs=1, players=[1, 2, 3, 4])

    # Push initial env state.
    initial_state = env.current_state()
    if batch_time:
      initial_state = [initial_state]
    send(initial_state)

    env_step = env.multi_step if batch_time else env.step

    while True:
      controllers = conn.recv()
      if controllers is None:
        send(None)  # signal end of outputs
        return
      send(env_step(controllers))

    # conn.close()
  except KeyboardInterrupt:
    # exit quietly without spamming stderr
    return
  except BrokenPipeError:
    # The other end closed the connection.
    return
  except Exception:
    logging.exception("Exception in _run_env")
    send(EnvError(traceback.format_exc()))
    send(None)  # signal end of outputs
  finally:
    if env:
      env.stop()

class EnvError(Exception):
  pass

def _is_namedtuple(x: tp.Any) -> bool:
  return isinstance(x, tuple) and hasattr(x, "_fields")

def _flatten_like(template: tp.Any, value: tp.Any, out: list) -> None:
  """Flatten `value` in a deterministic order guided by `template`."""
  if isinstance(template, collections.abc.Mapping):
    # Deterministic ordering for mappings (e.g. gamestates dict by port).
    for k in sorted(template.keys()):
      _flatten_like(template[k], value[k], out)
    return
  if _is_namedtuple(template):
    for field in template._fields:
      _flatten_like(getattr(template, field), getattr(value, field), out)
    return
  if isinstance(template, (list, tuple)) and not _is_namedtuple(template):
    for t_child, v_child in zip(template, value):
      _flatten_like(t_child, v_child, out)
    return

  out.append(np.asarray(value))

def _flatten_keys(template: tp.Any, prefix: str, out: list[str]) -> None:
  """Generate stable shm keys matching _flatten_like order."""
  if isinstance(template, collections.abc.Mapping):
    for k in sorted(template.keys()):
      _flatten_keys(template[k], f"{prefix}{k}.", out)
    return
  if _is_namedtuple(template):
    for field in template._fields:
      _flatten_keys(getattr(template, field), f"{prefix}{field}.", out)
    return
  if isinstance(template, (list, tuple)) and not _is_namedtuple(template):
    for i, child in enumerate(template):
      _flatten_keys(child, f"{prefix}{i}.", out)
    return

  out.append(prefix[:-1] if prefix.endswith(".") else prefix)

def _unflatten_like(template: tp.Any, it: tp.Iterator[np.ndarray]) -> tp.Any:
  """Inverse of _flatten_like using `template` as the structure."""
  if isinstance(template, collections.abc.Mapping):
    return {k: _unflatten_like(template[k], it) for k in sorted(template.keys())}
  if _is_namedtuple(template):
    values = [_unflatten_like(getattr(template, field), it) for field in template._fields]
    return type(template)(*values)
  if isinstance(template, list):
    return [_unflatten_like(child, it) for child in template]
  if isinstance(template, tuple) and not _is_namedtuple(template):
    return tuple(_unflatten_like(child, it) for child in template)
  return next(it)


def _run_env_shm(
    build_env_kwargs: dict,
    conn: Connection,
    *,
    batch_time: bool = False,
):
  """Run an env worker that streams outputs via shared memory.

  Protocol:
  - Send ('BOOTSTRAP', initial_output) once (pickled) so the parent can build
    the shm layout.
  - Receive ('SETUP_SHM', shm_name, specs) once.
  - Thereafter, on each controller input, write outputs to shm and send
    sequence ids (int or list[int] if batch_time=True).
  """
  send = conn.send

  env = None
  shm: ShmNumpyBuffer | None = None
  try:
    env = build_environment(**build_env_kwargs)
    initial_state = env.current_state()
    if batch_time:
      initial_state = [initial_state]
    send(("BOOTSTRAP", initial_state))

    msg = conn.recv()
    if msg is None:
      send(None)
      return
    tag, shm_name, specs = msg
    if tag != "SETUP_SHM":
      raise EnvError(f"Expected SETUP_SHM, got {tag!r}")

    shm = ShmNumpyBuffer.attach(shm_name, specs)
    seq_arr = shm.array("_seq")
    data_arrays = [shm.array(spec.key) for spec in specs if spec.key != "_seq"]
    depth = int(seq_arr.shape[0])

    # Use the bootstrap output as the template for fast deterministic flattening.
    template = initial_state[0] if isinstance(initial_state, list) else initial_state

    def write_output(output: EnvOutput, seq: int) -> None:
      slot = seq % depth
      seq_arr[slot] = seq
      flat_vals: list[np.ndarray] = []
      _flatten_like(template, output, flat_vals)
      if len(flat_vals) != len(data_arrays):
        raise EnvError(f"flattened {len(flat_vals)} leaves, expected {len(data_arrays)}")
      for arr, val in zip(data_arrays, flat_vals):
        # arr has shape (depth, ...) so arr[slot] matches val.shape.
        arr[slot][...] = val

    env_step = env.multi_step if batch_time else env.step
    seq = 0

    while True:
      controllers = conn.recv()
      if controllers is None:
        send(None)
        return

      outputs = env_step(controllers)
      if batch_time:
        assert isinstance(outputs, list)
        seqs = []
        for out in outputs:
          write_output(out, seq)
          seqs.append(seq)
          seq += 1
        send(seqs)
      else:
        assert not isinstance(outputs, list)
        write_output(outputs, seq)
        send(seq)
        seq += 1

  except KeyboardInterrupt:
    return
  except BrokenPipeError:
    return
  except Exception:
    logging.exception("Exception in _run_env_shm")
    try:
      send(EnvError(traceback.format_exc()))
      send(None)
    except Exception:
      pass
  finally:
    if shm is not None:
      shm.close()
    if env:
      env.stop()


class AsyncEnvMP:
  """An asynchronous environment using multiprocessing."""

  def __init__(
      self,
      dolphin_kwargs: dict,
      num_envs: int = 0,  # zero means non-batched env
      slippi_ports: Optional[list[int]] = None,
      num_retries: int = 4,
      batch_time: bool = False,
      agent_names: list[tuple[str, str]] = [],
      env_ids: Optional[list[int]] = None,
      scheduler = None,
      **env_kwargs,
  ):
    context = mp.get_context('forkserver')
    self._parent_conn, child_conn = context.Pipe()
    self._recv = self._parent_conn.recv

    builder_kwargs = dict(
        num_envs=num_envs,
        dolphin_kwargs=dolphin_kwargs,
        slippi_ports=slippi_ports,
        num_retries=num_retries,
        agent_names=agent_names,
        env_ids=env_ids,
        scheduler=scheduler,
        **env_kwargs,
    )
    self._builder_kwargs = builder_kwargs
    self._batch_time = batch_time
    self._context = context
    self._initial_reset_state = None
    self._process_base_name = f'_run_env({slippi_ports})'
    self._restart_count = 0
    # self._stop = mp.Event()
    self._process = context.Process(
        name=self._process_base_name,
        target=_run_env,
        args=(builder_kwargs, child_conn),
        kwargs=dict(batch_time=batch_time))
    self._process.start()
    self._process_name = self._process.name
    
    # Performance instrumentation
    self._send_profiler = utils.Profiler()
    self._recv_profiler = utils.Profiler()

  def stop(self):
    self.begin_stop()
    self.ensure_stopped()

  def begin_stop(self):
    """Non-blocking stop."""
    if self._process is not None:
      # self._stop.set()
      try:
        self._parent_conn.send(None)
      except BrokenPipeError:
        pass

  def ensure_stopped(self):
    if self._process is None:
      return

    # The _run_env process might be blocked on pushing data into the Pipe.
    # To unblock it, we pull all the pending data from the pipe.
    while self._process.is_alive():
      try:
        # _run_env pushes None to signal execution has finished.
        if self._parent_conn.poll(1) and self._parent_conn.recv() is None:
          break
      except (ConnectionResetError, EOFError):
        break

    # logging.info('Joining process %d', self._process.pid)
    self._process.join()
    self._process.close()
    self._process = None

  # def __del__(self):
  #   self.stop()

  def send(self, controllers: tp.Union[Controllers, list[Controllers]]):
    try:
      with self._send_profiler:
        self._parent_conn.send(controllers)
      return
    except (BrokenPipeError, ConnectionResetError, EOFError) as e:
      # Env chunk died between pop() and push(). Restart to match recv() behavior.
      logging.warning(
          'Env chunk %s send failed (%s); restarting.',
          getattr(self, '_process_name', '<unknown>'),
          type(e).__name__,
      )
      try:
        # Best-effort: drain any pending exception/sentinel.
        while self._parent_conn.poll(0):
          msg = self._parent_conn.recv()
          if isinstance(msg, Exception):
            logging.warning('Env chunk %s reported exception before send failure: %r', self._process.name, msg)
            break
          if msg is None:
            break
      except Exception:
        pass
      self._restart_env()
      # Drop this action; the next pop() will see the reset state.
      return

  def recv(self) -> EnvOutput:
    while True:
      try:
        with self._recv_profiler:
          output = self._recv()
      except ConnectionResetError:
        logging.warning('Env chunk %s disconnected; restarting.', self._process.name)
        self._restart_env()
        return self._consume_initial_state()

      if isinstance(output, Exception):
        logging.warning('Env chunk %s raised %s; restarting.', self._process.name, type(output).__name__)
        self._restart_env()
        return self._consume_initial_state()

      if output is None:
        logging.warning('Env chunk %s sent sentinel None; restarting.', self._process.name)
        self._restart_env()
        return self._consume_initial_state()

      return output

  def _restart_env(self):
    process_name = self._process_base_name
    self.begin_stop()
    self.ensure_stopped()
    context = self._context
    self._parent_conn, child_conn = context.Pipe()
    self._recv = self._parent_conn.recv
    self._restart_count += 1
    restart_suffix = f'#{self._restart_count}' if self._restart_count else ''
    self._process = context.Process(
        name=f'{process_name}{restart_suffix}',
        target=_run_env,
        args=(self._builder_kwargs, child_conn),
        kwargs=dict(batch_time=self._batch_time))
    self._process.start()
    self._process_name = self._process.name
    # Grab the initial reset state for downstream consumers.
    self._initial_reset_state = self._recv()

  def _consume_initial_state(self) -> EnvOutput:
    while True:
      state = self._initial_reset_state
      if state is None:
        # Should not happen but fall back to a blocking recv.
        state = self._recv()
      self._initial_reset_state = None
      if isinstance(state, Exception):
        logging.warning('Env chunk %s initial state raised %s; restarting again.', self._process.name, type(state).__name__)
        self._restart_env()
        continue
      if state is None:
        logging.warning('Env chunk %s initial state missing; restarting again.', self._process.name)
        self._restart_env()
        continue
      return state


class AsyncEnvShmMP:
  """Async env worker using shared memory for outputs (minimizes pickling)."""

  def __init__(
      self,
      dolphin_kwargs: dict,
      num_envs: int = 0,
      slippi_ports: Optional[list[int]] = None,
      num_retries: int = 4,
      batch_time: bool = False,
      agent_names: list[tuple[str, str]] = [],
      env_ids: Optional[list[int]] = None,
      scheduler=None,
      shm_depth: int = 0,
      **env_kwargs,
  ):
    if shm_depth <= 0:
      raise ValueError("shm_depth must be > 0 for AsyncEnvShmMP")

    context = mp.get_context("forkserver")
    self._parent_conn, child_conn = context.Pipe()
    self._recv = self._parent_conn.recv

    builder_kwargs = dict(
        num_envs=num_envs,
        dolphin_kwargs=dolphin_kwargs,
        slippi_ports=slippi_ports,
        num_retries=num_retries,
        agent_names=agent_names,
        env_ids=env_ids,
        scheduler=scheduler,
        **env_kwargs,
    )
    self._builder_kwargs = builder_kwargs
    self._batch_time = batch_time
    self._context = context
    self._process_base_name = f"_run_env_shm({slippi_ports})"
    self._restart_count = 0
    self._shm_depth = int(shm_depth)

    self._process = context.Process(
        name=self._process_base_name,
        target=_run_env_shm,
        args=(builder_kwargs, child_conn),
        kwargs=dict(batch_time=batch_time),
    )
    self._process.start()
    self._process_name = self._process.name

    # One-time bootstrap to learn the output structure and allocate shm.
    bootstrap = self._recv()
    if not isinstance(bootstrap, tuple) or len(bootstrap) != 2 or bootstrap[0] != "BOOTSTRAP":
      raise EnvError(f"Expected BOOTSTRAP, got {type(bootstrap).__name__}: {bootstrap!r}")
    initial_state = bootstrap[1]
    self._initial_reset_state = initial_state

    template = initial_state[0] if isinstance(initial_state, list) else initial_state
    flat_keys: list[str] = []
    _flatten_keys(template, "", flat_keys)
    flat_template_vals: list[np.ndarray] = []
    _flatten_like(template, template, flat_template_vals)
    if len(flat_keys) != len(flat_template_vals):
      raise EnvError(f"key/value mismatch: {len(flat_keys)} keys vs {len(flat_template_vals)} vals")

    depth = int(shm_depth)
    specs: list[ShmArraySpec] = [ShmArraySpec(key="_seq", dtype=np.dtype("int64"), shape=(depth,))]
    for key, arr in zip(flat_keys, flat_template_vals):
      specs.append(ShmArraySpec(key=key, dtype=arr.dtype, shape=(depth,) + tuple(arr.shape)))

    self._shm_specs = specs
    self._shm = ShmNumpyBuffer.create(self._shm_specs)
    self._seq_arr = self._shm.array("_seq")
    self._data_arrays = [self._shm.array(key) for key in flat_keys]
    self._template = template
    self._flat_keys = flat_keys

    # Tell the child to attach and start streaming.
    self._parent_conn.send(("SETUP_SHM", self._shm.name, self._shm_specs))

    # Performance instrumentation
    self._send_profiler = utils.Profiler()
    self._recv_profiler = utils.Profiler()

  def stop(self):
    self.begin_stop()
    self.ensure_stopped(unlink_shm=True)

  def begin_stop(self):
    if self._process is not None:
      try:
        self._parent_conn.send(None)
      except BrokenPipeError:
        pass

  def ensure_stopped(self, *, unlink_shm: bool = True):
    if self._process is None:
      return

    while self._process.is_alive():
      try:
        if self._parent_conn.poll(1) and self._parent_conn.recv() is None:
          break
      except (ConnectionResetError, EOFError):
        break

    self._process.join()
    self._process.close()
    self._process = None

    if unlink_shm and getattr(self, "_shm", None) is not None:
      self._shm.close()
      self._shm.unlink()
      self._shm = None
      self._seq_arr = None
      self._data_arrays = None

  def send(self, controllers: tp.Union[Controllers, list[Controllers]]):
    try:
      with self._send_profiler:
        self._parent_conn.send(controllers)
      return
    except (BrokenPipeError, ConnectionResetError, EOFError) as e:
      logging.warning(
          'Env chunk %s shm send failed (%s); restarting.',
          getattr(self, '_process_name', '<unknown>'),
          type(e).__name__,
      )
      self._restart_env()
      return

  def _read_seq(self):
    while True:
      try:
        with self._recv_profiler:
          msg = self._recv()
      except ConnectionResetError:
        logging.warning("Env chunk %s disconnected; restarting.", self._process.name)
        self._restart_env()
        return None

      if isinstance(msg, Exception):
        logging.warning("Env chunk %s raised %s; restarting.", self._process.name, type(msg).__name__)
        self._restart_env()
        return None

      if msg is None:
        logging.warning("Env chunk %s sent sentinel None; restarting.", self._process.name)
        self._restart_env()
        return None

      return msg

  def recv(self) -> EnvOutput:
    # Serve the bootstrap initial state first (pickled once).
    if self._initial_reset_state is not None:
      state = self._initial_reset_state
      self._initial_reset_state = None
      if self._batch_time:
        if isinstance(state, list):
          return state
        return [state]
      if isinstance(state, list):
        assert len(state) == 1
        return state[0]
      return state

    msg = self._read_seq()
    if msg is None:
      # Restart path returns the new initial state via _initial_reset_state.
      return self.recv()

    if self._batch_time:
      seqs = msg if isinstance(msg, list) else [msg]
      outputs = []
      for seq_item in seqs:
        seq = int(seq_item)
        slot = seq % int(self._seq_arr.shape[0])
        if int(self._seq_arr[slot]) != seq:
          raise EnvError(
              f"shm slot overwrite detected (slot={slot} seq={seq} got={int(self._seq_arr[slot])})")
        values = [arr[slot] for arr in self._data_arrays]
        output = _unflatten_like(self._template, iter(values))
        assert isinstance(output, EnvOutput)
        outputs.append(output)
      return outputs

    if isinstance(msg, list):
      raise EnvError("AsyncEnvShmMP.recv called in batch_time=False mode but got a batch")
    seq = int(msg)
    slot = seq % int(self._seq_arr.shape[0])
    if int(self._seq_arr[slot]) != seq:
      raise EnvError(
          f"shm slot overwrite detected (slot={slot} seq={seq} got={int(self._seq_arr[slot])})")
    values = [arr[slot] for arr in self._data_arrays]
    output = _unflatten_like(self._template, iter(values))
    assert isinstance(output, EnvOutput)
    return output

  def _consume_initial_state(self) -> EnvOutput:
    # For compatibility with AsyncEnvMP restart logic.
    return self.recv()

  def _restart_env(self):
    process_name = self._process_base_name
    self.begin_stop()
    self.ensure_stopped(unlink_shm=False)
    context = self._context
    self._parent_conn, child_conn = context.Pipe()
    self._recv = self._parent_conn.recv
    self._restart_count += 1
    restart_suffix = f"#{self._restart_count}" if self._restart_count else ""
    self._process = context.Process(
        name=f"{process_name}{restart_suffix}",
        target=_run_env_shm,
        args=(self._builder_kwargs, child_conn),
        kwargs=dict(batch_time=self._batch_time),
    )
    self._process.start()
    self._process_name = self._process.name

    # Consume bootstrap from the new process and reuse existing shm layout.
    bootstrap = self._recv()
    if not isinstance(bootstrap, tuple) or len(bootstrap) != 2 or bootstrap[0] != "BOOTSTRAP":
      raise EnvError(f"Expected BOOTSTRAP after restart, got {bootstrap!r}")
    self._initial_reset_state = bootstrap[1]
    if getattr(self, "_shm", None) is None:
      raise EnvError("shm buffer missing on restart")
    self._parent_conn.send(("SETUP_SHM", self._shm.name, self._shm_specs))

class AsyncBatchedEnvironmentMP:
  """A set of asynchronous environments with batched input/output."""

  def __init__(
      self,
      num_envs: int,
      dolphin_kwargs: dict,
      num_steps: int = 0,
      inner_batch_size: int = 1,
      slippi_ports: Optional[list[int]] = None,
      num_retries: int = 4,
      swap_ports: bool = True,
      enable_singles: bool = False, # Enable singles mode for half the envs
      include_controller_state: bool = True,
      legacy_observation_compat: bool = True,
      use_shared_memory: bool = False,
      shm_depth: int = 0,
      agent_names: list[tuple[str, str]] = [],
      env_ids: Optional[list[int]] = None,
      scheduler = None,
      controller_nerfs=None,
  ):
    if num_envs % inner_batch_size != 0:
      raise ValueError(
          f'num_envs={num_envs} must be divisible by '
          f'inner_batch_size={inner_batch_size}')

    if swap_ports and inner_batch_size % 2 != 0:
      raise ValueError('swap_ports=True requires an even inner_batch_size.')

    self._total_batch_size = num_envs
    self._outer_batch_size = num_envs // inner_batch_size
    self._inner_batch_size = inner_batch_size
    self._slice = lambda i, x: x[i * inner_batch_size:(i + 1) * inner_batch_size]

    self._dolphin_kwargs = dolphin_kwargs
    env_ids = env_ids or list(range(num_envs))

    self._envs: list[AsyncEnvMP] = []
    if use_shared_memory and shm_depth <= 0:
      raise ValueError("use_shared_memory=True requires shm_depth > 0")

    env_cls = AsyncEnvShmMP if use_shared_memory else AsyncEnvMP
    if slippi_ports is None:
      slippi_ports = utils.find_open_udp_ports(num_envs)
    if len(slippi_ports) != num_envs:
      raise ValueError(f"slippi_ports must have length num_envs={num_envs}, got {len(slippi_ports)}")
    print("slippi ports: ", slippi_ports)
    print("agent names: ", agent_names)

    for i in range(self._outer_batch_size):
      env_ports = slippi_ports[i * inner_batch_size:(i + 1) * inner_batch_size]

      # take the slice of names for the envs in this AsyncEnvMP
      env_agent_names = agent_names[i * inner_batch_size:(i + 1) * inner_batch_size]
      env_chunk_ids = env_ids[i * inner_batch_size:(i + 1) * inner_batch_size]

      env = env_cls(
          dolphin_kwargs=dolphin_kwargs,
          num_envs=inner_batch_size,
          batch_time=(num_steps > 0),
          slippi_ports=env_ports,
          num_retries=num_retries,
          swap_ports=swap_ports,
          enable_singles=enable_singles,
          include_controller_state=include_controller_state,
          legacy_observation_compat=legacy_observation_compat,
          controller_nerfs=controller_nerfs,
          agent_names=env_agent_names,
          env_ids=env_chunk_ids,
          scheduler=scheduler,
          **({"shm_depth": shm_depth} if use_shared_memory else {}),
      )
      self._envs.append(env)

    self._num_steps = num_steps
    self._action_queue: list[Controllers] = []
    self._state_queue = collections.deque()
    self._num_in_transit = 1  # take into account initial state
    
    # Performance instrumentation
    self._env_wait_profiler = utils.Profiler()  # Time waiting for envs to respond
    self._serialization_in_profiler = utils.Profiler()  # Time spent processing received data
    self._serialization_out_profiler = utils.Profiler()  # Time spent preparing data to send
    self._total_receive_profiler = utils.Profiler()  # Total time spent in _receive()
    self._last_pop_time = None  # Timestamp of last pop() call
    self._controller_wait_times = []  # Time between pop() and push()
    self._step_counter = 0  # Counter for periodic logging
    self._log_frequency = 2000  # Log performance stats every N steps

  def qsize(self):
    return self._num_in_transit + len(self._state_queue)

  @property
  def num_steps(self) -> int:
    return self._num_steps or 1  # 0 means 1

  def stop(self):
    # First initiate stop asynchronously for all envs.
    for env in self._envs:
      env.begin_stop()

    # Then ensure all envs are stopped.
    for env in self._envs:
      env.ensure_stopped()

  def __del__(self):
    self.stop()

  @contextlib.contextmanager
  def run(self):
    try:
      yield self
    finally:
      self.stop()

  def _flush(self):
    # Returns a time-indexed list of controller dictionaries.
    with self._serialization_out_profiler:
      get_action = lambda i: utils.map_single_structure(
          lambda x: self._slice(i, x), self._action_queue)

      for i, env in enumerate(self._envs):
        env.send(get_action(i))

    self._num_in_transit += len(self._action_queue)
    self._action_queue.clear()

  def push(self, controllers: Controllers):
    # Measure time gap from pop to push (model thinking time)
    if self._last_pop_time is not None:
        wait_time = time.perf_counter() - self._last_pop_time
        self._controller_wait_times.append(wait_time)
        self._last_pop_time = None
    
    self._step_counter += 1
    if self._step_counter >= self._log_frequency:
        self._log_performance_stats()
        self._step_counter = 0
    
    if self._num_steps == 0:
      with self._serialization_out_profiler:
        get_action = lambda i: utils.map_single_structure(
            lambda x: self._slice(i, x), controllers)
        for i, env in enumerate(self._envs):
          env.send(get_action(i))
      self._num_in_transit += 1
      return

    self._action_queue.append(controllers)
    if len(self._action_queue) == self._num_steps:
      self._flush()

  def _receive(self):
    with self._total_receive_profiler:
      if self._num_steps == 0:
        with self._env_wait_profiler:
          outputs = [env.recv() for env in self._envs]
        
        with self._serialization_in_profiler:
          output = utils.concat_nest_nt(outputs)
          self._state_queue.appendleft(output)
          self._num_in_transit -= 1
      else:
        with self._env_wait_profiler:
          batch_major = [env.recv() for env in self._envs]
        
        with self._serialization_in_profiler:
          time_major = zip(*batch_major)
          for batch in time_major:
            self._state_queue.appendleft(utils.concat_nest_nt(batch))
            self._num_in_transit -= 1

  def pop(self) -> EnvOutput:
    if not self._state_queue:
      self._receive()
    result = self._state_queue.pop()
    self._last_pop_time = time.perf_counter()
    return result

  def peek_n(self, n: int) -> list[EnvOutput]:
    while len(self._state_queue) < n:
      self._receive()
    return utils.peek_deque(self._state_queue, n)

  def peek(self) -> EnvOutput:
    if not self._state_queue:
      self._receive()
    return self._state_queue[-1]

  def _log_performance_stats(self):
    """Log performance statistics periodically."""
    # Skip if we don't have enough data
    if (self._env_wait_profiler.num_calls == 0 or 
        not self._controller_wait_times):
        return
        
    # Calculate mean waiting time for model input
    '''controller_wait = sum(self._controller_wait_times) / len(self._controller_wait_times)
    self._controller_wait_times = []  # Reset list
    
    # Calculate average serialization times from individual envs
    env_send_times = [env._send_profiler.mean_time() * 1000 for env in self._envs 
                     if env._send_profiler.num_calls > 0]
    env_recv_times = [env._recv_profiler.mean_time() * 1000 for env in self._envs 
                     if env._recv_profiler.num_calls > 0]
    
    avg_env_send = sum(env_send_times) / len(env_send_times) if env_send_times else 0
    avg_env_recv = sum(env_recv_times) / len(env_recv_times) if env_recv_times else 0
    
    # Log the performance stats
    logging.info(
        f"Env performance stats (avg ms, queue: {len(self._state_queue)}, in_transit: {self._num_in_transit}):\n"
        f"  Env wait time: {self._env_wait_profiler.mean_time() * 1000:.2f}\n"
        f"  Recv serialization: {self._serialization_in_profiler.mean_time() * 1000:.2f}\n"
        f"  Send serialization: {self._serialization_out_profiler.mean_time() * 1000:.2f}\n"
        f"  Total receive time: {self._total_receive_profiler.mean_time() * 1000:.2f}\n"
        f"  Env send time: {avg_env_send:.2f}\n"
        f"  Env recv time: {avg_env_recv:.2f}\n"
        f"  Controller wait time: {controller_wait * 1000:.2f}"
    )
    
    # Periodically reset profilers (every 10 logs)'''
    if self._step_counter % (self._log_frequency * 10) == 0:
        self._reset_profilers()
  
  def _reset_profilers(self):
    """Reset all profilers to avoid accumulating data over very long periods."""
    logging.info("Resetting performance profilers")
    self._env_wait_profiler = utils.Profiler()
    self._serialization_in_profiler = utils.Profiler()
    self._serialization_out_profiler = utils.Profiler()
    self._total_receive_profiler = utils.Profiler()
    
    # Reset profilers in child environments
    for env in self._envs:
        env._send_profiler = utils.Profiler()
        env._recv_profiler = utils.Profiler()

reified_game = utils.reify_tuple_type(Game)

class FakeBatchedEnvironment:
  def __init__(
      self,
      num_envs: int,
      players: Mapping[int, dolphin.Player],
      agent_names: list[tuple[str, ...]] = [],
      env_ids: Optional[list[int]] = None,
      scheduler = None,
      episode_length: int = 4,
  ):
    self._num_envs = num_envs
    self._players = players
    self._logical_ports = tuple(sorted(players))
    self._agent_names = agent_names or [tuple() for _ in range(num_envs)]
    self._env_ids = env_ids or list(range(num_envs))
    self._scheduler = scheduler
    self._episode_length = max(1, int(episode_length))
    self._steps_until_reset = np.full([num_envs], self._episode_length, dtype=np.int32)
    self._rngs = [random.Random(1000 + env_id) for env_id in self._env_ids]
    self._active_assignments: list[Optional[Assignment]] = [None] * num_envs
    self._current_characters: list[tuple[enums.Character, ...]] = [tuple() for _ in range(num_envs)]
    self._assignment_history: list[list[dict[str, tp.Any]]] = [[] for _ in range(num_envs)]
    self._template_game = utils.map_nt(
        lambda t: np.full([num_envs], 0, dtype=t), reified_game)
    self._template_game.stage[:] = Stage.FINAL_DESTINATION.value
    self._template_game.is_teams[:] = bool(len(self._logical_ports) != 2)
    for env_index in range(num_envs):
      self._assign_characters(env_index, is_initial=True)
    self._dummy_output = self._make_output(np.full([num_envs], True))
    self.num_steps = 1
    self._output_queue = collections.deque()
    self._output_queue.append(self._dummy_output)

  def stop(self):
    pass

  def debug_assignment_history(self) -> list[list[dict[str, tp.Any]]]:
    return copy.deepcopy(self._assignment_history)

  def current_assignments(self) -> list[tuple[enums.Character, ...]]:
    return list(self._current_characters)

  def _sample_character(self, env_index: int, player: dolphin.Player) -> enums.Character:
    if isinstance(player, dolphin.AI):
      if player.character_weight_table:
        population = list(player.character_weight_table.keys())
        weights = list(player.character_weight_table.values())
        character = self._rngs[env_index].choices(population, weights=weights, k=1)[0]
      else:
        character = player.character
      player.character = character
      return character
    if hasattr(player, 'character'):
      return getattr(player, 'character')
    return enums.Character.FOX

  def _assign_characters(self, env_index: int, *, is_initial: bool) -> None:
    if self._scheduler is not None:
      if not is_initial and self._active_assignments[env_index] is not None:
        previous = self._active_assignments[env_index]
        self._scheduler.report_outcome(
            self._env_ids[env_index],
            previous.assignment_id,
            AssignmentStatus.COMPLETE,
        )
      assignment = self._scheduler.request_assignment(self._env_ids[env_index])
      self._active_assignments[env_index] = assignment
      characters = assignment.characters
    else:
      characters = tuple(
          self._sample_character(env_index, self._players[port])
          for port in self._logical_ports
      )

    self._current_characters[env_index] = tuple(characters)
    history_item = dict(
        env_id=self._env_ids[env_index],
        names=tuple(self._agent_names[env_index]) if env_index < len(self._agent_names) else tuple(),
        characters=tuple(char.name for char in characters),
    )
    if self._active_assignments[env_index] is not None:
      history_item['assignment_id'] = self._active_assignments[env_index].assignment_id
    self._assignment_history[env_index].append(history_item)

  def _make_output(self, needs_reset: np.ndarray) -> EnvOutput:
    game = copy.deepcopy(self._template_game)
    for env_index, characters in enumerate(self._current_characters):
      for slot_index, character in enumerate(characters):
        player = getattr(game, f'p{slot_index}')
        player.character[env_index] = character.value
        player.stocks_left[env_index] = 4
        player.is_dead[env_index] = False
    return EnvOutput(
        gamestates={p: game for p in self._logical_ports},
        needs_reset=needs_reset.astype(np.bool_),
    )

  def current_state(self) -> EnvOutput:
    return self._dummy_output

  def pop(self) -> EnvOutput:
    return self._output_queue.popleft()

  def push(self, controllers: Controllers):
    del controllers
    self._steps_until_reset -= 1
    needs_reset = self._steps_until_reset <= 0
    if np.any(needs_reset):
      for env_index in np.flatnonzero(needs_reset):
        self._assign_characters(int(env_index), is_initial=False)
        self._steps_until_reset[env_index] = self._episode_length
    self._output_queue.append(self._make_output(needs_reset))

  def step(self, controllers: Controllers):
    self.push(controllers)
    return self.pop()

  def multi_step(
    self,
    controllers: list[Controllers],
  ) -> list[EnvOutput]:
    return [self.step(c) for c in controllers]

  def peek(self) -> EnvOutput:
    return self._output_queue[0]

class ReplayBatchedEnvironment:
  def __init__(
      self,
      num_envs: int,
      players: tp.Collection[int],
  ):
    self.batch_size = num_envs
    self.data_source = data.toy_data_source(
        batch_size=1, unroll_length=1, extra_frames=0)
    self.players = players
    self.num_steps = 1
    self._output_queue = collections.deque()
    self._push_output()

  def _push_output(self):
    batch, _ = next(self.data_source)

    gamestates = {}
    for i, p in enumerate(self.players):
      game = batch.frames.state_action.state
      swap = i % 2 == 1
      if swap:
        game = data.swap_players(game)
      gamestates[p] = game

    output = EnvOutput(
        gamestates=gamestates,  # [B=1, T=1]
        needs_reset=batch.frames.is_resetting,  # [B=1, T=1]
    )
    output = utils.map_nt(np.squeeze, output)  # []
    output = utils.map_nt(lambda x: np.tile(x, [self.batch_size]), output)

    self._output_queue.append(output)

  def stop(self):
    pass

  def pop(self) -> EnvOutput:
    return self._output_queue.popleft()

  def push(self, controllers: Controllers):
    del controllers
    self._push_output()

  def step(self, controllers: Controllers):
    self.push(controllers)
    return self.pop()

  def multi_step(
    self,
    controllers: list[Controllers],
  ) -> list[EnvOutput]:
    return [self.step(c) for c in controllers]

  def peek(self) -> EnvOutput:
    return self._output_queue[0]
def _clone_players(players: Mapping[int, dolphin.Player]) -> dict[int, dolphin.Player]:
  return {port: copy.deepcopy(player) for port, player in players.items()}
