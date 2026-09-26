"""FIFO of natural 2v1 starts; only event captures contain native savestates."""

import ctypes
import typing as tp

from melee_sim import dtypes
import numpy as np

from slippi_ai import controller_nerfs as execution_lib
from slippi_ai import utils
from slippi_ai.sim_env.matchmaking import ASSIGNMENT_DTYPE
from slippi_ai.types import BoolArray, Buttons, Controller, Stick


class ReplayInputs(tp.NamedTuple):
  warmup: BoolArray
  previous_forced: BoolArray
  forced: BoolArray
  previous: Controller
  future: Controller
  seed_forced: BoolArray
  seed: Controller


REPLAY_DTYPE = np.dtype([
    ('warmup', '?'), ('previous_forced', '?'), ('forced', '?'),
    ('previous', dtypes.controller_player_dtype()),
    ('future', dtypes.controller_player_dtype()),
    ('seed_forced', '?'), ('seed', dtypes.controller_player_dtype()),
])


class Endgame(tp.NamedTuple):
  state: bytes
  frames: np.ndarray
  controllers: np.ndarray
  sources: np.ndarray
  assignments: np.ndarray
  execution: object = None


class ExecutionReplay(tp.NamedTuple):
  requested: np.ndarray
  states: np.ndarray
  config_ids: np.ndarray


def replay_inputs(raw):
  def controller(src):
    return Controller(Stick(src['main_stick_x'], src['main_stick_y']),
                      Stick(src['c_stick_x'], src['c_stick_y']), src['shoulder'],
                      Buttons(*(src['buttons'][name].view(np.bool_) for name in Buttons._fields)))
  return ReplayInputs(raw['warmup'], raw['previous_forced'], raw['forced'],
                      controller(raw['previous']), controller(raw['future']),
                      raw['seed_forced'], controller(raw['seed']))


def encode_selected(embedding, source, selected, out=None):
  if out is None:
    out = embedding.dummy(selected.shape)
  indices = np.nonzero(selected)
  if indices[0].size:
    encoded = embedding.from_state(utils.map_nt(lambda x: x[indices], source))
    def copy(dst, src):
      dst[indices] = src
    utils.map_nt(copy, out, encoded)
  return out


class EndgameBank:
  def __init__(self, context, capacity: int, prefix: int, controller_nerfs=False):
    if capacity < 1 or prefix < 1:
      raise ValueError('Endgame capacity and warmup must be positive')
    self.capacity = capacity
    self.prefix = prefix
    # Native arenas are capped at 3 MiB; leave room for the Match and headers.
    self.state_bytes = 4 * 1024 * 1024
    self.states = context.RawArray(ctypes.c_uint8, capacity * self.state_bytes)
    self.frames = context.RawArray(ctypes.c_uint8, capacity * (prefix + 1) * dtypes.sizes()['gamestate'])
    self.controllers = context.RawArray(ctypes.c_uint8, capacity * (prefix + 1) * dtypes.sizes()['controller_input'])
    self.lengths = context.RawArray(ctypes.c_uint32, capacity)
    self.sources = context.RawArray(ctypes.c_uint8, capacity * 4)
    self.assignments = context.RawArray(ctypes.c_uint8, capacity * 4 * ASSIGNMENT_DTYPE.itemsize)
    self.execution = controller_nerfs
    if self.execution:
      self.requests = context.RawArray(ctypes.c_uint8, capacity * (prefix + 1) * dtypes.sizes()['controller_input'])
      self.executors = context.RawArray(ctypes.c_uint8, capacity * 4 * execution_lib.STATE_DTYPE.itemsize)
      self.execution_configs = context.RawArray(ctypes.c_uint64, capacity * 4)
    self.counts = context.RawArray(ctypes.c_uint64, 3)  # admitted, drawn, fallback
    # ponytail: a single lock protects rare event copies; shard only if measured contention matters.
    self.lock = context.Lock()

  def offer(self, state: bytes, frames, controllers, sources, assignments=None, execution=None):
    if (execution is not None) != self.execution:
      raise ValueError('Endgame bank and capture must agree on controller execution history')
    if not 0 < len(state) <= self.state_bytes:
      raise ValueError(f'Endgame state exceeds {self.state_bytes} bytes')
    if frames.shape != (self.prefix + 1,) or controllers.shape != (self.prefix + 1,):
      raise ValueError('Endgame history must contain prefix + 1 observations and previous inputs')
    if frames.dtype != dtypes.gamestate_dtype() or controllers.dtype != dtypes.controller_input_dtype():
      raise ValueError('Endgame history must use the native observation and controller layouts')
    if sorted(sources) != [0, 1, 2, 3]:
      raise ValueError('Endgame sources must be a permutation of the four original players')
    if assignments is None:
      assignments = np.empty(4, ASSIGNMENT_DTYPE)
      assignments['name'] = -1
      for source in range(4):
        slots = frames[-1]['slots']
        assignments['character'][source] = slots[slots['source_player'] == source]['char_id'][0]
    if assignments.shape != (4,) or assignments.dtype != ASSIGNMENT_DTYPE:
      raise ValueError('Endgame assignments must describe the four physical players')
    with self.lock:
      slot = self.counts[0] % self.capacity
      np.frombuffer(self.states, np.uint8).reshape(self.capacity, -1)[slot, :len(state)] = np.frombuffer(state, np.uint8)
      np.frombuffer(self.frames, frames.dtype).reshape(self.capacity, -1)[slot] = frames
      np.frombuffer(self.controllers, controllers.dtype).reshape(self.capacity, -1)[slot] = controllers
      np.frombuffer(self.sources, np.uint8).reshape(self.capacity, 4)[slot] = sources
      np.frombuffer(self.assignments, ASSIGNMENT_DTYPE).reshape(self.capacity, 4)[slot] = assignments
      if execution is not None:
        np.frombuffer(self.requests, controllers.dtype).reshape(self.capacity, -1)[slot] = execution.requested
        np.frombuffer(self.executors, execution_lib.STATE_DTYPE).reshape(self.capacity, 4)[slot] = execution.states
        np.frombuffer(self.execution_configs, np.uint64).reshape(self.capacity, 4)[slot] = execution.config_ids
      self.lengths[slot] = len(state)
      self.counts[0] += 1

  def sample(self, rng):
    with self.lock:
      count = min(self.counts[0], self.capacity)
      if not count:
        self.counts[2] += 1
        return None
      slot = int(rng.integers(count))
      state = np.frombuffer(self.states, np.uint8).reshape(self.capacity, -1)[slot, :self.lengths[slot]].tobytes()
      frames = np.frombuffer(self.frames, dtypes.gamestate_dtype()).reshape(self.capacity, -1)[slot].copy()
      controllers = np.frombuffer(self.controllers, dtypes.controller_input_dtype()).reshape(self.capacity, -1)[slot].copy()
      sources = np.frombuffer(self.sources, np.uint8).reshape(self.capacity, 4)[slot].copy()
      assignments = np.frombuffer(self.assignments, ASSIGNMENT_DTYPE).reshape(self.capacity, 4)[slot].copy()
      self.counts[1] += 1
      execution = None
      if self.execution:
        execution = ExecutionReplay(
            np.frombuffer(self.requests, controllers.dtype).reshape(self.capacity, -1)[slot].copy(),
            np.frombuffer(self.executors, execution_lib.STATE_DTYPE).reshape(self.capacity, 4)[slot].copy(),
            np.frombuffer(self.execution_configs, np.uint64).reshape(self.capacity, 4)[slot].copy())
      return Endgame(state, frames, controllers, sources, assignments, execution)

  def stats(self):
    with self.lock:
      admitted, drawn, fallback = self.counts[:]
    return dict(admitted=admitted, drawn=drawn, fallback=fallback,
                entries=min(admitted, self.capacity))


class Recorder:
  def __init__(self, env, bank, assignments, execution=None):
    if execution is not None and not bank.execution:
      raise ValueError('Endgame recording requires matching controller execution storage')
    self.execution = execution
    self.bank = bank
    self.assignments = assignments
    self.frames = np.empty((bank.prefix + 1, env.batch_size), dtypes.gamestate_dtype())
    self.controllers = np.zeros((bank.prefix + 1, env.batch_size), dtypes.controller_input_dtype())
    self.age = np.zeros(env.batch_size, np.int64)
    self.previous_alive = np.full(env.batch_size, 4, np.uint8)
    self.cursor = 0
    np.copyto(self.frames[0].view(np.uint8), env.current_frame.view(np.uint8))
    for field in ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'):
      self.controllers[0]['players'][field] = .5
    self.requests = (self.controllers.copy() if execution is not None else
                     self.controllers if bank.execution else None)

  def update(self, env, previous, reset, terminal, requested=None):
    self.cursor = (self.cursor + 1) % len(self.frames)
    np.copyto(self.frames[self.cursor].view(np.uint8), env.current_frame.view(np.uint8))
    np.copyto(self.controllers[self.cursor].view(np.uint8), previous.view(np.uint8))
    if self.requests is not None and self.requests is not self.controllers:
      self.requests[self.cursor] = requested
    if np.any(reset):
      self.controllers[self.cursor, reset] = np.zeros((), self.controllers.dtype)
      for field in ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'):
        self.controllers[self.cursor]['players'][field][reset] = .5
      if self.requests is not None:
        self.requests[self.cursor, reset] = self.controllers[self.cursor, reset]
    self.age += 1
    self.age[reset] = 0
    alive = terminal['alive_count']
    candidates = np.flatnonzero((self.previous_alive == 4) & (alive == 3)
                               & (self.age >= self.bank.prefix) & ~reset & ~terminal['done'].astype(bool))
    self.previous_alive[:] = alive
    for lane in candidates:
      slots = env.current_frame[lane]['slots']
      living = slots[slots['stocks'] > 0]
      teams, counts = np.unique(living['team_id'], return_counts=True)
      if sorted(counts) != [1, 2]:
        continue
      solo = living[living['team_id'] == teams[np.argmin(counts)]][0]
      # A fourth actor is required if the eliminated teammate can borrow a stock.
      if solo['stocks'] != 1:
        continue
      opponents = living[living['team_id'] != solo['team_id']]
      dead = slots[(slots['stocks'] == 0) & (slots['source_player'] != 255)]
      sources = [int(solo['source_player']), *sorted(map(int, opponents['source_player'])), int(dead[0]['source_player'])]
      order = (np.arange(len(self.frames)) + self.cursor + 1) % len(self.frames)
      self.bank.offer(env.save(int(lane)), self.frames[order, lane],
                      self.controllers[order, lane], sources, self.assignments[lane],
                      execution=(None if not self.bank.execution else ExecutionReplay(
                          self.requests[order, lane],
                          np.zeros(4, execution_lib.STATE_DTYPE) if self.execution is None else self.execution.snapshot(lane),
                          np.zeros(4, np.uint64) if self.execution is None else self.execution.config_ids)))


def copy_controller(dst: Controller, src):
  dst.main_stick.x[:] = src['main_stick_x']
  dst.main_stick.y[:] = src['main_stick_y']
  dst.c_stick.x[:] = src['c_stick_x']
  dst.c_stick.y[:] = src['c_stick_y']
  dst.shoulder[:] = src['shoulder']
  for name in dst.buttons._fields:
    getattr(dst.buttons, name)[:] = src['buttons'][name]


class Receiver:
  def __init__(self, env, bank, delay, seed, execution=None):
    if delay > bank.prefix:
      raise ValueError('Replay warmup must cover the policy action delay')
    self.bank = bank
    self.execution = execution
    if execution is not None and not bank.execution:
      raise ValueError('Replay bank lacks controller intent and executor state')
    self.num_players = env.num_players
    self.delay = delay
    self.age = np.full(env.batch_size, bank.prefix + 1, np.int64)
    self.sources = np.tile(np.arange(4), (env.batch_size, 1))
    self.slot_order = self.sources.copy()
    self.frames = np.empty((bank.prefix + 1, env.batch_size), dtypes.gamestate_dtype())
    self.controllers = np.zeros((bank.prefix + 1, env.batch_size, 4), dtypes.controller_player_dtype())
    for field in ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'):
      self.controllers[field] = .5
    self.requests = self.controllers.copy() if execution is not None else self.controllers
    self.output = np.empty(env.batch_size, dtypes.gamestate_dtype())
    self.rngs = [np.random.default_rng(seed + i) for i in range(env.batch_size)]
    self.restored = np.zeros(env.batch_size, bool)
    self.assignments = np.empty((env.batch_size, 4), ASSIGNMENT_DTYPE)

  @property
  def warmup(self):
    return self.age < self.bank.prefix

  def reset(self, env, ids):
    for lane in ids:
      entry = self.bank.sample(self.rngs[lane])
      self.age[lane] = self.bank.prefix + 1
      self.sources[lane] = self.slot_order[lane] = np.arange(4)
      self.restored[lane] = entry is not None
      if entry is None:
        continue
      state, frames, controllers, sources, assignments, execution = entry
      if execution is None and self.execution is not None:
        raise ValueError('Replay capture and receiving model disagree on controller execution')
      if execution is not None:
        config_ids = execution.config_ids[sources[:self.num_players]]
        if self.execution is None:
          if np.any(config_ids):
            raise ValueError('Replay enabled controller execution for a disabled receiving model')
        else:
          self.execution.restore(lane, execution.states[sources[:self.num_players]], config_ids)
        self.requests[:, lane] = execution.requested['players'][:, sources]
      env.restore(int(lane), state)
      self.sources[lane] = sources
      self.assignments[lane] = assignments[sources]
      self.frames[:, lane] = frames
      self.controllers[:, lane] = controllers['players'][:, sources]
      self.slot_order[lane] = [int(np.flatnonzero(frames[-1]['slots']['source_player'] == source)[0])
                               for source in sources]
      self.age[lane] = 0
    if np.any(self.restored[ids]):
      if env.t == env.length:
        env.reset_cursor()
      env.observe()

  def observe(self, frame, controllers):
    if not np.any(self.restored):
      return frame
    np.copyto(self.output.view(np.uint8), frame.view(np.uint8))
    warming = np.flatnonzero(self.warmup)
    self.output[warming] = self.frames[self.age[warming], warming]
    ordered = np.take_along_axis(self.output['slots'], self.slot_order, axis=1)
    np.copyto(self.output['slots'].view(np.uint8), ordered.view(np.uint8))
    self.output['slots']['source_player'] = np.arange(4)
    if self.num_players == 3:
      self.output['slots']['team_id'] = (0, 1, 1, 0)
    override = np.flatnonzero(self.age <= self.bank.prefix)
    for port in range(1, 5):
      if override.size:
        src = self.controllers[self.age[override], override, port - 1]
        dst = controllers[port]
        dst.main_stick.x[override] = src['main_stick_x']
        dst.main_stick.y[override] = src['main_stick_y']
        dst.c_stick.x[override] = src['c_stick_x']
        dst.c_stick.y[override] = src['c_stick_y']
        dst.shoulder[override] = src['shoulder']
        for name in dst.buttons._fields:
          getattr(dst.buttons, name)[override] = src['buttons'][name]
    return self.output

  def write_inputs(self, output: ReplayInputs, controllers, env_slice=None):
    size = len(self.age)
    env_slice = slice(0, size) if env_slice is None else env_slice
    total_envs = output.warmup.size // self.num_players
    future = np.minimum(self.age + self.delay + 1, self.bank.prefix)
    active = np.any(self.age <= self.bank.prefix)
    seed = np.minimum(self.age + self.delay, self.bank.prefix)
    for source in range(self.num_players):
      target = slice(source * total_envs + env_slice.start, source * total_envs + env_slice.stop)
      output.warmup[target] = self.warmup
      output.previous_forced[target] = self.age <= self.bank.prefix
      output.forced[target] = self.age + self.delay < self.bank.prefix
      output.seed_forced[target] = self.age == 0
      if not active:
        continue
      copy_controller(utils.map_nt(lambda x: x[target], output.future),
                      self.requests[future, np.arange(size), source])
      copy_controller(utils.map_nt(lambda x: x[target], output.seed),
                      self.requests[seed, np.arange(size), source])
      copy_controller(utils.map_nt(lambda x: x[target], output.previous),
                      self.requests[np.minimum(self.age, self.bank.prefix), np.arange(size), source])
