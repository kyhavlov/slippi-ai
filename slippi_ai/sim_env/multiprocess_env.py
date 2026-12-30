"""Multiprocess wrapper for sharding sim env steps across CPU workers.

The main JAX process owns policy inference plus the shared observation/action
buffers. Each worker owns a normal `SimBatchedEnvironment` shard, waits for the
main process to publish encoded actions, steps its shard, and fills its slice of
the shared `GameBatchBuffers`.
"""

import dataclasses
import math
import multiprocessing as mp
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event, Semaphore
from multiprocessing import shared_memory
import queue
from pathlib import Path
import traceback
import typing as tp

import melee
from slippi_ai.msl import packing, reward as native_reward
import numpy as np

from slippi_ai import utils
from slippi_ai.sim_env import env as sim_env, team_holds
from slippi_ai.sim_env.layout import Layout, Group
from slippi_ai.sim_env.matchmaking import ASSIGNMENT_DTYPE
from slippi_ai.sim_env.observations import (
    GameBatchBuffer,
    GameBatch,
    observation_dtype,
    observation_views,
    trajectory_buffer_from_struct,
)
from slippi_ai.types import Controller, reify_tuple_type
from slippi_ai.jax.jax_utils import slice_map, fast_map

T = tp.TypeVar('T')

@dataclasses.dataclass(frozen=True)
class SharedArraySpec:
  name: str
  shape: tuple[int, ...]
  dtype: np.dtype


class SharedArrayOwner:
  """Main process allocator, owns shared NumPy arrays and unlinks them during
  wrapper shutdown. Every call to array() creates a shared memory block and
  returns a NumPy view."""

  def __init__(self):
    self.specs: list[SharedArraySpec] = []
    self._blocks: list[shared_memory.SharedMemory] = []

  def array(self, shape: tuple[int, ...], dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    size = math.prod(shape) * dtype.itemsize
    block = shared_memory.SharedMemory(create=True, size=size)
    array = np.ndarray(shape, dtype=dtype, buffer=block.buf)
    array.fill(0)
    self.specs.append(SharedArraySpec(block.name, shape, dtype))
    self._blocks.append(block)
    return array

  def close(self):
    for block in self._blocks:
      block.close()

  def unlink(self):
    for block in self._blocks:
      try:
        block.unlink()
      except FileNotFoundError:
        pass


class SharedArrayAttacher:
  """Worker-side mirror of SharedArrayOwner. Attaches to arrays in the same
  order the owner allocated them."""

  def __init__(self, specs: tp.Sequence[SharedArraySpec]):
    self._specs = tuple(specs)
    self._index = 0
    self._blocks: list[shared_memory.SharedMemory] = []

  def array(self, shape: tuple[int, ...], dtype) -> np.ndarray:
    spec = self._specs[self._index]
    self._index += 1
    dtype = np.dtype(dtype)
    if shape != spec.shape or dtype != spec.dtype:
      raise ValueError(
          f'shared array mismatch: expected {spec.shape}/{spec.dtype}, '
          f'got {shape}/{dtype}')
    block = shared_memory.SharedMemory(name=spec.name)
    self._blocks.append(block)
    return np.ndarray(spec.shape, dtype=dtype, buffer=block.buf)

  def close(self):
    for block in self._blocks:
      block.close()

class Allocation(tp.NamedTuple, tp.Generic[T]):
  arrays: T
  specs: T
  blocks: list[shared_memory.SharedMemory]

  def close(self):
    for block in self.blocks:
      block.close()

  def unlink(self):
    for block in self.blocks:
      try:
        block.unlink()
      except FileNotFoundError:
        pass

def allocate(
    struct_t: type[T],
    shape: tuple[int, ...],
) -> Allocation[T]:
  reified = reify_tuple_type(struct_t)
  blocks: list[shared_memory.SharedMemory] = []

  def _shared_memory(dtype):
    dtype = np.dtype(dtype)
    size = math.prod(shape) * dtype.itemsize
    block = shared_memory.SharedMemory(create=True, size=size)
    blocks.append(block)
    return block

  block_struct = utils.map_nt(_shared_memory, reified)

  def _array(dtype, block: shared_memory.SharedMemory):
    array = np.ndarray(shape, dtype=dtype, buffer=block.buf)
    array.fill(0)
    return array

  arrays = utils.map_nt(_array, reified, block_struct)

  def _spec(dtype, block: shared_memory.SharedMemory):
    return SharedArraySpec(block.name, shape, dtype)

  specs = utils.map_nt(_spec, reified, block_struct)

  return Allocation(
      arrays=arrays,
      specs=specs,
      blocks=blocks,
  )

def alloc_from_specs(specs: T) -> Allocation[T]:
  blocks: list[shared_memory.SharedMemory] = []

  def _array(spec: SharedArraySpec):
    block = shared_memory.SharedMemory(name=spec.name)
    blocks.append(block)
    return np.ndarray(spec.shape, dtype=spec.dtype, buffer=block.buf)

  arrays = utils.map_nt(_array, specs)
  return Allocation(arrays, specs, blocks)

def _copy_into_slice(src: np.ndarray, dst: np.ndarray, dst_slice: slice):
  dst[dst_slice] = src

def _safe_close(process: BaseProcess, timeout: float = 5):
  process.join(timeout=timeout)
  process.terminate()
  process.join(timeout=timeout)
  process.close()

def _project_ports(rows, starts, count):
  """View just this worker's columns as a single structured assignment.

  Each field covers count consecutive lanes of one perspective. NumPy
  pairs fields by name even when source and destination strides differ.
  No field includes another worker's columns or alignment padding.
  """
  names, formats, offsets = [], [], []
  for name, (field, offset) in rows.dtype.fields.items():
    dtype, _ = field.subdtype
    for port, start in enumerate(starts):
      names.append(f'{name}_{port}')
      formats.append((dtype, (count,)))
      offsets.append(offset + int(start) * dtype.itemsize)
  return rows.view(np.dtype(dict(names=names, formats=formats, offsets=offsets,
                                 itemsize=rows.dtype.itemsize)))


class PracticeCommands:
  """Known inputs at a decision, in the same ring as the published POST.

  Store only practice seats. A worker writes the committed queue and
  the scripted prefix of the next prediction before releasing its slot.
  """

  def __init__(self, context, size, depth, delay, skip):
    from slippi_ai.msl import dtypes
    self.skip = skip
    self.dtype = np.dtype([('count', 'u1'), ('pads', dtypes.controller_player_dtype(), (delay + skip,))])
    self.size = size
    self.storage = context.RawArray('B', depth * size * self.dtype.itemsize)

  def view(self):
    return np.frombuffer(self.storage, self.dtype).reshape(-1, self.size)

  def shard(self, group, start, lanes):
    rows = self.view()[:, start:start + group.num_players * group.num_envs]
    return rows.reshape(len(rows), group.num_players, group.num_envs)[:, :, lanes]


class MultiprocessSimEnvironment:
  """Process-sharded `SimBatchedEnvironment` wrapper for JAX rollout."""

  def __init__(
      self,
      *,
      num_envs: int,
      inner_batch_size: int,
      players: tp.Sequence[sim_env.PlayerConfigs],
      stage: tp.Sequence[melee.Stage],
      frame_buffer_length: int = 128,
      queued_delay: int = 0,
      sim_window: int = 1,
      trajectory=None,
      view_columns=None,
      runahead: int = 0,  # number of extra actions that can be pushed
      max_frame_id: int | None = None,
      data_dir: str | None = None,
      fake: bool = False,
      seed_offset: int = 0,
      stocks: int | tp.Sequence[int] = 4,
      layout: Layout | None = None,
      action_delay: int = 0,
      practice_skip: int = 0,
      handoff_only: bool = False,
      collect_combat_stats: bool = False,
      collect_team_holds: bool = False,
      stop_after_game: bool = False,
      inactivity_frames: int = 0,
      matchmaking=None,
      controller_nerfs=None,
      scenario_trace_dir=None,
      game_capture=None,
  ):
    if game_capture is not None and (stop_after_game or fake or game_capture.lanes != num_envs):
      raise ValueError('Full-game capture requires a streaming native batch')
    self._game_capture = game_capture
    self._num_envs = num_envs
    if controller_nerfs is None or isinstance(controller_nerfs, tp.Mapping):
      controller_nerfs = [controller_nerfs or {}] * num_envs
    if len(controller_nerfs) != num_envs:
      raise ValueError('Controller execution must describe every environment')
    execution_enabled = any(c.enabled for configs in controller_nerfs for c in configs.values())
    self._inner_batch_size = inner_batch_size
    if inner_batch_size < 1:
      raise ValueError('inner_batch_size must be positive')
    self._closed = False
    self._stage_by_env = np.asarray(stage, dtype=object)

    # Shared buffers are allocated once by the parent. Workers attach to the
    # same blocks and fill only their shard, so rollout can read one global
    # GameBatch without gathering per-worker Python objects every frame.

    if type(sim_window) is not int or sim_window < 1 or (sim_window > 1 and (
        trajectory is None or sim_window >= runahead or sim_window > queued_delay
        or game_capture is not None or stop_after_game or fake)):
      raise ValueError('Native training windows require sufficient queued inputs and a trajectory')
    self._env_runahead = runahead + 1
    self.layout = layout or Layout.from_players(players, stocks)
    self.layout.validate_players(players)
    if self.layout.num_envs != num_envs:
      raise ValueError('Layout must describe every environment')
    # A rare replay exercise can occupy only a few lanes. Workers still own
    # one homogeneous group and share the same contiguous policy buffers.
    shards = [(group, start, min(group.stop, start+inner_batch_size))
              for group in self.layout.groups
              for start in range(group.start, group.stop, inner_batch_size)]
    self._num_workers = len(shards)
    self._ports = tuple(sorted(players[0]))
    num_players = self.layout.num_players
    self._player_slices = {
        port: slice(i * num_envs, (i + 1) * num_envs)
        for i, port in enumerate(self._ports)
    }

    self._misc_owner = SharedArrayOwner()
    if trajectory is None:
      rows = self._misc_owner.array((self._env_runahead,), observation_dtype(num_players))
      self._frame = 0
    else:
      # The first observation is also the previous rollout's bootstrap.
      # Advance the observation cursor independently of the shorter input ring.
      rows = trajectory.rows(num_players)
      self._frame = len(rows) - 1
    self._obs_buffer = trajectory_buffer_from_struct(observation_views(rows))

    self._action_alloc = allocate(Controller, (self._env_runahead, num_players))
    self._action_buffer = trajectory_buffer_from_struct(self._action_alloc.arrays)

    self._episode_ids = self._misc_owner.array((self._num_envs,), np.int64)
    self._reward_buffer = self._misc_owner.array(
        (self._env_runahead, num_players), native_reward.FRAME_DTYPE)
    self._outcome_buffer = self._misc_owner.array(
        (self._env_runahead, num_players), sim_env.OUTCOME_DTYPE)
    self._team_pass_buffer = self._misc_owner.array((self._env_runahead, num_envs, 2), np.uint32)
    self._team_hold_buffer = self._misc_owner.array((self._env_runahead, num_envs, *team_holds.SHAPE), np.uint32)
    self._assignment_buffer = self._misc_owner.array(
        (self._env_runahead, num_players), ASSIGNMENT_DTYPE)

    # Inputs, metadata and semaphores always use the short ring. Only
    # observation storage can span the full trajectory.
    self._obs_index = 0
    self._action_index = 0
    self._pushed_minus_popped = 1

    # Each slot has a single writer and reader. One semaphore token hands
    # off the entire shard. A peek returns the token for the following pop.
    self._context = mp.get_context('spawn')
    self.endgame_banks = {}
    self._replay_raw = None
    self._replay_buffer = None
    self.replay_inputs = None
    if self.layout.uses_replay:
      from slippi_ai.sim_env.endgames import EndgameBank, REPLAY_DTYPE, replay_inputs
      for group in self.layout.groups:
        capture = group.scenario.capture
        if capture is not None:
          self.endgame_banks[group.name] = EndgameBank(
              self._context, capture.capacity, capture.warmup, controller_nerfs=execution_enabled)
      dtype = np.uint16 if handoff_only else REPLAY_DTYPE
      self._replay_raw = self._misc_owner.array((self._env_runahead, num_players), dtype)
      if not handoff_only:
        self._replay_buffer = trajectory_buffer_from_struct(replay_inputs(self._replay_raw))
    self.practice_commands = None
    if practice_skip:
      self.practice_index = np.full(num_players, -1, np.int32)
      size = 0
      for group in self.layout.groups:
        if group.scenario.is_practice:
          end = size + group.num_players * group.num_envs
          self.practice_index[group.player_slice] = np.arange(size, end)
          size = end
      self.practice_commands = PracticeCommands(
          self._context, size, self._env_runahead, action_delay, practice_skip)
    self._obs_written_events = [
        [self._context.Semaphore(0) for _ in range(self._num_workers)]
        for _ in range(self._env_runahead)
    ]
    self._action_written_events = [
        [self._context.Semaphore(0) for _ in range(self._num_workers)]
        for _ in range(self._env_runahead)
    ]
    self._stop_event = self._context.Event()
    self._finish_event = self._context.Event()
    self._finish_ack = [self._context.Event() for _ in range(self._num_workers)]
    self._stop_after_game = stop_after_game
    self._completed_queue = self._context.Queue()
    self._completed_counts = self._context.RawArray('q', self._num_workers)
    self._completed_received = 0
    self._error_queue = self._context.Queue()
    self._processes: list[BaseProcess] = []

    # Each worker gets a contiguous env range. The policy-facing action buffer
    # remains global: [all port-1 perspectives, all port-2 perspectives].
    for worker_id, (group, start, stop) in enumerate(shards):

      # Passing per-seat maps to each subprocess can fill the spawn
      # pipe, serializing Python imports across the entire worker pool.
      starts = (() if trajectory is None else
                tuple(map(int, view_columns[group.player_slice][::group.num_envs])))
      commands = self.practice_commands if group.scenario.is_practice else None
      obs_events = [event[worker_id] for event in self._obs_written_events]
      action_events = [event[worker_id] for event in self._action_written_events]

      process = self._context.Process(
          target=_worker_main,
          name=f'sim-env-worker-{worker_id}',
          kwargs=dict(
              worker_id=worker_id,
              offset=start,
              seed_offset=seed_offset + start,
              batch_size=stop-start,
              total_envs=self._num_envs,
              group=group,
              endgame_bank=self.endgame_banks.get(group.scenario.source or group.name),
              controller_nerfs=controller_nerfs[start:stop],
              # Review samples come from the first shard.
              scenario_trace_dir=(str(Path(scenario_trace_dir) / group.name / 'traces')
                                  if scenario_trace_dir and start == group.start
                                  else None),
              replay_dtype=None if self._replay_raw is None else self._replay_raw.dtype,
              practice_commands=commands,
              practice_start=int(self.practice_index[group.player_start]) if commands else 0,
              view_starts=starts,
              game_capture=game_capture,
              action_delay=action_delay,
              collect_combat_stats=collect_combat_stats,
              collect_team_holds=collect_team_holds,
              stop_after_game=stop_after_game,
              inactivity_frames=inactivity_frames,
              matchmaking=(matchmaking.get(group.name) if isinstance(matchmaking, dict) else matchmaking),
              players=players[start:stop],
              stages=stage[start:stop],
              frame_buffer_length=frame_buffer_length,
              env_runahead=self._env_runahead,
              queued_delay=queued_delay,
              sim_window=sim_window,
              trajectory=trajectory,
              max_frame_id=max_frame_id,
              data_dir=data_dir,
              fake=fake,
              num_players=num_players,
              action_specs=self._action_alloc.specs,
              misc_specs=self._misc_owner.specs,
              obs_written_events=obs_events,
              action_written_events=action_events,
              stop_event=self._stop_event,
              finish_event=self._finish_event,
              finish_ack=self._finish_ack[worker_id],
              completed_queue=self._completed_queue,
              completed_counts=self._completed_counts,
              error_queue=self._error_queue,
          ),
      )
      process.start()
      self._processes.append(process)

  def finish_games(self):
    """Finish at a consumed observation boundary, without another simulation step."""
    if not self._stop_after_game or self._pushed_minus_popped != 0:
      raise RuntimeError('Forced adjudication requires a consumed one-game observation')
    self._finish_event.set()
    for event in self._action_written_events[self._action_index]:
      event.release()
    for event in self._finish_ack:
      while not event.wait(timeout=.1):
        self._check_worker_errors()
    return self.pop_completed_games()

  def stop(self):
    if self._closed:
      return
    self._closed = True
    self._stop_event.set()
    # free the workers from blocking on actions
    for events in self._action_written_events:
      for process, event in zip(self._processes, events):
        if process.is_alive():
          event.release()
    for process in self._processes:
      _safe_close(process, timeout=60 if self._game_capture is not None else 5)
    self._action_alloc.close()
    self._misc_owner.close()
    self._action_alloc.unlink()
    self._misc_owner.unlink()

  def _wait_obs_written(self, index: int, *, clear: bool):
    """Wait until all workers have written their observation shard.

    Workers run up to `runahead` steps behind the pushed actions, so a slot
    may not have been written yet even though its action has been consumed.
    """
    self._check_worker_errors()
    for event in self._obs_written_events[index]:
      while not event.acquire(timeout=0.1):
        self._check_worker_errors()
      if not clear:
        event.release()

  def pop(self) -> GameBatch:
    self._check_worker_errors()

    self._pushed_minus_popped -= 1
    if self._pushed_minus_popped < 0:
      raise RuntimeError('not enough actions pushed')

    self._wait_obs_written(self._obs_index, clear=True)

    game_batch = self._obs_buffer.slots[self._frame]
    self._frame = (self._frame + 1) % len(self._obs_buffer)
    self.reward_data = self._reward_buffer[self._obs_index]
    self.outcome = self._outcome_buffer[self._obs_index]
    self.assignments = self._assignment_buffer[self._obs_index]
    self.team_pass_data = self._team_pass_buffer[self._obs_index]
    self.team_hold_data = self._team_hold_buffer[self._obs_index]
    if self._replay_raw is not None:
      if self._replay_buffer is not None:
        self.replay_inputs = self._replay_buffer.slots[self._obs_index]
      self.replay_frame = self._replay_raw[self._obs_index]
    if self.practice_commands is not None:
      self.commands = self.practice_commands.view()[self._obs_index]
    self._obs_index = (self._obs_index + 1) % self._env_runahead
    return game_batch

  def push(self, controllers: sim_env.Controllers):
    self._check_worker_errors()

    self._pushed_minus_popped += 1
    if self._pushed_minus_popped > self._env_runahead:
      raise RuntimeError('too many actions pushed')

    if isinstance(controllers, Controller):
      fast_map(np.copyto, self._action_buffer.slots[self._action_index], controllers)
    else:
      if len(self.layout.groups) != 1:
        raise ValueError('Mixed environments require a flat controller batch')
      for port, controller in controllers.items():
        player_slice = self._player_slices[port]
        fast_map(
            lambda src, dst: _copy_into_slice(src, dst, player_slice),
            controller, self._action_buffer.slots[self._action_index])

    for event in self._action_written_events[self._action_index]:
      event.release()

    self._action_index = (self._action_index + 1) % self._env_runahead

  def push_window(self, count, blocks):
    """Publish a committed block directly into shared physical seat order."""
    if count < 1 or self._pushed_minus_popped + count > self._env_runahead:
      raise RuntimeError('Action window exceeds the shared ring')
    self._check_worker_errors()
    start = self._action_index
    stop = start + count
    for cols, controls in blocks:
      def write(dst, src):
        if stop <= self._env_runahead:
          dst[start:stop, cols] = src
        else:
          n = self._env_runahead - start
          dst[start:, cols] = src[:n]
          dst[:count-n, cols] = src[n:]
      fast_map(write, self._action_buffer.time_major, controls)
    self._pushed_minus_popped += count
    for i in range(start, stop):
      for event in self._action_written_events[i % self._env_runahead]:
        event.release()
    self._action_index = stop % self._env_runahead

  def peek(self) -> GameBatch:
    if not (self._pushed_minus_popped > 0):
      raise RuntimeError('no observations available')
    self._wait_obs_written(self._obs_index, clear=False)
    self.reward_data = self._reward_buffer[self._obs_index]
    self.outcome = self._outcome_buffer[self._obs_index]
    self.assignments = self._assignment_buffer[self._obs_index]
    self.team_pass_data = self._team_pass_buffer[self._obs_index]
    self.team_hold_data = self._team_hold_buffer[self._obs_index]
    if self._replay_raw is not None:
      if self._replay_buffer is not None:
        self.replay_inputs = self._replay_buffer.slots[self._obs_index]
      self.replay_frame = self._replay_raw[self._obs_index]
    return self._obs_buffer.slots[self._frame]

  def active_games(self) -> list[dict[str, int | str]]:
    return [
        {
            'env_id': env_id,
            'episode_id': int(self._episode_ids[env_id]),
            'stage': self._stage_by_env[env_id].name,
            'stage_id': int(self._stage_by_env[env_id].value),
        }
        for env_id in range(self._num_envs)
    ]

  def pop_completed_games(self) -> list[dict[str, tp.Any]]:
    games = []
    # Queue.put uses feeder threads: an empty pipe does not mean all published
    # records have arrived. Drain through the workers' published watermark.
    expected = sum(self._completed_counts)
    while self._completed_received < expected:
      try:
        completed = self._completed_queue.get(timeout=0.1)
      except queue.Empty:
        self._check_worker_errors()
        continue
      games.extend(completed)
      self._completed_received += len(completed)
    while True:
      try:
        completed = self._completed_queue.get_nowait()
      except queue.Empty:
        return games
      games.extend(completed)
      self._completed_received += len(completed)

  def _check_worker_errors(self):
    try:
      error = self._error_queue.get_nowait()
    except queue.Empty:
      for process in self._processes:
        if process.exitcode is not None:
          raise RuntimeError(f'{process.name} exited with code {process.exitcode}')
      return
    raise RuntimeError(error)


def _worker_main(
    *,
    worker_id: int,
    offset: int,
    seed_offset: int,
    batch_size: int,
    total_envs: int,
    group: Group,
    endgame_bank,
    controller_nerfs,
    scenario_trace_dir,
    replay_dtype,
    practice_commands,
    practice_start,
    view_starts,
    game_capture,
    action_delay: int,
    collect_combat_stats: bool,
    collect_team_holds: bool,
    stop_after_game: bool,
    inactivity_frames: int,
    matchmaking,
    players: tp.Sequence[sim_env.PlayerConfigs],
    stages: tp.Sequence[melee.Stage],
    frame_buffer_length: int,
    env_runahead: int,
    queued_delay: int,
    sim_window: int,
    trajectory,
    max_frame_id: int | None,
    data_dir: str | None,
    fake: bool,
    num_players: int,
    action_specs: Controller,
    misc_specs: tp.Sequence[SharedArraySpec],
    obs_written_events: list[Semaphore],
    action_written_events: list[Semaphore],
    stop_event: Event,
    finish_event: Event,
    finish_ack: Event,
    completed_queue: mp.Queue,
    completed_counts,
    error_queue: mp.Queue,
):
  action_alloc = alloc_from_specs(action_specs)
  misc_attacher = SharedArrayAttacher(misc_specs)
  env = None
  recorder = None
  try:
    rows = (misc_attacher.array((env_runahead,), observation_dtype(num_players))
            if trajectory is None else trajectory.rows(num_players))
    assert len(obs_written_events) == env_runahead

    group_slice = slice(offset - group.start, offset - group.start + batch_size)
    target = group_slice
    view_slice = group.player_slice
    scatter = None
    storage = rows
    if trajectory is not None:
      if np.all(np.diff(view_starts) == group.num_envs):
        view_slice = slice(view_starts[0], view_starts[-1] + group.num_envs)
      else:
        # The native writer and its animation filter use one regular
        # stride across perspectives. Only mixed teams need staging.
        storage = np.zeros(1, observation_dtype(batch_size * group.num_players))
        starts = np.asarray(view_starts) + group_slice.start
        scatter = _project_ports(rows, starts, batch_size)
        source = _project_ports(storage, np.arange(group.num_players) * batch_size, batch_size)
        target = slice(0, batch_size)
        view_slice = slice(None)
    obs_buffer = trajectory_buffer_from_struct(observation_views(storage))
    game_batch_buffers = [
        GameBatchBuffer(slice_map(view_slice, game_batch), group.num_players, env_slice=target)
        for game_batch in obs_buffer.slots]

    action_buffer = trajectory_buffer_from_struct(action_alloc.arrays)
    assert len(action_buffer) == env_runahead
    assert len(action_written_events) == env_runahead

    episode_ids = misc_attacher.array((total_envs,), np.int64)
    reward_slots = misc_attacher.array(
        (env_runahead, num_players), native_reward.FRAME_DTYPE)
    outcome_slots = misc_attacher.array(
        (env_runahead, num_players), sim_env.OUTCOME_DTYPE)
    team_pass_slots = misc_attacher.array((env_runahead, total_envs, 2), np.uint32)
    team_hold_slots = misc_attacher.array((env_runahead, total_envs, *team_holds.SHAPE), np.uint32)
    assignment_slots = misc_attacher.array(
        (env_runahead, num_players), ASSIGNMENT_DTYPE)
    replay_slots = None
    handoff = None
    if replay_dtype is not None:
      raw = misc_attacher.array((env_runahead, num_players), replay_dtype)[:, group.player_slice]
      if replay_dtype == np.uint16:
        # Generated startups are known at reset, but never delay the
        # first decision. Their supervision starts with the fresh game.
        if group.scenario.scripted_chunks:
          handoff = raw.reshape(env_runahead, group.num_players, group.num_envs)[:, :, group_slice]
      else:
        from slippi_ai.sim_env.endgames import replay_inputs
        replay_slots = trajectory_buffer_from_struct(replay_inputs(raw)).slots
    env = sim_env.SimBatchedEnvironment(
        num_envs=batch_size,
        players=players,
        stage=stages,
        frame_buffer_length=frame_buffer_length,
        max_frame_id=max_frame_id,
        data_dir=data_dir,
        fake=fake,
        # Seed matches by global env index so sharding doesn't change games.
        seed_offset=seed_offset,
        scenario=group.scenario,
        endgame_bank=endgame_bank,
        controller_nerfs=controller_nerfs,
        scenario_trace_dir=scenario_trace_dir,
        action_delay=action_delay,
        collect_combat_stats=collect_combat_stats,
        collect_team_holds=collect_team_holds,
        stop_after_game=stop_after_game,
        inactivity_frames=inactivity_frames,
        matchmaking=matchmaking,
    )
    if game_capture is not None:
      from slippi_db.full_game_capture import GameCapture
      recorder = GameCapture(game_capture, worker_id, offset, env._observation_frame,
                             env._env.action_view[0])
    del frame_buffer_length  # don't confuse with env runahead
    env_slice = slice(offset, offset + batch_size)
    port_slices = {
        port: slice(group.player_start + i * group.num_envs + offset - group.start,
                    group.player_start + i * group.num_envs + offset - group.start + batch_size)
        for i, port in enumerate(sorted(players[0]))
    }

    # Seed the parent-visible GameBatch with the shard's starting state so the
    # first policy inference sees valid observations.
    local_reset = np.ones(batch_size, dtype=np.bool_)
    episode_ids[env_slice] = 0
    if queued_delay:
      neutral = sim_env.neutral_controllers(batch_size)
      discard = np.zeros(batch_size, np.int32)

    # Bind the physical port views once. A worker may read an action
    # only after acquiring the semaphore for that exact ring slot.
    pads = [{port: slice_map(s, slot) for port, s in port_slices.items()}
            for slot in action_buffer.slots]
    window = None
    if sim_window > 1:
      from slippi_ai.sim_env.temporal import TemporalSteps
      if TemporalSteps.supports(env):
        window = TemporalSteps(env)
        # Practice applies its startup mask in both the preview and the
        # chronological pass, including replacements within a window.
        if window.practice and queued_delay == action_delay:
          queued_delay = 0

    index = frame = tick = 0
    if practice_commands is not None:
      commands = practice_commands.shard(group, practice_start, group_slice)
    if trajectory is not None:
      frame = len(rows) - 1
      startup = packing.StartupFilter(trajectory.filter_config, group.num_players, target)

    while not stop_event.is_set():
      buffer = game_batch_buffers[frame if scatter is None else 0]
      env.write_current_game(buffer, local_reset, env_slice=target)
      if trajectory is not None:
        startup.apply(buffer.writer)
        if scatter is not None:
          np.copyto(scatter[frame:frame+1], source)
      frame = (frame + 1) % len(rows)
      env.write_reward_data(
          reward_slots[index, group.player_slice], local_reset,
          group_slice)
      env.write_outcomes(
          outcome_slots[index, group.player_slice], local_reset,
          group_slice)
      env.write_assignments(assignment_slots[index, group.player_slice],
                            group_slice)
      team_pass_slots[index, env_slice, 0] = env.team_passes
      team_pass_slots[index, env_slice, 1] = env.team_pass_frames
      team_hold_slots[index, env_slice] = env.team_hold_counts
      if replay_slots is not None:
        env.write_replay_inputs(replay_slots[index],
                                group_slice)
      if handoff is not None:
        handoff[index] = env._scenario.remaining_script()
      if practice_commands is not None and tick % practice_commands.skip == 0:
        env._scenario.write_commands(commands[index])
      tick += 1
      # Notify the parent env that obs have been written
      obs_written_events[index].release()

      # The parent has already copied actions into shared_action. This worker
      # consumes only its port-1 and port-2 slices, steps its local EnvBatch, and
      # writes results back into the same global GameBatch buffers.

      if window is None or not window.pending:
        # The parent peeks at row T before enqueuing the next rollout.
        # Never wait across that boundary, or past the committed lead.
        width = (1 if window is None else
                 window.capacity(min(sim_window, len(rows) - (tick - 1) % len(rows))))
        queued = []
        for j in range(width):
          slot = (index + j) % env_runahead
          action_written_events[slot].acquire()
          if stop_event.is_set():
            return
          queued.append(pads[slot])
        if width > 1 and queued_delay:
          discard[local_reset] = queued_delay
          for j, block in enumerate(queued):
            invalid = discard > j
            if invalid.any():
              for pad in block.values():
                fast_map(lambda dst, src: np.copyto(dst, src, where=invalid), pad, neutral)
        if width > 1:
          window.stage(queued)
      controllers = pads[index]
      if finish_event.is_set():
        env.finish_games()
      else:
        if queued_delay:
          # Actions are published before the parent has seen this reset.
          # Flush the entire old queue, also across rollout boundaries.
          discard[local_reset] = queued_delay
          invalid = discard > 0
          if invalid.any():
            for pad in controllers.values():
              fast_map(lambda dst, src: np.copyto(dst, src, where=invalid), pad, neutral)
            discard[invalid] -= 1
        local_reset = env.advance(controllers) if window is None else window.advance(controllers)

      episode_ids[env_slice] = env.episode_ids
      completed_games = env.pop_completed_games()
      if recorder is not None:
        recorder.step(env._observation_frame, env._env.action_view[env.last_step_info.step_t],
                      local_reset, completed_games)
      if completed_games:
        for game in completed_games:
          game['env_id'] += offset
        completed_queue.put(completed_games)
        completed_counts[worker_id] += len(completed_games)

      if finish_event.is_set():
        finish_ack.set()
        stop_event.wait()
        break

      index = (index + 1) % env_runahead
  except BaseException:
    error_queue.put(traceback.format_exc())
  finally:
    if recorder is not None:
      try:
        recorder.close()
      except BaseException:
        error_queue.put(traceback.format_exc())
    if env is not None:
      env.stop()
    action_alloc.close()
    misc_attacher.close()
