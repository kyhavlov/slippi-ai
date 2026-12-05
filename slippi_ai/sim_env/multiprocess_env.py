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
from multiprocessing.synchronize import Event
from multiprocessing import shared_memory
import queue
from pathlib import Path
import traceback
import typing as tp

import melee
from melee_sim import reward as native_reward
import numpy as np

from slippi_ai import utils
from slippi_ai.sim_env import env as sim_env, team_holds
from slippi_ai.sim_env.layout import Layout, Group
from slippi_ai.sim_env.matchmaking import ASSIGNMENT_DTYPE
from slippi_ai.sim_env.observations import (
    GameBatchBuffer,
    GameBatch,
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
      runahead: int = 0,  # number of extra actions that can be pushed
      max_frame_id: int = -1,
      data_dir: str | None = None,
      fake: bool = False,
      seed_offset: int = 0,
      stocks: int | tp.Sequence[int] = 4,
      layout: Layout | None = None,
      action_delay: int = 0,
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
    if self._num_envs % self._inner_batch_size:
      raise ValueError(
          f'num_envs={self._num_envs} must be divisible by '
          f'inner_batch_size={self._inner_batch_size}.')
    self._num_workers = self._num_envs // self._inner_batch_size
    self._closed = False
    self._stage_by_env = np.asarray(stage, dtype=object)

    # Shared buffers are allocated once by the parent. Workers attach to the
    # same blocks and fill only their shard, so rollout can read one global
    # GameBatch without gathering per-worker Python objects every frame.

    self._env_runahead = runahead + 1
    self.layout = layout or Layout.from_players(players, stocks)
    self.layout.validate_players(players)
    if self.layout.num_envs != num_envs:
      raise ValueError('Layout must describe every environment')
    if any(g.num_envs % inner_batch_size for g in self.layout.groups):
      raise ValueError('Each scenario must contain whole workers')
    self._ports = tuple(sorted(players[0]))
    num_players = self.layout.num_players
    self._player_slices = {
        port: slice(i * num_envs, (i + 1) * num_envs)
        for i, port in enumerate(self._ports)
    }

    self._obs_alloc = allocate(GameBatch, (self._env_runahead, num_players))
    self._obs_buffer = trajectory_buffer_from_struct(self._obs_alloc.arrays)

    self._action_alloc = allocate(Controller, (self._env_runahead, num_players))
    self._action_buffer = trajectory_buffer_from_struct(self._action_alloc.arrays)

    self._misc_owner = SharedArrayOwner()
    self._episode_ids = self._misc_owner.array((self._num_envs,), np.int64)
    self._reward_buffer = self._misc_owner.array(
        (self._env_runahead, num_players), native_reward.FRAME_DTYPE)
    self._outcome_buffer = self._misc_owner.array(
        (self._env_runahead, num_players), sim_env.OUTCOME_DTYPE)
    self._team_pass_buffer = self._misc_owner.array((self._env_runahead, num_envs, 2), np.uint32)
    self._team_hold_buffer = self._misc_owner.array((self._env_runahead, num_envs, *team_holds.SHAPE), np.uint32)
    self._assignment_buffer = self._misc_owner.array(
        (self._env_runahead, num_players), ASSIGNMENT_DTYPE)

    # Parent sets the target trajectory frame before releasing workers. Workers
    # fill their shard of that frame, then parent marks it current after the
    # observation barrier completes.
    self._obs_index = 0
    self._action_index = 0
    self._pushed_minus_popped = 1

    # Each ring slot has events for publishing actions and completed observations.
    self._context = mp.get_context('spawn')
    self.endgame_banks = {}
    self._replay_raw = None
    self.replay_inputs = None
    if self.layout.uses_replay:
      from slippi_ai.sim_env.endgames import EndgameBank, REPLAY_DTYPE, replay_inputs
      for group in self.layout.groups:
        capture = group.scenario.capture
        if capture is not None:
          self.endgame_banks[group.name] = EndgameBank(
              self._context, capture.capacity, capture.warmup, controller_nerfs=execution_enabled)
      self._replay_raw = self._misc_owner.array((self._env_runahead, num_players), REPLAY_DTYPE)
      self._replay_buffer = trajectory_buffer_from_struct(replay_inputs(self._replay_raw))
    self._obs_written_events = [
        [self._context.Event() for _ in range(self._num_workers)]
        for _ in range(self._env_runahead)
    ]
    self._action_written_events = [
        [self._context.Event() for _ in range(self._num_workers)]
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
    for worker_id in range(self._num_workers):
      start = worker_id * self._inner_batch_size
      stop = start + self._inner_batch_size
      group = next(g for g in self.layout.groups if g.start <= start < g.stop)

      obs_events = [event[worker_id] for event in self._obs_written_events]
      action_events = [event[worker_id] for event in self._action_written_events]

      process = self._context.Process(
          target=_worker_main,
          name=f'sim-env-worker-{worker_id}',
          kwargs=dict(
              worker_id=worker_id,
              offset=start,
              seed_offset=seed_offset + start,
              batch_size=self._inner_batch_size,
              total_envs=self._num_envs,
              group=group,
              endgame_bank=self.endgame_banks.get(group.scenario.source or group.name),
              controller_nerfs=controller_nerfs[start:stop],
              # Review samples come from the first shard; team saves keep every save.
              scenario_trace_dir=(str(Path(scenario_trace_dir) / group.name / 'traces')
                                  if scenario_trace_dir and (start == group.start or
                                                             group.scenario.type == 'team_save')
                                  else None),
              replay_enabled=self._replay_raw is not None,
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
              max_frame_id=max_frame_id,
              data_dir=data_dir,
              fake=fake,
              obs_specs=self._obs_alloc.specs,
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
      event.set()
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
          event.set()
    for process in self._processes:
      _safe_close(process, timeout=60 if self._game_capture is not None else 5)
    self._obs_alloc.close()
    self._action_alloc.close()
    self._misc_owner.close()
    self._obs_alloc.unlink()
    self._action_alloc.unlink()
    self._misc_owner.unlink()

  def _wait_obs_written(self, index: int, *, clear: bool):
    """Wait until all workers have written their observation shard.

    Workers run up to `runahead` steps behind the pushed actions, so a slot
    may not have been written yet even though its action has been consumed.
    """
    # TODO: is there a more efficient way to do this? A semaphore could work
    # but it doesn't allow you to acquire N at once.
    self._check_worker_errors()
    for event in self._obs_written_events[index]:
      while not event.wait(timeout=0.1):
        self._check_worker_errors()
      if clear:
        event.clear()

  def pop(self) -> GameBatch:
    self._check_worker_errors()

    self._pushed_minus_popped -= 1
    if self._pushed_minus_popped < 0:
      raise RuntimeError('not enough actions pushed')

    self._wait_obs_written(self._obs_index, clear=True)

    game_batch = self._obs_buffer.slots[self._obs_index]
    self.reward_data = self._reward_buffer[self._obs_index]
    self.outcome = self._outcome_buffer[self._obs_index]
    self.assignments = self._assignment_buffer[self._obs_index]
    self.team_pass_data = self._team_pass_buffer[self._obs_index]
    self.team_hold_data = self._team_hold_buffer[self._obs_index]
    if self._replay_raw is not None:
      self.replay_inputs = self._replay_buffer.slots[self._obs_index]
      self.replay_frame = self._replay_raw[self._obs_index]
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
      event.set()

    self._action_index = (self._action_index + 1) % self._env_runahead

  def peek(self) -> GameBatch:
    if not (self._pushed_minus_popped > 0):
      raise RuntimeError('no observations available')
    # Don't clear the events so that a subsequent pop() also completes.
    self._wait_obs_written(self._obs_index, clear=False)
    self.reward_data = self._reward_buffer[self._obs_index]
    self.outcome = self._outcome_buffer[self._obs_index]
    self.assignments = self._assignment_buffer[self._obs_index]
    self.team_pass_data = self._team_pass_buffer[self._obs_index]
    self.team_hold_data = self._team_hold_buffer[self._obs_index]
    if self._replay_raw is not None:
      self.replay_inputs = self._replay_buffer.slots[self._obs_index]
      self.replay_frame = self._replay_raw[self._obs_index]
    return self._obs_buffer.slots[self._obs_index]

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
    replay_enabled,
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
    max_frame_id: int,
    data_dir: str | None,
    fake: bool,
    obs_specs: GameBatch,
    action_specs: Controller,
    misc_specs: tp.Sequence[SharedArraySpec],
    obs_written_events: list[Event],
    action_written_events: list[Event],
    stop_event: Event,
    finish_event: Event,
    finish_ack: Event,
    completed_queue: mp.Queue,
    completed_counts,
    error_queue: mp.Queue,
):
  obs_alloc = alloc_from_specs(obs_specs)
  action_alloc = alloc_from_specs(action_specs)
  misc_attacher = SharedArrayAttacher(misc_specs)
  env = None
  recorder = None
  try:
    obs_buffer = trajectory_buffer_from_struct(obs_alloc.arrays)
    assert len(obs_buffer) == env_runahead
    assert len(obs_written_events) == env_runahead

    game_batch_buffers = [
        GameBatchBuffer(slice_map(group.player_slice, game_batch), group.num_players)
        for game_batch in obs_buffer.slots]

    action_buffer = trajectory_buffer_from_struct(action_alloc.arrays)
    assert len(action_buffer) == env_runahead
    assert len(action_written_events) == env_runahead

    episode_ids = misc_attacher.array((total_envs,), np.int64)
    reward_slots = misc_attacher.array(
        (env_runahead, obs_buffer.slots[0].needs_reset.size), native_reward.FRAME_DTYPE)
    outcome_slots = misc_attacher.array(
        (env_runahead, obs_buffer.slots[0].needs_reset.size), sim_env.OUTCOME_DTYPE)
    team_pass_slots = misc_attacher.array((env_runahead, total_envs, 2), np.uint32)
    team_hold_slots = misc_attacher.array((env_runahead, total_envs, *team_holds.SHAPE), np.uint32)
    assignment_slots = misc_attacher.array(
        (env_runahead, obs_buffer.slots[0].needs_reset.size), ASSIGNMENT_DTYPE)
    replay_slots = None
    if replay_enabled:
      from slippi_ai.sim_env.endgames import REPLAY_DTYPE, replay_inputs
      raw = misc_attacher.array((env_runahead, obs_buffer.slots[0].needs_reset.size), REPLAY_DTYPE)
      replay_slots = trajectory_buffer_from_struct(replay_inputs(raw[:, group.player_slice])).slots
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

    index = 0

    while not stop_event.is_set():
      # The trajectory buffer knows the full batch size, and so can figure out
      # where to write p2's data just from p1's slice.
      env.write_current_game(
          game_batch_buffers[index],
          local_reset,
          env_slice=slice(offset - group.start, offset - group.start + batch_size),
      )
      env.write_reward_data(
          reward_slots[index, group.player_slice], local_reset,
          slice(offset - group.start, offset - group.start + batch_size))
      env.write_outcomes(
          outcome_slots[index, group.player_slice], local_reset,
          slice(offset - group.start, offset - group.start + batch_size))
      env.write_assignments(assignment_slots[index, group.player_slice],
                            slice(offset - group.start, offset - group.start + batch_size))
      team_pass_slots[index, env_slice, 0] = env.team_passes
      team_pass_slots[index, env_slice, 1] = env.team_pass_frames
      team_hold_slots[index, env_slice] = env.team_hold_counts
      if replay_slots is not None:
        env.write_replay_inputs(replay_slots[index],
                                slice(offset - group.start, offset - group.start + batch_size))
      # Notify the parent env that obs have been written
      obs_written_events[index].set()

      # The parent has already copied actions into shared_action. This worker
      # consumes only its port-1 and port-2 slices, steps its local EnvBatch, and
      # writes results back into the same global GameBatch buffers.

      action_written_events[index].wait()
      action_written_events[index].clear()

      if stop_event.is_set():
        break

      controllers = {
          port: slice_map(s, action_buffer.slots[index])
          for port, s in port_slices.items()
      }
      if finish_event.is_set():
        env.finish_games()
      else:
        local_reset = env.advance(controllers)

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
    obs_alloc.close()
    action_alloc.close()
    misc_attacher.close()
