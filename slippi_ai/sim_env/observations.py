"""MSL buffer to slippi-ai observation adapters.

This module converts melee-sim-light native buffer views into the
`slippi_ai.types.Game` structures consumed by policies. The fast path writes
into reusable `GameBatch` buffers so rollout can avoid rebuilding Python
observation objects every step.
"""

import typing as tp

import jax

import melee
import melee_sim
from melee_sim import dtypes
import numpy as np

from slippi_ai import utils
from slippi_ai.msl import packing
from slippi_ai.controller_lib import neutral_controller

from slippi_ai.types import (
    Buttons, Controller, Game, Nana, Player,
    FIGHTER_SPEED_FIELDS, FighterStatus, FighterTiming, StoredFighterState, empty_stored, reify_tuple_type
)


TEAM_IDS = {2: (0, 1), 3: (0, 1, 1), 4: (0, 1, 1, 0)}


def validate_checkpoint_observations(config):
  """Reject a simulator that would silently omit trained fighter inputs."""
  player = config.get('embed', {}).get('player', {})
  if player.get('with_status') and not {'state_flags', 'ground_id', 'hurtbox_state'}.issubset(
      dtypes.gamestate_player_dtype().fields):
    raise ValueError('The policy requires MSL fighter status observations.')
  if config.get('embed', {}).get('items', {}).get('with_motion') and not {
      'owner', 'vel_x', 'vel_y', 'misc1', 'spawn_id'}.issubset(dtypes.item_dtype().fields):
    raise ValueError('The policy requires MSL item motion observations.')
  if player.get('with_timing') and not {'action_frame', 'hitlag', 'hitstun'}.issubset(
      dtypes.gamestate_player_dtype().fields):
    raise ValueError('The policy requires MSL fighter timing observations.')
  if (player.get('with_stored_fighter_state', False)
      and 'stored' not in dtypes.gamestate_player_dtype().fields):
    raise ValueError(
        'Checkpoint requires stored fighter state. Use an MSL build and Python '
        'bindings that expose MslObservationPlayer.stored.')


def perspective_sources(source: int, num_players: int):
  if num_players == 2:
    return (source, None, 1 - source, None)
  teams = TEAM_IDS[num_players]
  teammate = next((i for i in range(num_players)
                   if i != source and teams[i] == teams[source]), None)
  opponents = tuple(i for i in range(num_players) if teams[i] != teams[source])
  return (source, teammate, *opponents, *([None] * (2 - len(opponents))))


OUTCOME_DTYPE = packing.OUTCOME_DTYPE


def timeout_winners(frame, num_players):
  """Adjudicate by surviving sides, then team stocks/percent and physical port."""
  slots = _slots_by_source(frame['slots'], num_players)
  counts, stocks, percents, ports, exceeded = [], [], [], [], []
  for team in (0, 1):
    players = [p for p, t in enumerate(TEAM_IDS[num_players]) if t == team]
    if num_players == 3 and team == 0:
      players.append(3)  # Captured doubles teammate, absent in fresh 2v1.
    exceeded.append(np.logical_or.reduce([slots[p]['ledge_grabs'] > 60 for p in players]))
    counts.append(sum(slots[p]['stocks'] > 0 for p in players))
    stocks.append(sum(slots[p]['stocks'].astype(np.int32) for p in players))
    percents.append(sum(np.where(slots[p]['stocks'] > 0, slots[p]['percent'], 0)
                        for p in players))
    ports.append(np.minimum.reduce([np.where(slots[p]['stocks'] > 0, p, 4)
                                    for p in players]))
  winner = ((stocks[1] > stocks[0]) | ((stocks[1] == stocks[0]) &
      ((percents[1] < percents[0]) | ((percents[1] == percents[0]) & (ports[1] < ports[0])))))
  winner = np.where((counts[0] == 2) & (counts[1] == 1), False, winner)
  winner = np.where((counts[1] == 2) & (counts[0] == 1), True, winner)
  winner = np.where(exceeded[0] != exceeded[1], exceeded[0], winner)
  return winner.astype(np.int32)


def write_outcomes(frame, terminal, needs_reset, output, num_players, env_slice,
                   adjudicate_timeouts=False):
  winners = (timeout_winners(frame, num_players)
             if adjudicate_timeouts and terminal['max_frame_reached'].any() else None)
  packing.outcomes(frame, terminal, needs_reset, output, env_slice, TEAM_IDS[num_players], winners)


def write_reward_frames(frame, events, needs_reset, output, num_players, env_slice):
  """Pack native reward inputs without quantizing percent into model features."""
  _REWARDS[num_players].fill(frame, events, needs_reset, output, env_slice)


_SIM_TO_MELEE_STAGE = {
    int(melee_sim.Stage.FOUNTAIN_OF_DREAMS): melee.Stage.FOUNTAIN_OF_DREAMS.value,
    int(melee_sim.Stage.POKEMON_STADIUM): melee.Stage.POKEMON_STADIUM.value,
    int(melee_sim.Stage.YOSHIS_STORY): melee.Stage.YOSHIS_STORY.value,
    int(melee_sim.Stage.DREAM_LAND_N64): melee.Stage.DREAMLAND.value,
    int(melee_sim.Stage.BATTLEFIELD): melee.Stage.BATTLEFIELD.value,
    int(melee_sim.Stage.FINAL_DESTINATION): melee.Stage.FINAL_DESTINATION.value,
}

# Preserve the watcher's libmelee estimate for existing model inputs. Native
# stage.randall exposes the exact collision surface; libmelee's clock-based
# estimate differs slightly at the corners and in floating-point rounding.
_RANDALL_POSITIONS = np.asarray([
    ((left + right) * .5, height)
    for height, left, right in map(melee.randall_position, range(1200))
], dtype=np.float32)


_STAGES = np.zeros(256, np.uint8)
_EDGES = np.zeros(256, np.float32)
for _sim, _stage in _SIM_TO_MELEE_STAGE.items():
  _STAGES[_sim] = _stage
  _EDGES[_sim] = melee.stages.EDGE_POSITION[melee.Stage(_stage)]
_REWARDS = {
    n: packing.RewardWriter(n, [perspective_sources(p, n) for p in range(n)], _EDGES)
    for n in TEAM_IDS
}

# melee_sim exposes native C buffers as NumPy structured-array views. Field
# access like frame["slots"] or slot["percent"] selects dtype field views; these
# are not dicts.
# TODO: add TypedDict signatures for these
FrameView = np.ndarray
SlotsView = np.ndarray
PlayerSlotView = np.ndarray
ItemsView = np.ndarray
ArrayAllocator = tp.Callable[[tuple[int, ...], tp.Any], np.ndarray]

S = tp.TypeVar('S', bound=tuple[int, ...])
Rank1 = tuple[int]

class GameBatch(tp.NamedTuple, tp.Generic[S]):
  """Policy-facing observations in port-major order."""
  game: Game[S]
  needs_reset: np.ndarray[S, np.dtype[np.bool_]]


def copy_controller_slice(dst: Controller, src: Controller, target: slice):
  dst.main_stick.x[target] = src.main_stick.x
  dst.main_stick.y[target] = src.main_stick.y
  dst.c_stick.x[target] = src.c_stick.x
  dst.c_stick.y[target] = src.c_stick.y
  dst.shoulder[target] = src.shoulder
  for name in Buttons._fields:
    getattr(dst.buttons, name)[target] = getattr(src.buttons, name)


def reorder_replay_players(frame, slots, sources):
  """Reorder a private frame buffer in place, including references to fighters.

  For each lane and role, slots indexes native observation storage, while
  sources indexes controllers and item owners. They can differ by viewpoint.
  """
  n = sources.shape[1]
  for field in ('slots', 'followers'):
    if field not in frame.dtype.fields:
      continue
    players = frame[field]
    dst = players[:, :n]
    dst[:] = np.take_along_axis(players, slots, axis=1)
    dst['source_player'] = np.arange(n)
    dst['team_id'] = TEAM_IDS[n]

  items = frame['items']
  exists = items['exists'] != 0
  if exists.any():
    # Read every match from the original IDs so cyclic swaps cannot alias.
    # Keep unowned (-1) and inactive items unchanged.
    original = items['owner'].copy()
    for role in range(n):
      items['owner'][exists & (original == sources[:, role, None])] = role


def _slots_by_source(slots: SlotsView, num_players: int = 2) -> dict[int, PlayerSlotView]:
  result = {}
  for i in range(slots.shape[1]):
    source = slots[:, i]['source_player']
    if np.all(source == 255):
      continue
    if np.all(source == source[0]):
      result[int(source[0])] = slots[:, i]
  if num_players == 3:
    # The fourth slot is absent in fresh 2v1 and is the original teammate in
    # a restored endgame (including its live pre-elimination warmup history).
    if 3 not in result:
      missing = np.zeros(slots.shape[0], slots.dtype)
      missing['shield_hp'] = 60
      missing['facing'] = missing['on_ground'] = 1
      result[3] = missing
  if set(result) != set(range(4 if num_players == 3 else num_players)):
    raise RuntimeError(f'Expected {num_players} source players, got {tuple(result)}')
  return result


def _empty_player(batch_size: int) -> Player:
  batch_size = int(batch_size)
  zeros_bool = np.zeros(batch_size, dtype=np.bool_)
  zeros_f32 = np.zeros(batch_size, dtype=np.float32)
  zeros_u16 = np.zeros(batch_size, dtype=np.uint16)
  zeros_u8 = np.zeros(batch_size, dtype=np.uint8)
  return Player(
      percent=zeros_u16.copy(),
      facing=np.ones(batch_size, dtype=np.bool_),
      x=zeros_f32.copy(),
      y=zeros_f32.copy(),
      action=zeros_u16.copy(),
      invulnerable=zeros_bool.copy(),
      character=zeros_u8.copy(),
      jumps_left=zeros_u8.copy(),
      shield_strength=np.full(batch_size, 60.0, dtype=np.float32),
      on_ground=np.ones(batch_size, dtype=np.bool_),
      is_dead=np.ones(batch_size, dtype=np.bool_),
      stocks_left=zeros_u8.copy(),
      controller=neutral_controller([batch_size]),
      nana=_empty_nana(batch_size),
      ledge_remaining=zeros_f32.copy(),
      ledge_exceeded=zeros_bool.copy(),
      stored=empty_stored(batch_size),
      status=utils.map_nt(lambda t: np.zeros(batch_size, t), reify_tuple_type(FighterStatus)),
      timing=FighterTiming(zeros_f32.copy(), zeros_u16.copy(), zeros_u16.copy(), zeros_bool.copy()),
      **{name: zeros_f32.copy() for name in FIGHTER_SPEED_FIELDS},
  )


def _empty_nana(
    batch_size: int,
    allocate_array: ArrayAllocator | None = None,
) -> Nana:
  if allocate_array is None:
    allocate_array = lambda shape, dtype: np.zeros(shape, dtype=dtype)
  shape = (batch_size,)

  def zeros(dtype):
    array = allocate_array(shape, dtype)
    array[...] = 0
    return array

  return Nana(
      exists=zeros(np.bool_),
      percent=zeros(np.uint16),
      facing=zeros(np.bool_),
      x=zeros(np.float32),
      y=zeros(np.float32),
      action=zeros(np.uint16),
      invulnerable=zeros(np.bool_),
      character=zeros(np.uint8),
      jumps_left=zeros(np.uint8),
      shield_strength=zeros(np.float32),
      on_ground=zeros(np.bool_),
      stored=utils.map_nt(zeros, reify_tuple_type(StoredFighterState)),
      timing=utils.map_nt(zeros, reify_tuple_type(FighterTiming)),
      status=utils.map_nt(zeros, reify_tuple_type(FighterStatus)),
      **{name: zeros(np.float32) for name in FIGHTER_SPEED_FIELDS},
  )


class GameBatchBuffer:
  """Reusable Game storage for batched policy calls.

  The policy sees each env once per controlled port. Keeping this storage live lets rollout code fill arrays
  in place instead of allocating a fresh Game nest for every frame.
  """

  @classmethod
  def from_frame(
      cls,
      frame: FrameView,
      needs_reset: np.ndarray,
      controllers: tp.Mapping[int, Controller] | None = None,
      num_players: int = 2,
      *,
      physical_ports: bool = False,
  ) -> 'GameBatchBuffer':
    """Allocate a snapshot whose arrays are independent of the native buffers."""
    size = frame.shape[0] * (1 if physical_ports else num_players)
    game_batch = utils.map_single_structure(
        lambda dtype: np.empty(size, dtype=dtype), reify_tuple_type(GameBatch),
    )
    buffer = cls(game_batch, num_players, physical_ports=physical_ports)
    buffer.fill(frame, needs_reset, controllers)
    return buffer

  def __init__(
      self,
      game_batch: GameBatch[Rank1],
      num_players: int = 2,
      *,
      physical_ports: bool = False,
      env_slice: slice | None = None,
  ):
    leaves: list[np.ndarray] = jax.tree.leaves(game_batch)
    (total_players,) = leaves[0].shape
    for leaf in leaves:
      if leaf.shape != leaves[0].shape:
        raise ValueError('game_batch must have uniform shape')

    self.game_batch = game_batch
    self.game = game_batch.game
    self.needs_reset = game_batch.needs_reset

    if num_players not in TEAM_IDS:
      raise ValueError('num_players must be 2, 3, or 4')
    self.num_players = total_players
    self.players_per_env = num_players
    if physical_ports:
      self._perspectives = (tuple(range(4)) if num_players >= 3 else (0, 1, None, None),)
    else:
      self._perspectives = tuple(perspective_sources(source, num_players) for source in range(num_players))
    self.num_envs, remainder = divmod(total_players, len(self._perspectives))
    if remainder:
      raise ValueError('Game batch size must be divisible by num_players')
    self._players = (self.game.p0, self.game.p1, self.game.p2, self.game.p3)
    self.writer = packing.ObservationWriter(
        leaves, num_players, self.num_envs, self._perspectives, _STAGES, _RANDALL_POSITIONS)
    # Workers attach independently. A sibling may already have published
    # its initial observation in the same shared buffer.
    owned = env_slice if env_slice is not None else slice(0, self.num_envs)
    empty = _empty_player(owned.stop - owned.start)
    for view in range(len(self._perspectives)):
      target = self._target(view, owned)
      for player in self._players:
        utils.map_nt(lambda dst, src: np.copyto(dst[target], src), player, empty)

  def _target(self, view: int, env_slice: slice) -> slice:
    offset = view * self.num_envs
    return slice(offset + env_slice.start, offset + env_slice.stop)

  def fill(
      self,
      frame: FrameView,
      needs_reset: np.ndarray,
      controllers: tp.Mapping[int, Controller] | None = None,
  ):
    self.fill_slice(frame, needs_reset, slice(0, self.num_envs), controllers)

  def fill_slice(
      self,
      frame: FrameView,
      needs_reset: np.ndarray,
      env_slice: slice,
      controllers: tp.Mapping[int, Controller] | None = None,
  ):
    self.writer.fill(frame, needs_reset, env_slice, controllers)


T = tp.TypeVar('T')

def game_from_native_frames(frames, controllers, num_players):
  """Convert a recorded native trajectory to the canonical physical-slot order."""
  return GameBatchBuffer.from_frame(
      frames, np.zeros(len(frames), dtype=bool), controllers, num_players,
      physical_ports=True).game


class TrajectoryBuffer(tp.NamedTuple, tp.Generic[T]):
  """Time-major storage for a structure.

  Slots are numpy views into the contiguous memory region.
  """

  time_major: T
  slots: list[T]  # T+1 views into states

  def __len__(self):
    return len(self.slots)

def observation_dtype(batch):
  """A whole timestep is contiguous. Its fields are contiguous player arrays."""
  types = jax.tree.leaves(reify_tuple_type(GameBatch))
  return np.dtype([(f'f{i}', dtype, (batch,)) for i, dtype in enumerate(types)], align=True)


def observation_views(rows):
  structure = jax.tree.structure(reify_tuple_type(GameBatch))
  return jax.tree.unflatten(structure, [rows[name] for name in rows.dtype.names])


def trajectory_buffer_from_struct(struct: T) -> TrajectoryBuffer[T]:
  """Initialize from an existing time-major struct."""

  leaves = jax.tree.leaves(struct)
  first = leaves[0]
  assert isinstance(first, np.ndarray)

  for leaf in leaves:
    assert isinstance(leaf, np.ndarray)
    assert leaf.shape == first.shape

  slots = [
      utils.map_nt(lambda leaf, i=i: leaf[i], struct)
      for i in range(first.shape[0])
  ]

  return TrajectoryBuffer(struct, slots)

def build_trajectory_buffer(
    type_: type[T],
    batch_size: int,
    rollout_length: int,
) -> TrajectoryBuffer[T]:
  struct = utils.map_single_structure(
      lambda dtype: np.empty((rollout_length, batch_size), dtype=dtype),
      reify_tuple_type(type_),
  )
  return trajectory_buffer_from_struct(struct)
