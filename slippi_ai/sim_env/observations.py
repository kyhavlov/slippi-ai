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
import numpy as np

from slippi_ai import utils
from slippi_ai.controller_lib import neutral_controller

from slippi_ai.types import (
    Buttons, Controller, FoDPlatforms, Game, Item, Items, Nana, Player, Randall,
    reify_tuple_type
)


TEAM_IDS = {2: (0, 1), 3: (0, 1, 1), 4: (0, 1, 1, 0)}


def perspective_sources(source: int, num_players: int):
  if num_players == 2:
    return (source, None, 1 - source, None)
  teams = TEAM_IDS[num_players]
  teammate = next((i for i in range(num_players)
                   if i != source and teams[i] == teams[source]), None)
  opponents = tuple(i for i in range(num_players) if teams[i] != teams[source])
  return (source, teammate, *opponents, *([None] * (2 - len(opponents))))


OUTCOME_DTYPE = np.dtype([
    ('result', np.float32), ('terminal', np.bool_), ('truncated', np.bool_),
    ('episode_terminal', np.bool_)])


def write_outcomes(frame, terminal, needs_reset, output, num_players, env_slice):
  needs_reset = np.asarray(needs_reset, np.bool_)
  rows = output.reshape(num_players, -1)[:, env_slice]
  rows.fill(0)
  slots = _slots_by_source(frame['slots'], num_players)
  alive = np.stack([
      np.logical_or.reduce([slots[source]['stocks'] > 0
                            for source, team in enumerate(TEAM_IDS[num_players])
                            if team == target])
      for target in (0, 1)])
  # Native max-frame limits are training cutoffs, not observed match results.
  resolved = terminal['match_ended'].astype(bool) & (alive[0] != alive[1]) & ~needs_reset
  truncated = terminal['done'].astype(bool) & ~resolved & ~needs_reset
  for source, row in enumerate(rows):
    row['result'] = alive[TEAM_IDS[num_players][source]]
    row['terminal'] = resolved
    row['truncated'] = truncated


def write_reward_frames(frame, events, needs_reset, output, num_players, env_slice):
  """Pack native reward inputs without quantizing percent into model features."""
  rows = output.reshape(num_players, -1)[:, env_slice]
  rows.fill(0)
  slots = _slots_by_source(frame['slots'], num_players)
  for source, target in enumerate(rows):
    target['is_teams'] = frame['is_teams']
    target['is_resetting'] = needs_reset
    for native_stage, melee_stage in _SIM_TO_MELEE_STAGE.items():
      target['edge_x'][frame['stage_id'] == native_stage] = melee.stages.EDGE_POSITION[
          melee.Stage(melee_stage)]
    for index, observed_source in enumerate(perspective_sources(source, num_players)):
      if observed_source is None:
        if num_players != 3:
          continue
        observed_source = 3
      slot = slots[observed_source]
      player = target['players'][:, index]
      for native_field, reward_field in (
          ('percent', 'percent'), ('pos_x', 'x'), ('pos_y', 'y'),
          ('action_id', 'action'), ('stocks', 'stocks'),
          ('invulnerable', 'invulnerable'), ('on_ground', 'on_ground'),
          ('present', 'present')):
        player[reward_field] = slot[native_field]
      player['team'] = index // 2
      player['is_zelda'] = slot['char_id'] == melee.Character.ZELDA.value
      for field in events.dtype.names:
        player[field] = events[field][:, observed_source]


_SIM_TO_MELEE_STAGE = {
    int(melee_sim.Stage.FOUNTAIN_OF_DREAMS): melee.Stage.FOUNTAIN_OF_DREAMS.value,
    int(melee_sim.Stage.POKEMON_STADIUM): melee.Stage.POKEMON_STADIUM.value,
    int(melee_sim.Stage.YOSHIS_STORY): melee.Stage.YOSHIS_STORY.value,
    int(melee_sim.Stage.DREAM_LAND_N64): melee.Stage.DREAMLAND.value,
    int(melee_sim.Stage.BATTLEFIELD): melee.Stage.BATTLEFIELD.value,
    int(melee_sim.Stage.FINAL_DESTINATION): melee.Stage.FINAL_DESTINATION.value,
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

class PlayerArrays(tp.TypedDict, tp.Generic[S]):
  percent: np.ndarray[S, np.dtype[np.uint16]]
  facing: np.ndarray[S, np.dtype[np.bool_]]
  x: np.ndarray[S, np.dtype[np.float32]]
  y: np.ndarray[S, np.dtype[np.float32]]
  action: np.ndarray[S, np.dtype[np.uint16]]
  invulnerable: np.ndarray[S, np.dtype[np.bool_]]
  character: np.ndarray[S, np.dtype[np.uint8]]
  jumps_left: np.ndarray[S, np.dtype[np.uint8]]
  shield_strength: np.ndarray[S, np.dtype[np.float32]]
  on_ground: np.ndarray[S, np.dtype[np.bool_]]


class GameBatch(tp.NamedTuple, tp.Generic[S]):
  """Policy-facing observations in port-major order."""
  game: Game[S]
  needs_reset: np.ndarray[S, np.dtype[np.bool_]]


def game_for_port(
    frame: FrameView,
    port: int,
    controllers: tp.Mapping[int, Controller],
    num_players: int | None = None,
) -> Game:
  """Build the ordinary port-keyed Game view used by EnvOutput."""
  num_players = len(controllers) if num_players is None else num_players
  slots_by_source = _slots_by_source(frame['slots'], num_players)
  batch_size = frame.shape[0]
  sources = perspective_sources(port - 1, num_players)
  if num_players == 3:
    sources = tuple(3 if source is None else source for source in sources)
  players = [
      _empty_player(batch_size) if source is None
      else player_from_slot(slots_by_source[source], controllers.get(source + 1, neutral_controller([batch_size])))
      for source in sources
  ]
  stage = np.zeros(frame['stage_id'].shape, dtype=np.uint8)
  for sim_stage, melee_stage in _SIM_TO_MELEE_STAGE.items():
    stage[frame['stage_id'] == sim_stage] = melee_stage
  return Game(
      p0=players[0], p1=players[1], p2=players[2], p3=players[3],
      stage=stage,
      randall_phase=np.mod(frame['frame_id'], 1200).astype(np.float32),
      is_teams=frame['is_teams'].astype(np.bool_, copy=True),
      randall=Randall(
          x=frame['stage']['randall']['x'].astype(np.float32, copy=True),
          y=frame['stage']['randall']['y'].astype(np.float32, copy=True),
      ),
      fod_platforms=FoDPlatforms(
          left=frame['stage']['fod_platforms']['left'].copy(),
          right=frame['stage']['fod_platforms']['right'].copy(),
      ),
      items=items_from_frame(frame['items']),
  )


def copy_controller_slice(dst: Controller, src: Controller, target: slice):
  dst.main_stick.x[target] = src.main_stick.x
  dst.main_stick.y[target] = src.main_stick.y
  dst.c_stick.x[target] = src.c_stick.x
  dst.c_stick.y[target] = src.c_stick.y
  dst.shoulder[target] = src.shoulder
  for name in Buttons._fields:
    getattr(dst.buttons, name)[target] = getattr(src.buttons, name)


def player_from_slot(slot: PlayerSlotView, controller: Controller) -> Player:
  """Convert one melee_sim source-player slot into a policy-facing Player."""
  return Player(
      percent=slot['percent'].clip(0, np.iinfo(np.uint16).max).astype(np.uint16),
      facing=slot['facing'].astype(np.bool_, copy=True),
      x=slot['pos_x'].astype(np.float32, copy=True),
      y=slot['pos_y'].astype(np.float32, copy=True),
      action=slot['action_id'].astype(np.uint16, copy=True),
      invulnerable=slot['invulnerable'].astype(np.bool_, copy=True),
      character=slot['char_id'].astype(np.uint8, copy=True),
      jumps_left=_libmelee_jumps_left(slot),
      shield_strength=slot['shield_hp'].astype(np.float32, copy=True),
      on_ground=slot['on_ground'].astype(np.bool_, copy=True),
      stocks_left=slot['stocks'].astype(np.uint8, copy=True),
      is_dead=np.logical_or(slot['present'] == 0, slot['stocks'] == 0),
      controller=controller,
      nana=_empty_nana(slot.shape[0]),
  )


def items_from_frame(items: ItemsView) -> Items:
  """Convert melee_sim item slots into the fixed policy-facing item nest."""
  items = _canonical_items(items)
  return Items(**{
      f'item_{i}': Item(
          exists=items[:, i]['exists'].astype(np.bool_, copy=True),
          type=items[:, i]['type'].astype(np.uint16, copy=True),
          state=items[:, i]['state'].astype(np.uint8, copy=True),
          x=items[:, i]['pos_x'].astype(np.float32, copy=True),
          y=items[:, i]['pos_y'].astype(np.float32, copy=True),
      )
      for i in range(len(Items._fields))
  })


def _slots_by_source(slots: SlotsView, num_players: int = 2) -> dict[int, PlayerSlotView]:
  result = {}
  for i in range(slots.shape[1]):
    if not np.any(slots[:, i]['present']):
      continue
    source = slots[:, i]['source_player']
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
  )


def _libmelee_jumps_left(slot: PlayerSlotView) -> np.ndarray:
  raw = np.asarray(slot['jumps_left'], dtype=np.int16)
  airborne_with_ground_jump_available = (np.asarray(slot['on_ground']) == 0) & (raw > 1)
  values = np.where(airborne_with_ground_jump_available, raw - 1, raw)
  return np.maximum(values, 0).astype(np.uint8)


def _canonical_items(items: ItemsView) -> ItemsView:
  # Native item slots are storage slots. Sort into a stable policy-facing order
  # so observations do not depend on item allocator history.
  exists_key = -items['exists'].astype(np.int16)
  type_key = -items['type'].astype(np.int32)
  index_key = np.broadcast_to(
      np.arange(items.shape[1], dtype=np.int16),
      items.shape,
  )
  order = np.lexsort((index_key, type_key, exists_key), axis=1)
  return np.take_along_axis(items, order, axis=1)


class GameBatchBuffer:
  """Reusable Game storage for batched policy calls.

  The policy sees each env once per controlled port. Keeping this storage live lets rollout code fill arrays
  in place instead of allocating a fresh Game nest for every frame.
  """

  def __init__(
      self,
      game_batch: GameBatch[Rank1],
      num_players: int = 2,
  ):
    leaves: list[np.ndarray] = jax.tree.leaves(game_batch)
    (total_players,) = leaves[0].shape
    for leaf in leaves:
      if leaf.shape != leaves[0].shape:
        raise ValueError('game_batch must have uniform shape')

    self.game_batch = game_batch
    self.game = game_batch.game
    self.needs_reset = game_batch.needs_reset
    self._item_arrays = self.game.items

    if num_players not in TEAM_IDS:
      raise ValueError('num_players must be 2, 3, or 4')
    self.num_players = total_players
    self.players_per_env = num_players
    self.num_envs, remainder = divmod(total_players, num_players)
    if remainder:
      raise ValueError('Game batch size must be divisible by num_players')
    self._players = (self.game.p0, self.game.p1, self.game.p2, self.game.p3)
    # The native observation API does not expose Nana's follower state.
    for player in self._players:
      for leaf in jax.tree.leaves(player.nana):
        leaf[:] = 0
    empty = _empty_player(total_players)
    for player in self._players:
      utils.map_nt(np.copyto, player, empty)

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
    slots = _slots_by_source(frame['slots'], self.players_per_env)
    items = _canonical_items(frame['items'])
    for source in range(self.players_per_env):
      target = slice(source * self.num_envs + env_slice.start,
                     source * self.num_envs + env_slice.stop)
      self.needs_reset[target] = needs_reset
      for player, observed_source in zip(
          self._players, perspective_sources(source, self.players_per_env)):
        if observed_source is None:
          if self.players_per_env != 3:
            continue
          observed_source = 3
        self._fill_player(player, target, slots[observed_source])
        if controllers is not None:
          if observed_source + 1 in controllers:
            copy_controller_slice(player.controller, controllers[observed_source + 1], target)
      self._fill_stage_like(frame, target)
      self._fill_items(items, target)

  def _fill_player(self, dst: Player, target: slice, slot: PlayerSlotView):
    np.clip(slot['percent'], 0, np.iinfo(np.uint16).max, out=dst.percent[target], casting='unsafe')
    dst.facing[target] = slot['facing']
    dst.x[target] = slot['pos_x']
    dst.y[target] = slot['pos_y']
    dst.action[target] = slot['action_id']
    dst.invulnerable[target] = slot['invulnerable']
    dst.character[target] = slot['char_id']
    dst.jumps_left[target] = _libmelee_jumps_left(slot)
    dst.shield_strength[target] = slot['shield_hp']
    dst.on_ground[target] = slot['on_ground']
    dst.stocks_left[target] = slot['stocks']
    dst.is_dead[target] = np.logical_or(slot['present'] == 0, slot['stocks'] == 0)

  def _fill_stage_like(self, frame: FrameView, target: slice):
    stage = self.game.stage[target]
    stage[:] = 0
    for sim_stage, melee_stage in _SIM_TO_MELEE_STAGE.items():
      stage[frame['stage_id'] == sim_stage] = melee_stage
    self.game.randall.x[target] = frame['stage']['randall']['x']
    self.game.randall.y[target] = frame['stage']['randall']['y']
    self.game.randall_phase[target] = np.mod(frame['frame_id'], 1200)
    self.game.is_teams[target] = frame['is_teams']
    self.game.fod_platforms.left[target] = frame['stage']['fod_platforms']['left']
    self.game.fod_platforms.right[target] = frame['stage']['fod_platforms']['right']

  def _fill_items(self, items: ItemsView, target: slice):
    for i, arrays in enumerate(self._item_arrays):
      src = items[:, i]
      arrays.exists[target] = src['exists']
      arrays.type[target] = src['type']
      arrays.state[target] = src['state']
      arrays.x[target] = src['pos_x']
      arrays.y[target] = src['pos_y']


T = tp.TypeVar('T')

class TrajectoryBuffer(tp.NamedTuple, tp.Generic[T]):
  """Time-major storage for a structure.

  Slots are numpy views into the contiguous memory region.
  """

  time_major: T
  slots: list[T]  # T+1 views into states

  def __len__(self):
    return len(self.slots)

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
