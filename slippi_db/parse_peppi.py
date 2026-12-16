import numpy as np
import pyarrow.compute as pc

import melee
from melee import Button
import peppi_py

from slippi_ai import types, utils
from slippi_ai.match_rules import LEDGE_CATCH, LEDGE_LIMIT
from slippi_db import parsing_utils

BUTTON_MASKS = {
    Button.BUTTON_A: 0x0100,
    Button.BUTTON_B: 0x0200,
    Button.BUTTON_X: 0x0400,
    Button.BUTTON_Y: 0x0800,
    Button.BUTTON_START: 0x1000,
    Button.BUTTON_Z: 0x0010,
    Button.BUTTON_R: 0x0020,
    Button.BUTTON_L: 0x0040,
    Button.BUTTON_D_LEFT: 0x0001,
    Button.BUTTON_D_RIGHT: 0x0002,
    Button.BUTTON_D_DOWN: 0x0004,
    Button.BUTTON_D_UP: 0x0008,
}


def _arrow_to_numpy(array, *, dtype=None, nan=0.0):
  """Convert a pyarrow array into numpy while handling NaNs."""

  np_array = array.to_numpy(zero_copy_only=False)
  if np.issubdtype(np_array.dtype, np.floating):
    np_array = np.nan_to_num(np_array, nan=nan)

  if dtype is not None:
    np_array = np_array.astype(dtype, copy=False)

  return np_array


def _to_bool(array) -> np.ndarray:
  return array.to_numpy(zero_copy_only=False).astype(bool, copy=False)


def _to_float(array) -> np.ndarray:
  return np.nan_to_num(
      array.to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
      nan=0.0)


def _to_uint(array, dtype) -> np.ndarray:
  arr = np.nan_to_num(array.to_numpy(zero_copy_only=False), nan=0.0)
  return arr.astype(dtype, copy=False)


def _libmelee_trigger(array) -> np.ndarray:
  return np.nan_to_num(
      array.to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
      nan=0.0)


def _libmelee_stick(position) -> types.Stick:
  x = _to_float(position.x)
  y = _to_float(position.y)
  return types.Stick(
      x=(x / 2.0) + 0.5,
      y=(y / 2.0) + 0.5,
  )


def _controller_from_pre(pre) -> types.Controller:
  button_bits = np.nan_to_num(
      pre.buttons_physical.to_numpy(zero_copy_only=False),
      nan=0.0,
  ).astype(np.uint32, copy=False)
  buttons = types.Buttons(**{
      name: np.asarray(np.bitwise_and(button_bits, BUTTON_MASKS[button]), dtype=bool)
      for name, button in types.LIBMELEE_BUTTONS.items()
  })

  return types.Controller(
      main_stick=_libmelee_stick(pre.joystick),
      c_stick=_libmelee_stick(pre.cstick),
      shoulder=_libmelee_trigger(pre.triggers),
      buttons=buttons,
  )


_NANA_TYPE = utils.reify_tuple_type(types.Nana)
_ITEM_TYPE = utils.reify_tuple_type(types.Item)


def _empty_nana(length: int) -> types.Nana:
  return utils.map_nt(lambda t: np.zeros(length, dtype=t), _NANA_TYPE)


def has_stored_fighter_state() -> bool:
  return hasattr(peppi_py.frame.Post, 'stored_charge')


def _stored_from_post(post, present) -> types.StoredFighterState:
  charge = getattr(post, 'stored_charge', None)
  if charge is None:
    return types.empty_stored(len(present))
  columns = (charge, post.spent_flags, post.wall_jumps_used,
             post.character_byte, post.character_value)
  available = present & charge.is_valid().to_numpy(zero_copy_only=False)
  values = [
      np.where(available, pc.fill_null(array, 0).to_numpy(), 0).astype(dtype, copy=False)
      for array, dtype in zip(columns, (np.uint8,) * 4 + (np.uint32,))
  ]
  return types.StoredFighterState(available, *values)


def timing_from_post(post, present, *, required=False):
  """Use the damage-state flag before interpreting the shared action-state word."""
  flags = getattr(post, 'state_flags', None)
  fields = (getattr(post, 'state_age', None), getattr(post, 'hitlag', None),
            getattr(post, 'misc_as', None), flags[3] if flags else None)
  if any(v is None for v in fields):
    if required:
      raise ValueError('Missing Slippi timing columns')
    return types._zeros_for_type(types.FighterTiming, len(present))
  age, lag, misc, flag = fields
  active = (pc.fill_null(flag, 0).to_numpy() & 2) != 0
  available = present & np.logical_and.reduce([
      v.is_valid().to_numpy(zero_copy_only=False) for v in (age, lag, flag)])
  available &= ~active | misc.is_valid().to_numpy(zero_copy_only=False)
  available &= np.isfinite(age.to_numpy(zero_copy_only=False))
  available &= np.isfinite(lag.to_numpy(zero_copy_only=False))
  available &= ~active | np.isfinite(misc.to_numpy(zero_copy_only=False))
  if required and np.any(present & ~available):
    raise ValueError('Missing timing for a present fighter')
  animation = np.where(available, _to_float(age), 0.)
  hitlag = np.where(available, _to_float(lag), 0.)
  hitstun = np.where(available & active, _to_float(misc), 0.)
  def frames(raw):
    return np.clip(raw, 0, 65535).astype(np.uint16)
  return types.FighterTiming(animation, frames(hitlag), frames(hitstun), available)


def _fighter_speeds(post, length):
  velocity = post.velocities
  if velocity is None:
    return {name: np.zeros(length, dtype=np.float32) for name in types.FIGHTER_SPEED_FIELDS}
  return dict(zip(types.FIGHTER_SPEED_FIELDS, map(_to_float, (
      velocity.self_x_air, velocity.self_x_ground, velocity.self_y,
      velocity.knockback_x, velocity.knockback_y,
  ))))


def _ledge_features(actions):
  catching = actions == LEDGE_CATCH
  entries = catching & ~np.r_[False, catching[:-1]]
  counts = np.cumsum(entries, dtype=np.int32)
  remaining = np.maximum(LEDGE_LIMIT - counts, 0).astype(np.float32) / LEDGE_LIMIT
  return remaining, counts > LEDGE_LIMIT


def status_from_post(post, present, port, *, required=False):
  flags = getattr(post, 'state_flags', None)
  ground = getattr(post, 'ground', None)
  hurtbox = getattr(post, 'hurtbox_state', None)
  if flags is None or len(flags) != 5 or ground is None or hurtbox is None:
    if required:
      raise ValueError('Missing Slippi fighter status columns')
    return types._zeros_for_type(types.FighterStatus, len(present))
  available = present.copy()
  for column in (*flags, ground, hurtbox):
    if column.null_count:
      available &= column.is_valid().to_numpy(zero_copy_only=False)
  if required and np.any(present & ~available):
    raise ValueError('Missing status for a present fighter')
  def values(column, dtype):
    return np.where(available, pc.fill_null(column, 0).to_numpy(), 0).astype(dtype)
  packed = values(flags[0], np.uint32)
  for i in range(1, 4):
    packed |= values(flags[i], np.uint32) << (8 * i)
  return types.FighterStatus(packed, values(flags[4], np.uint8), values(ground, np.uint16),
                             values(hurtbox, np.uint8), available.astype(np.uint8) * (port + 1))


def _player_from_port(port: peppi_py.frame.PortData, source: int) -> types.Player:
  leader = port.leader
  pre = leader.pre
  post = leader.post

  position_x_raw = post.position.x.to_numpy(zero_copy_only=False)
  position_y_raw = post.position.y.to_numpy(zero_copy_only=False)
  direction_raw = post.direction.to_numpy(zero_copy_only=False)
  percent_raw = post.percent.to_numpy(zero_copy_only=False)
  state_raw = post.state.to_numpy(zero_copy_only=False)
  shield_raw = post.shield.to_numpy(zero_copy_only=False)
  jumps_raw = post.jumps.to_numpy(zero_copy_only=False)
  character_raw = post.character.to_numpy(zero_copy_only=False)
  stocks_raw = post.stocks.to_numpy(zero_copy_only=False)
  airborne_raw = post.airborne.to_numpy(zero_copy_only=False)

  position_x = np.nan_to_num(position_x_raw, nan=0.0).astype(np.float32, copy=False)
  position_y = np.nan_to_num(position_y_raw, nan=0.0).astype(np.float32, copy=False)
  direction = np.nan_to_num(direction_raw, nan=0.0)
  percent = np.nan_to_num(percent_raw, nan=0.0)
  state = np.nan_to_num(state_raw, nan=0.0)
  shield = np.nan_to_num(shield_raw, nan=0.0).astype(np.float32, copy=False)
  jumps = np.nan_to_num(jumps_raw, nan=0.0)
  character = np.nan_to_num(character_raw, nan=0.0)
  stocks = np.nan_to_num(stocks_raw, nan=0.0)
  airborne = np.nan_to_num(airborne_raw, nan=0.0)

  game_length = len(position_x)

  nana = _empty_nana(game_length)
  follower = port.follower
  if follower is not None:
    follower_post = follower.post
    follower_position = follower_post.position
    nana_x = follower_position.x.to_numpy(zero_copy_only=False)
    exists = ~np.isnan(nana_x)

    def _safe_nan_to_num(array, dtype=None):
      arr = array.to_numpy(zero_copy_only=False)
      arr = np.nan_to_num(arr, nan=0.0)
      if dtype is not None:
        arr = arr.astype(dtype, copy=False)
      return arr

    nana = types.Nana(
        exists=exists,
        percent=_safe_nan_to_num(follower_post.percent, dtype=np.uint16),
        facing=_safe_nan_to_num(follower_post.direction, dtype=np.float32) > 0,
        x=_safe_nan_to_num(follower_position.x, dtype=np.float32),
        y=_safe_nan_to_num(follower_position.y, dtype=np.float32),
        action=_safe_nan_to_num(follower_post.state, dtype=np.uint16),
        invulnerable=(
            follower_post.hurtbox_state.to_numpy(zero_copy_only=False)
            if follower_post.hurtbox_state is not None
            else np.zeros(game_length, dtype=np.uint8)) != 0,
        character=_safe_nan_to_num(follower_post.character, dtype=np.uint8),
        jumps_left=_safe_nan_to_num(follower_post.jumps, dtype=np.uint8),
        shield_strength=_safe_nan_to_num(follower_post.shield, dtype=np.float32),
        on_ground=np.logical_not(_safe_nan_to_num(follower_post.airborne).astype(bool)),
        stored=_stored_from_post(follower_post, exists),
        timing=timing_from_post(follower_post, exists),
        status=status_from_post(follower_post, exists, source),
        **_fighter_speeds(follower_post, game_length),
    )
    nana = utils.map_nt(lambda arr: np.where(exists, arr, np.zeros((), dtype=arr.dtype)), nana)

  ledge_remaining, ledge_exceeded = _ledge_features(state)
  return types.Player(
      percent=percent.astype(np.uint16, copy=False),
      facing=direction.astype(np.float32, copy=False) > 0,
      x=position_x,
      y=position_y,
      action=state.astype(np.uint16, copy=False),
      invulnerable=((post.hurtbox_state.to_numpy(zero_copy_only=False)
                     if post.hurtbox_state is not None else np.zeros_like(position_x_raw)) != 0),
      character=character.astype(np.uint8, copy=False),
      jumps_left=jumps.astype(np.uint8, copy=False),
      shield_strength=shield,
      on_ground=np.logical_not(airborne.astype(bool, copy=False)),
      is_dead=np.isnan(position_x_raw),
      stocks_left=stocks.astype(np.uint8, copy=False),
      controller=_controller_from_pre(pre),
      nana=nana,
      stored=_stored_from_post(post, ~np.isnan(position_x_raw)),
      timing=timing_from_post(post, ~np.isnan(position_x_raw)),
      status=status_from_post(post, ~np.isnan(position_x_raw), source),
      ledge_remaining=ledge_remaining,
      ledge_exceeded=ledge_exceeded,
      **_fighter_speeds(post, game_length),
  )

# Create a copy of the given player but with all fields zeroed out
def zero_out_namedtuple(nt: types.NamedTuple) -> types.NamedTuple:
  def zero_out_field(field):
    if isinstance(field, np.ndarray):
      return np.zeros_like(field)  # Maintain shape and type
    elif isinstance(field, (np.uint16, np.bool_, np.float32, np.uint8)):
      return type(field)(0)  # Return zero of the same type
    elif isinstance(field, tuple) and hasattr(field, "_fields"):  # Check for NamedTuple
      return zero_out_namedtuple(field)  # Recursively zero out subfields
    else:
      return field  # Return as is for non-handled types

  zeroed_fields = {key: zero_out_field(getattr(nt, key)) for key in nt._fields}
  return type(nt)(**zeroed_fields)


RANDALL_INTERVAL = 1200
RANDALL_HLR = np.array([
    melee.stages.randall_position(frame)
    for frame in range(RANDALL_INTERVAL)
])


def _parse_randall(stage: melee.Stage, frame_ids: np.ndarray) -> types.Randall:
  if stage is melee.Stage.YOSHIS_STORY:
    randall_idx = (frame_ids + RANDALL_INTERVAL) % RANDALL_INTERVAL
    randall_hlr = RANDALL_HLR[randall_idx]
    randall_x = (randall_hlr[:, 1] + randall_hlr[:, 2]) / 2
    randall_y = randall_hlr[:, 0]
  else:
    randall_x = np.zeros(len(frame_ids), dtype=np.float32)
    randall_y = np.zeros(len(frame_ids), dtype=np.float32)

  return types.Randall(
      x=randall_x.astype(np.float32),
      y=randall_y.astype(np.float32),
  )


def _empty_items(game_length: int) -> types.Items:
  transposed = utils.map_nt(
      lambda t: np.zeros([game_length, types.MAX_ITEMS], dtype=t),
      _ITEM_TYPE,
  )
  items = utils.map_nt(np.transpose, transposed)
  return types.Items(**{
      f'item_{i}': utils.map_nt(lambda arr: arr[i], items)
      for i in range(types.MAX_ITEMS)
  })


def _parse_items(game_length: int, peppi_items: peppi_py.frame.Item | None, *,
                 required=False) -> types.Items:
  if peppi_items is None:
    return _empty_items(game_length)

  offsets = peppi_items.id.offsets.to_numpy()
  lengths = np.diff(offsets)
  offset = int(offsets[0])
  count = int(offsets[-1]) - offset
  if not count:
    return _empty_items(game_length)

  transposed = utils.map_nt(
      lambda t: np.zeros([game_length, types.MAX_ITEMS], dtype=t),
      _ITEM_TYPE,
  )

  # Peppi derives all item lists from the same list-of-struct offsets.
  ids = peppi_items.id.values.slice(offset, count).to_pylist()
  slots = np.empty(count, dtype=np.intp)
  assigner = parsing_utils.ItemAssigner()
  previous_frame = -1
  for frame in np.flatnonzero(lengths):
    if frame > previous_frame + 1:
      # Empty spans release slots once; preserve the allocator's reuse order.
      assigner.assign(())
    start = int(offsets[frame]) - offset
    end = start + int(lengths[frame])
    slots[start:end] = assigner.assign(ids[start:end])
    previous_frame = frame

  rows = np.repeat(np.arange(game_length), lengths)
  motion = transposed.motion
  def values(column):
    values = column.values.slice(offset, count)
    if required and values.null_count:
      raise ValueError('Missing item motion data')
    return pc.fill_null(values, 0).to_numpy()
  motion.spawn_id[rows, slots] = values(peppi_items.id)
  motion.vx[rows, slots] = values(peppi_items.velocity.x)
  motion.vy[rows, slots] = values(peppi_items.velocity.y)
  if peppi_items.owner is not None:
    owner = values(peppi_items.owner)
    motion.owner[rows, slots] = np.where((owner >= 0) & (owner < 4), owner + 1, 0)
  elif required:
    raise ValueError('Missing item owner')
  turnip = values(peppi_items.type) == 99
  if peppi_items.misc is not None:
    motion.face[rows, slots] = np.where(turnip, values(peppi_items.misc[1]), 0)
  elif required and turnip.any():
    raise ValueError('Missing turnip face')
  transposed.exists[rows, slots] = True
  for source, target in (
      (peppi_items.type, transposed.type),
      (peppi_items.state, transposed.state),
      (peppi_items.position.x, transposed.x),
      (peppi_items.position.y, transposed.y),
  ):
    target[rows, slots] = source.values.slice(offset, count).to_numpy()

  items = utils.map_nt(np.transpose, transposed)
  return types.Items(**{
      f'item_{i}': utils.map_nt(lambda arr: arr[i], items)
      for i in range(types.MAX_ITEMS)
  })


def _parse_fod(stage, length, moves):
  if stage is not melee.Stage.FOUNTAIN_OF_DREAMS:
    zeros = np.zeros(length, dtype=np.float32)
    return types.FoDPlatforms(left=zeros, right=zeros)

  # Slippi reports changes to the side platforms. They start at their stage
  # collision heights and retain the last reported value between events.
  left, right = np.float32(20), np.float32(28)
  if moves is None or len(moves.platform.values) == 0:
    return types.FoDPlatforms(np.full(length, left), np.full(length, right))

  offsets = moves.platform.offsets.to_numpy()
  frame_rows = np.repeat(np.arange(length, dtype=np.int32), np.diff(offsets))
  platform = moves.platform.values.slice(int(offsets[0]), len(frame_rows)).to_numpy()
  height = moves.height.values.slice(int(moves.height.offsets[0].as_py()), len(frame_rows)).to_numpy()

  def heights_for(side, initial):
    mask = platform == side
    values = np.concatenate(([initial], height[mask]))
    latest = np.zeros(length, dtype=np.int32)
    np.maximum.at(latest, frame_rows[mask], np.arange(1, len(values), dtype=np.int32))
    np.maximum.accumulate(latest, out=latest)
    return values[latest]

  return types.FoDPlatforms(left=heights_for(1, left), right=heights_for(0, right))


def _match_time(frame_ids, timer):
  if timer == 0:
    return np.full(len(frame_ids), -1., dtype=np.float32)
  return np.clip(frame_ids.astype(np.float32) / (60 * timer), 0., 1.)


def from_peppi(game: peppi_py.Game, *, physical_ports: bool = False) -> types.GAME_TYPE:
  frames = game.frames

  port_data = list(frames.ports)
  players_map: dict[str, types.Player] = {}

  if physical_ports:
    for player, port in zip(sorted(game.start.players, key=lambda p: p.port.value), port_data, strict=True):
      players_map[f'p{player.port.value}'] = _player_from_port(port, player.port.value)
    empty = zero_out_namedtuple(next(iter(players_map.values())))
    empty.is_dead.fill(True)
    for idx in range(4):
      players_map.setdefault(f'p{idx}', empty)
  else:
    ports = sorted(p.port.value for p in game.start.players)
    for idx, port in enumerate(port_data):
      players_map[f'p{idx}'] = _player_from_port(port, ports[idx])

  if not physical_ports and len(port_data) == 2:
    p0 = players_map['p0']
    p1 = players_map['p1']
    empty = zero_out_namedtuple(p0)
    empty.is_dead.fill(True)

    players_map = {
        'p0': p0,
        'p1': empty,
        'p2': p1,
        'p3': zero_out_namedtuple(p0),
    }
    players_map['p3'].is_dead.fill(True)
  elif not physical_ports and len(port_data) != 4:
    raise ValueError(f'Unexpected port count: {len(port_data)}')

  frame_ids = frames.id.to_numpy(zero_copy_only=False)
  game_length = len(frame_ids)

  stage = melee.enums.to_internal_stage(game.start.stage)
  stage_array = np.full(game_length, stage.value, dtype=np.uint8)
  is_teams = np.full(game_length, game.start.is_teams, dtype=np.bool_)
  clock = frame_ids if physical_ports else np.arange(game_length)
  randall_phase = np.mod(clock, 1200).astype(np.float32)
  randall = _parse_randall(stage, frame_ids)
  peppi_items = getattr(frames, 'items', None)
  items = _parse_items(game_length, peppi_items)

  game_nt = types.Game(
      stage=stage_array,
      randall_phase=randall_phase,
      randall=randall,
      items=items,
      is_teams=is_teams,
      fod_platforms=_parse_fod(stage, game_length, frames.fod_platforms),
      match_time=_match_time(frame_ids, game.start.timer),
      **players_map,
  )
  return types.array_from_nt(game_nt)

def get_slp(path: str) -> types.GAME_TYPE:
  game = peppi_py.read_slippi(path)
  return from_peppi(game)


def read_slippi(path: str, *, finalized: bool = False) -> peppi_py.Game:
  if finalized:
    return peppi_py.read_slippi(path, rollback_mode=peppi_py.RollbackMode.LAST)
  return peppi_py.read_slippi(path)
