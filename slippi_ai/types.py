import functools
from types import GenericAlias
from typing import Generic, Mapping, NamedTuple, TypeVar, Union
import typing as tp
import numpy as np

import pyarrow as pa
from melee.enums import Button

T = TypeVar('T')
S = TypeVar('S', bound=tuple[int, ...])
Nest = Union[Mapping[str, 'Nest'], T]
Rank1 = tuple[int]
Rank2 = tuple[int, int]

BoolDType = np.dtype[np.bool_]
FloatDType = np.dtype[np.float32]
Int32DType = np.dtype[np.int32]
BoolArray: tp.TypeAlias = np.ndarray[S, BoolDType]
FloatArray: tp.TypeAlias = np.ndarray[S, FloatDType]
Int32Array: tp.TypeAlias = np.ndarray[S, Int32DType]
UInt8Array: tp.TypeAlias = np.ndarray[S, np.dtype[np.uint8]]
UInt16Array: tp.TypeAlias = np.ndarray[S, np.dtype[np.uint16]]
UInt32Array: tp.TypeAlias = np.ndarray[S, np.dtype[np.uint32]]

# we define NamedTuples for python typechecking and IDE integration

class Buttons(NamedTuple, Generic[S]):
  A: BoolArray[S]
  B: BoolArray[S]
  X: BoolArray[S]
  Y: BoolArray[S]
  Z: BoolArray[S]
  L: BoolArray[S]
  R: BoolArray[S]
  D_UP: BoolArray[S]

LIBMELEE_BUTTONS = {name: Button(name) for name in Buttons._fields}

class Stick(NamedTuple, Generic[S]):
  x: FloatArray[S]
  y: FloatArray[S]

class Controller(NamedTuple, Generic[S]):
  main_stick: Stick[S]
  c_stick: Stick[S]
  shoulder: FloatArray[S]
  buttons: Buttons[S]

FIGHTER_SPEED_FIELDS = (
    'speed_air_x_self', 'speed_ground_x_self', 'speed_y_self',
    'speed_x_attack', 'speed_y_attack',
)


class StoredFighterState(NamedTuple, Generic[S]):
  available: BoolArray[S]
  charge: UInt8Array[S]
  spent: UInt8Array[S]
  wall_jumps: UInt8Array[S]
  character_byte: UInt8Array[S]
  character_value_bits: UInt32Array[S]


class FighterTiming(NamedTuple, Generic[S]):
  # Signed post-frame animation cursor. Slippi can also supply its fraction.
  animation: FloatArray[S]
  hitlag: UInt16Array[S]
  hitstun: UInt16Array[S]
  available: BoolArray[S]


class FighterStatus(NamedTuple, Generic[S]):
  # Post-frame bytes 0x26..0x29 packed little endian, then 0x2A.
  flags: UInt32Array[S]
  flags5: UInt8Array[S]
  ground_id: UInt16Array[S]
  hurtbox: UInt8Array[S]
  # One-based physical port. Zero denotes absent or unavailable data.
  port: UInt8Array[S]


class Nana(NamedTuple, Generic[S]):
  exists: BoolArray[S]
  percent: UInt16Array[S]
  facing: BoolArray[S]
  x: FloatArray[S]
  y: FloatArray[S]
  action: UInt16Array[S]
  invulnerable: BoolArray[S]
  character: UInt8Array[S]
  jumps_left: UInt8Array[S]
  shield_strength: FloatArray[S]
  on_ground: BoolArray[S]
  stored: StoredFighterState[S] = ()
  speed_air_x_self: FloatArray[S] = ()
  speed_ground_x_self: FloatArray[S] = ()
  speed_y_self: FloatArray[S] = ()
  speed_x_attack: FloatArray[S] = ()
  speed_y_attack: FloatArray[S] = ()
  timing: FighterTiming[S] = ()
  status: FighterStatus[S] = ()


class Player(NamedTuple, Generic[S]):
  percent: UInt16Array[S]
  facing: BoolArray[S]
  x: FloatArray[S]
  y: FloatArray[S]
  action: UInt16Array[S]
  invulnerable: BoolArray[S]
  character: UInt8Array[S]
  jumps_left: UInt8Array[S]
  shield_strength: FloatArray[S]
  on_ground: BoolArray[S]
  is_dead: BoolArray[S]
  stocks_left: UInt8Array[S]
  controller: Controller[S]
  nana: Nana[S]
  ledge_remaining: FloatArray[S] = ()
  ledge_exceeded: BoolArray[S] = ()
  stored: StoredFighterState[S] = ()
  speed_air_x_self: FloatArray[S] = ()
  speed_ground_x_self: FloatArray[S] = ()
  speed_y_self: FloatArray[S] = ()
  speed_x_attack: FloatArray[S] = ()
  speed_y_attack: FloatArray[S] = ()
  timing: FighterTiming[S] = ()
  status: FighterStatus[S] = ()


class Randall(NamedTuple, Generic[S]):
  x: FloatArray[S]
  y: FloatArray[S]


class FoDPlatforms(NamedTuple, Generic[S]):
  left: FloatArray[S]
  right: FloatArray[S]


MAX_ITEMS = 15


class ItemMotion(NamedTuple, Generic[S]):
  vx: FloatArray[S]
  vy: FloatArray[S]
  spawn_id: UInt32Array[S]
  owner: UInt8Array[S]  # Same convention as FighterStatus.port, zero if unowned.
  face: UInt8Array[S]  # Only meaningful for a turnip.


class Item(NamedTuple, Generic[S]):
  exists: BoolArray[S]
  type: UInt16Array[S]
  state: UInt8Array[S]
  x: FloatArray[S]
  y: FloatArray[S]
  motion: ItemMotion[S] = ()


Items = NamedTuple('Items', [
    (f'item_{i}', Item) for i in range(MAX_ITEMS)
])


class Game(NamedTuple, Generic[S]):
  p0: Player[S]
  p1: Player[S]
  p2: Player[S]
  p3: Player[S]
  stage: UInt8Array[S]
  randall_phase: FloatArray[S]
  randall: Randall[S]
  items: Items
  is_teams: BoolArray[S]
  fod_platforms: FoDPlatforms = ()
  match_time: FloatArray[S] = ()

# maps pyarrow types back to NamedTuples
PA_TO_NT = {}

Leaf = type[np.generic]
Node = list[tuple[str, type]]


@functools.cache
def get_node_or_leaf(t: type | GenericAlias | tp._GenericAlias) -> Node | Leaf:
  if isinstance(t, GenericAlias):
    assert t.__origin__ is np.ndarray
    generic_dtype = t.__args__[1]
    if (
        not isinstance(generic_dtype, GenericAlias)
        or generic_dtype.__origin__ is not np.dtype
    ):
      raise ValueError(
          f'Expected numpy dtype GenericAlias, got {generic_dtype}')
    dtype = generic_dtype.__args__[0]
    assert issubclass(dtype, np.generic)
    return dtype

  if isinstance(t, tp._GenericAlias):
    t = t.__origin__

  if isinstance(t, type) and issubclass(t, tuple):
    return [(name, t.__annotations__[name]) for name in t._fields]

  return t


def reify_tuple_type(t: type[T] | GenericAlias | tp._GenericAlias) -> T:
  node_or_leaf = get_node_or_leaf(t)
  if isinstance(node_or_leaf, list):
    tuple_type = t.__origin__ if hasattr(t, '__origin__') else t
    return tuple_type(*(
        reify_tuple_type(field_type) for _, field_type in node_or_leaf))
  return node_or_leaf


def _zeros_for_type(t: type, length: int):
  """Return a numpy nest matching the given type filled with zeros/False."""
  node_or_leaf = get_node_or_leaf(t)
  if isinstance(node_or_leaf, list):
    tuple_type = t.__origin__ if hasattr(t, '__origin__') else t
    values = {
        name: _zeros_for_type(field_type, length)
        for name, field_type in node_or_leaf
    }
    return tuple_type(**values)
  else:
    return np.zeros(length, dtype=node_or_leaf)

def empty_stored(length: int) -> StoredFighterState:
  return _zeros_for_type(StoredFighterState, length)


@functools.lru_cache
def nt_to_pa(nt: type | GenericAlias) -> pa.StructType:
  """Convert and register a NamedTuple (or numpy) type."""

  node_or_leaf = get_node_or_leaf(nt)
  if isinstance(node_or_leaf, list):
    struct_type = pa.struct([
        (name, nt_to_pa(field_type))
        for name, field_type in node_or_leaf
    ])
    PA_TO_NT[struct_type] = nt
    return struct_type
  return pa.from_numpy_dtype(node_or_leaf)

BUTTONS_TYPE = nt_to_pa(Buttons)
STICK_TYPE = nt_to_pa(Stick)
CONTROLLER_TYPE = nt_to_pa(Controller)
NANA_TYPE = nt_to_pa(Nana)
PLAYER_TYPE = nt_to_pa(Player)
RANDALL_TYPE = nt_to_pa(Randall)
FOD_PLATFORMS_TYPE = nt_to_pa(FoDPlatforms)
ITEM_TYPE = nt_to_pa(Item)
ITEMS_TYPE = nt_to_pa(Items)
GAME_TYPE = nt_to_pa(Game)

def array_from_nest(val: Nest[np.ndarray]) -> pa.StructArray:
  if isinstance(val, Mapping):
    values = [array_from_nest(v) for v in val.values()]
    return pa.StructArray.from_arrays(values, names=val.keys())
  else:
    return val

def array_from_nt(val: Union[tuple, np.ndarray]) -> pa.StructArray:
  """Serialize present fields; empty tuples mark omitted optional observations."""
  if isinstance(val, tuple):
    fields = [(name, value) for name, value in zip(val._fields, val)
              if not (isinstance(value, tuple) and not value)]
    return pa.StructArray.from_arrays(
        [array_from_nt(value) for _, value in fields],
        names=[name for name, _ in fields])
  else:
    return val

def nt_to_nest(val: Union[tuple, T]) -> Nest[T]:
  """ Converts a NamedTuple to a Nest."""
  if isinstance(val, tuple) and hasattr(val, '_fields'):
    return {k: nt_to_nest(v) for k, v in zip(val._fields, val)}
  return val

def array_to_nest(val: pa.Array) -> Nest[np.ndarray]:
  if isinstance(val.type, pa.StructType):
    result = {}
    for field in val.type:
      result[field.name] = array_to_nest(val.field(field.name))
    return result
  else:
    assert val.type.num_fields == 0
    return val.to_numpy(zero_copy_only=False)

def array_to_nt(nt: type, val: pa.Array) -> Union[tuple, np.ndarray]:
  node_or_leaf = get_node_or_leaf(nt)
  if isinstance(node_or_leaf, list):
    tuple_type = nt.__origin__ if hasattr(nt, '__origin__') else nt
    assert isinstance(val.type, pa.StructType)
    result = {}
    field_names = {field.name for field in val.type}
    for name, field_type in node_or_leaf:
      if name in field_names:
        result[name] = array_to_nt(field_type, val.field(name))
      else:
        result[name] = _zeros_for_type(field_type, len(val))
    return tuple_type(**result)

  assert val.type.num_fields == 0
  return val.to_numpy(zero_copy_only=False).astype(node_or_leaf, copy=False)

def _compile_array_decoder(nt, *, legacy=False):
  fields = get_node_or_leaf(nt)
  if not isinstance(fields, list):
    return lambda val: val.to_numpy(zero_copy_only=False).astype(fields, copy=False)
  tuple_type = getattr(nt, '__origin__', nt)
  decoders = tuple(_compile_array_decoder(field_type, legacy=legacy)
                   for name, field_type in fields if not legacy or name not in _NEW_FIELDS)
  return lambda val: tuple_type(*(decode(val.field(i)) for i, decode in enumerate(decoders)))


_NEW_FIELDS = {'timing', 'status', 'motion'}
_decode_game = _compile_array_decoder(Game)
_decode_legacy_game = _compile_array_decoder(Game, legacy=True)


def _legacy_type(t):
  if not pa.types.is_struct(t):
    return t
  return pa.struct([(f.name, _legacy_type(f.type)) for f in t if f.name not in _NEW_FIELDS])


LEGACY_GAME_TYPE = _legacy_type(GAME_TYPE)


def game_array_to_nt(game: pa.StructArray) -> Game:
  if game.type == GAME_TYPE:
    return _decode_game(game)
  if game.type == LEGACY_GAME_TYPE:
    return _decode_legacy_game(game)
  return array_to_nt(Game, game)

class InvalidGameError(Exception):
  """Base class for invalid game exceptions."""


Action = TypeVar('Action')
NAME_DTYPE = np.int32


class StateAction(NamedTuple, Generic[S, Action]):
  state: Game[S]
  action: Action
  name: np.ndarray[S, np.dtype[NAME_DTYPE]]


class Frames(NamedTuple, Generic[S, Action]):
  state_action: StateAction[S, Action]
  is_resetting: BoolArray[S]
  reward: FloatArray[S]
