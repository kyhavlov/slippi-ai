"""
Converts SSBM types to JAX types.
"""

import abc
import dataclasses
import enum
import math
import typing as tp
from typing import (
    Any, Callable, Generic, Iterator, Mapping, Sequence,
    Tuple, Type, TypeVar, Union
)

import jax
import jax.numpy as jnp
import optax
import numpy as np
from melee.enums import Character
from flax import nnx

from slippi_ai.policy_types import ItemsType
from slippi_ai import utils, types
from slippi_ai.jax import jax_utils
from slippi_ai.types import (
  Action, Buttons, Controller, Game, Player, Stick,
  Randall, FoDPlatforms, Item, Items, Nana,
)
from slippi_ai.controller_lib import LEGAL_BUTTONS
from slippi_ai.data import StateAction
from slippi_ai.action_space import custom_v1 as cv1

if tp.TYPE_CHECKING:
  from tensorflow_probability.substrates import jax as tfp

Array = jax.Array
In = TypeVar('In')
Out = TypeVar('Out')
Inputs = tp.TypeVarTuple('Inputs')

# TODO: distinguish between leaf and composite embeddings
class Embedding(Generic[In, Out], abc.ABC):
  """Embeds game type (In) into jax-ready type Out."""

  @property
  @abc.abstractmethod
  def dtype(self) -> type:
    """The numpy dtype of the input/output."""

  @property
  @abc.abstractmethod
  def size(self) -> int:
    """The size of the embedded output."""

  def from_state(self, state: In) -> Out:
    """Encodes a parsed state."""
    return self.dtype(state)

  @abc.abstractmethod
  def __call__(self, x: Out) -> Array:
    """Embed the input state as a flat tensor."""

  def map(self, f: tp.Callable[[tp.Self, *Inputs], Out], *args: Out) -> Out:
    return f(self, *args)

  def flatten(self, struct: Out) -> Iterator[Any]:
    yield struct

  def unflatten(self, seq: Iterator[Any]) -> Out:
    return next(seq)

  def decode(self, out: Out) -> In:
    """Inverse of `from_state`."""
    return out

  def dummy(self, shape: Sequence[int] = ()) -> Out:
    """A dummy value."""
    return np.zeros(shape, self.dtype)

  def dummy_embedding(self, shape: Sequence[int] = ()) -> Out:
    return np.zeros(list(shape) + [self.size], np.float32)

  def distribution_size(self) -> int:
    """The size of the distribution parameters."""
    return self.size

  def sample(self, rng: jax.Array, distribution: Array, **kwargs) -> Out:
    """Sample from the distribution."""
    raise NotImplementedError

  def distance(self, distribution: Array, target: Out) -> Out:
    """Negative log-prob of the target sample."""
    raise NotImplementedError

  def distribution(self, distribution: Array) -> "tfp.distributions.Distribution":
    raise NotImplementedError(
        f'{type(self).__name__} does not support distribution')

  def kl_divergence(self, logits_p: Array, logits_q: Array) -> Array:
    logits_p = logits_p.astype(jnp.float32)
    logits_q = logits_q.astype(jnp.float32)
    return self.distribution(logits_p).kl_divergence(self.distribution(logits_q))

  def entropy(self, logits: Array) -> Array:
    logits = logits.astype(jnp.float32)
    return self.distribution(logits).entropy()

class BoolEmbedding(Embedding[np.bool, np.bool]):

  def __init__(self, name='bool', on=1., off=0.):
    self.name = name
    self.on = on
    self.off = off

  @property
  def dtype(self):
    return np.bool

  @property
  def size(self):
    return 1

  def __call__(self, t):
    return jnp.expand_dims(jnp.where(t, self.on, self.off), -1)

  def distance(self, distribution: Array, target: Array):
    logits = jnp.squeeze(distribution, axis=-1).astype(jnp.float32)
    return optax.sigmoid_binary_cross_entropy(
        logits, target)

  def sample(self, rng: jax.Array, distribution: Array, temperature=None, **_):
    logits = jnp.squeeze(distribution, axis=-1).astype(jnp.float32)
    if temperature is not None:
      logits = logits / temperature
    probs = jax.nn.sigmoid(logits)
    return jax.random.bernoulli(rng, probs)

  def distribution(self, distribution: Array) -> "tfp.distributions.Bernoulli":
    from tensorflow_probability.substrates import jax as tfp

    logits = jnp.squeeze(distribution, axis=-1).astype(jnp.float32)
    return tfp.distributions.Bernoulli(logits=logits)

embed_bool = BoolEmbedding()

class FloatEmbedding(Embedding[tp.Any, Out]):

  def __init__(
      self, name, scale=None, bias=None, lower=-10., upper=10.,
      dtype: type = np.float32,
  ):
    self.name = name
    self.scale = scale
    self.bias = bias
    self.lower = lower
    self.upper = upper
    self._dtype = dtype

  @property
  def dtype(self):
    return self._dtype

  @property
  def size(self):
    return 1

  def encode(self, t):
    t = t.astype(jnp.float32)
    if self.bias is not None:
      t = t + self.bias
    if self.scale is not None:
      t = t * self.scale
    if self.lower:
      t = jnp.maximum(t, self.lower)
    if self.upper:
      t = jnp.minimum(t, self.upper)
    return t

  def __call__(self, t, **_):
    return jnp.expand_dims(self.encode(t), -1)

  def extract(self, t):
    if self.scale:
      t = t / self.scale
    if self.bias:
      t = t - self.bias
    return jnp.squeeze(t, axis=-1)


embed_float = FloatEmbedding("float")

class OneHotPolicy(enum.Enum):
  CLAMP = 0  # Clamp to 0 or size-1
  ERROR = 1  # Raise an error for invalid inputs
  EXTRA = 2  # Add an extra dimension for invalid inputs
  EMPTY = 3  # Treat invalid inputs as empty (all off)

T = tp.TypeVar("T")

class OneHotEmbedding(Embedding[int, T]):
  """Embeds integers in the range [0, size) as one-hot vectors."""

  def __init__(
      self, name: str, size: int,
      dtype: type[T] = np.int32,
      one_hot_policy: OneHotPolicy = OneHotPolicy.ERROR,
  ):
    self.name = name
    self.one_hot_policy = one_hot_policy
    self._size = size
    if one_hot_policy is OneHotPolicy.EXTRA:
      self._size += 1
    self.input_size = size
    self._dtype = dtype

  @property
  def size(self) -> int:
    return self._size

  @property
  def dtype(self) -> type[T]:
    return self._dtype

  def from_state(self, state: np.ndarray):
    if self.one_hot_policy is OneHotPolicy.CLAMP:
      state = np.clip(state, 0, self.input_size - 1)
    elif self.one_hot_policy is OneHotPolicy.ERROR:
      if np.any(state < 0):
        raise ValueError(f"Got negative input in {self.name}")
      if np.any(state >= self.input_size):
        x = np.max(state)
        raise ValueError(f"Got invalid input {x} >= {self.input_size} in {self.name}")
    elif self.one_hot_policy is OneHotPolicy.EXTRA:
      invalid = (state < 0) | (state >= self.input_size)
      if np.any(invalid):
        state = state.copy()
        state[invalid] = self.input_size

    # For EMPTY, jax.nn.one_hot already does the right thing of setting everything
    # to 0 for invalid inputs, so we don't need to do anything here.

    return state.astype(self.dtype)

  def __call__(self, t: Array, residual=False, **_):
    one_hot = jax.nn.one_hot(t, self.size)

    if residual:
      logits = math.log(self.size * 10) * one_hot
      return logits
    else:
      return one_hot

  def extract(self, embedded):
    # TODO: pick a random sample?
    return jnp.argmax(embedded, axis=-1).astype(self.dtype)

  def distance(self, distribution: Array, target: Array):
    return optax.softmax_cross_entropy_with_integer_labels(
        distribution.astype(jnp.float32), target)

  def sample(self, rng: jax.Array, distribution: Array, temperature=None, **_):
    logits = distribution.astype(jnp.float32)
    if temperature is not None:
      logits = logits / temperature
    return jax.random.categorical(rng, logits, axis=-1).astype(self.dtype)

  def distribution(self, distribution: Array) -> "tfp.distributions.Categorical":
    from tensorflow_probability.substrates import jax as tfp

    return tfp.distributions.Categorical(logits=distribution.astype(jnp.float32), dtype=self.dtype)

NT = TypeVar("NT")

class StructEmbedding(Embedding[NT, NT]):
  """Embeds structures: dictionaries or NamedTuples or dataclasses.

  Sub-embeddings are a subset of the keys/fields in the input type.
  The order of sub-embeddings determines the order of traversal, which
  is important for autoregressive sampling.
  """
  def __init__(
      self,
      name: str,
      embedding: Sequence[Tuple[str, Embedding]],
      builder: Callable[[Mapping[str, Any]], NT],
      getter: Callable[[NT, str], Any],
  ):
    self.name = name
    self.embedding = embedding
    self.builder = builder
    self.getter = getter

    self._size = 0
    for _, op in embedding:
      self._size += op.size

  @property
  def size(self) -> int:
    return self._size

  @property
  def dtype(self):
    raise NotImplementedError('StructEmbedding has no single dtype')

  def map_shallow(self, f, *args: NT) -> NT:
    result = {
        k: f(e, *(self.getter(x, k) for x in args))
        for k, e in self.embedding}
    return self.builder(result)

  def map(self, f, *args: NT) -> NT:
    result = {
        k: e.map(f, *(self.getter(x, k) for x in args))
        for k, e in self.embedding}
    return self.builder(result)

  def flatten(self, struct: NT):
    for k, e in self.embedding:
      yield from e.flatten(self.getter(struct, k))

  def unflatten(self, seq: Iterator[Any]) -> NT:
    return self.builder({k: e.unflatten(seq) for k, e in self.embedding})

  def from_state(self, state: NT) -> NT:
    return self.map_shallow(lambda e, x: e.from_state(x), state)

  def __call__(self, struct: NT, **kwargs) -> Array:
    embed = []

    for field, op in self.embedding:
      if op.size == 0:
        continue

      t = op(self.getter(struct, field), **kwargs)
      embed.append(t)

    assert embed, "Embedding must not be empty"
    return jnp.concatenate(embed, axis=-1)

  def dummy(self, shape: Sequence[int] = ()):
    return self.map(lambda e: e.dummy(shape))

  def dummy_embedding(self, shape: Sequence[int] = ()):
    return self.map(lambda e: e.dummy_embedding(shape))

  def decode(self, out: NT) -> NT:
    return self.map(lambda e, x: e.decode(x), out)

T = TypeVar("T")

# use this because lambdas can't be properly pickled :(
class SplatKwargs(Generic[T]):
  """Wraps a function that takes kwargs."""

  def __init__(self, f: Callable[..., T], fixed_kwargs: Mapping[str, Any] = {}):
    self._func = f
    self._fixed_kwargs = fixed_kwargs

  def __call__(self, kwargs: Mapping[str, Any]) -> T:
    return self._func(**kwargs, **self._fixed_kwargs)

def struct_embedding_from_nt(name: str, nt: NT) -> StructEmbedding[NT]:
  return StructEmbedding(
      name=name,
      embedding=list(zip(nt._fields, nt)),
      builder=SplatKwargs(type(nt)),
      getter=getattr,
  )

# annoyingly, type inference doesn't work here
def ordered_struct_embedding(
    name: str,
    embedding: Sequence[Tuple[str, Embedding]],
    nt_type: Type[NT],
    embedding_type=StructEmbedding,
) -> StructEmbedding[NT]:
  """Supports missing fields, which will appear as ()."""
  existing_fields = set(k for k, _ in embedding)
  missing_fields = set(nt_type._fields) - existing_fields
  missing_kwargs = {k: () for k in missing_fields}

  return embedding_type(
      name=name,
      embedding=embedding,
      builder=SplatKwargs(nt_type, missing_kwargs),
      getter=getattr,
  )

# NOTE: embedding dtypes need to match parse_libmelee.py so that dummy()
# returns the same types as dolphin; this is necessary for arg packing to work.
# TODO: Both should match the types in types.py and this should be automated.

# Note: some Kirby ability-copy actions states go beyond this.
embed_action = OneHotEmbedding(
    'Action', size=0x18F, dtype=np.uint16,
    one_hot_policy=OneHotPolicy.CLAMP)

# one larger than SANDBAG
# embed_char = EnumEmbedding(enums.Character, size=0x21, dtype=np.uint8)
embed_char = OneHotEmbedding(
    'Character', size=0x21, dtype=np.uint8,
    one_hot_policy=OneHotPolicy.EMPTY)

# puff and kirby have 6 jumps
legacy_embed_jumps_left = OneHotEmbedding(
    "jumps_left", 6, dtype=np.uint8, one_hot_policy=OneHotPolicy.EMPTY)
# we initially forgot to add 1 to the max jumps left, fixed Sep 2025
embed_jumps_left = OneHotEmbedding("jumps_left", 7, dtype=np.uint8)

def _base_player_embedding(
    xy_scale: float = 0.05,
    shield_scale: float = 0.01,
    speed_scale: float = 0.5,
    with_speeds: bool = False,
    legacy_jumps_left: bool = False,
) -> list[tuple[str, Embedding]]:
  embed_xy = FloatEmbedding("xy", scale=xy_scale)

  embedding = [
      ("percent", FloatEmbedding("percent", scale=0.01, dtype=np.uint16)),
      ("facing", BoolEmbedding("facing", off=-1.)),
      ('x', embed_xy),
      ('y', embed_xy),
      ("action", embed_action),
      ("character", embed_char),
      ("invulnerable", embed_bool),
      ("jumps_left", legacy_embed_jumps_left if legacy_jumps_left else embed_jumps_left),
      # ("charging_smash", embedFloat),
      ("shield_strength", FloatEmbedding("shield_size", scale=shield_scale)),
      ("on_ground", embed_bool),
      ("is_dead", embed_bool),
      ("stocks_left", FloatEmbedding("stocks_left", scale=0.25, dtype=np.uint8)),
  ]

  if with_speeds:
    embed_speed = FloatEmbedding("speed", scale=speed_scale)
    embedding.extend((name, embed_speed) for name in types.FIGHTER_SPEED_FIELDS)

  return embedding

class TimingEmbedding(StructEmbedding):
  """A bounded scalar and linear interpolation between neighboring frame knots."""
  ANIMATION = (*range(-1, 13), 15, 18, 24, 30, 40, 60, 90, 120)
  HITLAG = (*range(13), 15, 18, 24, 30, 60)
  HITSTUN = (*range(13), 15, *range(18, 25), 30, 40, 60, 90, 120)

  def __init__(self):
    fields = types.reify_tuple_type(types.FighterTiming)
    super().__init__('timing', [(k, FloatEmbedding(k, dtype=dtype))
                                for k, dtype in zip(fields._fields, fields)],
                     SplatKwargs(types.FighterTiming), getattr)

  @property
  def size(self):
    # Two counters replace their zero knot with an explicit active bit.
    return 3 + len(self.ANIMATION) + len(self.HITLAG) + len(self.HITSTUN)

  @staticmethod
  def _encode(frames, knots, countdown=False):
    # Native MSL archives expose floor(cur_anim_frame), including negative values.
    t = jnp.floor(frames.astype(jnp.float32))[..., None]
    k = jnp.asarray(knots, jnp.float32)
    width = jnp.diff(k)
    steps = jnp.clip((t - k[:-1]) / width, 0., 1.)
    basis = jnp.concatenate([1. - steps[..., :1], steps[..., :-1] - steps[..., 1:],
                             steps[..., -1:]], axis=-1)
    if countdown:
      basis = jnp.concatenate([(t > 0).astype(jnp.float32), basis[..., 1:]], axis=-1)
    return jnp.concatenate([jnp.clip(t / 50., -4., 4.), basis], axis=-1)

  def __call__(self, timing, **kwargs):
    features = jnp.concatenate([
        self._encode(timing.animation, self.ANIMATION),
        self._encode(timing.hitlag, self.HITLAG, True),
        self._encode(timing.hitstun, self.HITSTUN, True),
    ], axis=-1)
    return jnp.where(timing.available[..., None], features, 0.)


class StoredFighterEmbedding(StructEmbedding):
  def __init__(self):
    fields = types.reify_tuple_type(types.StoredFighterState)
    super().__init__(
        'stored', [(name, FloatEmbedding(name, dtype=dtype))
                   for name, dtype in zip(fields._fields, fields)],
        SplatKwargs(types.StoredFighterState), getattr)

  @property
  def size(self):
    return 25

  def __call__(self, stored, *, character):
    available = stored.available
    kirby = character == Character.KIRBY.value
    copy = stored.character_byte
    effective = jnp.where(kirby, copy, character)
    watch = character == Character.GAMEANDWATCH.value
    max_charge = jnp.select([
        watch, effective == Character.DK.value, effective == Character.SHEIK.value,
        (effective == Character.SAMUS.value) | (effective == Character.MEWTWO.value),
    ], [3, 10, 6, 7], default=0)
    charge = jnp.minimum(stored.charge / jnp.maximum(max_charge, 1), 1.) * (max_charge > 0)
    value = jax.lax.bitcast_convert_type(stored.character_value_bits, jnp.float32)
    value = jnp.where(jnp.isfinite(value), value, 0.)
    damage = jax.lax.bitcast_convert_type(stored.character_value_bits, jnp.int32)
    scalars = jnp.stack([
        charge, jnp.minimum(stored.wall_jumps / 3., 1.),
        jnp.where(effective == Character.BOWSER.value, jnp.clip(value / 360., 0., 1.), 0.),
        jnp.where(character == Character.PEACH.value, jnp.clip(value / 150., 0., 1.), 0.),
        jnp.where(watch, jnp.clip(damage / 100., 0., 3.), 0.),
    ], axis=-1)

    def bits(x, count):
      return (x[..., None] >> jnp.arange(count, dtype=jnp.uint8)) & 1

    payload = jnp.concatenate([
        scalars, bits(stored.spent, 6),
        bits(copy, 5) * kirby[..., None],
        bits(copy, 4) * watch[..., None],
        bits(copy >> 4, 4) * watch[..., None],
    ], axis=-1)
    return jnp.concatenate([
        available[..., None], jnp.where(available[..., None], payload, 0.)
    ], axis=-1)


class FighterStatusEmbedding(StructEmbedding):
  def __init__(self, with_items):
    self.with_items = with_items
    # The last flag byte and ground ID are archival only. Physical port is
    # used to pair a fighter with an item, never as a policy input.
    super().__init__('status', [
        ('flags', FloatEmbedding('flags', dtype=np.uint32)),
        ('hurtbox', FloatEmbedding('hurtbox', dtype=np.uint8)),
        ('port', FloatEmbedding('port', dtype=np.uint8)),
    ], SplatKwargs(types.FighterStatus, {'flags5': (), 'ground_id': ()}), getattr)

  @property
  def size(self):
    return 7 + (5 if self.with_items else 0)

  def __call__(self, status, *, visible, held_item=None):
    # 0x2218 allow_interrupt is a script flag, not general actionability.
    masks = jnp.array([0x80, 0x08 << 8, 0x80 << 16, 0x20 << 24], jnp.uint32)
    flags = (status.flags[..., None] & masks) != 0
    collision = jax.nn.one_hot(status.hurtbox, 3)
    result = jnp.concatenate([flags, collision], axis=-1)
    result = jnp.where(visible[..., None], result, 0.)
    if self.with_items:
      if held_item is None:
        held_item = jnp.zeros_like(status.port)
      result = jnp.concatenate([result, jax.nn.one_hot(held_item, 5)], axis=-1)
    return jnp.where(status.port[..., None] != 0, result, 0.)


class ItemView(tp.NamedTuple):
  item: Item
  relation: Array
  held: Array


def _item_order(keys):
  """Stable argsort over the 15 item slots, including absent slots tied at UINT32_MAX."""
  # Rank each slot by counting predecessors, then invert the permutation.
  # The fixed, short axis lets XLA fuse comparisons across the whole batch.
  slots = jnp.arange(keys.shape[-1], dtype=jnp.int32)
  smaller = keys[..., None, :] < keys[..., :, None]
  earlier = (keys[..., None, :] == keys[..., :, None]) & (slots[None, :] < slots[:, None])
  ranks = jnp.sum(smaller | earlier, axis=-1)
  return jnp.sum(jnp.where(ranks[..., None, :] == slots[:, None], slots, 0), axis=-1)


def project_items(game):
  """Canonicalize a single observation independently of slot and port order."""
  items = jax.tree.map(lambda *xs: jnp.stack(xs, axis=-1), *game.items)
  # Active spawn IDs are unique. A new item follows all surviving older items.
  order = _item_order(jnp.where(items.exists, items.motion.spawn_id, np.uint32(0xffffffff)))
  items = jax.tree.map(lambda x: jnp.take_along_axis(x, order, axis=-1), items)
  kind, state = items.type, items.state
  owner = items.motion.owner
  # Melee item pickup callbacks. A throw can retain ownership, and a
  # recaught turnip can retain its old velocity and pickup position.
  held_type = jnp.select([
      (kind == 99) & ((state == 0) | (state == 4)),
      (kind == 6) & ((state == 7) | (state == 8)),
      (kind == 7) & (state == 4),
      (kind == 12) & (state == 2),
  ], [1, 2, 3, 4], default=0)
  held = items.exists & (held_type != 0)
  x, y = items.x, items.y
  relation = jnp.zeros_like(owner)
  carried = {}
  for key, role in (('p0', 1), ('p1', 2), ('p2', 3), ('p3', 3)):
    player = getattr(game, key)
    matches = items.exists & (owner != 0) & (owner == player.status.port[..., None])
    relation = jnp.where(matches, role, relation)
    carrying = held & matches
    carried[key] = jnp.max(jnp.where(carrying, held_type, 0), axis=-1)
    x = jnp.where(carrying, player.x[..., None], x)
    y = jnp.where(carrying, player.y[..., None], y)
  return ItemView(items._replace(x=x, y=y), relation, held), carried


class MotionItemEmbedding(StructEmbedding):
  @property
  def size(self):
    return super().size + 2 + 4 + 1 + 8

  def __call__(self, view):
    item, relation, held = view
    base = super().__call__(item)
    velocity = jnp.stack([item.motion.vx, item.motion.vy], axis=-1)
    velocity = jnp.where(held[..., None], 0., jnp.clip(velocity * 0.5, -10., 10.))
    face = jax.nn.one_hot(item.motion.face, 8) * (item.type == 99)[..., None]
    return jnp.concatenate([base, velocity, jax.nn.one_hot(relation, 4),
                            held[..., None], face], axis=-1)


class RawMotion(StructEmbedding):
  """Motion is projected jointly with the players by MotionGameEmbedding."""
  def __init__(self):
    fields = types.reify_tuple_type(types.ItemMotion)
    super().__init__('motion', [(k, FloatEmbedding(k, dtype=dtype))
                                for k, dtype in zip(fields._fields, fields)],
                     SplatKwargs(types.ItemMotion), getattr)

  @property
  def size(self):
    return 0


class MotionGameEmbedding(StructEmbedding):
  def __call__(self, game, **kwargs):
    view, carried = project_items(game)
    parts = []
    for key, op in self.embedding:
      if key == 'items':
        # One shared MLP across all slots. Omit bias/one-hot values on padding.
        item_op = op.embedding[0][1]
        values = item_op(view)
        values = jnp.where(view.item.exists[..., None], values, 0.)
        parts.append(values.reshape((*values.shape[:-2], op.size)))
      elif key in carried:
        parts.append(op(getattr(game, key), held_item=carried[key]))
      else:
        parts.append(op(getattr(game, key), **kwargs))
    return jnp.concatenate(parts, axis=-1)


class FighterEmbedding(StructEmbedding):
  def from_state(self, fighter):
    if not isinstance(fighter.stored, types.StoredFighterState) and any(
        field == 'stored' for field, _ in self.embedding):
      fields = types.reify_tuple_type(types.StoredFighterState)
      fighter = fighter._replace(stored=types.StoredFighterState(*(
          jnp.zeros_like(fighter.character, dtype=dtype) for dtype in fields)))
    return super().from_state(fighter)

  def __call__(self, fighter, *, held_item=None, **kwargs):
    return jnp.concatenate([
        op(fighter.stored, character=fighter.character) if field == 'stored'
        else op(fighter.status, visible=fighter.timing.available, held_item=held_item)
        if field == 'status'
        else op(getattr(fighter, field), **kwargs)
        for field, op in self.embedding if op.size
    ], axis=-1)


def _make_nana_embedding(
    base_embedding: list[tuple[str, Embedding]],
) -> StructEmbedding[Nana]:
  nana_embedding = [
      (name, embed)
      for name, embed in base_embedding
      if name not in ('is_dead', 'stocks_left')
  ]
  nana_embedding.append(('exists', embed_bool))
  embedding_type = FighterEmbedding if any(name in ('stored', 'status') for name, _ in nana_embedding) else StructEmbedding
  return ordered_struct_embedding("nana", nana_embedding, types.Nana, embedding_type)

@dataclasses.dataclass
class PlayerConfig:
  xy_scale: float = 0.05
  shield_scale: float = 0.01
  speed_scale: float = 0.5
  with_speeds: bool = False
  # don't use opponent's controller
  # our own will be embedded separately
  with_controller: bool = False
  with_nana: bool = False
  legacy_jumps_left: bool = True
  with_ledge_limit: bool = False
  with_stored_fighter_state: bool = False
  with_timing: bool = False
  with_status: bool = False

  def make_embedding(self, *, with_items=False) -> StructEmbedding[Player]:
    if self.with_status and not self.with_timing:
      raise ValueError('Fighter status needs timing for startup masking')
    base_embedding = _base_player_embedding(
        xy_scale=self.xy_scale,
        shield_scale=self.shield_scale,
        speed_scale=self.speed_scale,
        with_speeds=self.with_speeds,
        legacy_jumps_left=self.legacy_jumps_left,
    )
    if self.with_stored_fighter_state:
      base_embedding.append(('stored', StoredFighterEmbedding()))
    if self.with_timing:
      base_embedding.append(('timing', TimingEmbedding()))
    if self.with_status:
      base_embedding.append(('status', FighterStatusEmbedding(with_items)))
    embedding = list(base_embedding)

    if self.with_nana:
      embedding.append(('nana', _make_nana_embedding(base_embedding)))

    if self.with_controller:
      # TODO: make this configurable
      embed_controller_default = get_controller_embedding()  # continuous sticks
      embedding.append(('controller', embed_controller_default))

    if self.with_ledge_limit:
      embedding.extend([('ledge_remaining', FloatEmbedding('ledge_remaining', lower=0., upper=1.)),
                        ('ledge_exceeded', embed_bool)])
    embedding_type = FighterEmbedding if self.with_stored_fighter_state or self.with_status else StructEmbedding
    return ordered_struct_embedding("player", embedding, Player, embedding_type)

default_player_config = PlayerConfig()

# future proof in case we want to play on wacky stages
# embed_stage = EnumEmbedding(enums.Stage, size=64, dtype=np.uint8)
embed_stage = OneHotEmbedding(
    'Stage', size=64, dtype=np.uint8,
    one_hot_policy=OneHotPolicy.EMPTY)
embed_randall_phase = FloatEmbedding("randall_phase", scale=1/1200.)

# https://docs.google.com/spreadsheets/d/1JX2w-r2fuvWuNgGb6D3Cs4wHQKLFegZe2jhbBuIhCG8/edit?gid=20#gid=20
MAX_ITEM_TYPE = 0xEC
embed_item_type = OneHotEmbedding(
    'ItemType', size=MAX_ITEM_TYPE + 1, dtype=np.int32,
    one_hot_policy=OneHotPolicy.EMPTY)

MAX_ITEM_STATE = 11  # empirically determined from a ~1K sample
embed_item_state = OneHotEmbedding(
    'ItemState', size=MAX_ITEM_STATE + 1, dtype=np.uint8,
    one_hot_policy=OneHotPolicy.EMPTY)

def make_item_embedding(xy_scale: float, *, with_motion=False) -> StructEmbedding[Item]:
  embed_xy = FloatEmbedding("xy", scale=xy_scale)
  fields = [('exists', embed_bool), ('type', embed_item_type), ('state', embed_item_state),
            ('x', embed_xy), ('y', embed_xy)]
  if with_motion:
    fields.append(('motion', RawMotion()))
  return ordered_struct_embedding('Item', fields, Item,
                                  MotionItemEmbedding if with_motion else StructEmbedding)


def _items_type(value: ItemsType | enum.Enum | str) -> ItemsType:
  if isinstance(value, ItemsType):
    return value
  if isinstance(value, enum.Enum):
    value = value.value
  return ItemsType(value)

@dataclasses.dataclass
class ItemsConfig:
  type: ItemsType = ItemsType.SKIP
  mlp_sizes: tuple[int, ...] = (128, 32)
  with_motion: bool = False

class MLPWrapper(nnx.Module, Embedding[In, Out]):

  def __init__(
      self,
      rngs: nnx.Rngs,
      output_sizes: Sequence[int],
      embed: Embedding[In, Out],
  ):
    self.name = f'MLP_{embed.name}'
    self._embed = embed
    self._mlp = jax_utils.MLP(
        rngs=rngs,
        input_size=embed.size,
        features=list(output_sizes),
        activation=nnx.relu,
        activate_final=True,
    )
    self._size = output_sizes[-1]

  @property
  def dtype(self):
    return self._embed.dtype

  @property
  def size(self):
    return self._size

  def from_state(self, state: In) -> Out:
    return self._embed.from_state(state)

  def __call__(self, inputs: Out) -> Array:
    return self._mlp(self._embed(inputs).astype(jax_utils.module_dtype(self._mlp)))

  def map(self, f, *args: Out) -> Out:
    return self._embed.map(f, *args)

  def flatten(self, struct: Out) -> Iterator[Any]:
    yield from self._embed.flatten(struct)

  def unflatten(self, seq: Iterator[Any]) -> Out:
    return self._embed.unflatten(seq)

  def decode(self, out: Out) -> In:
    return self._embed.decode(out)

  def dummy(self, shape: Sequence[int] = ()) -> Out:
    return self._embed.dummy(shape)

  def dummy_embedding(self, shape: Sequence[int] = ()) -> Out:
    return self._embed.dummy_embedding(shape)

# Embeddings for controllers
embed_buttons = ordered_struct_embedding(
    'buttons',
    [(b.value, BoolEmbedding(name=b.value)) for b in LEGAL_BUTTONS],
    Buttons,
)

class DiscreteEmbedding(OneHotEmbedding):
  """Buckets float inputs in [0, 1]."""

  def __init__(self, n=16):
    super().__init__('DiscreteEmbedding', n+1, dtype=np.uint8)
    self.n = n

  def from_state(self, state: Union[np.float32, np.ndarray]):
    assert state.dtype == np.float32
    return (state * self.n + 0.5).astype(self.dtype)

  def decode(self, out: Union[np.uint8, np.ndarray]) -> Union[np.float32, np.ndarray]:
    assert out.dtype == self.dtype
    return (out / self.n).astype(np.float32)

NATIVE_AXIS_SPACING = 160
NATIVE_SHOULDER_SPACING = 140

def get_controller_embedding(
    axis_spacing: int = 0,
    shoulder_spacing: int = 4,
) -> StructEmbedding[Controller]:
  """Controller embedding. Used for autoregressive sampling, so order matters."""
  if axis_spacing:
    if NATIVE_AXIS_SPACING % axis_spacing != 0:
      raise ValueError(
        f'Axis spacing must divide {NATIVE_AXIS_SPACING}, got {axis_spacing}.')
    embed_axis = DiscreteEmbedding(axis_spacing)
  else:
    embed_axis = embed_float

  embed_stick = struct_embedding_from_nt(
      "stick", Stick(x=embed_axis, y=embed_axis))

  if NATIVE_SHOULDER_SPACING % shoulder_spacing != 0:
    raise ValueError(
      f'Shoulder spacing must divide {NATIVE_SHOULDER_SPACING}, got {shoulder_spacing}.')
  embed_shoulder = DiscreteEmbedding(shoulder_spacing)

  return ordered_struct_embedding(
      "controller", [
          ("buttons", embed_buttons),
          ("main_stick", embed_stick),
          ("c_stick", embed_stick),
          ("shoulder", embed_shoulder),
      ], Controller)

@dataclasses.dataclass
class DefaultControllerConfig:
  axis_spacing: int = 16
  shoulder_spacing: int = 4

  def make_embedding(self):
    return get_controller_embedding(
        axis_spacing=self.axis_spacing,
        shoulder_spacing=self.shoulder_spacing,
    )

Mid = tp.TypeVar("Mid")

class CompoundEmbedding(Embedding[In, Out]):

  def __init__(
      self,
      encode: Callable[[In], Mid],
      decode: Callable[[Mid], In],
      embed_mid: Embedding[Mid, Out],
  ):
    self._encode = encode
    self._decode = decode
    self._embed_mid = embed_mid

  @property
  def dtype(self) -> type:
    return self._embed_mid.dtype

  @property
  def size(self) -> int:
    return self._embed_mid.size

  def from_state(self, state: In) -> Out:
    mid = self._encode(state)
    return self._embed_mid.from_state(mid)

  def __call__(self, x: Out) -> Array:
    return self._embed_mid(x)

  def map(self, f, *args: Out) -> Out:
    return self._embed_mid.map(f, *args)

  def flatten(self, struct: Out) -> Iterator[Any]:
    yield from self._embed_mid.flatten(struct)

  def unflatten(self, seq: Iterator[Any]) -> Out:
    return self._embed_mid.unflatten(seq)

  def decode(self, out: Out) -> In:
    """Inverse of `from_state`."""
    mid = self._embed_mid.decode(out)
    return self._decode(mid)

  def dummy(self, shape: Sequence[int] = ()) -> Out:
    return self._embed_mid.dummy(shape)

  def dummy_embedding(self, shape: Sequence[int] = ()) -> Out:
    return self._embed_mid.dummy_embedding(shape)

  def distribution_size(self) -> int:
    return self._embed_mid.distribution_size()

  def sample(self, rng: jax.Array, distribution: Array, **kwargs) -> Out:
    return self._embed_mid.sample(rng, distribution, **kwargs)

  def distance(self, distribution: Array, target: Out) -> Out:
    return self._embed_mid.distance(distribution, target)

  def distribution(self, distribution: Array) -> "tfp.distributions.Distribution":
    return self._embed_mid.distribution(distribution)

  def kl_divergence(self, logits_p: Array, logits_q: Array) -> Array:
    logits_p = logits_p.astype(jnp.float32)
    logits_q = logits_q.astype(jnp.float32)
    return self._embed_mid.kl_divergence(logits_p, logits_q)

  def entropy(self, logits: Array) -> Array:
    logits = logits.astype(jnp.float32)
    return self._embed_mid.entropy(logits)

def make_custom_v1_embedding(
    config: cv1.Config,
) -> Embedding[Controller, cv1.ControllerV1]:
  bucketer = config.create_bucketer()
  buttons_size, main_stick_size = bucketer.axis_sizes

  embed_custom_v1 = ordered_struct_embedding(
      name="custom_v1",
      embedding=[
          ('buttons', OneHotEmbedding('buttons', buttons_size, dtype=np.uint16)),
          ('main_stick', OneHotEmbedding('main_stick', main_stick_size, dtype=np.uint16)),
      ],
      nt_type=cv1.ControllerV1,
  )

  return CompoundEmbedding(
      encode=bucketer.bucket,
      decode=bucketer.decode,
      embed_mid=embed_custom_v1,
  )

class ControllerType(enum.Enum):
  DEFAULT = 'default'
  CUSTOM_V1 = 'custom_v1'

@dataclasses.dataclass
class ControllerConfig:
  type: str = ControllerType.DEFAULT.value  # make this an enum?
  default: DefaultControllerConfig = utils.field(DefaultControllerConfig)
  custom_v1: cv1.Config = utils.field(cv1.Config.default)

  def make_embedding(self):
    match ControllerType(self.type):
      case ControllerType.DEFAULT:
        return self.default.make_embedding()
      case ControllerType.CUSTOM_V1:
        return make_custom_v1_embedding(self.custom_v1)

@dataclasses.dataclass
class EmbedConfig(tp.Generic[Action]):
  num_players: int = 4
  player: PlayerConfig = utils.field(PlayerConfig)
  controller: ControllerConfig = utils.field(ControllerConfig)
  with_randall_phase: bool = True
  with_randall_xy: bool = False
  with_fod: bool = False
  with_match_time: bool = False
  items: ItemsConfig = utils.field(ItemsConfig)

  def make_item_embedding(self):
    return make_item_embedding(xy_scale=self.player.xy_scale, with_motion=self.items.with_motion)

  def make_items_embedding(self, rngs: nnx.Rngs | None = None):
    items_type = _items_type(self.items.type)
    if items_type is ItemsType.SKIP:
      return ordered_struct_embedding("items", [], Items)

    embed_item: Embedding[Item, Any] = self.make_item_embedding()
    if items_type is ItemsType.MLP:
      if rngs is None:
        raise ValueError('ItemsType.MLP requires rngs')
      embed_item = MLPWrapper(
          rngs=rngs,
          output_sizes=self.items.mlp_sizes,
          embed=embed_item,
      )
    elif items_type is not ItemsType.FLAT:
      raise ValueError(f'Unsupported items config type: {self.items.type}')

    # TODO: Can bulk-embed these more efficiently
    return ordered_struct_embedding("items", [
        (field, embed_item) for field in Items._fields
    ], Items)

  def make_game_embedding(self, rngs: nnx.Rngs | None = None):
    if self.num_players not in (2, 4):
      raise ValueError(f'num_players must be 2 or 4, got {self.num_players}')

    if self.items.with_motion and (not self.player.with_status or self.num_players != 4
                                   or _items_type(self.items.type) is ItemsType.SKIP):
      raise ValueError('Item motion requires fighter status and four perspective slots')
    embed_player = self.player.make_embedding(with_items=self.items.with_motion)

    embedding_fields: list[tuple[str, Embedding]] = [
        ('p0', embed_player),
        ('p1', embed_player),
    ]
    if self.num_players == 4:
      embedding_fields.extend([
          ('p2', embed_player),
          ('p3', embed_player),
      ])

    embedding_fields.append(('stage', embed_stage))
    if self.with_randall_phase:
      embedding_fields.append(('randall_phase', embed_randall_phase))
    embedding_fields.append(('is_teams', embed_bool))

    if self.with_randall_xy:
      embed_xy = FloatEmbedding("randall_xy", scale=self.player.xy_scale)
      embedding_fields.append((
          'randall',
          struct_embedding_from_nt("randall", Randall(x=embed_xy, y=embed_xy)),
      ))

    if _items_type(self.items.type) is not ItemsType.SKIP:
      embedding_fields.append(('items', self.make_items_embedding(rngs=rngs)))

    if self.with_fod:
      embed_height = FloatEmbedding("fod_height", scale=self.player.xy_scale)
      embedding_fields.append((
          'fod_platforms',
          struct_embedding_from_nt(
              "fod", FoDPlatforms(left=embed_height, right=embed_height)),
      ))

    if self.with_match_time:
      embedding_fields.append(('match_time', FloatEmbedding('match_time', lower=-1., upper=1.)))
    return ordered_struct_embedding("game", embedding_fields, Game,
                                    MotionGameEmbedding if self.items.with_motion else StructEmbedding)

  def make_controller_embedding(self) -> Embedding[Controller, Action]:
    return self.controller.make_embedding()

  def make_state_action_embedding(self, num_names: int):
    return get_state_action_embedding(
        embed_game=self.make_game_embedding(),
        embed_action=self.make_controller_embedding(),
        num_names=num_names,
    )

NAME_DTYPE = np.int32

class ListEmbedding(Embedding[list[In], list[Out]]):
  """Embeds lists of items, e.g. for frame-skipped actions."""

  def __init__(self, item_embedding: Embedding[In, Out], num_items: int):
    self.item_embedding = item_embedding
    self.num_items = num_items

  @property
  def dtype(self):
    return self.item_embedding.dtype

  @property
  def size(self):
    return self.item_embedding.size * self.num_items

  def from_state(self, state: list[In]) -> list[Out]:
    """Encodes a parsed state."""
    return [self.item_embedding.from_state(s) for s in state]

  def __call__(self, items: list[Out], **kwargs) -> Array:
    if len(items) != self.num_items:
      raise ValueError(f"Expected {self.num_items} items, got {len(items)}")
    embedded_items = [self.item_embedding(item, **kwargs) for item in items]
    return jnp.concatenate(embedded_items, axis=-1)

  def map(self, f, *args: list[Out]) -> list[Out]:
    if len(args) == 0:
      return [self.item_embedding.map(f) for _ in range(self.num_items)]

    for arg in args:
      if len(arg) != self.num_items:
        raise ValueError(f"Expected {self.num_items} items, got {len(arg)}")
    zipped_args = list(zip(*args))
    return [self.item_embedding.map(f, *zipped) for zipped in zipped_args]

  def flatten(self, struct: list[Out]) -> Iterator[Any]:
    for item in struct:
      yield from self.item_embedding.flatten(item)

  def unflatten(self, seq: Iterator[Any]) -> list[Out]:
    return [self.item_embedding.unflatten(seq) for _ in range(self.num_items)]

  def decode(self, out: list[Out]) -> list[In]:
    """Inverse of `from_state`."""
    return [self.item_embedding.decode(o) for o in out]

  def dummy(self, shape: Sequence[int] = ()) -> list[Out]:
    """A dummy value."""
    return [self.item_embedding.dummy(shape) for _ in range(self.num_items)]

  def dummy_embedding(self, shape: Sequence[int] = ()) -> list[Out]:
    return [self.item_embedding.dummy_embedding(shape) for _ in range(self.num_items)]

def get_state_action_embedding(
  embed_game: Embedding[Game, Any],
  embed_action: Embedding[Controller, Action],
  num_names: int,
  frame_skip: int = 1,
  teammate_name_conditioning: bool = False,
) -> Embedding[StateAction[tp.Any, Controller], StateAction[tp.Any, Action]]:
  if frame_skip > 1:
    embed_action = ListEmbedding(embed_action, frame_skip)
  fields = [
      ('state', embed_game),
      ('action', embed_action),
      ('name', OneHotEmbedding('name', num_names, dtype=NAME_DTYPE,
                               one_hot_policy=OneHotPolicy.EMPTY)),
  ]
  if teammate_name_conditioning:
    fields.append(('teammate_name', OneHotEmbedding(
        'teammate_name', num_names, dtype=NAME_DTYPE, one_hot_policy=OneHotPolicy.EMPTY)))
  return ordered_struct_embedding("state_action", fields, StateAction)
