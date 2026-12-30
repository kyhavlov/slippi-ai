"""Optional shared, permutation-equivariant player interactions for imitation."""

from flax import nnx
import jax
import jax.numpy as jnp

from slippi_ai.jax import jax_utils

# Every source sees all three other players. Slot 0 is self, 1 is our
# teammate, and 2/3 are the two opponents in arbitrary order.
NEIGHBORS = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))


def relations(game):
  players = (game.p0, game.p1, game.p2, game.p3)
  def stack(key):
    return jnp.stack([getattr(p, key) for p in players], axis=-1)

  n = jnp.asarray(NEIGHBORS)
  def delta(z):
    return z[..., n] - z[..., :, None]

  grounded = stack('on_ground')
  vx = jnp.where(grounded, stack('speed_ground_x_self'), stack('speed_air_x_self'))
  vx = vx + stack('speed_x_attack')
  vy = stack('speed_y_self') + stack('speed_y_attack')
  facing = jnp.where(stack('facing'), 1., -1.)
  dx, dy = delta(stack('x')) * .05, delta(stack('y')) * .05
  alive = stack('stocks_left') > 0
  valid = alive[..., :, None] & alive[..., n]
  same_team = jnp.arange(4)[:, None] // 2 == n // 2
  features = jnp.stack([
      dx, dy, jnp.abs(dx), jnp.abs(dy), delta(vx) * .5, delta(vy) * .5,
      facing[..., :, None] * dx, -facing[..., n] * dx,
      jnp.broadcast_to(same_team, valid.shape),
  ], axis=-1)
  return jnp.clip(features, -10., 10.), valid


class InteractionLayer(nnx.Module):
  """Exchange messages with an ordinary sum and independent learned gates."""

  def __init__(self, width, rngs):
    self.message = jax_utils.MLP(
        rngs, 2 * width + 9, [width, width], activation=nnx.silu, activate_final=True)
    self.gate = nnx.Linear(width, 1, rngs=rngs)
    self.combine = nnx.Linear(2 * width, width, rngs=rngs)

  def __call__(self, players, geometry, valid):
    return self.aggregate(players, self.messages(players, geometry, valid), valid)

  def messages(self, players, geometry, valid):
    other = players[..., jnp.asarray(NEIGHBORS), :]
    own = jnp.broadcast_to(players[..., None, :], other.shape)
    inputs = jnp.concatenate((own, other, geometry.astype(own.dtype)), axis=-1)
    return jnp.where(valid[..., None], self.message(inputs), 0.)

  def aggregate(self, players, msg, valid):
    gated = msg * jax.nn.sigmoid(self.gate(msg))
    pooled = jnp.concatenate((msg.sum(axis=-2), gated.sum(axis=-2)), axis=-1)
    update = nnx.silu(self.combine(pooled))
    return players + jnp.where(valid.any(axis=-1, keepdims=True), update, 0.)


def contextualize(project, layers, players, game):
  """Learned player features before the raw residual and opponent pooling."""
  players = nnx.silu(project(players))
  geometry, valid = relations(game)
  for layer in layers:
    players = layer(players, geometry, valid)
  return players, valid


class Encoder(nnx.Module):
  """Add a per-player residual before the existing opponent set pooling."""

  def __init__(self, embedding, width, rngs):
    fields = embedding.embedding[:4]
    if ([name for name, _ in fields] != ['p0', 'p1', 'p2', 'p3']
        or len({op.size for _, op in fields}) != 1):
      raise ValueError('Interaction encoder requires four leading, equal player embeddings')
    self.player_size = fields[0][1].size
    self.project = nnx.Linear(self.player_size, width, rngs=rngs)
    self.layers = nnx.List([InteractionLayer(width, rngs) for _ in range(2)])
    # Exact baseline at initialization. No change to recurrent width or controller.
    self.output = nnx.Linear(
        width, self.player_size, use_bias=False, kernel_init=nnx.initializers.zeros_init(),
        rngs=rngs)

  def __call__(self, embedded, game):
    size = 4 * self.player_size
    original = embedded[..., :size]
    players, valid = contextualize(
        self.project, self.layers, original.reshape(*original.shape[:-1], 4, self.player_size), game)
    return self._residual(embedded, players, valid)

  def temporal(self, embedded, game, memory, state, reset, history):
    original = embedded[..., :4 * self.player_size]
    players = nnx.silu(self.project(original.reshape(*original.shape[:-1], 4, self.player_size)))
    geometry, valid = relations(game)
    first, second = self.layers
    messages, state = memory(first.messages(players, geometry, valid), game, state, reset, history)
    players = second(first.aggregate(players, messages, valid), geometry, valid)
    return self._residual(embedded, players, valid), state

  def _residual(self, embedded, players, valid):
    size = 4 * self.player_size
    original = embedded[..., :size]
    residual = jnp.where(valid.any(axis=-1, keepdims=True), self.output(players), 0.)
    return jnp.concatenate((original + residual.reshape(original.shape), embedded[..., size:]), -1)
