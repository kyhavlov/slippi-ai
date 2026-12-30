"""Shared timing and supervision for train-only future prediction experiments."""

from typing import NamedTuple

from flax import nnx
import jax
import jax.numpy as jnp

from slippi_ai.jax import offline_rl
from slippi_ai.jax.experimental.movement import HORIZONS


class Rows(NamedTuple):
  obs: jax.Array
  anchor: jax.Array
  end: jax.Array
  valid: jax.Array  # decision, batch, horizon, player


def indices(game, valid, delay, skip):
  """All indices are relative to the same full game window.

  With 18/6, observe at 5, anchor at 23, execute starting at 24 and
  supervise at 41/59/77. Missing future rows only mask the objective.
  """
  n = valid.shape[0]
  obs = jnp.arange(skip - 1, n, skip)
  anchor = obs + delay
  offset = obs - (skip - 1)
  until = offset[:, None] + jnp.asarray(HORIZONS)
  end = jnp.minimum(until, n) + delay + skip - 1
  prefix = jnp.pad(jnp.cumsum(~valid, axis=0), ((1, 0), (0, 0)))
  complete = (until <= n)[..., None] & (prefix[jnp.minimum(until, n)] == prefix[offset, None])

  stocks = stack(game, 'stocks_left')
  dead = stack(game, 'is_dead') | (stocks == 0)
  unavailable = jnp.pad(jnp.cumsum(dead, axis=0), ((1, 0), (0, 0), (0, 0)))
  alive = ((unavailable[end + 1] == unavailable[obs, None])
           & (stocks[end] == stocks[obs, None]))
  # Stop at the focal stock boundary. Other deaths only remove their own labels.
  mask = complete[..., None] & alive & alive[..., :1]
  return Rows(obs, anchor, end, jnp.swapaxes(mask, 1, 2))


def stack(game, key):
  return jnp.stack([getattr(p, key) for p in game[:4]], -1)


def player_queries(game, obs):
  """Describe roles and positions at observation time, without a port index."""
  def field(key):
    return stack(game, key)[obs].astype(jnp.float32)
  x, y = field('x'), field('y')
  ground = field('on_ground')
  vx = jnp.where(ground > 0, field('speed_ground_x_self'), field('speed_air_x_self'))
  vx += field('speed_x_attack')
  vy = field('speed_y_self') + field('speed_y_attack')
  roles = jnp.broadcast_to(jnp.arange(4), x.shape)
  features = jnp.stack((
      roles == 0, roles == 1, x / 60., y / 60., vx / 3., vy / 3.,
      field('facing'), ground, field('percent') / 100.), -1)
  character = jax.nn.one_hot(stack(game, 'character')[obs], 32)
  return jnp.concatenate((jnp.clip(features, -5., 5.), character), -1)


class PlayerHidden(nnx.Module):
  """Shared across all four players, conditioned on the same causal trunk."""

  def __init__(self, width, rngs):
    self.trunk = nnx.Linear(width, 256, rngs=rngs)
    self.player = nnx.Linear(9 + 32, 256, rngs=rngs)

  def __call__(self, hidden, query):
    return nnx.silu(self.trunk(hidden)[..., None, :] + self.player(query.astype(hidden.dtype)))


def average(value, mask, axis):
  total = offline_rl.sum_batch(jnp.where(mask, value, 0.), axis)
  return total / jnp.maximum(offline_rl.sum_batch(mask, axis), 1)


def objective(head, network, hidden, frames, valid, delay, skip, axis, auxiliary_weight=None):
  # Heads specify the number of supervised horizons or relations per decision.
  error, mass, stats = head.loss(network, hidden, frames, valid, delay, skip, axis)
  mass = mass.astype(jnp.float32)
  weight = mass
  if not isinstance(frames.movement_weight, tuple):
    weight = mass * frames.movement_weight[0][None, :]
  expert = weight > mass
  if auxiliary_weight is not None:
    weight = weight * auxiliary_weight
  # No supervised targets is a zero contribution. Preserve small positive
  # masses exactly, without amplifying a bad reduction by a factor of 1e12.
  total = offline_rl.sum_batch(weight, axis)
  total = jnp.where(total > 0., total, 1.)
  batch = offline_rl.sum_batch(jnp.ones_like(weight[0]), axis)
  result = (error * weight).sum(0) * batch / total
  count = offline_rl.sum_batch(mass, axis)
  stats.update(
      loss=offline_rl.sum_batch(error * mass, axis) / jnp.maximum(count, 1.),
      targets=count,
      upweighted_mass=offline_rl.sum_batch(jnp.where(expert, weight, 0.), axis) / total)
  return result, jax.tree.map(lambda x: jnp.broadcast_to(x, (1, valid.shape[1])), stats)
