"""One eight-way mixture for the entire observed future trajectory, training only."""

import math

from flax import nnx
import jax
import jax.numpy as jnp

from slippi_ai.jax import offline_rl
from slippi_ai.jax.experimental import future, movement

COMPONENTS = 8
LEFT = (0, 0, 0, 1, 1, 2)
RIGHT = (1, 2, 3, 2, 3, 3)
UNIT = 30.
LIMIT = 8.
MIN_SCALE = .05
MAX_SCALE = 4.


def pairs(x):
  return x[..., jnp.asarray(LEFT), :], x[..., jnp.asarray(RIGHT), :]


def labels(game, rows):
  """XY displacement per fighter and change in Euclidean gap per unordered pair."""
  xy = jnp.stack((future.stack(game, 'x'), future.stack(game, 'y')), -1).astype(jnp.float32)
  before = xy[rows.anchor][:, :, None]
  after = jnp.swapaxes(xy[rows.end], 1, 2)

  def gaps(z):
    a, b = pairs(z)
    return jnp.linalg.norm(a - b, axis=-1)

  delta = (after - before).reshape(*after.shape[:3], 8)
  value = jnp.concatenate((delta, gaps(after) - gaps(before)), -1)
  left, right = pairs(rows.valid[..., None])
  mask = jnp.concatenate((jnp.repeat(rows.valid, 2, -1), (left & right)[..., 0]), -1)
  return jnp.where(mask, value / UNIT, 0.), mask


def focal_labels(game, valid, delay, skip):
  """Focal XY and signed progress to the three fixed points used by movement."""
  obs, displacement, progress, present = movement.fixed_targets(game, valid, delay, skip)
  relations = jnp.swapaxes(present, -1, -2)
  value = jnp.concatenate((displacement, jnp.swapaxes(progress, -1, -2)), -1)
  # XY adds evidence to the joint likelihood, never an extra training example.
  xy = jnp.repeat(relations.any(-1, keepdims=True), 2, -1)
  mask = jnp.concatenate((xy, relations), -1)
  return obs, jnp.where(mask, value / UNIT, 0.), mask


def distribution(raw):
  mu, scale = jnp.split(raw.astype(jnp.float32), 2, axis=-1)
  return LIMIT * jnp.tanh(mu / LIMIT), MIN_SCALE + (MAX_SCALE - MIN_SCALE) * jax.nn.sigmoid(scale - 1.2)


def joint_nll(logits, mean, sigma, target, mask):
  """Sum diagonal log densities, mix once, then normalize by scalar count."""
  z = (jnp.clip(target, -LIMIT, LIMIT)[..., None] - mean) / sigma
  density = -0.5 * (z * z + math.log(2 * math.pi)) - jnp.log(sigma)
  evidence = jnp.where(mask[..., None], density, 0.).sum(axis=(-3, -2))
  log_joint = jax.nn.log_softmax(logits, -1) + evidence
  count = mask.sum(axis=(-2, -1))
  loss = -jax.nn.logsumexp(log_joint, axis=-1) / jnp.maximum(count, 1)
  return jnp.where(count > 0, loss, 0.), jax.nn.softmax(log_joint, -1)


class Head(nnx.Module):
  def __init__(self, width, rngs, *, focal_only=False):
    self.focal_only = focal_only
    self.features = future.PlayerHidden(width, rngs)
    self.prior = nnx.Linear(width, COMPONENTS, rngs=rngs)
    size = len(future.HORIZONS) * COMPONENTS * 2
    self.xy = nnx.Linear(256, 2 * size, rngs=rngs)
    self.spacing = nnx.Linear(512, size, rngs=rngs)

  def __call__(self, hidden, query):
    z = self.features(hidden, query)
    if self.focal_only:
      a, b = z[..., :1, :], z[..., 1:, :]
      xy = self.xy(a).reshape(*z.shape[:2], 2, -1)
    else:
      a, b = pairs(z)
      xy = self.xy(z).reshape(*z.shape[:2], 8, -1)
    # Swapping opponents permutes the corresponding predictions. All
    # readouts share the same mixture choice across the whole trajectory.
    gap = self.spacing(jnp.concatenate((a + b, jnp.abs(a - b)), -1))
    raw = jnp.concatenate((xy, gap), -2)
    raw = raw.reshape(*raw.shape[:3], len(future.HORIZONS), COMPONENTS, 2)
    mu, sigma = distribution(jnp.swapaxes(raw, 2, 3))
    return self.prior(hidden).astype(jnp.float32), mu[..., 0], sigma[..., 0]

  def loss(self, network, hidden, frames, valid, delay, skip, axis):
    game = frames.state_action.state
    del network
    if self.focal_only:
      obs, target, mask = focal_labels(game, valid, delay, skip)
      mass = mask[..., 2:].sum(axis=(-2, -1))
    else:
      rows = future.indices(game, valid, delay, skip)
      obs = rows.obs
      target, mask = labels(game, rows)
      mass = rows.valid.any(-1).sum(-1)
    logits, mu, sigma = self(hidden, future.player_queries(game, obs))
    error, posterior = joint_nll(logits, mu, sigma, target, mask)
    active = mask.any(axis=(-2, -1))
    count = jnp.maximum(offline_rl.sum_batch(active, axis), 1)
    usage = (posterior * active[..., None]).sum(axis=(0, 1))
    if axis is not None:
      usage = jax.lax.psum(usage, axis)
    usage = usage / count
    scale = (sigma * posterior[..., None, None, :]).sum(-1)
    low = ((sigma <= MIN_SCALE * 1.1) * posterior[..., None, None, :]).sum(-1)
    return error, mass, dict(
        used_components=jnp.exp(-jax.scipy.special.xlogy(usage, usage).sum()),
        largest_share=usage.max(),
        peak_prior=future.average(jax.nn.softmax(logits, -1).max(-1), active, axis),
        posterior_scale=future.average(scale, mask, axis),
        near_floor=future.average(low, mask, axis),
        clipped=future.average(jnp.abs(target) > LIMIT, mask, axis))
