"""Prediction and optional detached guidance for focal movement relative to three fixed points."""

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from slippi_ai.jax import offline_rl

HORIZONS = (18, 36, 54)
BOUNDARIES = (-30., -12., -3., 3., 12., 30.)
NUM_BINS = len(BOUNDARIES) + 1


PROFILES = ('Generalist', 'Doubles Specialist')


def observed_features(game):
  """One feature row per relation, using only the current observation."""
  def axis(key):
    return jnp.stack([getattr(p, key) for p in game[:4]], axis=-1).astype(jnp.float32)
  def relative(v):
    return jnp.clip((v[..., 1:] - v[..., :1]) * .05, -10., 10.)
  dx, dy = relative(axis('x')), relative(axis('y'))
  ally = jnp.broadcast_to(jnp.array([1., 0., 0.]), dx.shape)
  return jnp.stack((dx, dy, ally), axis=-1)


def fixed_targets(game, valid, delay, skip):
  """Focal displacement and progress toward each fixed action-onset position.

  Rows are time-major. When delay=18 and skip=6 the first observation
  is row 5. Row 23 is the last state before the first controlled action.
  The first targets end at rows 41, 59 and 77.
  """
  n = valid.shape[0]
  obs = jnp.arange(skip - 1, n, skip)
  start = obs + delay
  horizon = jnp.array(HORIZONS)
  end = start[:, None] + horizon
  last = game.stage.shape[0] - 1
  safe = jnp.minimum(end, last)

  def xy(p):
    return jnp.stack((p.x, p.y), axis=-1).astype(jnp.float32)

  focal = xy(game.p0)
  others = (game.p1, game.p2, game.p3)
  other = jnp.stack([xy(p) for p in others], axis=-2)

  # Freeze the reference point at action onset. Another fighter moving
  # closer to a stationary focal player must not create an approach label.
  anchor = other[start]
  origin = focal[start]
  future = jnp.swapaxes(focal[safe], 1, 2)
  before = jnp.linalg.norm(origin[:, :, None] - anchor, axis=-1)
  after = jnp.linalg.norm(future[:, :, None] - anchor[..., None, :], axis=-1)
  delta = before[..., None] - after  # positive means approach

  # Require a complete supervised interval without a stock transition.
  # Dead or absent players at observation/start are not reference points.
  gap_count = jnp.pad(jnp.cumsum(~valid, axis=0), ((1, 0), (0, 0)))
  offset = obs - (skip - 1)
  missing = gap_count[jnp.minimum(offset[:, None] + horizon, n)] - gap_count[offset, None]
  p = game.p0
  def live(q):
    return ((q.stocks_left[obs] > 0) & (q.stocks_left[obs] == q.stocks_left[start])
            & ~q.is_dead[obs] & ~q.is_dead[start])
  active = (live(p)[:, None] & (end <= last)[..., None] & (missing == 0)
            & (p.stocks_left[safe] == p.stocks_left[start, None]) & ~p.is_dead[safe])
  present = jnp.stack([live(q) for q in others], -1)
  mask = jnp.swapaxes(active, 1, 2)[:, :, None] & present[..., None]
  return obs, future - origin[:, :, None], delta, mask


def examples(game, valid, delay, skip):
  obs, _, delta, mask = fixed_targets(game, valid, delay, skip)
  target = (delta[..., None] > jnp.array(BOUNDARIES)).sum(axis=-1)
  return observed_features(game)[obs], target, mask


class Head(nnx.Module):
  """One shared classifier conditioned on each observed relative position."""

  def __init__(self, width, rngs, profiled=False):
    self.hidden = nnx.Linear(width, 128, rngs=rngs)
    self.relation = nnx.Linear(3, 128, rngs=rngs)
    self.out = nnx.Linear(128, NUM_BINS * len(HORIZONS), rngs=rngs)
    if profiled:
      self.specialist_bias = nnx.Param(jnp.zeros(128))

  def __call__(self, hidden, features, profile=None):
    # Opponent slots were pooled before the trunk. Match this output to the
    # correct opponent via observation-time geometry, not a fixed port index.
    x = self.hidden(hidden)[..., None, :] + self.relation(features.astype(hidden.dtype))
    if hasattr(self, 'specialist_bias'):
      if profile is None or isinstance(profile, tuple):
        raise ValueError('Choose a movement profile for each player')
      x = x + profile[..., None, None].astype(x.dtype) * self.specialist_bias[...].astype(x.dtype)
    logits = self.out(nnx.silu(x)).astype(jnp.float32)
    return logits.reshape(*logits.shape[:-1], len(HORIZONS), NUM_BINS)


class Feedback(nnx.Module):
  """Give the decoder a detached forecast, matched to observed geometry."""

  def __init__(self, width, rngs):
    self.forecast = nnx.Linear(NUM_BINS * len(HORIZONS), 128, use_bias=False, rngs=rngs)
    self.geometry = nnx.Linear(3, 128, rngs=rngs)
    self.out = nnx.Linear(256, width, use_bias=False,
                          kernel_init=nnx.initializers.zeros_init(), rngs=rngs)

  def __call__(self, hidden, game, features, logits):
    # Uniform predictions contribute zero. Only observed stocks/deaths
    # can suppress an input, even at the end of a training window.
    prob = jax.nn.softmax(jax.lax.stop_gradient(logits), axis=-1)
    centered = (prob - 1. / NUM_BINS).reshape(*prob.shape[:-2], -1)
    message = self.forecast(centered.astype(hidden.dtype))
    message *= 1 + jnp.tanh(self.geometry(features.astype(hidden.dtype)))
    live = jnp.stack([(p.stocks_left > 0) & ~p.is_dead for p in game[:4]], axis=-1)
    message = jnp.where((live[..., :1] & live[..., 1:])[..., None], message, 0.)
    # Distinct ally slot, symmetric aggregation after binding each
    # opponent's forecast to its own location.
    pooled = jnp.concatenate((message[..., 0, :], message[..., 1, :] + message[..., 2, :]), -1)
    return hidden + self.out(pooled).astype(hidden.dtype)


def objective(head, hidden, frames, valid, delay, skip, axis, logits=None, auxiliary_weight=None):
  features, target, mask = examples(frames.state_action.state, valid, delay, skip)
  if logits is None:
    logits = head(hidden, features)
  nll = optax.softmax_cross_entropy_with_integer_labels(logits, target)
  weight = mask.astype(jnp.float32)
  if not isinstance(frames.movement_weight, tuple):
    weight = weight * frames.movement_weight[0][None, :, None, None]
  expert = weight > 1.
  if auxiliary_weight is not None:
    weight = weight * auxiliary_weight[..., None, None]
  total = offline_rl.sum_batch(weight, axis)
  total = jnp.where(total > 0., total, 1.)
  size = offline_rl.sum_batch(jnp.ones_like(valid), axis)
  # Each target contributes once. Specialist weights redistribute only the
  # auxiliary budget. The caller averages across the batch just like actions.
  loss = (weight * nll).sum(axis=(0, 2, 3)) * size / (valid.shape[0] * total)
  counted = offline_rl.sum_batch(mask, axis)
  stats = dict(
      loss=offline_rl.sum_batch(jnp.where(mask, nll, 0.), axis) / jnp.maximum(counted, 1),
      accuracy=offline_rl.sum_batch(mask & (jnp.argmax(logits, -1) == target), axis)
      / jnp.maximum(counted, 1),
      upweighted_mass=offline_rl.sum_batch(jnp.where(expert, weight, 0.), axis)
      / total,
      targets=counted)
  if not isinstance(frames.movement_profile, tuple):
    stats['specialist_fraction'] = jnp.mean(frames.movement_profile.astype(jnp.float32))
  # The validation reducer expects one time series per window.
  return loss, jax.tree.map(lambda x: jnp.broadcast_to(x, (1, valid.shape[1])), stats)
