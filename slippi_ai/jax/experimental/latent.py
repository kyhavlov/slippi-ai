"""Train-only prediction of a slow copy of the contextual player encoder."""

from flax import nnx
import jax
import jax.numpy as jnp

from slippi_ai.jax import embed, offline_rl
from slippi_ai.jax.experimental import future, interactions

DECAY = .99


def context_modules(encoder):
  # Omit the readout that adds a residual to the raw observation.
  return encoder.project, encoder.layers


def unit(x):
  x = x.astype(jnp.float32)
  x = x - x.mean(axis=-1, keepdims=True)
  return x * jax.lax.rsqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True) + 1.e-8)


def spread(x, mask, axis):
  """Trace of the covariance of unit vectors. Zero for a constant code."""
  values = jnp.where(mask[..., None], x, 0.)
  total = values.sum(axis=(0, 1, 2, 3))
  if axis is not None:
    total = jax.lax.psum(total, axis)
  n = jnp.maximum(offline_rl.sum_batch(mask, axis), 1)
  return offline_rl.sum_batch(jnp.square(values), axis) / n - jnp.square(total / n).sum()


class Head(nnx.Module):
  def __init__(self, width, encoder, rngs):
    self.features = future.PlayerHidden(width, rngs)
    self.out = nnx.Linear(256, len(future.HORIZONS) * encoder.project.out_features, rngs=rngs)
    # Plain variables are checkpointed but excluded by the learner's nnx.Param
    # filters for gradients, Adam moments and weight decay.
    self.teacher = nnx.data(nnx.map(
        lambda _, v: nnx.Variable(v[...].copy()), context_modules(encoder)))

  def update(self, encoder):
    state = nnx.state(self.teacher)
    current = nnx.state(context_modules(encoder)).to_pure_dict()
    values = jax.tree.map(
        lambda old, new: old + (1. - DECAY) * (new - old), state.to_pure_dict(), current)
    nnx.replace_by_pure_dict(state, values)
    nnx.update(self.teacher, state)

  def __call__(self, hidden, query):
    z = self.out(self.features(hidden, query))
    z = z.reshape(*z.shape[:3], len(future.HORIZONS), -1)
    return unit(jnp.swapaxes(z, 2, 3))

  def targets(self, network, game, dtype):
    # The player prefix is deterministic. Include held-item observations
    # exactly as in MotionGameEmbedding. No controller, LSTM or pooling here.
    embedding = network._embed_module._embed_game
    carried = embed.project_items(game)[1] if isinstance(embedding, embed.MotionGameEmbedding) else {}
    players = jnp.stack([
        op(getattr(game, k), held_item=carried[k]) if k in carried else op(getattr(game, k))
        for k, op in embedding.embedding[:4]], axis=-2)
    project, layers = nnx.map(lambda _, v: v.replace(v[...].astype(dtype)), self.teacher)
    return jax.lax.stop_gradient(unit(
        interactions.contextualize(project, layers, players.astype(dtype), game)[0]))

  def loss(self, network, hidden, frames, valid, delay, skip, axis):
    game = frames.state_action.state
    rows = future.indices(game, valid, delay, skip)
    query = future.player_queries(game, rows.obs)
    # The 19/4 endpoints are on different grids from the visible POSTs.
    # Encode each distinct row just once and gather exact horizons.
    if (delay, skip) == (19, 4):
      import numpy as np
      obs = np.arange(skip - 1, len(valid), skip)
      end = np.minimum(obs[:, None] + delay + future.HORIZONS, game.stage.shape[0] - 1)
      indices = np.unique(np.r_[obs, end.ravel()])
      points = jax.tree.map(lambda x: x[indices], game)
      current_idx, target_idx = np.searchsorted(indices, obs), np.searchsorted(indices, end)
    else:
      points = jax.tree.map(lambda x: x[5::6], game)
      current_idx, target_idx = rows.obs // 6, rows.end // 6
    embeddings = self.targets(network, points, hidden.dtype)
    target = jnp.swapaxes(embeddings[target_idx], 1, 2)
    current = embeddings[current_idx][:, :, None]
    pred = self(hidden, query)
    error = 1. - (pred * target).sum(-1)
    persistence = 1. - (current * target).sum(-1)
    mask = rows.valid
    mean = jnp.where(mask, error, 0.).sum((-2, -1)) / jnp.maximum(mask.sum((-2, -1)), 1)
    stats = dict(
        target_spread=spread(target, mask, axis),
        prediction_spread=spread(pred, mask, axis),
        persistence=future.average(persistence, mask, axis),
        gain=future.average(persistence - error, mask, axis))
    for i, frames in enumerate(future.HORIZONS):
      stats[f'gain_{frames}'] = future.average(
          (persistence - error)[:, :, i], mask[:, :, i], axis)
    return mean, rows.valid.any(-1).sum(-1), stats
