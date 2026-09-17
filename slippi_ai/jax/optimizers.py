"""Optimizer variants used by imitation and reinforcement learning."""

import jax
import jax.numpy as jnp
import optax


def adamw(learning_rate, *, weight_decay=0.0, cautious=False, nesterov=False):
  """Decay matrix parameters, using Adam's update direction for CWD.

  CWD follows https://arxiv.org/abs/2510.12402: the sign test precedes
  multiplication by the negative learning rate and is not renormalized.
  One-dimensional biases and normalization parameters receive no decay.
  """
  def decay(updates, state, params=None):
    if params is None:
      raise ValueError('Weight decay requires parameters')

    def apply(update, param):
      if param.ndim < 2:
        return update
      decayed = jnp.where(update * param >= 0, param, 0) if cautious else param
      return update + weight_decay * decayed

    return jax.tree.map(apply, updates, params), state

  return optax.chain(
      optax.scale_by_adam(nesterov=nesterov),
      optax.GradientTransformation(lambda _: optax.EmptyState(), decay),
      optax.scale_by_learning_rate(learning_rate),
  )
