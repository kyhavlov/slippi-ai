"""Optimizer variants used by imitation and reinforcement learning."""

import jax
import jax.numpy as jnp
import optax


def with_learning_rate(unit_optimizer, learning_rate):
  """Apply a live LR to a unit-rate optimizer without changing its state tree.

  The unit optimizer retains any burn-in schedule. Scaling its updates rather
  than gradients preserves Adam/Muon moments and existing checkpoint layouts.
  """
  def update(updates, state, params=None, *, learning_rate=learning_rate):
    updates, state = unit_optimizer.update(updates, state, params)
    return jax.tree.map(lambda g: jnp.asarray(learning_rate, g.dtype) * g, updates), state

  return optax.GradientTransformationExtraArgs(unit_optimizer.init, update)


def adamw(learning_rate, *, b1=0.9, b2=0.999, weight_decay=0.0,
          cautious=False, nesterov=False):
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
      optax.scale_by_adam(b1=b1, b2=b2, nesterov=nesterov),
      optax.GradientTransformation(lambda _: optax.EmptyState(), decay),
      optax.scale_by_learning_rate(learning_rate),
  )
