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


def muon(learning_rate):
  """PufferLib Muon for Flax kernels, with FP32 momentum and orthogonalization.

  Matches PufferLib 42f70d6: Nesterov momentum .95, norm cap 1.5, no decay,
  and five Newton–Schulz iterations. Vectors retain the Nesterov update.
  Flax's output axis is last, transposed relative to PyTorch linear kernels.
  https://github.com/PufferAI/PufferLib/blob/42f70d6932c30ac977736f861006809c50168ba9/pufferlib/muon.py
  """
  coefficients = (
      (4.0848, -6.8946, 2.9270),
      (3.9505, -6.3029, 2.6377),
      (3.7418, -5.5913, 2.3037),
      (2.8769, -3.1427, 1.2046),
      (2.8366, -3.0525, 1.2012),
  )
  momentum = optax.trace(.95, nesterov=True, accumulator_dtype=jnp.float32)

  def orthogonalize(update):
    if update.ndim < 2:
      return update
    matrix = update.astype(jnp.float32).reshape(-1, update.shape[-1])
    transposed = matrix.shape[0] > matrix.shape[1]
    x = matrix.T if transposed else matrix
    x /= jnp.maximum(jnp.linalg.norm(x), 1e-7)
    for a, b, c in coefficients:
      gram = jnp.matmul(x, x.T, precision=jax.lax.Precision.HIGHEST)
      polynomial = b * gram + c * jnp.matmul(gram, gram, precision=jax.lax.Precision.HIGHEST)
      x = a * x + jnp.matmul(polynomial, x, precision=jax.lax.Precision.HIGHEST)
    x = x.T if transposed else x
    scale = max(1, matrix.shape[1] / matrix.shape[0]) ** .5
    return (x * scale).reshape(update.shape)

  def update_fn(updates, state, params=None):
    updates = jax.tree.map(lambda g: g.astype(jnp.float32), updates)
    clip = jnp.minimum(1, 1.5 / (optax.tree.norm(updates) + 1e-6))
    updates = jax.tree.map(lambda g: g * clip, updates)
    updates, state = momentum.update(updates, state, params)
    return jax.tree.map(orthogonalize, updates), state

  return optax.chain(
      optax.GradientTransformation(momentum.init, update_fn),
      optax.scale_by_learning_rate(learning_rate),
  )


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
