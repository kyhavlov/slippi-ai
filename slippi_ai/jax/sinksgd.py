"""Dense-matrix SinkSGD_adv from adv-optm 2.5.13.

This is the unfactored full-weight path used for Flax policy kernels. The
reference stores weights as [out, in], while Flax stores [in, out].
"""

import dataclasses
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax


@dataclasses.dataclass(frozen=True)
class Config:
  learning_rate: float = 2e-4
  momentum: float = 0.99
  nesterov: bool = True
  nesterov_coef: float = 0.2
  normed_momentum: bool = True
  snr_cond: bool = True
  sinkhorn_iterations: int = 5
  orthogonal_sinkhorn: bool = True
  spectral_normalization: bool = True
  state_precision: str = 'bf16_sr'
  weight_decay: float = 1e-4
  geometric_wd: bool = True
  cautious_wd: bool = True

  def __post_init__(self):
    if not 0 < self.learning_rate < math.inf:
      raise ValueError('sinksgd.learning_rate must be finite and positive')
    if not 0 < self.momentum < 1:
      raise ValueError('sinksgd.momentum must be in (0, 1)')
    if not 0 <= self.nesterov_coef <= 1:
      raise ValueError('sinksgd.nesterov_coef must be in [0, 1]')
    if self.snr_cond and not self.normed_momentum:
      raise ValueError('sinksgd.snr_cond requires normed_momentum')
    if type(self.sinkhorn_iterations) is not int or self.sinkhorn_iterations < 1:
      raise ValueError('sinksgd.sinkhorn_iterations must be a positive integer')
    if self.state_precision not in ('bf16_sr', 'fp32'):
      raise ValueError('sinksgd.state_precision must be bf16_sr or fp32')
    if not 0 <= self.weight_decay < math.inf:
      raise ValueError('sinksgd.weight_decay must be finite and nonnegative')


class _MatrixState(NamedTuple):
  momentum: jax.Array
  u: jax.Array | None
  v: jax.Array | None


class _State(NamedTuple):
  count: jax.Array
  rounding_key: jax.Array
  matrices: tuple[_MatrixState, ...]


def _l2_norm(matrix, axis):
  return jnp.sqrt(jnp.sum(jnp.square(matrix), axis=axis, keepdims=True))


def _sinkhorn(gradient, param, *, iterations, orthogonal):
  first_axis = int(param.shape[1] > param.shape[0])
  axes = (first_axis, 1 - first_axis)
  param_norm_sq = (
    tuple(jnp.sum(jnp.square(param), axis=a, keepdims=True) + 1e-30 for a in axes)
    if orthogonal
    else (None, None)
  )

  def normalize(matrix, axis, norm_sq):
    scale = math.sqrt(param.shape[axis])
    matrix = matrix * (scale / jnp.maximum(_l2_norm(matrix, axis), 1 / scale))
    if orthogonal:
      projection = jnp.sum(param * matrix, axis=axis, keepdims=True) / norm_sq
      matrix = matrix - projection * param
      matrix = matrix * (scale / jnp.maximum(_l2_norm(matrix, axis), 1 / scale))
    return matrix

  def iteration(_, matrix):
    for axis, norm_sq in zip(axes, param_norm_sq):
      matrix = normalize(matrix, axis, norm_sq)
    return matrix

  return jax.lax.fori_loop(0, iterations, iteration, gradient)


def _spectral_step(direction, u, v, rate):
  # One power iteration, with the reference's fallback to the old vector
  # when the matrix-vector product is too small to normalize reliably.
  v_candidate = jnp.matmul(direction, u, precision=jax.lax.Precision.HIGHEST)
  v_norm = jnp.linalg.norm(v_candidate)
  v = jnp.where(v_norm >= 1e-6, v_candidate / jnp.maximum(v_norm, 1e-8), v)
  u_candidate = jnp.matmul(v, direction, precision=jax.lax.Precision.HIGHEST)
  u_norm = jnp.linalg.norm(u_candidate)
  u = jnp.where(u_norm >= 1e-6, u_candidate / jnp.maximum(u_norm, 1e-8), u)
  sigma = jnp.dot(u, u_candidate, precision=jax.lax.Precision.HIGHEST)
  in_size, out_size = direction.shape
  eps = 1 / (math.sqrt(out_size) + math.sqrt(in_size))
  return direction * (rate * (math.sqrt(out_size / in_size) / jnp.maximum(sigma, eps))), u, v


def _stochastic_bfloat16(value, bits):
  value_bits = jax.lax.bitcast_convert_type(value, jnp.uint32)
  rounded = ((value_bits + bits.astype(jnp.uint32)) >> 16).astype(jnp.uint16)
  return jax.lax.bitcast_convert_type(rounded, jnp.bfloat16)


def _update_matrix(param, gradient, state, *, config, rate, rounding_bits):
  gradient = gradient.astype(jnp.float32)

  def normalize(x):
    return _sinkhorn(
      x, param, iterations=config.sinkhorn_iterations, orthogonal=config.orthogonal_sinkhorn
    )

  if config.normed_momentum:
    gradient = normalize(gradient)

  previous = state.momentum.astype(jnp.float32)
  momentum = previous + (1 - config.momentum) * (gradient - previous)
  if config.nesterov:
    current = jnp.abs(previous) * gradient if config.normed_momentum else gradient
    direction = current + config.nesterov_coef * (momentum - current)
  else:
    direction = momentum

  if config.snr_cond:
    previous_sq = jnp.square(previous)
    row_noise = jnp.maximum(1 - previous_sq.mean(axis=0, keepdims=True), 1e-30)
    col_noise = jnp.maximum(1 - previous_sq.mean(axis=1, keepdims=True), 1e-30)
    direction = jnp.arctan(direction * jax.lax.rsqrt(row_noise) * jax.lax.rsqrt(col_noise))
  if not config.normed_momentum:
    direction = normalize(direction)

  u, v = state.u, state.v
  if config.spectral_normalization:
    direction, u, v = _spectral_step(direction, u, v, rate)
  else:
    direction = direction * (rate * (4 / math.pi) if config.snr_cond else rate)

  delta = -direction
  if config.weight_decay:
    decay = config.weight_decay * rate
    if config.geometric_wd:
      row_factor = jnp.sqrt(jnp.maximum(_l2_norm(param, 0), 1 / math.sqrt(param.shape[0])))
      col_factor = jnp.sqrt(jnp.maximum(_l2_norm(param, 1), 1 / math.sqrt(param.shape[1])))
      if config.snr_cond:
        row_factor = jnp.arctan2(row_factor, jnp.sqrt(row_noise))
        col_factor = jnp.arctan2(col_factor, jnp.sqrt(col_noise))
      # The mean of the outer product is the product of the two means.
      scale = row_factor * col_factor / jnp.maximum(row_factor.mean() * col_factor.mean(), 1e-12)
      decay *= scale
    decayed = jnp.where(direction * param >= 0, param, 0) if config.cautious_wd else param
    # Round the decayed weight before subtracting the direction, as in PyTorch.
    decayed_param = param - decay * decayed
    delta = (decayed_param - direction) - param

  # The reference rounds the saved buffer but uses the FP32 value for this step.
  if rounding_bits is not None:
    momentum = _stochastic_bfloat16(momentum, rounding_bits)
  return delta, _MatrixState(momentum, u, v)


def optimizer(config: Config, learning_rate):
  """Optax transformation for FP32 policy kernels of rank two."""
  use_bf16 = config.state_precision == 'bf16_sr'

  def init(params):
    matrices = jax.tree.leaves(params)
    # Match the reference seed convention with a checkpointed JAX stream.
    key = jax.random.PRNGKey(42)
    seeds = jax.random.split(key, 1 + 2 * len(matrices))
    state = []
    for i, param in enumerate(matrices):
      if param.ndim != 2 or param.dtype != jnp.float32:
        raise ValueError('SinkSGD requires two-dimensional FP32 master parameters')
      momentum = jnp.zeros_like(param, dtype=jnp.bfloat16 if use_bf16 else jnp.float32)
      u = v = None
      if config.spectral_normalization:
        v = jax.random.normal(seeds[1 + 2 * i], (param.shape[0],), dtype=jnp.float32)
        u = jax.random.normal(seeds[2 + 2 * i], (param.shape[1],), dtype=jnp.float32)
        v = v / (jnp.linalg.norm(v) + 1e-12)
        u = u / (jnp.linalg.norm(u) + 1e-12)
      state.append(_MatrixState(momentum, u, v))
    return _State(jnp.zeros((), dtype=jnp.int32), seeds[0], tuple(state))

  def update(gradients, state, params=None):
    if params is None:
      raise ValueError('SinkSGD requires parameters')
    params, structure = jax.tree.flatten(params)
    gradients = structure.flatten_up_to(gradients)
    rate = learning_rate(state.count) if callable(learning_rate) else learning_rate
    keys = jax.random.split(state.rounding_key, 1 + len(params)) if use_bf16 else None
    updates, matrices = [], []
    for i, (param, gradient, matrix) in enumerate(zip(params, gradients, state.matrices)):
      bits = jax.random.bits(keys[i + 1], param.shape, dtype=jnp.uint16) if use_bf16 else None
      delta, new_state = _update_matrix(
        param, gradient, matrix, config=config, rate=rate, rounding_bits=bits
      )
      updates.append(delta)
      matrices.append(new_state)
    return (
      structure.unflatten(updates),
      _State(
        optax.safe_int32_increment(state.count),
        keys[0] if use_bf16 else state.rounding_key,
        tuple(matrices),
      ),
    )

  return optax.GradientTransformation(init, update)
