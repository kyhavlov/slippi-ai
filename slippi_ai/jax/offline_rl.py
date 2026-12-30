"""HAL O59 advantage weighting for frameskip imitation."""

import math

import jax
import jax.numpy as jnp
from flax import nnx

from slippi_ai.offline_returns import Config as Config

AWR_BETA = 1.25  # HAL uses 150 with a stock worth 120.
AWR_WEIGHT_CAP = 10.0
AWR_WARMUP = 4096


def rms_norm(x):
  x = x.astype(jnp.float32)
  return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-6)


class ValueHead(nnx.Module):
  def __init__(self, width, rngs, trunk_gradient_scale=0.):
    if not 0 <= trunk_gradient_scale <= 1:
      raise ValueError('AWR trunk gradient scale must be between 0 and 1')
    self.trunk_gradient_scale = trunk_gradient_scale
    self.up = nnx.Linear(
      width,
      1024,
      use_bias=False,
      rngs=rngs,
      kernel_init=nnx.initializers.normal(0.5 / math.sqrt(width)),
    )
    self.down = nnx.Linear(
      512, 1, rngs=rngs, kernel_init=nnx.initializers.normal(math.sqrt(128) / 512)
    )

  def __call__(self, hidden):
    return self.predict(hidden)[..., 0]

  def predict(self, hidden):
    x = rms_norm(hidden)
    value_input = jax.lax.stop_gradient(x)
    if self.trunk_gradient_scale:
      # Scale only the extra trunk gradient. The forward pass, head update
      # and stop-gradient on action weights are identical at every scale.
      value_input = value_input + self.trunk_gradient_scale * (x - value_input)
    gate, linear = jnp.split(self.up(value_input), 2, axis=-1)
    # Keep HAL's head parameterization and express the output in stock units.
    return self.down(jax.nn.silu(gate) * linear) / 120.0


def sum_batch(x, axis=None):
  total = x.sum()
  return total if axis is None else jax.lax.psum(total, axis)


def advantage_weights(advantage, eligible, active, axis=None):
  log_cap = math.log(AWR_WEIGHT_CAP)
  capped = jnp.minimum(jax.lax.stop_gradient(advantage) / AWR_BETA, log_cap)
  max_log = jnp.max(jnp.where(eligible, capped, -jnp.inf))
  if axis is not None:
    max_log = jax.lax.pmax(max_log, axis)
  max_log = jnp.where(jnp.isfinite(max_log), max_log, 0.0)
  # Subtract the cap-adjusted maximum first to avoid underflow in the mean.
  raw = jnp.exp(jnp.where(eligible, capped - max_log, -jnp.inf))
  mean = sum_batch(raw, axis) / jnp.maximum(sum_batch(eligible, axis), 1)
  safe_mean = jnp.where(mean > 0.0, mean, 1.0)
  return jnp.where(active & eligible, raw / safe_mean, 1.0), eligible & (capped >= log_cap)


def awr_objective(nll, valid, value, target, active, axis=None):
  # A prefix can have fewer than six real targets at the end of a corpus window.
  eligible = valid.any(axis=1) & jnp.isfinite(target)
  target = jnp.where(eligible, target, 0.0)
  value = value.astype(jnp.float32)
  advantage = jnp.where(eligible, target - value, 0.0)
  weight, capped = advantage_weights(advantage, eligible, active, axis)
  value_loss = jnp.square(jnp.where(eligible, -advantage / AWR_BETA, 0.0))
  metrics = dict(
    value_loss=value_loss,
    eligible=eligible.astype(jnp.float32),
    weight=weight,
    capped=capped.astype(jnp.float32),
    active=jnp.broadcast_to(active, eligible.shape),
    advantage=jax.lax.stop_gradient(advantage),
  )
  return (nll * weight[:, None]).reshape(-1, nll.shape[-1]), metrics
