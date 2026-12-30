"""Opt-in multi-horizon AWR. Only the training loss consumes these predictions."""
import jax
import jax.numpy as jnp
from flax import nnx
import optax

from slippi_ai.action_space import custom_v1

MIX = (.20, .35, .30, .15)
STOCK = 1.2  # Reference stock units, including the scale of the Huber transition.
VALUE_COEFFICIENT = .30


class Head(nnx.Module):
  """A single causal readout shared by all six positions within a decision."""
  def __init__(self, width, trunk_gradient_scale, rngs):
    self.trunk_gradient_scale = trunk_gradient_scale
    self.norm = nnx.LayerNorm(width, rngs=rngs)
    self.context = nnx.Linear(width, 128, rngs=rngs)
    nb, ns = custom_v1.Config.default().create_bucketer().axis_sizes
    self.buttons = nnx.Embed(nb, 16, rngs=rngs)
    self.stick = nnx.Embed(ns, 16, rngs=rngs)
    self.prefix = nnx.Linear(6 * 32, 128, use_bias=False, rngs=rngs)
    self.position = nnx.Param(.02 * jax.random.normal(rngs.params(), (6, 128)))
    self.down = nnx.Linear(128, len(MIX), rngs=rngs)
    self.moments = nnx.Variable(jnp.stack([jnp.zeros(len(MIX)), jnp.ones(len(MIX))]))

  def __call__(self, hidden, actions):
    # t=24 observes POSTs through 5 and inputs 18..23, t=25 uses 19..24,
    # etc. Only the causal trunk and the permitted teacher-forced prefix enter.
    x = hidden.astype(jnp.float32)
    fixed = jax.lax.stop_gradient(x)
    context = self.context(self.norm(fixed + self.trunk_gradient_scale * (x - fixed)))
    count, batch = hidden.shape[:2]
    cmd = jnp.concatenate((self.buttons(actions.buttons), self.stick(actions.main_stick)), -1)
    start = 18 + jnp.arange(count * 6)
    prefix = cmd[start[:, None] + jnp.arange(6)].swapaxes(1, 2)
    prefix = self.prefix(prefix.reshape(count, 6, batch, -1))
    z = context[:, None] + prefix + self.position[None, :, None]
    return self.down(jax.nn.silu(z)).reshape(count * 6, batch, len(MIX))


def objective(value, target, valid, moments, active):
  """Return per-input metrics and proposed moments. Commit only on a training update."""
  if value.shape != target.shape or value.shape != (*valid.shape, len(MIX)):
    raise ValueError('Expected one four-horizon prediction per controller frame')
  ok = valid[..., None] & jnp.isfinite(target)
  error = jnp.where(ok, STOCK * target - value, 0.)
  count = ok.sum(-1)
  loss = optax.huber_loss(error).sum(-1) / jnp.maximum(count, 1)
  residual = jax.lax.stop_gradient(error)
  sample = jnp.stack([residual.sum((0, 1)), jnp.square(residual).sum((0, 1))])
  n = ok.sum((0, 1))
  update = sample / jnp.maximum(n, 1)
  updated = moments + .01 * jnp.where(n > 0, update - moments, 0.)
  mu, second = updated
  z = (residual - mu) * jax.lax.rsqrt(jnp.maximum(second - mu**2, .05**2))
  # Missing terms contribute zero. Keep the original relative weights on the
  # observed horizons. With no evidence the AWR multiplier is exactly one.
  advantage = (jnp.where(ok, z, 0.) * jnp.asarray(MIX)).sum(-1)
  weight = jnp.where(active, jnp.exp(jnp.clip(advantage, -1.6, 1.6)), 1.)
  return dict(value_loss=loss, eligible=(count > 0).astype(jnp.float32),
              weight=weight, capped=jnp.zeros_like(weight),
              active=jnp.broadcast_to(active, valid.shape), advantage=advantage,
              next_moments=updated.T, coverage=ok.astype(jnp.float32))
