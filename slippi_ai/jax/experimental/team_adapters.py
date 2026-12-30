"""Team-only residuals after each recurrent + feed-forward block."""

from flax import nnx
import jax.numpy as jnp


class Adapter(nnx.Module):
  def __init__(self, size, bottleneck, rngs):
    self.norm = nnx.LayerNorm(size, rngs=rngs)
    self.down = nnx.Linear(size, bottleneck, rngs=rngs)
    self.up = nnx.Linear(
        bottleneck, size, use_bias=False, kernel_init=nnx.initializers.zeros_init(), rngs=rngs)

  def __call__(self, x, enabled):
    y = self.up(nnx.silu(self.down(self.norm(x).astype(x.dtype))))
    return x + jnp.where(enabled[..., None], y.astype(x.dtype), 0.)


def apply(layers, adapters, method, inputs, state, is_teams, reset=None):
  """Keep the trunk's state tree unchanged in training, scanning and play."""
  states = []
  x = inputs
  for i, (layer, carry) in enumerate(zip(layers, state, strict=True)):
    x, new = (layer.step(x, carry) if method == 'step'
              else getattr(layer, method)(x, reset, carry))
    states.append(new)
    if i and i % 2 == 0:  # tx_like has one projection followed by LSTM/FFW pairs.
      x = adapters[i // 2 - 1](x, is_teams)
  return x, states
