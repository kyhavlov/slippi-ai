"""Optional HAL-style return conditioning for the action decoder."""

from flax import nnx
import jax
import jax.numpy as jnp

from slippi_ai.jax import networks


class ReturnConditioner(nnx.Module):
  """A shared scalar embedding and one affine for each decoder residual branch."""

  def __init__(self, decoder_networks, rngs):
    self.embed = nnx.Linear(1, 128, rngs=rngs, kernel_init=nnx.initializers.normal(0.5))
    projections = []
    for network in decoder_networks:
      if not isinstance(network, networks.TransformerLike):
        raise ValueError('Return conditioning requires a tx_like action decoder')
      layers = network._layers
      for recurrent, ffw in zip(layers[1::2], layers[2::2]):
        if not (
          isinstance(recurrent, networks.ResidualWrapper)
          and isinstance(ffw, networks.FFWWrapper)
          and isinstance(ffw._module, networks.ResBlock)
        ):
          raise ValueError('Return conditioning requires the unwrapped tx_like decoder')
      projections.append(
        nnx.List(
          [
            nnx.Linear(
              128, 4 * network.output_size, rngs=rngs, kernel_init=nnx.initializers.zeros_init()
            )
            for _ in layers[1::2]
          ]
        )
      )
    self.projections = nnx.List(projections)

  def __call__(self, value, present):
    safe = jnp.where(present, value, 0).astype(jnp.float32)
    embedded = jax.nn.silu(self.embed(safe[..., None]))
    return tuple(
      tuple(
        jnp.split(jnp.where(present[..., None], layer(embedded), 0), 4, axis=-1)
        for layer in modules
      )
      for modules in self.projections
    )


def decoder_step(network, inputs, state, modulation):
  if modulation is None:
    return network.step(inputs, state)

  def affine(x, scale, shift):
    return (1 + scale.astype(x.dtype)) * x + shift.astype(x.dtype)

  layers = network._layers
  x, first = layers[0].step(inputs, state[0])
  states = [first]
  for i, (rec_scale, rec_shift, ffw_scale, ffw_shift) in enumerate(modulation):
    recurrent = layers[2 * i + 1]
    ffw = layers[2 * i + 2]._module
    y, carry = recurrent._net.step(affine(x, rec_scale, rec_shift), state[2 * i + 1])
    x = x + y
    y = affine(ffw.layernorm(x), ffw_scale, ffw_shift)
    x = x + ffw.linear2(ffw.activation(ffw.linear1(y)))
    states.extend((carry, ()))
  return x, states
