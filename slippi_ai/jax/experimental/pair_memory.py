"""One GRU shared across directed player pairs, before neighbor pooling."""

from typing import NamedTuple

from flax import nnx
import jax
import jax.numpy as jnp

from slippi_ai.jax.experimental import interactions


class State(NamedTuple):
  hidden: jax.Array  # [..., 4 sources, 3 destinations, width]
  ports: jax.Array  # [..., 4], zero while missing or dead
  stocks: jax.Array  # [..., 4]


def _incoming(state, ports, stocks, reset):
  # Port identifies the occupant, never a learned feature. Find both ends
  # of each current edge in the previous POV, including opponent reorders.
  match = ((ports[..., :, None] == state.ports[..., None, :])
           & (stocks[..., :, None] == state.stocks[..., None, :])
           & (ports[..., :, None] != 0))
  previous = jnp.argmax(match, axis=-1)
  present = match.any(-1) & ~reset[..., None]
  n = jnp.asarray(interactions.NEIGHBORS)
  src, dst = previous[..., :, None], previous[..., n]
  # Each row stores all other indices in ascending order, skipping self.
  edge = 3 * src + dst - (dst > src).astype(src.dtype)
  flat = state.hidden.reshape(*ports.shape[:-1], 12, state.hidden.shape[-1])
  index = edge.reshape(*ports.shape[:-1], 12, 1)
  aligned = jnp.take_along_axis(flat, index, axis=-2).reshape(state.hidden.shape)
  keep = present[..., :, None] & present[..., n]
  return jnp.where(keep[..., None], aligned, 0.)


class PairMemory(nnx.Module):
  """Project all time steps together. Only the hidden projection recurs."""

  def __init__(self, width, rngs):
    self.width = width
    self.inputs = nnx.Linear(width, 3 * width, rngs=rngs)
    self.recurrent = nnx.Linear(width, 3 * width, use_bias=False, rngs=rngs)
    self.output = nnx.Linear(
        width, width, use_bias=False, kernel_init=nnx.initializers.zeros_init(), rngs=rngs)
    # Inference intervention only. Still compute a fresh GRU response.
    self.reset_incoming = False

  def initial_state(self, shape, dtype):
    if isinstance(shape, int):
      shape = (shape,)
    return State(jnp.zeros((*shape, 4, 3, self.width), dtype),
                 jnp.zeros((*shape, 4), jnp.uint8), jnp.zeros((*shape, 4), jnp.uint8))

  def __call__(self, messages, game, initial, reset, history):
    ports = jnp.stack([p.status.port for p in game[:4]], -1).astype(jnp.uint8)
    stocks = jnp.stack([p.stocks_left for p in game[:4]], -1).astype(jnp.uint8)
    dead = jnp.stack([p.is_dead for p in game[:4]], -1)
    ports = jnp.where(dead | (stocks == 0), 0, ports)
    projected = self.inputs(messages)
    kernel = self.recurrent.kernel[...]
    clear = self.reset_incoming

    def tick(state, frame):
      x, port, stock, restart = frame
      h = (jnp.zeros_like(state.hidden) if clear
           else _incoming(state, port, stock, restart))
      xr, xz, xn = jnp.split(x, 3, axis=-1)
      hr, hz, hn = jnp.split(h @ kernel, 3, axis=-1)
      candidate = jnp.tanh(xn + jax.nn.sigmoid(xr + hr) * hn)
      new = candidate + jax.nn.sigmoid(xz + hz) * (h - candidate)
      live = port != 0
      valid = live[..., :, None] & live[..., jnp.asarray(interactions.NEIGHBORS)]
      new = jnp.where(valid[..., None], new, 0.).astype(h.dtype)
      return State(new, port, stock), new

    if reset is None:
      # step_with_reset has already replaced the whole state on fresh lanes.
      final, hidden = tick(initial, (projected, ports, stocks, jnp.zeros(ports.shape[:-1], bool)))
    else:
      final, hidden = jax.lax.scan(tick, initial, (projected, ports, stocks, reset))
      if history:
        final = State(hidden, ports, stocks)
    return messages + self.output(hidden).astype(messages.dtype), final
