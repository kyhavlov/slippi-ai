"""A single demonstration-origin bit on the looped controller context only."""
from flax import nnx
import jax.numpy as jnp


def generated(origin: str) -> bool:
  if origin not in ('human', 'generated'):
    raise ValueError(f'Unknown recording origin {origin!r}')
  return origin == 'generated'


class DecoderSource(nnx.Module):
  """Learn one offset with opposite signs. Zero initially preserves shared weights."""

  def __init__(self, width):
    self.offset = nnx.Param(jnp.zeros(width, dtype=jnp.float32))

  def __call__(self, hidden, source):
    if isinstance(source, tuple):
      raise ValueError('Missing demonstration origin')
    # Training uses one label per window, transposed to [1, B]. Actors
    # can specify one origin for all seats or explicitly select by lane.
    source = jnp.asarray(source)
    if source.dtype != jnp.bool_ or source.shape not in (
        (), hidden.shape[:-1], (1, hidden.shape[-2]) if hidden.ndim == 3 else ()):
      raise ValueError('Expected boolean origin per window or acting lane')
    offset = self.offset[...].astype(hidden.dtype)
    return hidden + jnp.where(source[..., None], offset, -offset)
