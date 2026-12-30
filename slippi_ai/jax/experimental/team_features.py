"""Remove direct teammate information for a frozen Keygap control model."""

import jax
import jax.numpy as jnp


def hide_teammate(game):
  # Transform every observation before any item projection or recurrence.
  # A held item can reveal its owner's precise location, even after masking p1.
  port = game.p1.status.port

  def visible(item):
    allied = (port != 0) & (item.motion.owner == port)
    return item._replace(exists=item.exists & ~allied)

  items = type(game.items)(*(visible(item) for item in game.items))
  return game._replace(p1=jax.tree.map(jnp.zeros_like, game.p1), items=items)
