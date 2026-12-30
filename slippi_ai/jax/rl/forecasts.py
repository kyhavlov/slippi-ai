"""Use demonstrated forecast heads on live, delayed PPO trajectories."""

import jax
import jax.numpy as jnp

from slippi_ai import data
from slippi_ai.jax.experimental import future, movement


def window(trajectory, slots, delay, skip):
  """Align PPO's decision zero to the imitation heads' skip-1 convention."""
  # The last partial chunk cannot furnish a complete future horizon.
  n = (len(trajectory.rewards) - delay) // skip * skip
  valid = slots.reshape(-1, slots.shape[-1])[:n]
  # The heads only access rows >= skip-1. Left padding never enters
  # inference, and there is no right padding or inferred terminal label.
  def shift(x):
    return jnp.concatenate((jnp.repeat(x[:1], skip - 1, axis=0), x[:delay + n + 1]))
  game = jax.tree.map(shift, trajectory.states)
  resets = shift(trajectory.is_resetting)
  last = jnp.full((valid.shape[1],), len(resets) - 1, jnp.int32)
  frames = data.Frames(data.StateAction(game, (), ()), resets, (),
                       outcome_window=jnp.stack((last, jnp.zeros_like(last))))
  return frames, valid


def loss(policy, trajectory, features, slots):
  delay, skip = policy.delay, policy.frame_skip
  frames, valid = window(trajectory, slots, delay, skip)
  hidden = features[:len(valid) // skip]
  # IL outcome targets intentionally ignore action availability. Apply
  # RL ownership before each denominator, including helper-only seats.
  owned = slots[:len(hidden)].any(axis=1).astype(jnp.float32)
  movement_loss, _ = movement.objective(
      policy.movement_head, hidden, frames, valid, delay, skip, None, auxiliary_weight=owned)
  result = dict(movement=movement_loss)
  for name in ('latent', 'outcome'):
    result[name], _ = future.objective(
        getattr(policy, name + '_head'), policy.network, hidden, frames, valid, delay, skip, None,
        auxiliary_weight=owned)
  # These are already averages over available horizons per seat. Add
  # them once after the PPO mask, never once per surviving action.
  total = sum(getattr(policy, name + '_loss_weight') * x for name, x in result.items())
  return total[None], {name: x[None] for name, x in result.items()}
