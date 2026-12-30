"""Decision features, frame-aligned values and returns for looped PPO."""

from flax import nnx
import jax
import jax.numpy as jnp

from slippi_ai.jax import offline_rl, value_function


class SharedCritic(nnx.Module):
  """Own the value readout, leaving the actor in charge of the trunk.

  At 19/4, decision t predicts values at t+16,17,18,19. PPO uses t+19,
  immediately before the first chosen action. The other columns provide
  exact frame indices for bootstrapping at arbitrary cuts. For example,
  the last action at frame 83 uses V(83) from decision 64 and V(84) from
  decision 68. Neither feature has seen the result of its predicted frame.
  """

  def __init__(self, policy):
    if (not getattr(policy.network, 'looped', False)
        or not isinstance(policy.awr_head, offline_rl.ValueHead)
        or policy.delay < policy.frame_skip):
      raise ValueError('Shared critic requires a delayed looped actor with an AWR head')
    self.skip = policy.frame_skip
    self.start = policy.delay - self.skip + 1
    # Fork the pretrained scalar readout once. A separate optimizer can
    # warm it up while the actor (including its original IL heads) is frozen.
    self.head = nnx.clone(policy.awr_head)
    self.head.up.kernel = nnx.Param(jnp.copy(self.head.up.kernel[...]))
    down = self.head.down
    down.kernel = nnx.Param(jnp.repeat(down.kernel[...], self.skip, axis=-1))
    down.bias = nnx.Param(jnp.repeat(down.bias[...], self.skip, axis=-1))
    down.out_features = self.skip

  def initial_state(self, batch_size, rngs):
    return ()

  def loss(self, trajectory, discount):
    features = trajectory.policy_chunks.features
    if isinstance(features, tuple):
      raise ValueError('Shared critic requires cached actor features')
    count = len(trajectory.rewards) - self.start
    predictions = self.head.predict(features[:count // self.skip + 1])
    # [decision, seat, offset] -> [physical frame, seat]
    values = predictions.swapaxes(1, 2).reshape(-1, features.shape[1])[:count + 1]
    return aligned_loss(trajectory, discount, values.astype(jnp.float32), self.start, self.skip)


def action_rows(trajectory, delay, skip):
  """First policy-controlled transition of each possibly scripted chunk."""
  length = len(trajectory.rewards) - delay
  origins = delay + jnp.arange(0, length, skip)[:, None]
  scripted = trajectory.policy_chunks.scripted
  pad = (-length) % skip
  forced = jnp.pad(scripted[:length], ((0, pad), (0, 0)), constant_values=True)
  first = jnp.argmax(~forced.reshape(-1, skip, forced.shape[1]), axis=1)
  # argmax returns zero for an entirely scripted chunk, masked by PPO.
  return origins + first


def aligned_loss(trajectory, discount, values, start, skip):
  rewards = trajectory.rewards[start:]
  rows = slice(skip - 1, None, skip)
  context = trajectory.policy_chunks
  if context and not isinstance(context.scripted, tuple):
    # A script can end inside a block. Train the decision's own last
    # projection against the first live return. The next decision's
    # features have already seen the sampled inputs and would leak them
    # into the baseline if we simply moved the advantage index.
    first = action_rows(trajectory, start + skip - 1, skip) - start
    seats = jnp.arange(values.shape[1])
    values = values.at[first, seats].set(values[:-1][rows])
    rows = (first, seats)
  reset = trajectory.is_resetting
  discounts = jnp.where(reset[start + 1:], 0., discount)
  outcome = jax.tree.map(lambda x: x[start:], trajectory.outcome)
  targets = jax.lax.stop_gradient(value_function.combat_returns(
      rewards, discounts, values, outcome))

  # No value target may cross from the decision's game to a later game.
  epoch = jnp.cumsum(reset, axis=0)
  indices = jnp.arange(len(rewards)) // skip * skip
  valid = epoch[start:-1] == epoch[indices]
  weight = valid.astype(jnp.float32)
  if trajectory.loss_weights:
    weight *= trajectory.loss_weights.value[start:-1]
  delta = targets - values[:-1]
  loss = jnp.square(delta) * weight
  n = jnp.maximum(weight.sum(), 1.)
  mean = (targets * weight).sum() / n
  variance = (weight * jnp.square(targets - mean)).sum() / n
  metrics = dict(loss=loss, variance=jnp.full_like(loss, variance),
                 uev=loss / (variance + 1e-8), valid=valid.astype(jnp.float32))
  # Preserve seat axis 1 across microbatching. Only the last column
  # corresponds to the start of a sampled action chunk.
  labels = jnp.stack((delta[rows], targets[rows]), axis=-1)
  return loss, metrics, (), labels
