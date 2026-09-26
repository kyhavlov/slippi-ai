import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
import optax

from melee.enums import Action

from slippi_ai import data, types, utils
from slippi_ai.jax import embed, networks, jax_utils, opponent_pooling, rl_lib
from slippi_ai.jax import win_probability as win_lib
from slippi_ai.jax.networks import RecurrentState

Array = jax.Array


class ValueOutputs(tp.NamedTuple):
  returns: Array  # [T, B]
  advantages: Array  # [T, B]
  loss: Array
  metrics: dict

def combat_returns(rewards, discounts, values, outcome=()):
  """Bootstrap artificial cuts from their final state and retain incoming rewards."""
  if outcome:
    # A cut is marked on the final observation. Its outgoing transition leads
    # to a different episode; replace that continuation with this state's value.
    cut = outcome.truncated[:-1]
    rewards = jnp.where(cut, values[:-1], rewards)
    discounts = jnp.where(cut | outcome.terminal[1:], 0, discounts)
    if not isinstance(outcome.episode_terminal, tuple):
      rewards = jnp.where(outcome.episode_terminal[:-1], 0, rewards)
      discounts = jnp.where(outcome.episode_terminal[:-1] | outcome.episode_terminal[1:],
                            0, discounts)
  return rl_lib.discounted_returns(rewards, discounts, values[-1])

def player_respawn(player: types.Player) -> Array:
  """Returns a boolean mask indicating when a player respawns."""
  actions = player.action
  # Note: players seem to be able to skip ON_HALO_WAIT
  respawn = Action.ON_HALO_DESCENT.value
  return jnp.logical_and(actions[:-1] != respawn, actions[1:] == respawn)


class ValueFunction(nnx.Module):

  def __init__(
      self,
      rngs: nnx.Rngs,
      network_config: dict,
      num_names: int,
      embed_config: embed.EmbedConfig,
      opponent_pooling_config: opponent_pooling.OpponentPoolingConfig | None = None,
      win_probability: bool = False,
  ):
    self.network = networks.build_embed_network(
        rngs=rngs,
        embed_config=embed_config,
        num_names=num_names,
        network_config=network_config,
        opponent_pooling=opponent_pooling_config,
    )
    self.value_head = nnx.Linear(self.network.output_size, 1, rngs=rngs)
    if win_probability:
      self.win_head = nnx.Sequential(
          nnx.Linear(self.network.output_size, 128, rngs=rngs),
          jax.nn.relu,
          nnx.Linear(128, 1, kernel_init=nnx.initializers.zeros_init(), rngs=rngs))

  def initial_state(self, batch_size: int, rngs: nnx.Rngs) -> RecurrentState:
    return self.network.initial_state(batch_size, rngs)

  def loss(
      self,
      frames: data.Frames,
      initial_state: RecurrentState,
      discount: float,
      discount_on_death: tp.Optional[float] = None,
      outcome=(),
      win_config: win_lib.Config | None = None,
      return_predictions: bool = False,
  ) -> tp.Tuple[ValueOutputs, RecurrentState]:
    """Computes prediction loss on a batch of frames.

    Args:
      frames: Time-major batch of states, actions, and rewards.
        Assumed to have one frame of overlap.
      initial_state: Batch of initial recurrent states.
      discount: Per-frame discount factor for returns.
      discount_on_death: Discount factor to use when either player *respawns*.
        The reward for KOs comes on the frame of death, which precedes respawn.
    """
    rewards = jnp.asarray(frames.reward, jnp.float32)

    inputs = utils.map_nt(lambda t: t[:-1], frames.state_action)
    last_input = utils.map_nt(lambda t: t[-1], frames.state_action)
    outputs, final_state = self.network.unroll(
        inputs, frames.is_resetting[:-1], initial_state)

    values = jnp.asarray(jnp.squeeze(self.value_head(outputs), -1), jnp.float32)
    last_output, _ = self.network.step_with_reset(
        last_input, frames.is_resetting[-1], final_state)
    last_value = jnp.asarray(
        jnp.squeeze(self.value_head(last_output), -1), jnp.float32)
    discounts = jnp.full_like(rewards, discount)

    if discount_on_death is not None:
      respawn_happened = jnp.logical_or(
          player_respawn(frames.state_action.state.p0),
          player_respawn(frames.state_action.state.p1))

      discounts_on_death = jnp.full_like(discounts, discount_on_death)

      discounts = jnp.where(respawn_happened, discounts_on_death, discounts)

    discounts = jnp.where(frames.is_resetting[1:], 0, discounts)
    value_targets = combat_returns(
        rewards=rewards,
        discounts=discounts,
        values=jnp.concatenate([values, last_value[None]], axis=0),
        outcome=outcome)
    value_targets = jax.lax.stop_gradient(value_targets)
    advantages = value_targets - values
    value_loss = jnp.square(advantages)

    _, value_variance = jax_utils.mean_and_variance(value_targets)
    uev = value_loss / (value_variance + 1e-8)

    metrics = {
        # Scalar metrics aren't allowed in shard_map
        # 'reward': jax_utils.get_stats(rewards),
        # 'return': jax_utils.get_stats(value_targets),
        'loss': value_loss,
        # Note: full_like raises an error due to pvary.
        # TODO: this is probably a jax bug and we should report it.
        'variance': jnp.full(value_loss.shape, value_variance),
        'uev': uev,  # unexplained variance
    }
    if return_predictions:
      metrics['_return_predictions'] = values

    if win_config is not None and win_config.enabled:
      if not outcome:
        raise ValueError('Win-probability training requires game outcome metadata')
      features = jnp.concatenate([outputs, last_output[None]], axis=0)
      stopped = jax.lax.stop_gradient(features)
      features = stopped + win_config.trunk_gradient_scale * (features - stopped)
      logits = self.win_head(jnp.asarray(features, jnp.float32)).squeeze(-1)
      probabilities = jax.nn.sigmoid(logits)
      labels, known, valid = win_lib.targets(probabilities, outcome, frames.is_resetting)
      win_loss = optax.sigmoid_binary_cross_entropy(logits[:-1], labels)
      win_advantages = jnp.where(valid, labels - probabilities[:-1], 0)
      value_loss = value_loss + win_config.loss_weight * jnp.where(valid, win_loss, 0)
      if win_config.advantage_weight:
        advantages = advantages + win_config.advantage_weight * win_advantages
      metrics['win_probability'] = dict(
          loss=jnp.where(valid, win_loss, 0),
          prediction=jnp.where(valid, probabilities[:-1], 0),
          prediction_squared=jnp.where(valid, jnp.square(probabilities[:-1]), 0),
          advantage=win_advantages,
          advantage_squared=jnp.square(win_advantages),
          valid_fraction=valid.astype(jnp.float32),
          outcome_target_fraction=known.astype(jnp.float32))
      metrics['_win_predictions'] = probabilities[:-1]

    value_outputs = ValueOutputs(
        returns=value_targets,
        advantages=advantages,
        loss=value_loss,
        metrics=metrics,
    )

    return value_outputs, final_state


class FakeValueFunction(nnx.Module):

  def initial_state(self, batch_size: int, rngs: nnx.Rngs) -> RecurrentState:
    del batch_size, rngs
    return ()

  def loss(self, frames: data.Frames, initial_state, discount, **_):
    del discount

    outputs = ValueOutputs(
        returns=jnp.zeros_like(frames.reward),
        loss=jnp.array(0.0),
        advantages=jnp.zeros_like(frames.reward),
        metrics={},
    )

    return outputs, initial_state
