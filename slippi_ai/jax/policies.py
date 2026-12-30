import dataclasses
from typing import Optional, Tuple
import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx

from slippi_ai.jax import offline_rl as hal
from slippi_ai.jax.experimental import demo_source, future, movement, multi_awr

from slippi_ai.jax.controller_heads import (
    FrameSkipAutoRegressive,
    ControllerHead,
    DistanceOutputs,
    SampleOutputs,
    ControllerType,
)
from slippi_ai.jax import embed, networks, jax_utils, opponent_pooling as opponent_pooling_lib
from slippi_ai.jax import win_probability as win_lib
from slippi_ai import data, types, utils
from slippi_ai.policy_types import Platform
from slippi_ai.types import S

Array = jax.Array
RecurrentState = networks.RecurrentState


class UnrollOutputs(tp.NamedTuple, tp.Generic[S, ControllerType]):
  log_probs: Array  # [T, B]
  distances: DistanceOutputs[ControllerType]  # Struct of [T, B]
  final_state: RecurrentState  # [B]
  metrics: dict  # mixed


class LogitUnrollOutputs(tp.NamedTuple, tp.Generic[ControllerType]):
  logits: ControllerType
  final_state: RecurrentState


class UnrollWithOutputs(tp.NamedTuple, tp.Generic[S, ControllerType]):
  imitation_loss: Array  # [T, B]
  distances: DistanceOutputs[ControllerType]  # Struct of [T, B]
  outputs: Array  # [T, B]
  final_state: RecurrentState  # [B]
  metrics: dict  # mixed

Rank1 = tuple[int]
Rank2 = tuple[int, int]

class Policy(nnx.Module, tp.Generic[ControllerType]):

  @property
  def platform(self) -> Platform:
    return Platform.JAX

  def __init__(
      self,
      network: networks.StateActionNetwork[ControllerType],
      controller_head: ControllerHead[ControllerType],
      delay: int = 0,
      win_probability: bool = False,
      rngs: nnx.Rngs | None = None,
      win_probability_state: bool = False,
      frame_skip: int = 1,
      offline_rl_config: hal.Config = hal.Config(),
      movement_loss_weight: float = 0.,
      movement_feedback: bool = False,
      decoder_source: bool = False,
      awr_trunk_gradient_scale: float = 0.,
  ):
    four = getattr(network, 'looped', False) and (delay, frame_skip) == (19, 4)
    if frame_skip < 1 or delay < 0 or (delay % frame_skip and not four):
      raise ValueError('delay must be a nonnegative multiple of positive frame_skip')
    if frame_skip > 1 and (
        not isinstance(controller_head, FrameSkipAutoRegressive) or win_probability):
      raise ValueError('Frameskip imitation requires its autoregressive head without win prediction')
    self.network = network
    self._controller_head = controller_head

    self._delay = delay
    self._frame_skip = frame_skip
    self.offline_rl = offline_rl_config
    if offline_rl_config.enabled and frame_skip != 6 and not (four and not offline_rl_config.return_conditioning):
      raise ValueError('HAL offline objectives require six-frame action chunks')
    if win_probability:
      self.win_head = win_lib.make_head(
          network.output_size, rngs or nnx.Rngs(0), win_probability_state)
    if awr_trunk_gradient_scale and not offline_rl_config.awr:
      raise ValueError('AWR trunk gradients require an AWR head')
    self.awr_head = (hal.ValueHead(
        network.output_size, rngs or nnx.Rngs(0), awr_trunk_gradient_scale)
        if offline_rl_config.awr else None)
    if offline_rl_config.return_conditioning:
      controller_head.enable_return_conditioning(rngs or nnx.Rngs(0))
    if movement_feedback and not movement_loss_weight:
      raise ValueError('Movement feedback requires movement supervision')
    self.future_head = None
    self.latent_head = None
    self.outcome_head = None
    self.movement_loss_weight = movement_loss_weight
    self.movement_feedback = movement_feedback
    if decoder_source and (not getattr(network, 'looped', False)
                           or (delay, frame_skip) != (18, 6)
                           or movement_feedback or offline_rl_config.return_conditioning):
      raise ValueError('Decoder source requires the untagged 18/6 looped setup')
    self.decoder_source = demo_source.DecoderSource(network.output_size) if decoder_source else None
    if movement_loss_weight:
      if frame_skip <= 1 or not 0 < movement_loss_weight < float('inf'):
        raise ValueError('Movement prediction needs positive weight and action chunks')
      movement_rngs = rngs or nnx.Rngs(0)
      self.movement_head = movement.Head(network.output_size, movement_rngs, movement_feedback)
      if movement_feedback:
        self.guidance = movement.Feedback(network.output_size, movement_rngs)

  def guided_output(self, hidden, game, profile):
    features = movement.observed_features(game)
    logits = self.movement_head(hidden, features, profile)
    return self.guidance(hidden, game, features, logits), logits

  @property
  def delay(self) -> int:
    return self._delay

  @property
  def frame_skip(self) -> int:
    return self._frame_skip

  @property
  def teammate_name_conditioning(self) -> bool:
    return getattr(self.network, 'teammate_name_conditioning', False)

  @property
  def controller_head(self) -> ControllerHead[ControllerType]:
    return self._controller_head

  def encode_game(self, game: data.Game) -> data.Game:
    return self.network.encode_game(game)

  def encode_state_action(self, state_action):
    """Encode raw replay rows before aligning them into decisions."""
    if self.frame_skip == 1:
      return self.network.encode(state_action)
    return state_action._replace(
        state=self.network.encode_game(state_action.state),
        action=self.controller_head.controller_embedding.from_state(state_action.action))

  def initial_state(self, batch_size: networks.Shape, rngs: tp.Optional[nnx.Rngs] = None) -> RecurrentState:
    if rngs is None:
      rngs = nnx.Rngs(0)
    return self.network.initial_state(batch_size, rngs)

  def unroll(
      self,
      frames: data.Frames[S, ControllerType],
      initial_state: RecurrentState,
  ) -> UnrollOutputs[S, ControllerType]:
    """Computes prediction loss on a batch of frames.

    Assumes that actions and rewards are delayed, and that one extra
    "overlap" frame is tacked on at the end.

    Args:
      frames: Time-major batch of states, actions, and rewards.
      initial_state: Batch of initial recurrent states.
      discount: Per-frame discount factor for returns.
    """
    if self.frame_skip > 1:
      raise ValueError('Per-frame unroll is unsupported for frame-skipped policies')
    inputs = utils.map_nt(lambda t: t[:-1], frames.state_action)
    outputs, final_state = self.network.unroll(
        inputs, frames.is_resetting[:-1], initial_state)

    # Predict next action.
    action = frames.state_action.action
    prev_action = jax.tree.map(lambda t: t[:-1], action)
    next_action = jax.tree.map(lambda t: t[1:], action)

    distance_outputs = self._controller_head.distance(
        outputs, prev_action, next_action)
    distances = distance_outputs.distance
    policy_loss = jax_utils.add_n(jax.tree.leaves(distances))
    log_probs = -policy_loss

    metrics = dict(
        loss=policy_loss,
        controller=types.nt_to_nest(distances),
    )

    return UnrollOutputs(
        log_probs=log_probs,
        distances=distance_outputs,
        final_state=final_state,
        metrics=metrics)

  def unroll_logits(
      self,
      frames: data.Frames[S, ControllerType],
      initial_state: RecurrentState,
  ) -> LogitUnrollOutputs[ControllerType]:
    if self.frame_skip > 1:
      raise ValueError('Per-frame unroll is unsupported for frame-skipped policies')
    inputs = utils.map_nt(lambda t: t[:-1], frames.state_action)
    outputs, final_state = self.network.unroll(
        inputs, frames.is_resetting[:-1], initial_state)

    action = frames.state_action.action
    prev_action = jax.tree.map(lambda t: t[:-1], action)
    next_action = jax.tree.map(lambda t: t[1:], action)
    logits = self._controller_head.logits(outputs, prev_action, next_action)

    return LogitUnrollOutputs(logits=logits, final_state=final_state)

  def imitation_loss(
      self,
      frames: data.Frames[Rank2, ControllerType],
      initial_state: RecurrentState,
      win_loss_weight: float = 1.0,
      win_trunk_gradient_scale: float = 0.0,
      awr_active=False,
      batch_axis=None,
      auxiliary_weight=None,
  ) -> tp.Tuple[Array, RecurrentState, dict]:
    # Let's say that delay is D and total unroll-length is U + D + 1 (overlap
    # is D + 1). Then the first trajectory has game states [0, U + D] and the
    # second trajectory has game states [U, 2U + D]. That means that we want to
    # use states [0, U-1] to predict actions [D + 1, U + D] (with previous
    # actions being [D, U + D - 1]). The final hidden state should be the one
    # preceding timestep U, meaning we compute it from game states [0, U-1]. We
    # will use game state U to bootstrap the value function.

    if self.frame_skip > 1:
      return self._imitation_block_loss(frames, initial_state, awr_active, batch_axis, auxiliary_weight)

    outcomes = frames.outcome
    action_valid = frames.action_valid
    state_action = frames.state_action
    # Includes "overlap" frame.
    unroll_length = state_action.state.stage.shape[0] - self._delay

    frames = data.Frames(
        state_action=data.StateAction(
            state=jax.tree.map(
                lambda t: t[:unroll_length], state_action.state),
            action=jax.tree.map(
                lambda t: t[self._delay:], state_action.action),
            name=state_action.name[self._delay:],
            teammate_name=jax.tree.map(lambda t: t[:unroll_length], state_action.teammate_name),
        ),
        is_resetting=frames.is_resetting[:unroll_length],
        # Only use rewards that follow actions.
        reward=frames.reward[self._delay:],
    )

    unroll_outputs = self.unroll_with_outputs(frames, initial_state)
    metrics = unroll_outputs.metrics

    loss = unroll_outputs.imitation_loss.astype(jnp.float32)
    if not isinstance(action_valid, tuple):
      valid_targets = action_valid[self._delay + 1:]
      loss = jnp.where(valid_targets, loss, 0.)
      metrics['loss'] = loss
      metrics['controller'] = jax.tree.map(
          lambda values: jnp.where(valid_targets, values, 0.), metrics['controller'])
      metrics['action_valid'] = valid_targets.astype(jnp.float32)
    if hasattr(self, 'win_head') and not isinstance(outcomes, tuple):
      labels = outcomes[:unroll_length - 1]
      valid = (labels >= 0) & (labels <= 1)
      labels = jnp.clip(labels, 0, 1)
      logits = win_lib.logits(
          self.win_head, unroll_outputs.outputs, win_trunk_gradient_scale,
          game=jax.tree.map(lambda x: x[:-1], frames.state_action.state))
      bce = jax.nn.softplus(logits) - labels * logits
      win_loss = jnp.where(valid, bce, 0)
      metrics['win'] = dict(
          loss=win_loss,
          brier=jnp.where(valid, jnp.square(jax.nn.sigmoid(logits) - labels), 0),
          valid=valid.astype(jnp.float32),
      )
      loss = loss + win_loss_weight * win_loss

    # All metrics and loss should have shape [T, B]
    return loss, metrics, unroll_outputs.final_state

  def _imitation_block_loss(self, frames, initial_state, awr_active, batch_axis, auxiliary_weight=None):
    skip = self.frame_skip
    state, action, name, teammate_name = frames.state_action
    total, batch = frames.is_resetting.shape
    unroll = total - self.delay - skip
    if unroll <= 0 or unroll % skip:
      raise ValueError('The game-frame unroll must be a positive multiple of frame_skip')

    # Observe the last row of each block. The previous action block is
    # already committed by the delay queue when that observation is made.
    observe = slice(skip - 1, unroll, skip)
    targets = slice(self.delay + skip, total)

    def blocks(start):
      return [jax.tree.map(lambda x: x[start+i:start+unroll:skip], action)
              for i in range(skip)]

    previous = blocks(self.delay)
    inputs = data.StateAction(
        state=jax.tree.map(lambda x: x[observe], state), action=previous, name=name[observe],
        teammate_name=jax.tree.map(lambda x: x[observe], teammate_name))
    resets = frames.is_resetting[:unroll].reshape(-1, skip, batch).any(axis=1)
    belief = None
    if getattr(self.network, 'looped', False):
      outputs, final_state, belief = self.network.training_outputs(frames, unroll, batch_axis)
    else:
      outputs, final_state = self.network.unroll(inputs, resets, initial_state)

    head = self.controller_head
    target_blocks = blocks(targets.start)
    controller = outputs
    if self.decoder_source is not None:
      controller = self.decoder_source(outputs, frames.generated_demo)
    forecast = None
    if self.movement_feedback:
      controller, forecast = self.guided_output(outputs, inputs.state, frames.movement_profile)
    if self.offline_rl.return_conditioning:
      labels = frames.offline_returns
      distances = head.distance_outputs(
          controller, previous, target_blocks, condition=(labels.near, labels.present))
    else:
      distances = head.distance_outputs(controller, previous, target_blocks)
    distances = jax.tree.map(
        lambda *xs: jnp.stack(xs, axis=1).reshape(unroll, batch).astype(jnp.float32),
        *(output.distance for output in distances))
    valid = (jnp.ones((unroll, batch), bool) if isinstance(frames.action_valid, tuple)
             else frames.action_valid[targets])
    distances = jax.tree.map(lambda x: jnp.where(valid, x, 0.), distances)
    loss = jax_utils.add_n(jax.tree.leaves(distances))
    metrics = dict(loss=loss, controller=types.nt_to_nest(distances),
                   action_valid=valid.astype(jnp.float32))
    if belief is not None:
      metrics['belief'] = belief
    if isinstance(self.awr_head, multi_awr.Head):
      prediction = self.awr_head(outputs, action)
      metrics['awr'] = multi_awr.objective(
          prediction, frames.offline_returns.full, valid, self.awr_head.moments[...], awr_active)
    elif self.awr_head is not None:
      loss, metrics['awr'] = hal.awr_objective(
          loss.reshape(-1, skip, batch), valid.reshape(-1, skip, batch),
          self.awr_head(outputs), frames.offline_returns.full, awr_active, batch_axis)
    if self.movement_loss_weight:
      auxiliary, metrics['movement'] = movement.objective(
          self.movement_head, outputs, frames, valid, self.delay, skip, batch_axis, forecast, auxiliary_weight)
      # Send a separate per-window term to the learner after all action weights.
      metrics['movement']['objective'] = auxiliary[None, :] * self.movement_loss_weight
    for key in ('future', 'latent', 'outcome'):
      predictor = getattr(self, key + '_head')
      if predictor is not None:
        auxiliary, metrics[key] = future.objective(
            predictor, self.network, outputs, frames, valid, self.delay, skip, batch_axis,
            auxiliary_weight)
        metrics[key]['objective'] = auxiliary[None, :] * getattr(self, key + '_loss_weight')
    return loss, metrics, final_state

  def unroll_with_outputs(
      self,
      frames: data.Frames[S, ControllerType],
      initial_state: RecurrentState,
  ) -> UnrollWithOutputs[S, ControllerType]:
    if self.frame_skip > 1:
      raise ValueError('Per-frame unroll is unsupported for frame-skipped policies')
    inputs = utils.map_nt(lambda t: t[:-1], frames.state_action)
    outputs, final_state = self.network.unroll(
        inputs, frames.is_resetting[:-1], initial_state)

    # Predict next action.
    action = frames.state_action.action
    prev_action = jax.tree.map(lambda t: t[:-1], action)
    next_action = jax.tree.map(lambda t: t[1:], action)

    distance_outputs = self._controller_head.distance(
        outputs, prev_action, next_action)
    distances = distance_outputs.distance
    policy_loss = jax_utils.add_n(jax.tree.leaves(distances))

    metrics = dict(
        loss=policy_loss,
        controller=types.nt_to_nest(distances),
    )

    return UnrollWithOutputs(
        imitation_loss=policy_loss,
        distances=distance_outputs,
        outputs=outputs,
        final_state=final_state,
        metrics=metrics,
    )

  def sample(
      self,
      rngs: nnx.Rngs,
      state_action: data.StateAction[S, ControllerType],
      initial_state: RecurrentState,
      is_resetting: Optional[Array] = None,
      **kwargs,
  ) -> tp.Tuple[SampleOutputs[ControllerType] | tuple[SampleOutputs[ControllerType], ...],
                RecurrentState]:
    if is_resetting is None:
      batch_size = (state_action.state[1].shape[1] if getattr(self.network, 'looped', False)
                    else state_action.state.stage.shape[0])
      is_resetting = jnp.zeros([batch_size], dtype=jnp.bool_)

    if self.frame_skip > 1:
      start = self.delay - self.frame_skip if getattr(self.network, 'looped', False) else 0
      previous_block = [
          jax.tree.map(lambda x: x[start + i], state_action.action) for i in range(self.frame_skip)]
      inputs = (state_action if getattr(self.network, 'looped', False)
                else state_action._replace(action=previous_block))
      output, final_state = self.network.step_with_reset(inputs, is_resetting, initial_state)
      if self.movement_feedback:
        output, _ = self.guided_output(
            output, state_action.state, kwargs.pop('movement_profile', None))
      if self.decoder_source is not None:
        source = kwargs.pop('demo_source', None)
        if source is None:
          raise ValueError('Select human or generated with demo_source')
        if isinstance(source, str):
          source = demo_source.generated(source)
        output = self.decoder_source(output, source)
      if self.offline_rl.return_conditioning:
        # None explicitly requests the unconditioned policy.
        desired = kwargs.pop('requested_return', self.offline_rl.inference_return)
        present = jnp.full(output.shape[:-1], desired is not None)
        value = jnp.full(output.shape[:-1], 0. if desired is None else desired, jnp.float32)
        kwargs['condition'] = (value, present)
      keep_features = kwargs.pop('return_features', False)
      samples = tuple(self.controller_head.sample(rngs, output, previous_block, **kwargs))
      return ((samples, output) if keep_features else samples), final_state

    output, final_state = self.network.step_with_reset(
        state_action, is_resetting, initial_state)

    prev_action = state_action.action
    next_action = self._controller_head.sample(
        rngs, output, prev_action, **kwargs)
    return next_action, final_state

  def multi_sample(
      self,
      rngs: nnx.Rngs,
      states: list[embed.Game[S]],  # time-indexed
      prev_action: ControllerType,  # only for first step
      name_code: int,
      initial_state: RecurrentState,
      **kwargs,
  ) -> Tuple[list[SampleOutputs[ControllerType]], RecurrentState]:
    if self.frame_skip > 1:
      raise ValueError('Use the frame-skipped agent to sample consecutive game frames')
    actions = []
    hidden_state = initial_state
    for game in states:
      state_action = data.StateAction[S, ControllerType](
          state=game,
          action=prev_action,
          name=name_code,
      )
      next_action, hidden_state = self.sample(
          rngs, state_action, hidden_state, **kwargs)
      actions.append(next_action)
      prev_action = next_action.controller_state

    return actions, hidden_state

  def build_agent(self, batch_size: int, **kwargs):
    from slippi_ai.jax import agents  # avoid circular import
    return agents.BasicAgent(self, batch_size, **kwargs)

  def get_state(self, to_numpy: bool = True):
    return jax_utils.get_module_state(self, to_numpy=to_numpy)

  def set_state(self, state):
    jax_utils.set_module_state(self, state)

@dataclasses.dataclass
class PolicyConfig:
  offline_rl: hal.Config = utils.field(hal.Config)
  train_value_head: bool = True
  delay: int = 0
  frame_skip: int = 1
  win_probability: bool = False
  win_probability_state: bool = False
  teammate_name_conditioning: bool = False
  hide_teammate: bool = False
  interaction_width: int = 0
  temporal_interactions: bool = False
  doubles_adapter_width: int = 0
  awr_trunk_gradient_scale: float = 0.
  multi_horizon_awr: bool = False
  movement_loss_weight: float = 0.
  movement_feedback: bool = False
  decoder_source: bool = False
  future_objective: str = ''
  future_loss_weight: float = 0.
  latent_loss_weight: float = 0.
  outcome_loss_weight: float = 0.
  opponent_pooling: opponent_pooling_lib.OpponentPoolingConfig = (
      utils.field(opponent_pooling_lib.OpponentPoolingConfig))
