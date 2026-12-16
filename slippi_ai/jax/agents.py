from collections import deque
import enum
import functools
import typing as tp

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai import utils, data, agents
from slippi_ai.types import Game, S
from slippi_ai.controller_lib import neutral_controller
from slippi_ai.data import StateAction
from slippi_ai.policy_types import Platform, SampleOutputs, ControllerType
from slippi_ai.jax import networks, policies, jax_utils

# Resetting one lane otherwise dispatches a separate kernel per action leaf.
_mask_reset = jax.jit(networks.where_pytree)


class DType(enum.Enum):
  FP32 = 'float32'
  FP16 = 'float16'
  BF16 = 'bfloat16'

  @property
  def dtype(self) -> jnp.dtype:
    return getattr(jnp, self.value)

  def is_default(self):
    return self is DType.FP32

class BasicAgent(agents.BasicAgent[ControllerType, policies.RecurrentState]):
  """Wraps a Policy to track hidden state."""

  @property
  def platform(self) -> Platform:
    return Platform.JAX

  def __init__(
      self,
      policy: policies.Policy[ControllerType],
      batch_size: int,
      name_code: tp.Union[int, tp.Sequence[int]],
      rngs: tp.Optional[nnx.Rngs] = None,
      seed: int = 0,
      sample_kwargs: dict = {},
      compile: bool = True,
      run_on_cpu: bool = False,
      pack_args: bool = False,
      functionalize: bool = False,
      dtype: str | DType = DType.FP32,
      teammate_name_code: int | tp.Sequence[int] = -1,
  ):
    self._policy = policy
    self._batch_size = batch_size
    self.set_name_code(name_code)
    self.set_teammate_name_code(teammate_name_code)
    self._compile = compile

    if run_on_cpu:
      raise NotImplementedError('run_on_cpu is not supported in JAX agents.')

    # The controller_head may discretize certain components of the action.
    # Agents only work with the discretized action space; you will need
    # to call `decode` on the action before sending it to Dolphin.
    default_controller = self._policy.controller_head.dummy_controller([batch_size])
    self._prev_controller = default_controller
    if policy.frame_skip > 1:
      neutral = policy.controller_head.controller_embedding.from_state(
          neutral_controller((batch_size,)))
      self._neutral_output = policy.controller_head.dummy_sample_outputs((batch_size,))._replace(
          controller_state=neutral)
      self._neutral_block = jax.tree.map(
          lambda x: jnp.broadcast_to(x, (policy.frame_skip, *x.shape)), neutral)
      self._prev_controller = self._neutral_block
      self._pending_actions = deque()
      self._reset_slots = np.zeros(batch_size, np.int32)
      self.chunk_context = None

    if rngs is None:
      rngs = nnx.Rngs(seed)

    def sample(
        policy: policies.Policy[ControllerType],
        /,
        rngs: nnx.Rngs,
        state_and_reset: tuple[Game, jax.Array],
        names: tuple[jax.Array, jax.Array | tuple],
        prev_action: ControllerType,
        prev_state: policies.RecurrentState,
    ):
      # Note: sample outputs are discretized by the controller_head.
      game, needs_reset, *forced = state_and_reset
      if len(forced) == 4:
        previous, previous_mask = forced[2:]
        prev_action = jax.tree.map(
            lambda old, recorded: jnp.where(previous_mask, recorded, old),
            prev_action, previous)
      state_action = StateAction(
          state=game,
          action=prev_action,
          name=names[0],
          teammate_name=names[1],
      )
      output, hidden = policy.sample(
          rngs, state_action, prev_state, needs_reset, **sample_kwargs)
      if forced:
        controller, mask = forced[:2]
        output = output._replace(controller_state=jax.tree.map(
            lambda chosen, recorded: jnp.where(mask, recorded, chosen),
            output.controller_state, controller))
      if policy.frame_skip > 1:
        block = jax.tree.map(lambda *xs: jnp.stack(xs), *(x.controller_state for x in output))
        return (output, block), hidden
      return output, hidden

    if isinstance(dtype, str):
      dtype = DType(dtype)
    self._dtype = dtype
    if policy.frame_skip > 1:
      self._neutral_output = jax.device_put(
          jax_utils.cast_floats_to_dtype(self._neutral_output, dtype.dtype))

    if dtype is not DType.FP32:
      sample = jax_utils.with_compute_dtype(sample, dtype.dtype)

    self._sample = functools.partial(sample, policy, rngs)

    if functionalize:
      self._jitted_sample = jax_utils.cached_functional_jit(
          sample, policy, rngs, donate_argnums=(5,))
    else:
      if pack_args:
        jitted_sample = jax_utils.packed_nnx_jit(
            sample, donate_argnums=(1, 5), pack_argnums=(2,))
      else:
        jitted_sample = jax_utils.nnx_jit(sample, donate_argnums=(1, 5))

      self._jitted_sample = jax_utils.cached_partial(
          jitted_sample, policy, rngs)

    def multi_sample(
        policy: policies.Policy[ControllerType],
        /,
        rngs: nnx.Rngs,
        states_and_resets: tuple[Game[S], jax.Array],  # time-major
        names: tuple[jax.Array, jax.Array | tuple],
        prev_action: ControllerType,  # only for first step
        initial_state: policies.RecurrentState,
    ) -> tuple[list[SampleOutputs[ControllerType]], policies.RecurrentState]:

      @nnx.scan(in_axes=(0, 0, 0, nnx.Carry), out_axes=(0, nnx.Carry))
      def scan_fn(
          rngs: nnx.Rngs,
          state_and_reset: tuple[Game, jax.Array],
          current_names: tuple[jax.Array, jax.Array | tuple],
          prev_action_and_state: tuple[ControllerType, policies.RecurrentState],
      ) -> tuple[SampleOutputs[ControllerType], tuple[ControllerType, policies.RecurrentState]]:
        prev_action, prev_state = prev_action_and_state
        sample_outputs, new_state = sample(
            policy, rngs, state_and_reset, current_names, prev_action, prev_state)
        return sample_outputs, (sample_outputs.controller_state, new_state)

      length = states_and_resets[1].shape[0]

      stacked_sample_outputs, (_, final_state) = scan_fn(
          rngs.fork(split=length), states_and_resets, names,
          (prev_action, initial_state))

      sample_outputs = [
          utils.map_nt(lambda t: t[i], stacked_sample_outputs)
          for i in range(length)
      ]

      return sample_outputs, final_state

    if dtype is not DType.FP32:
      multi_sample = jax_utils.with_compute_dtype(multi_sample, dtype.dtype)

    self._multi_sample = jax_utils.cached_partial(multi_sample, policy, rngs)

    if functionalize:
      self._jitted_multi_sample = jax_utils.cached_functional_jit(
          multi_sample, policy, rngs, donate_argnums=(5,))
    else:
      if pack_args:
        jitted_multi_sample = jax_utils.packed_nnx_jit(
            multi_sample, donate_argnums=(1, 5), pack_argnums=(2,))
      else:
        jitted_multi_sample = jax_utils.nnx_jit(multi_sample, donate_argnums=(1, 5))

      self._jitted_multi_sample = jax_utils.cached_partial(
          jitted_multi_sample, policy, rngs)

    self._jitted_recorded_sample = self._jitted_multi_sample
    if pack_args and not functionalize:
      # ArgPacker fixes its input layout on first use; recorded actions add
      # leaves, so they need their own packer while sharing policy/RNG state.
      self._jitted_recorded_sample = jax_utils.cached_partial(
          jax_utils.packed_nnx_jit(
              multi_sample, donate_argnums=(1, 5), pack_argnums=(2,)), policy, rngs)

    self._hidden_state = self._policy.initial_state(batch_size, rngs)
    if dtype is not DType.FP32:
      self._hidden_state = jax_utils.cast_floats_to_dtype(
          self._hidden_state, dtype.dtype)

  def hidden_state(self) -> policies.RecurrentState:
    """Returns the current hidden state."""
    # Return a copy for buffer donation.
    return jax.tree.map(jnp.copy, self._hidden_state)

  def _name_array(self, codes):
    if np.isscalar(codes):
      return np.full(self._batch_size, codes, dtype=data.NAME_DTYPE)
    codes = np.asarray(codes, dtype=data.NAME_DTYPE)
    if codes.shape != (self._batch_size,):
      raise ValueError(f'Name codes must have length batch_size={self._batch_size}')
    return codes.copy()

  def set_name_code(self, name_code: tp.Union[int, tp.Sequence[int]]):
    self._name_code = self._name_array(name_code)

  def set_teammate_name_code(self, name_code: int | tp.Sequence[int]):
    self.teammate_name_code = (
        self._name_array(name_code) if self._policy.teammate_name_conditioning else ())

  @property
  def name_code(self) -> np.ndarray[tuple[int], np.dtype[data.NAME_DTYPE]]:
    return self._name_code

  def warmup(self):
    """Warm up the agent by running a dummy step."""
    game = self._policy.network.dummy((self._batch_size,)).state
    needs_reset = np.full([self._batch_size], False)
    if self._policy.frame_skip == 1:
      self.step(game, needs_reset)
      return
    hidden = self.hidden_state()
    jax.block_until_ready(self._policy_step(game, needs_reset))
    self._hidden_state = hidden

  def dummy_sample_outputs(self, shape: tp.Sequence[int]) -> SampleOutputs[ControllerType]:
    outputs = self._policy.controller_head.dummy_sample_outputs(shape)
    return jax_utils.cast_floats_to_dtype(outputs, self._dtype.dtype)

  def step(
      self,
      game: Game,
      needs_reset: agents.BoolArray,
      startup=None,
      replay_block=None,
  ) -> SampleOutputs[ControllerType]:
    """Doesn't take into account delay."""
    sample_outputs = self.step_device(game, needs_reset, startup, replay_block)
    jax.copy_to_host_async(sample_outputs.controller_state)
    return sample_outputs

  def step_device(
      self,
      game: Game,
      needs_reset: agents.BoolArray,
      startup=None,
      replay_block=None,
  ) -> SampleOutputs[ControllerType]:
    """Sample an action and leave the output tree on device."""
    if self._policy.frame_skip == 1:
      output = self._policy_step(game, needs_reset)
      self._prev_controller = output.controller_state
      return output

    # On a mid-block reset, the new episode receives neutral inputs until
    # the next decision. Only the preceding slots belong to practice startup.
    skip = self._policy.frame_skip
    self._reset_slots[needs_reset] = skip - len(self._pending_actions)
    reset = self._reset_slots > 0
    if not self._pending_actions:
      if reset.any():
        block = self._neutral_block
        if startup is not None:
          controller, forced = startup
          scripted = (np.arange(skip)[:, None] < self._reset_slots) & forced
          block = _mask_reset(scripted, controller, block)
        self._prev_controller = _mask_reset(reset[None, :], block, self._prev_controller)
      if replay_block is not None:
        controller, selected = replay_block
        self._prev_controller = _mask_reset(selected, controller, self._prev_controller)
      self.chunk_context = (self._prev_controller, reset)
      outputs, self._prev_controller = self._policy_step(game, reset)
      self._pending_actions.extend(outputs)
      self._reset_slots.fill(0)
      return self._pending_actions.popleft()

    output = self._pending_actions.popleft()
    if reset.any():
      output = _mask_reset(reset, self._neutral_output, output)
    return output

  def _policy_step(self, game, needs_reset):
    game = self._policy.network.encode_game(game)
    sample_fn = self._jitted_sample if self._compile else self._sample
    outputs, self._hidden_state = sample_fn(
        (game, needs_reset), (self._name_code, self.teammate_name_code),
        self._prev_controller, self._hidden_state)
    return outputs

  def multi_step(
      self,
      states: list[tuple[Game, agents.BoolArray]],
  ) -> list[SampleOutputs[ControllerType]]:
    if self._policy.frame_skip > 1:
      return [self.step(game, reset) for game, reset in states]
    states_and_resets = [
        (self._policy.network.encode_game(game), needs_reset)
        for game, needs_reset in states
    ]
    return self.multi_step_encoded(jax_utils.fast_map(
        lambda *xs: np.stack(xs), *states_and_resets))

  def multi_step_encoded(
      self,
      states_and_resets: tuple[Game, agents.BoolArray],
      name_codes=None,
      teammate_name_codes=None,
  ) -> list[SampleOutputs[ControllerType]]:
    if self._policy.frame_skip > 1:
      raise ValueError('Use step or multi_step for frame-skipped actions')
    shape = states_and_resets[1].shape

    def time_major(codes, default):
      if codes is None:
        codes = np.broadcast_to(default, shape)
      if codes.shape != shape:
        raise ValueError('Batched name codes must have the same [time, batch] shape as resets')
      # CPU JAX can retain host storage while the caller refills its next chunk.
      return np.array(codes, copy=True)

    name_codes = time_major(name_codes, self._name_code)
    teammate_name_codes = (time_major(teammate_name_codes, self.teammate_name_code)
                           if self._policy.teammate_name_conditioning else ())
    # Keep hidden state and _prev_controller on device.
    multi_sample_fn = self._jitted_multi_sample if self._compile else self._multi_sample
    if self._compile and len(states_and_resets) > 2:
      multi_sample_fn = self._jitted_recorded_sample
    sample_outputs, self._hidden_state = multi_sample_fn(
        states_and_resets, (name_codes, teammate_name_codes),
        self._prev_controller, self._hidden_state)

    for output in sample_outputs:
      jax.copy_to_host_async(output.controller_state)

    self._prev_controller = sample_outputs[-1].controller_state

    return sample_outputs
