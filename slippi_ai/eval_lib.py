from __future__ import annotations

import contextlib
import os
import sys
import enum
import logging
import multiprocessing as mp
import threading, queue
from typing import Callable, Optional, Tuple, TYPE_CHECKING
import typing as tp

import numpy as np
import fancyflags as ff

import melee

from slippi_ai import observations
from slippi_ai import (
  dolphin, saving, data, utils, nametags, types
)
from slippi_ai.controller_lib import neutral_controller, ControllerSender
from slippi_ai.policy_types import SampleOutputs
from slippi_db.parse_libmelee import get_game

if TYPE_CHECKING:
  import tensorflow as tf
  from slippi_ai import embed, policies, tf_utils


def disable_gpus():
  os.environ['CUDA_VISIBLE_DEVICES'] = ''
  if 'tensorflow' in sys.modules:
    sys.modules['tensorflow'].config.set_visible_devices([], 'GPU')


Sample = Callable[
    [data.StateAction, tp.Any],
    Tuple[data.Action, tp.Any]]

def dummy_sample_outputs(
    controller_embedding: embed.Embedding[tp.Any, embed.Action],
    shape: tp.Sequence[int],
    legacy_controller_compat: bool = True,
):
  controller_state = (
      controller_embedding.dummy(shape)
      if legacy_controller_compat
      else controller_embedding.from_state(neutral_controller(shape)))
  return SampleOutputs(
      controller_state=controller_state,
      logits=controller_embedding.dummy_embedding(shape),
  )

class FakeAgent:

  def __init__(
      self,
      policy: policies.Policy,
      batch_size: int,
      multi_step_size: int = 1,
  ):
    del multi_step_size
    self._sample_outputs = dummy_sample_outputs(
        policy.controller_embedding, [batch_size])
    self._prev_controller = self._sample_outputs.controller_state
    self.hidden_state = policy.initial_state(batch_size)
    self._name_code = types.NAME_DTYPE(0)

  def step(
      self,
      game: embed.Game,
      needs_reset: np.ndarray
  ) -> SampleOutputs:
    del game, needs_reset
    return self._sample_outputs

  def multi_step(
      self,
      states: list[tuple[embed.Game, np.ndarray]],
  ) -> list[SampleOutputs]:
    return [self._sample_outputs] * len(states)

  def warmup(self):
    pass

class BasicAgent:
  """Wraps a Policy to track hidden state."""

  def __init__(
      self,
      policy: policies.Policy,
      batch_size: int,
      name_code: tp.Union[int, tp.Sequence[int]],
      sample_kwargs: dict | None = None,
      compile: bool = True,
      jit_compile: bool = False,
      run_on_cpu: bool = False,
      multi_step_size: int = 1,
      assume_game_is_from_state: bool = False,
      legacy_controller_compat: bool = True,
  ):
    import tensorflow as tf
    from slippi_ai import tf_utils

    sample_kwargs = {} if sample_kwargs is None else sample_kwargs
    self._policy = policy
    self._embed_controller = policy.controller_embedding
    self._batch_size = batch_size
    self.set_name_code(name_code)
    self._multi_step_size = int(multi_step_size) if multi_step_size else 1
    self._assume_game_is_from_state = bool(assume_game_is_from_state)

    # The controller_head may discretize certain components of the action.
    # Agents only work with the discretized action space; you will need
    # to call `decode` on the action before sending it to Dolphin.
    default_controller = (
        self._embed_controller.dummy([batch_size])
        if legacy_controller_compat
        else self._embed_controller.from_state(neutral_controller([batch_size])))
    self._prev_controller = default_controller

    def sample(
        state_action: embed.StateAction,
        prev_state: policies.RecurrentState,
        needs_reset: tf.Tensor,
    ) -> tuple[SampleOutputs, policies.RecurrentState]:
      return policy.sample(
          state_action, prev_state, needs_reset, **sample_kwargs)

    # IMPORTANT: multi_sample runs inside a tf.function, so its inputs are
    # tf.Tensors. tf_utils.packed_compile expects numpy arrays on the Python
    # side, so we must call an *unpacked* sample implementation from within
    # multi_sample. (A fuller optimization would pack multi_sample's *own*
    # inputs at the outer boundary; see note below.)
    sample_tf = sample

    def multi_sample(
        states: list[tuple[embed.Game, tf.Tensor]],  # time-indexed
        prev_action: embed.Action,  # only for first step
        initial_state: policies.RecurrentState,
        name_code: tf.Tensor,  # [B]
    ) -> Tuple[list[SampleOutputs], policies.RecurrentState]:
      actions: list[SampleOutputs] = []
      hidden_state = initial_state
      for game, needs_reset in states:
        state_action = data.StateAction(
            state=game,
            action=prev_action,
            name=name_code,
        )
        next_action, hidden_state = sample_tf(
            state_action, hidden_state, needs_reset)
        actions.append(next_action)
        prev_action = next_action.controller_state

      return actions, hidden_state

    if run_on_cpu:
      if jit_compile and tf.config.list_physical_devices('GPU'):
        raise UserWarning("jit compilation may ignore run_on_cpu")
      sample = tf_utils.run_on_cpu(sample)
      sample_tf = sample
      multi_sample = tf_utils.run_on_cpu(multi_sample)

    if compile:
      compile_fn = tf.function(jit_compile=jit_compile, autograph=False)
      if self._multi_step_size > 1:
        # Pack multi-step inputs to avoid converting thousands of small numpy
        # arrays into tf.Tensors at the Python boundary (especially painful
        # when items are enabled).
        multi_sample = tf_utils.packed_compile(
            multi_sample,
            self.multi_sample_signature(self._multi_step_size),
            jit_compile=jit_compile,
            autograph=False,
        )
      else:
        multi_sample = compile_fn(multi_sample)

      # Packing significantly speeds up single-step inference, particularly
      # when items are enabled (lots of small input arrays).
      sample = tf_utils.packed_compile(
          sample,
          self.sample_signature(),
          jit_compile=jit_compile,
          autograph=False,
      )

    self._sample = sample
    self._multi_sample = multi_sample

    self.hidden_state = self._policy.initial_state(batch_size)

  def sample_signature(self) -> tf_utils.Signature:
    from slippi_ai import tf_utils

    dummy_state_action = self._policy.embed_state_action.dummy([self._batch_size])
    dummy_state_action = utils.map_nt(
        lambda x: tf_utils.ArraySpec(
            shape=x.shape,
            dtype=x.dtype,
        ), dummy_state_action)

    # Don't pack action and prev_state as they are already Tensors.
    dummy_state_action = dummy_state_action._replace(action=None)
    prev_state = None

    needs_reset = tf_utils.ArraySpec(
        shape=(self._batch_size,),
        dtype=np.dtype('bool'),
    )

    return (dummy_state_action, prev_state, needs_reset)

  def multi_sample_signature(self, num_steps: int) -> tf_utils.Signature:
    from slippi_ai import tf_utils

    dummy_game = self._policy.embed_game.dummy([self._batch_size])
    dummy_game = utils.map_nt(
        lambda x: tf_utils.ArraySpec(
            shape=x.shape,
            dtype=x.dtype,
        ),
        dummy_game,
    )
    needs_reset = tf_utils.ArraySpec(
        shape=(self._batch_size,),
        dtype=np.dtype('bool'),
    )
    states = [(dummy_game, needs_reset)] * int(num_steps)

    # Don't pack prev_action / initial_state as they are already Tensors.
    prev_action = None
    initial_state = None
    name_code = tf_utils.ArraySpec(
        shape=(self._batch_size,),
        dtype=np.dtype(types.NAME_DTYPE),
    )
    return (states, prev_action, initial_state, name_code)

  def set_name_code(self, name_code: tp.Union[int, tp.Sequence[int]]):
    if isinstance(name_code, int):
      name_code = [name_code] * self._batch_size
    elif len(name_code) != self._batch_size:
      raise ValueError(f'name_code list must have length batch_size={self._batch_size}')
    self._name_code = np.array(name_code, dtype=types.NAME_DTYPE)

  def warmup(self):
    """Warm up the agent by running a dummy step."""
    game = self._policy.embed_game.dummy([self._batch_size])
    needs_reset = np.full([self._batch_size], False)
    self.step(game, needs_reset)

  def step(
      self,
      game: embed.Game,
      needs_reset: np.ndarray
  ) -> SampleOutputs:
    """Doesn't take into account delay."""
    if not self._assume_game_is_from_state:
      game = self._policy.embed_game.from_state(game)
    state_action = data.StateAction(
        state=game,
        action=self._prev_controller,
        name=self._name_code,
    )

    # Keep hidden state and _prev_controller on device.
    sample_outputs: SampleOutputs
    try:
      sample_outputs, self.hidden_state = self._sample(
          state_action, self.hidden_state, needs_reset)
    except Exception:
      if not self._assume_game_is_from_state:
        raise
      # Inputs weren't in the expected dtype/shape structure; fall back to
      # embed_game.from_state for compatibility.
      state_action = state_action._replace(
          state=self._policy.embed_game.from_state(game))
      sample_outputs, self.hidden_state = self._sample(
          state_action, self.hidden_state, needs_reset)
    self._prev_controller = sample_outputs.controller_state

    return utils.map_single_structure(lambda t: t.numpy(), sample_outputs)

  def multi_step(
      self,
      states: list[tuple[embed.Game, np.ndarray]],
  ) -> list[SampleOutputs]:
    if not self._assume_game_is_from_state:
      states = [
          (self._policy.embed_game.from_state(game), needs_reset)
          for game, needs_reset in states
      ]

    # Keep hidden state and _prev_controller on device.
    sample_outputs: list[SampleOutputs]
    try:
      sample_outputs, self.hidden_state = self._multi_sample(
          states, self._prev_controller, self.hidden_state, self._name_code)
    except Exception:
      if not self._assume_game_is_from_state:
        raise
      # Fall back to embed_game.from_state for compatibility.
      cast_states = [
          (self._policy.embed_game.from_state(game), needs_reset)
          for game, needs_reset in states
      ]
      sample_outputs, self.hidden_state = self._multi_sample(
          cast_states, self._prev_controller, self.hidden_state, self._name_code)
    self._prev_controller = sample_outputs[-1].controller_state

    return utils.map_single_structure(lambda t: t.numpy(), sample_outputs)

  def step_unbatched(
      self,
      game: embed.Game,
      needs_reset: bool
  ) -> SampleOutputs:
    import tensorflow as tf

    assert self._batch_size == 1
    batched_game = tf.nest.map_structure(
        lambda x: tf.expand_dims(x, 0), game)
    batched_needs_reset = np.array([needs_reset])
    batched_action = self.step(batched_game, batched_needs_reset)
    return tf.nest.map_structure(lambda x: x.item(), batched_action)

def build_basic_agent(
    policy: policies.Policy,
    batch_size: int,
    fake: bool = False,
    **kwargs,
) -> tp.Union[FakeAgent, BasicAgent]:
  if fake:
    return FakeAgent(policy, batch_size)
  return BasicAgent(policy, batch_size, **kwargs)

class DelayedAgent:
  """Wraps a BasicAgent with delay."""

  def __init__(
      self,
      state: dict,
      batch_size: int,
      console_delay: int = 0,
      batch_steps: int = 0,
      legacy_controller_compat: bool = True,
      **agent_kwargs,
  ):
    self.observation_filter = observations.ObservationFilter(
        observations.config_from_checkpoint(state['config']))
    policy = saving.load_policy_from_state(state)

    self._batch_steps = batch_steps
    self._input_queue = []

    self._agent = build_basic_agent(
        policy=policy,
        batch_size=batch_size,
        multi_step_size=self.batch_steps,
        legacy_controller_compat=legacy_controller_compat,
        **agent_kwargs)
    self.warmup = self._agent.warmup
    self._policy = policy
    self.embed_controller = policy.controller_embedding

    if console_delay > policy.delay:
      raise ValueError(
          f'console delay ({console_delay}) must be <='
          f' policy delay ({policy.delay})')

    self.delay = policy.delay - console_delay
    self.dummy_sample_outputs = dummy_sample_outputs(
        self.embed_controller,
        [batch_size],
        legacy_controller_compat=legacy_controller_compat)
    self._reset_delay_queue()

    # TODO: put this in the BasicAgent?
    self.step_profiler = utils.Profiler(burnin=1)

  @property
  def policy(self):
    return self._policy

  @property
  def batch_steps(self) -> int:
    return self._batch_steps or 1

  @property
  def hidden_state(self):
    return self._agent.hidden_state

  @property
  def name_code(self):
    return self._agent._name_code

  def step(
      self,
      game: embed.Game,
      needs_reset: np.ndarray
  ) -> SampleOutputs:
    """Synchronous agent step."""
    self.push(game, needs_reset)
    delayed_controller = self.pop()
    return delayed_controller

  def step_undelayed(
      self,
      game: embed.Game,
      needs_reset: np.ndarray,
  ) -> SampleOutputs:
    """Sample immediately when the caller already supplied delayed observations."""
    game = self.observation_filter.filter(game, needs_reset)
    with self.step_profiler:
      return self._agent.step(game, needs_reset)

  def _reset_delay_queue(self):
    self._output_queue: utils.PeekableQueue[SampleOutputs] = utils.PeekableQueue()
    for _ in range(self.delay):
      self._output_queue.put(self.dummy_sample_outputs)
    self.pop = self._output_queue.get
    self.peek_n = self._output_queue.peek_n

  # Present the same interface as the async agent.
  def push(self, game: embed.Game, needs_reset: np.ndarray):
    game = self.observation_filter.filter(game, needs_reset)
    if self._batch_steps == 0:
      with self.step_profiler:
        sampled_controller = self._agent.step(game, needs_reset)
      self._output_queue.put(sampled_controller)
      return game

    self._input_queue.append((game, needs_reset))
    if len(self._input_queue) == self._batch_steps:
      with self.step_profiler:
        sample_outputs = self._agent.multi_step(self._input_queue)
      for output in sample_outputs:
        self._output_queue.put(output)
      self._input_queue = []
    return game

  @contextlib.contextmanager
  def run(self):
    """For compatibility with the async agent."""
    yield self

  def start(self):
    """For compatibility with the async agent."""

  def stop(self):
    """For compatibility with the async agent."""


class ThreadedDelayedAgent(DelayedAgent):
  """Runs one delayed agent's inference on a background thread."""

  _STOP = object()

  def __init__(
      self,
      *args,
      inference_lock=None,
      **kwargs,
  ):
    super().__init__(*args, **kwargs)
    self._inference_lock = inference_lock
    self._input_queue = queue.Queue()
    self._worker_thread: Optional[threading.Thread] = None

  def start(self):
    if self._worker_thread is not None:
      raise RuntimeError('ThreadedDelayedAgent is already started.')
    self._worker_thread = threading.Thread(
        target=self._run_worker,
        name='DelayedAgentInference',
        daemon=True,
    )
    self._worker_thread.start()

  def stop(self):
    worker = self._worker_thread
    if worker is None:
      return
    if worker.is_alive():
      self._input_queue.put(self._STOP)
      worker.join(timeout=10)
    if worker.is_alive():
      logging.error('Timed out stopping threaded delayed-agent inference.')
    self._worker_thread = None

  def push(self, game: embed.Game, needs_reset: np.ndarray):
    if self._worker_thread is None:
      raise RuntimeError('ThreadedDelayedAgent must be started before use.')
    game = self.observation_filter.filter(game, needs_reset)
    self._input_queue.put((game, needs_reset))
    return game

  def step(
      self,
      game: embed.Game,
      needs_reset: np.ndarray,
  ) -> SampleOutputs:
    self.push(game, needs_reset)
    output = self.pop()
    if isinstance(output, BaseException):
      raise output
    return output

  def step_undelayed(
      self,
      game: embed.Game,
      needs_reset: np.ndarray,
  ) -> SampleOutputs:
    if self._worker_thread is not None:
      raise RuntimeError(
          'step_undelayed cannot run while threaded inference is active.')
    return super().step_undelayed(game, needs_reset)

  def _run_worker(self):
    try:
      while True:
        inputs = []
        num_inputs = self._batch_steps or 1
        for _ in range(num_inputs):
          item = self._input_queue.get()
          if item is self._STOP:
            return
          inputs.append(item)

        lock = self._inference_lock or contextlib.nullcontext()
        with lock:
          with self.step_profiler:
            if self._batch_steps:
              outputs = self._agent.multi_step(inputs)
            else:
              game, needs_reset = inputs[0]
              outputs = [self._agent.step(game, needs_reset)]
        for output in outputs:
          self._output_queue.put(output)
    except BaseException as exc:
      self._output_queue.put(exc)


def _sample_outputs_to_numpy(sample_outputs: SampleOutputs) -> SampleOutputs:
  return utils.map_single_structure(np.asarray, sample_outputs)


class JaxDelayedAgent:
  """DelayedAgent-compatible wrapper using the JAX policy implementation."""

  def __init__(
      self,
      state: dict,
      batch_size: int,
      console_delay: int = 0,
      batch_steps: int = 0,
      legacy_controller_compat: bool = True,
      name_code: tp.Union[int, tp.Sequence[int]] = 0,
      sample_kwargs: dict | None = None,
      compile: bool = True,
      pack_args: bool = True,
      jit_compile: bool = False,
      jax_param_dtype: str = 'float32',
      teammate_name_code: int | tp.Sequence[int] = -1,
      seed: int = 0,
      fake: bool = False,
      async_inference: bool = False,
      policy=None,
      opponent_pool=None,
      movement_profile: str | tp.Sequence[str] | None = None,
      rollout_packer=None,
      **agent_kwargs,
  ):
    sample_kwargs = {} if sample_kwargs is None else sample_kwargs
    if fake:
      raise ValueError('fake agents are not supported with platform="jax"')
    if async_inference:
      raise ValueError('async_inference is not supported with platform="jax"')
    if jit_compile:
      logging.info('Ignoring jit_compile=True for JAX inference; JAX uses jit.')
    agent_kwargs.pop('run_on_cpu', None)
    unsupported = set(agent_kwargs)
    if unsupported:
      raise ValueError(
          f'Unsupported JAX agent kwargs: {sorted(unsupported)}')

    from slippi_ai.jax import agents as jax_agents
    from slippi_ai.jax import jax_utils
    from slippi_ai.jax import tf_checkpoint

    self.observation_filter = observations.ObservationFilter(
        observations.config_from_checkpoint(state['config']),
        require_timing=state['config'].get('embed', {}).get('player', {}).get('with_timing', False),
        require_status=state['config'].get('embed', {}).get('player', {}).get('with_status', False))
    if policy is None:
      policy = tf_checkpoint.load_policy_from_tf_state(
          state, param_dtype='float32')

    self._batch_steps = batch_steps
    self._map_fn = jax_utils.fast_map
    self._input_buffers = None
    self._forced_buffers = None
    self._forced_compiled = False
    self._input_index = 0
    self.movement_profiles = ()
    if getattr(policy, 'movement_feedback', False):
      from slippi_ai.jax.experimental.movement import PROFILES
      profiles = ([movement_profile] * batch_size if isinstance(movement_profile, str)
                  else list(movement_profile) if movement_profile is not None else [])
      if len(profiles) != batch_size or any(p not in PROFILES for p in profiles):
        raise ValueError(f'Select a movement_profile per seat from {PROFILES}')
      self.movement_profiles = tuple(profiles)
      codes = np.asarray([PROFILES.index(p) for p in profiles], dtype=np.int32)
      sample_kwargs = dict(sample_kwargs, movement_profile=codes)
    elif movement_profile is not None:
      raise ValueError('This checkpoint has no selectable movement profile')
    self._agent = jax_agents.BasicAgent(
        policy=policy,
        batch_size=batch_size,
        name_code=name_code,
        teammate_name_code=teammate_name_code,
        seed=seed,
        sample_kwargs=sample_kwargs,
        compile=compile,
        pack_args=pack_args,
        rollout_packer=rollout_packer,
        dtype=jax_param_dtype,
        opponent_pool=opponent_pool,
    )
    self.warmup = self._agent.warmup
    self._policy = policy
    self.embed_controller = policy.controller_head.controller_embedding
    self.mask_reset_logits = True
    if policy.frame_skip > 1:
      if batch_steps:
        raise ValueError('Frame-skipped checkpoints currently use unbatched delayed inference')
      legacy_controller_compat = False
    if legacy_controller_compat:
      self._agent._prev_controller = self.embed_controller.dummy([batch_size])

    if console_delay > policy.delay:
      raise ValueError(
          f'console delay ({console_delay}) must be <='
          f' policy delay ({policy.delay})')

    self.delay = policy.delay - console_delay
    self._output_queue: utils.PeekableQueue[SampleOutputs] = utils.PeekableQueue()

    self.dummy_sample_outputs = dummy_sample_outputs(
        self.embed_controller,
        [batch_size],
        legacy_controller_compat=legacy_controller_compat)
    self.dummy_sample_outputs = self.dummy_sample_outputs._replace(
        logits=utils.map_nt(
            lambda x: x.astype(jax_agents.DType(jax_param_dtype).dtype),
            self.dummy_sample_outputs.logits))
    self._reset_delay_queue()

    self.step_profiler = utils.Profiler(burnin=1)

  @property
  def policy(self):
    return self._policy

  @property
  def batch_steps(self) -> int:
    return self._batch_steps or 1

  @property
  def hidden_state(self):
    hidden_state = self._agent.hidden_state
    return hidden_state() if callable(hidden_state) else hidden_state

  @property
  def name_code(self):
    return self._agent.name_code

  def set_name_code(self, name_code: tp.Union[int, tp.Sequence[int]]):
    self._agent.set_name_code(name_code)

  def set_teammate_name_code(self, name_code: int | tp.Sequence[int]):
    self._agent.set_teammate_name_code(name_code)

  @property
  def chunk_context(self):
    return self._agent.chunk_context

  def step(
      self,
      game: embed.Game,
      needs_reset: np.ndarray
  ) -> SampleOutputs:
    self.push(game, needs_reset)
    return self.pop()

  def step_undelayed(
      self,
      game: embed.Game,
      needs_reset: np.ndarray,
  ) -> SampleOutputs:
    game = self.observation_filter.filter(game, needs_reset)
    with self.step_profiler:
      return _sample_outputs_to_numpy(self._agent.step(game, needs_reset))

  def _reset_delay_queue(self):
    self._output_queue: utils.PeekableQueue[SampleOutputs] = utils.PeekableQueue()
    for _ in range(self.delay):
      self._output_queue.put(self.dummy_sample_outputs)
    if self.policy.frame_skip > 1:
      self._queue_head = 0
      self._reset_before = np.zeros(len(self.name_code), np.int64)
      self.pop = self._pop_chunk_action
      self.peek_n = self._peek_chunk_actions
    else:
      self.pop = self._output_queue.get
      self.peek_n = self._output_queue.peek_n

  def _mask_chunk_action(self, index, action):
    reset = index < self._reset_before
    if not np.any(reset):
      return action
    def mask(neutral, previous):
      return np.where(
          reset.reshape(reset.shape + (1,) * (previous.ndim - reset.ndim)),
          neutral, previous)

    if self.mask_reset_logits:
      return self._map_fn(mask, self.dummy_sample_outputs, action)
    return action._replace(controller_state=self._map_fn(
        mask, self.dummy_sample_outputs.controller_state, action.controller_state))

  def queued_controller(self, offset):
    """Undecoded input for a reset-aware worker, without advancing the actor."""
    if not 0 <= offset < self.delay:
      raise ValueError('Input must already be committed')
    return self._output_queue.peek_n(offset + 1)[-1].controller_state

  def pop_queued_action(self, needs_reset):
    """Consume an already decided input before computing this frame's prediction.

    Called once immediately before push, only by positive-delay chunk actors.
    On reset the discard boundary is identical in either order, since popping
    increments the head and decreases the queue length by the same amount.
    """
    if self.delay <= 0 or self.policy.frame_skip <= 1:
      raise ValueError('An early pop requires a delayed chunk policy')
    self._invalidate_queue(needs_reset)
    return self._pop_chunk_action()

  def _invalidate_queue(self, needs_reset):
    if np.any(needs_reset):
      self._reset_before[needs_reset] = self._queue_head + self._output_queue.qsize()

  def _pop_chunk_action(self):
    action = self._output_queue.get()
    output = self._mask_chunk_action(self._queue_head, action)
    self._queue_head += 1
    return output

  def _peek_chunk_actions(self, n):
    return [self._mask_chunk_action(i, action) for i, action in enumerate(
        self._output_queue.peek_n(n), self._queue_head)]

  def push(self, game: embed.Game, needs_reset: np.ndarray, forced=None, startup=None, replay_block=None):
    game = self.observation_filter.filter(game, needs_reset)
    return self.push_filtered(game, needs_reset, forced, startup, replay_block)

  def push_observation_page(self, frames, tick: int, stride: int):
    """Submit a fixed-start evaluation page after the early queue pops."""
    if self._batch_steps or self.delay < stride or self.policy.frame_skip <= 1:
      raise ValueError('Observation pages require a delayed chunk actor')
    if self._queue_head != tick + stride:
      raise ValueError('Expected one early pop per simulated frame')
    if not tick:
      self._invalidate_queue(np.ones(len(self.name_code), bool))
    with self.step_profiler:
      for output in self._agent.step_page(frames, tick, stride):
        self._output_queue.put(output)

  def push_filtered(self, game, needs_reset, forced=None, startup=None, replay_block=None, observed=None):
    """Accept an already filtered frame, or just the reset between chunk decisions."""
    if forced is not None and self._batch_steps == 0:
      raise ValueError("Forced replay inputs require batched JAX inference")
    if self._batch_steps == 0:
      with self.step_profiler:
        sampled_controller = self._agent.step(
            game, needs_reset, startup=startup, replay_block=replay_block, observed=observed)
      if self.policy.frame_skip > 1:
        self._invalidate_queue(needs_reset)
      self._output_queue.put(sampled_controller)
      return game

    # Names are observation-time inputs: a buffered inference chunk can span
    # several games with different conditioning in the same batch lane.
    inputs = (self._policy.network.encode_game(game), needs_reset,
              self.name_code, self._agent.teammate_name_code)
    if self._input_buffers is None:
      self._input_buffers = self._map_fn(
          lambda x: np.empty((self._batch_steps, *x.shape), x.dtype), inputs)
    self._map_fn(
        lambda dst, src: np.copyto(dst[self._input_index], src),
        self._input_buffers, inputs)
    if forced is not None:
      if self._forced_buffers is None:
        self._forced_buffers = self._map_fn(
            lambda x: np.zeros((self._batch_steps, *x.shape), x.dtype), forced)
      for i in range(0, len(forced), 2):
        self._forced_buffers[i + 1][self._input_index] = forced[i + 1]
        if np.any(forced[i + 1]):
          self._map_fn(lambda dst, src: np.copyto(dst[self._input_index], src),
                       self._forced_buffers[i], forced[i])
    elif self._forced_buffers is not None:
      for mask in self._forced_buffers[1::2]:
        mask[self._input_index] = False
    self._input_index += 1
    if self._input_index == self._batch_steps:
      inputs = self._input_buffers[:2]
      if self._forced_buffers is not None and (
          not self._forced_compiled or any(np.any(mask) for mask in self._forced_buffers[1::2])):
        # Compile recorded inference once at startup, then use ordinary
        # inference for batches with no recorded actions.
        inputs += self._forced_buffers
        self._forced_compiled = True
      with self.step_profiler:
        sample_outputs = self._agent.multi_step_encoded(
            inputs, name_codes=self._input_buffers[2],
            teammate_name_codes=self._input_buffers[3])
      for output in sample_outputs:
        self._output_queue.put(output)
      self._input_index = 0

    return game

  @contextlib.contextmanager
  def run(self):
    yield self

  def start(self):
    """For compatibility with the async agent."""

  def stop(self):
    """For compatibility with the async agent."""


def _run_agent_mp(
    state: dict,
    batch_size: int,
    agent_kwargs: dict,
    state_queue: mp.Queue,
    controller_queue: mp.Queue,
    batch_steps: int,  # number of timesteps to process at a time
):
  policy = saving.load_policy_from_state(state)
  agent = build_basic_agent(
      policy=policy,
      batch_size=batch_size,
      multi_step_size=(batch_steps or 1),
      **agent_kwargs
  )

  while batch_steps == 0:
    next_item: Optional[tuple[embed.Game, bool]] = state_queue.get()
    if next_item is None:
      return
    game, needs_reset = next_item
    sampled_controller = agent.step(game, needs_reset)
    controller_queue.put(sampled_controller)

  while batch_steps > 0:
    states = []
    for _ in range(batch_steps):
      next_item: Optional[tuple[embed.Game, bool]] = state_queue.get()
      if next_item is None:
        return
      states.append(next_item)

    sampled_controllers = agent.multi_step(states)

    for controller in sampled_controllers:
      controller_queue.put(controller)

def _run_agent_mp_wrapper(*args, **kwargs):
  try:
    _run_agent_mp(*args, **kwargs)
  except KeyboardInterrupt:
    # Exit gracefully on keyboard interrupt
    pass

class AsyncDelayedAgent:

  def __init__(
      self,
      state: dict,
      batch_size: int,
      console_delay: int = 0,
      batch_steps: int = 0,
      legacy_controller_compat: bool = True,
      **agent_kwargs,
  ):
    self.observation_filter = observations.ObservationFilter(
        observations.config_from_checkpoint(state['config']))
    self._state = state
    self._batch_size = batch_size
    self._batch_steps = batch_steps
    self._agent_kwargs = dict(
        agent_kwargs,
        legacy_controller_compat=legacy_controller_compat)

    config = state['config']
    policy_delay = config['policy']['delay']
    from slippi_ai import embed

    self.embed_controller = embed.get_controller_embedding(
        **config['embed']['controller'])

    self.delay = policy_delay - console_delay
    if self.delay < 0:
      raise ValueError(
          f"Console delay ({console_delay}) cannot exceed policy delay ({policy_delay})."
      )

    # We create separate multiprocessing queues for input (state) and output (controllers).
    self._state_queue = mp.Queue()
    self._controller_queue = mp.Queue()

    # This queue holds the final delayed frames in the parent (in memory).
    self._output_delay_queue = utils.PeekableQueue[SampleOutputs](q=self._controller_queue)

    # Fill the initial "delay queue" with dummy frames
    self.dummy_sample_outputs = dummy_sample_outputs(
        self.embed_controller,
        [batch_size],
        legacy_controller_compat=legacy_controller_compat)
    for _ in range(self.delay):
      self._output_delay_queue.put(self.dummy_sample_outputs)

    self._worker_process = None

    self.pop = self._output_delay_queue.get
    self.peek_n = self._output_delay_queue.peek_n

  @property
  def batch_steps(self) -> int:
    return self._batch_steps or 1

  def start(self):
    if self._worker_process is not None:
      raise RuntimeError("AsyncDelayedAgent is already started.")

    # Spawn the separate process, passing only the picklable data
    self._worker_process = mp.Process(
        name="DelayedAgent",
        target=_run_agent_mp_wrapper,
        kwargs=dict(
            state=self._state,
            batch_size=self._batch_size,
            agent_kwargs=self._agent_kwargs,
            state_queue=self._state_queue,
            controller_queue=self._controller_queue,
            batch_steps=self._batch_steps,
        ),
    )
    self._worker_process.start()

  def stop(self):
    """Send a sentinel (None) to the child and join it."""
    if self._worker_process:
      self._state_queue.put(None)  # sentinel to exit
      self._worker_process.join()
      self._worker_process = None

  # Optional context manager for ease of use
  @contextlib.contextmanager
  def run(self):
    """Context manager that calls start/stop for you."""
    self.start()
    try:
      yield self
    finally:
      self.stop()

  def push(self, game: embed.Game, needs_reset: np.ndarray):
    game = self.observation_filter.filter(game, needs_reset)
    self._state_queue.put((game, needs_reset))
    return game

  def step(self, game: embed.Game, needs_reset: np.ndarray) -> SampleOutputs:
    self.push(game, needs_reset)
    return self._output_delay_queue.get()


def load_state(path: Optional[str] = None, tag: Optional[str] = None) -> dict:
  if path:
    return saving.load_state_from_disk(path)
  elif tag:
    return saving.load_state_from_s3(tag)
  else:
    raise ValueError('Must specify one of "tag" or "path".')

def get_name_code(state: dict, name: str) -> int:
  name_map: dict[str, int] = state.get('name_map', {})
  if not name_map:
    # max_names=0 produces an empty name map and a zero-width name embedding.
    # Any name code is equivalent; use 0 for compatibility.
    return 0

  if name in name_map:
    return name_map[name]
  if name == nametags.NAME_UNKNOWN:
    return nametags.max_name_code(name_map)

  normalized_name = nametags.normalize_name(name)
  if normalized_name in name_map:
    return name_map[normalized_name]

  raise ValueError(f'Nametag must be one of {name_map.keys()}.')

def teammate_name_code(name_map: dict[str, int], name: str) -> int:
  return name_map.get(name, name_map.get(
      nametags.normalize_name(name), nametags.max_name_code(name_map)))

def get_name_from_rl_state(state: dict) -> Optional[list[str]]:
  # A nameless policy has no conditioning to validate. The matchmaker's
  # display label can differ from the launcher's default name on resume.
  if 'name_map' in state and not state['name_map']:
    return None
  # TODO: unify self-train and train-two
  if 'rl_config' in state and 'agent' in state['rl_config']:  # self-train aka rl/run.py
    name = state['rl_config']['agent']['name']
  elif 'agent_config' in state:  # rl/train_two.py
    name = state['agent_config']['name']
  else:
    return None

  names = [name] if isinstance(name, str) else list(name)
  names = [n for n in names if isinstance(n, str) and n.strip()]
  return names or None


def resolve_platform(state: dict, platform: str = 'auto') -> str:
  platform = str(platform).lower()
  if platform not in ('auto', 'tf', 'jax'):
    raise ValueError(f'Unknown inference platform: {platform}')
  # Matches jax.tf_checkpoint: JAX saves a parameter dict, TF a variable sequence.
  checkpoint_platform = 'jax' if isinstance(state['state']['policy'], dict) else 'tf'
  if platform == 'auto':
    return checkpoint_platform
  if platform == 'tf' and checkpoint_platform == 'jax':
    raise ValueError('A JAX checkpoint requires platform="auto" or "jax", not "tf"')
  return platform


def build_delayed_agent(
    state: dict,
    console_delay: int,
    name: Optional[tp.Union[str, list[str]]] = None,
    async_inference: bool = False,
    threaded_inference: bool = False,
    sample_temperature: float = 1.0,
    platform: str = 'auto',
    jax_param_dtype: str = 'float32',
    return_target: str | float | None = None,
    movement_profile: str | tp.Sequence[str] | None = None,
    teammate_name: str | list[str] = '',
    **agent_kwargs,
) -> tp.Union[
    DelayedAgent,
    ThreadedDelayedAgent,
    AsyncDelayedAgent,
    JaxDelayedAgent,
]:
  agent_kwargs.pop('legacy_observation_compat', None)
  if async_inference and threaded_inference:
    raise ValueError(
        'async_inference and threaded_inference are mutually exclusive.')

  if isinstance(name, str) and name and not name.strip():
    name = nametags.DEFAULT_NAME
  elif isinstance(name, list):
    name = [
        nametags.DEFAULT_NAME if isinstance(n, str) and n and not n.strip() else n
        for n in name
    ]

  rl_name = get_name_from_rl_state(state)

  if rl_name is not None:
    override = False

    if name is None:
      override = True
    elif isinstance(name, str) and name != nametags.NAME_UNKNOWN and name not in rl_name:
      logging.warning(f'Agent trained with name(s) "{rl_name}", got "{name}"')
      override = True
    elif isinstance(name, list):
      for n in name:
        if n != nametags.NAME_UNKNOWN and n not in rl_name:
          raise ValueError(f'Agent trained with name(s) {rl_name}, got "{n}"')
      logging.info('Requested agent name batch is valid.')

    if override:
      logging.info('Setting agent name to "%s" from RL', rl_name[0])
      name = rl_name[0]

  if name is None:
    name_map: dict[str, int] = state.get('name_map', {})
    if not name_map:
      name_code = 0
    else:
      # TODO: just pick from the name_map?
      raise ValueError('Must specify an agent name.')
  elif isinstance(name, str):
    name_code = get_name_code(state, name)
  else:
    name_code = [get_name_code(state, n) for n in name]

  platform = resolve_platform(state, platform)
  if platform == 'jax':
    if async_inference or threaded_inference:
      raise ValueError(
          'Asynchronous inference is not supported with platform="jax"')
    agent_class = JaxDelayedAgent
  elif platform == 'tf':
    if str(jax_param_dtype).lower() not in ('float32', 'fp32', 'f32'):
      raise ValueError('jax_param_dtype is only supported with platform="jax"')
    if async_inference:
      agent_class = AsyncDelayedAgent
    elif threaded_inference:
      agent_class = ThreadedDelayedAgent
    else:
      agent_class = DelayedAgent
  else:
    raise ValueError(f'Unknown inference platform: {platform}')

  sample_kwargs = dict(temperature=sample_temperature)
  if return_target is not None:
    conditioned = state['config']['policy'].get('offline_rl', {}).get('return_conditioning', False)
    if platform != 'jax' or not conditioned:
      raise ValueError('return_target requires a JAX return-conditioned checkpoint')
    target = None if return_target == 'absent' else float(return_target)
    if target is not None and not np.isfinite(target):
      raise ValueError('return_target must be finite or "absent"')
    sample_kwargs['requested_return'] = target

  kwargs = dict(
      state=state,
      name_code=name_code,
      console_delay=console_delay,
      sample_kwargs=sample_kwargs,
      **agent_kwargs,
  )
  if platform == 'jax':
    kwargs['jax_param_dtype'] = jax_param_dtype
    kwargs['movement_profile'] = movement_profile
    if state['config']['policy'].get('teammate_name_conditioning', False):
      name_map = state.get('name_map', {})
      kwargs['teammate_name_code'] = (
          teammate_name_code(name_map, teammate_name) if isinstance(teammate_name, str)
          else [teammate_name_code(name_map, name) for name in teammate_name])
  elif movement_profile is not None:
    raise ValueError('Movement feedback requires JAX')
  return agent_class(**kwargs)

class NameChangeMode(enum.Enum):
  FIXED = enum.auto()
  CYCLE = enum.auto()
  RANDOM = enum.auto()

from melee import enums

def requires_item_motion(config):
  return config.get('embed', {}).get('items', {}).get('with_motion', False)


class Agent:
  """Wraps a Policy to interact with Dolphin."""

  def __init__(
      self,
      state: dict,
      opponent_port: int,
      teammate_port: int,
      config: dict,  # use train.Config instead
      is_singles: bool = False,
      port: tp.Optional[int] = None,
      controller: tp.Optional[melee.Controller] = None,
      name_change_mode: NameChangeMode = NameChangeMode.FIXED,
      legacy_observation_compat: bool = True,
      **agent_kwargs,
  ):
    self._controller = controller
    if controller:
      self._port = controller.port
    elif port:
      self._port = port
    else:
      raise ValueError('Must provide either controller or port.')

    self.players = (self._port, teammate_port)
    self.teammate_port = teammate_port
    # Append the two players that aren't ourself or our teammate
    self.players += tuple(p for p in (1, 2, 3, 4) if p not in self.players)

    self._is_singles = is_singles
    self._legacy_observation_compat = (
        legacy_observation_compat and not requires_item_motion(state['config']))
    if is_singles:
      self.players = (self._port, opponent_port)
    # print("agent players: ", self._port, self.players)

    self.config = config
    self._controller_sender = ControllerSender.from_checkpoint(state['config'], port=self._port)
    self.name_change_mode = name_change_mode
    self._pressed_start = False
    self._dead_frame = 0

    self.name_map: dict[str, int] = state['name_map']
    rl_names = get_name_from_rl_state(state)
    if rl_names is not None:
      self.name_codes = [get_name_code(state, n) for n in rl_names]
    else:
      self.name_codes = list(set(self.name_map.values()))
    if not self.name_codes:
      self.name_codes = [0]
    self.name_index = 0

    agent_kwargs['platform'] = resolve_platform(state, agent_kwargs.get('platform', 'auto'))
    if agent_kwargs['platform'] == 'jax' and 'seed' not in agent_kwargs:
      # Keep same-policy Dolphin evals from sharing the exact sampling stream.
      agent_kwargs['seed'] = self._port - 1

    self._agent = build_delayed_agent(state, batch_size=1, **agent_kwargs)
    # self._agent.warmup()
    # Forward async interface
    self.run = self._agent.run
    self.start = self._agent.start
    self.stop = self._agent.stop

  def set_controller(self, controller: melee.Controller):
    if controller.port != self._port:
      raise ValueError('Controller has wrong port.')
    self._controller = controller

  def update_name(self):
    if self.name_change_mode == NameChangeMode.FIXED:
      return
    elif self.name_change_mode == NameChangeMode.CYCLE:
      self.name_index = (self.name_index + 1) % len(self.name_codes)
    elif self.name_change_mode == NameChangeMode.RANDOM:
      self.name_index = np.random.randint(len(self.name_codes))
    self._agent._agent.set_name_code(self.name_codes[self.name_index])

  def step(self, gamestate: melee.GameState) -> SampleOutputs:
    new_game = gamestate.frame == -123
    if new_game:
      self.update_name()

    needs_reset = np.array([new_game])
    game = get_game(
        gamestate,
        ports=self.players,
        legacy_observation_compat=self._legacy_observation_compat,
    )

    '''if gamestate.frame == 60:
      print("characters by port: ", {'p0': game.p0.character, 'p1': game.p1.character,
        'p2': game.p2.character, 'p3': game.p3.character})'''

    game = utils.map_nt(lambda x: np.expand_dims(x, 0), game)

    sample_outputs = self._agent.step(game, needs_reset)
    action = sample_outputs.controller_state
    # Note: x.item() can return the wrong dtype, e.g. int instead of uint8.
    action = utils.map_nt(lambda x: np.asarray(x)[0], action)
    action = self._agent.embed_controller.decode(action)

    # Check if the game is over because one team ran out of stocks or timeout
    game_over = (game.p0.stocks_left == 0 and game.p1.stocks_left == 0) or (game.p2.stocks_left == 0 and game.p3.stocks_left == 0)
    if game_over or gamestate.frame >= 28799:
      self._controller.release_all()
      return sample_outputs

    self._controller_sender.send(self._controller, action, gamestate.frame)

    # stock stealing hack
    if not self._is_singles:
      if game.p0.is_dead:
        self._dead_frame += 1
        if not self._pressed_start and self._dead_frame >= 120 and self.teammate_port in gamestate.players and gamestate.players[self.teammate_port].stock > 1:
          logging.info("p0 is dead, stock stealing from %d, %s", self.teammate_port, gamestate.players)
          logging.info("pressing start")
          self._controller.press_button(enums.Button.BUTTON_START)
          self._pressed_start = True
        elif self._pressed_start:
          self._controller.release_button(enums.Button.BUTTON_START)
          self._pressed_start = False
      else:
        self._dead_frame = 0

    return sample_outputs

def build_agent(
    opponent_port: int,
    teammate_port: int = 0,
    name: str = nametags.DEFAULT_NAME,
    port: tp.Optional[int] = None,
    controller: tp.Optional[melee.Controller] = None,
    is_singles: bool = False,
    legacy_observation_compat: bool = True,
    state: Optional[dict] = None,
    path: Optional[str] = None,
    tag: Optional[str] = None,
    **agent_kwargs,
) -> Agent:
  if state is None:
    state = load_state(path, tag)

  logging.info("building agent with name: %s", name)

  return Agent(
      controller=controller,
      port=port,
      opponent_port=opponent_port,
      teammate_port=teammate_port,
      is_singles=is_singles,
      legacy_observation_compat=legacy_observation_compat,
      config=state['config'],
      # The rest are passed through to build_delayed_agent
      state=state,
      name=name,
      **agent_kwargs,
  )

BATCH_AGENT_FLAGS = dict(
    path=ff.String(None, 'Local path to pickled agent state.'),
    tag=ff.String(None, 'Tag used to save state in s3.'),
    sample_temperature=ff.Float(1.0, 'Change sampling temperature at run-time.'),
    compile=ff.Boolean(True, 'Compile the sample function.'),
    jit_compile=ff.Boolean(False, 'Jit-compile the sample function.'),
    batch_steps=ff.Integer(0, 'Batch consecutive agent steps for inference.'),
    legacy_observation_compat=ff.Boolean(
        True,
        'Use legacy live-observation baselines for older checkpoints.'),
    name=ff.String(nametags.DEFAULT_NAME, 'Name of the agent.'),
    platform=ff.Enum('auto', ('auto', 'tf', 'jax'), 'Inference backend; auto detects the checkpoint format.'),
    jax_param_dtype=ff.Enum(
        'float32',
        ('float32', 'float16', 'bfloat16'),
        'JAX compute dtype; master parameters stay fp32.'),
    # arg to build_delayed_agent
    async_inference=ff.Boolean(False, 'run agent asynchronously'),
    fake=ff.Boolean(False, 'Use fake agents.'),
    # Generally we want to set `run_on_cpu` once for all agents.
    # run_on_cpu=ff.Boolean(False, 'Run the agent on the CPU.'),
)

AGENT_FLAGS = dict(
    BATCH_AGENT_FLAGS,
    name_change_mode=ff.EnumClass(
        NameChangeMode.FIXED, NameChangeMode,
        'How to change the agent name.'),
)

PLAYER_FLAGS = dict(
    type=ff.Enum('ai', ('ai', 'human', 'cpu', 'remoteai'), 'Player type.'),
    character=ff.EnumClass(
        melee.Character.FOX, melee.Character,
        'Character selected by agent or CPU.'),
    level=ff.Integer(9, 'CPU level.'),
    ai=AGENT_FLAGS,
)

BATCH_PLAYER_FLAGS = dict(
    PLAYER_FLAGS,
    ai=BATCH_AGENT_FLAGS,
)


def get_player(
    type: str,
    character: melee.Character,
    level: int,
    **_,  # for convenience
) -> dolphin.Player:
  if type == 'ai':
    return dolphin.AI(character)
  elif type == 'human':
    return dolphin.Human()
  elif type == 'cpu':
    return dolphin.CPU(character, level)
  elif type == 'remoteai':
    return dolphin.RemoteAI()


def update_character(player: dolphin.AI, config: dict):
  allowed_characters = config['dataset']['allowed_characters']
  character_list = data.chars_from_string(allowed_characters)
  if character_list is None or player.character in character_list:
    return

  if len(character_list) == 1:
    # If there's only one option, then go with that.
    player.character = character_list[0]
    print('Setting character to', player.character)
  else:
    # Could use character_list[0] here, but that might lead to silently never
    # picking the other options.
    raise ValueError(f"Character must be one of {character_list}")


def allowed_characters(config: dict):
  return data.chars_from_string(config['dataset']['allowed_characters'])
