
import dataclasses
import functools
import logging
from typing import Optional
import typing as tp

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from slippi_ai.data import Frames
from slippi_ai.reward import RewardConfig
from slippi_ai.jax.policies import Policy
from slippi_ai.jax.networks import LSTM, RecurrentState
from slippi_ai.jax import value_function as vf_lib
from slippi_ai.jax import jax_utils, offline_rl, optimizers
from slippi_ai.jax.policy_learner import (
    LRDecayConfig, LearnerConfig as PolicyLearnerConfig,
    jit_method, Metrics, policy_loss_fn,
)
from slippi_ai.jax.vf_learner import value_loss_fn


PS = jax.sharding.PartitionSpec
Array = jax.Array

@dataclasses.dataclass
class LearnerConfig(PolicyLearnerConfig):
  reward_halflife: float = 4
  reward: RewardConfig = dataclasses.field(default_factory=RewardConfig)
  value_bf16: bool = False
  batched_lstm_gradients: bool = False

class Learner(nnx.Module):

  def __init__(
      self,
      policy: Policy,
      value_function: vf_lib.ValueFunction,
      config: LearnerConfig,
      mesh: tp.Optional[jax.sharding.Mesh] = None,
      compile: bool = True,
  ):
    self.policy = policy
    self.value_function = value_function
    self.discount = 0.5 ** (1 / (config.reward_halflife * 60))
    self.compile = compile
    self.config = config
    self.policy_loss_fn = policy_loss_fn(config)
    self.value_loss_fn = value_loss_fn
    if config.value_bf16:
      self.value_loss_fn = jax_utils.with_compute_dtype(self.value_loss_fn, jnp.bfloat16)
    if config.batched_lstm_gradients:
      for _, module in nnx.iter_graph((self.policy, self.value_function)):
        if isinstance(module, LSTM):
          module.batch_weight_gradients = True

    if config.lr_decay.steps is None:
      schedule = config.learning_rate
    else:
      schedule = optax.cosine_decay_schedule(
          init_value=config.learning_rate,
          decay_steps=int(config.lr_decay.steps),
          alpha=config.lr_decay.alpha,
      )
    self.learning_rate = schedule

    self.policy_optimizer = nnx.Optimizer(
        policy,
        optimizers.adamw(
            schedule,
            b1=config.adam_beta1,
            b2=config.adam_beta2,
            weight_decay=config.weight_decay,
            cautious=config.cautious_weight_decay,
            nesterov=config.nesterov_momentum),
        wrt=nnx.Param)

    self.value_optimizer = nnx.Optimizer(
        self.value_function,
        optimizers.adamw(
            schedule,
            b1=config.adam_beta1,
            b2=config.adam_beta2,
            weight_decay=config.weight_decay,
            cautious=config.cautious_weight_decay),
        wrt=nnx.Param)

    self.jit_step = jit_method(self._step, static_argnames=('train', 'compile'))
    self.jit_step_policy = jit_method(
        self._step_policy, static_argnames=('train',))
    self.jit_step_value_function = jit_method(
        self._step_value_function, static_argnames=('train',))

    if mesh is not None:
      jax_utils.replicate_module(self, mesh)

    if config.use_shard_map:
      if mesh is None:
        raise ValueError('mesh must be provided when use_shard_map is True.')

      if config.combined:
        raise NotImplementedError('Combined shard_map not implemented yet.')

      # Train and run functions using shard_map. Empirically these have better
      # performance for the frame_tx network than the above "jit_step" methods,
      # which let XLA handle sharding automatically.
      sharded_loss = (self.policy_loss_fn if policy.awr_head is None
                      else policy_loss_fn(config, batch_axis=jax_utils.DATA_AXIS))
      self.sharded_train_policy = jax_utils.data_parallel_train(
          module=self.policy,
          optimizer=self.policy_optimizer,
          loss_fn=sharded_loss,
          mesh=mesh,
          explicit_pmean=config.explicit_pmean,
          smap_optimizer=config.smap_optimizer,
          pack_data=config.pack_data,
      )

      self.sharded_run_policy = jax_utils.shard_map_loss_fn(
          module=self.policy,
          loss_fn=sharded_loss,
          mesh=mesh,
      )

      value_loss = functools.partial(
          self.value_loss_fn, delay=policy.delay + policy.frame_skip - 1)
      self.sharded_train_value_function = jax_utils.data_parallel_train(
          module=self.value_function,
          optimizer=self.value_optimizer,
          loss_fn=value_loss,
          mesh=mesh,
          explicit_pmean=config.explicit_pmean,
          smap_optimizer=config.smap_optimizer,
          pack_data=config.pack_data,
      )

      self.sharded_run_value_function = jax_utils.shard_map_loss_fn(
          module=self.value_function,
          loss_fn=value_loss,
          mesh=mesh,
      )

  def initial_state(self, batch_size: int, rngs: nnx.Rngs) -> RecurrentState:
    policy_state = self.policy.initial_state(batch_size, rngs)
    if self.config.bf16:
      policy_state = jax_utils.cast_floats_to_dtype(policy_state, jnp.bfloat16)
    value_state = self.value_function.initial_state(batch_size, rngs)
    if self.config.value_bf16:
      value_state = jax_utils.cast_floats_to_dtype(value_state, jnp.bfloat16)
    return policy_state, value_state

  def _awr_args(self, train):
    if self.policy.awr_head is None:
      return ()
    return (train & (self.policy_optimizer.step[...] >= offline_rl.AWR_WARMUP),)

  def _step_policy(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[Array, Metrics, RecurrentState]:
    """Single training/eval step for policy only."""
    awr_args = self._awr_args(train)

    def loss_fn(policy: Policy):
      loss, metrics, final_states = self.policy_loss_fn(policy, bm_frames, initial_states, *awr_args)
      return jnp.mean(loss), (metrics, final_states)

    if train:
      # Compute gradients for policy using value_and_grad to also get loss
      (loss, (bm_metrics, final_states)), grads = nnx.value_and_grad(
          loss_fn, has_aux=True)(self.policy)

      # jax.debug.inspect_array_sharding(final_states, callback=_sharding_callback)
      # jax.debug.inspect_array_sharding(grads, callback=_sharding_callback)

      # Apply gradients
      self.policy_optimizer.update(self.policy, grads)
    else:
      # Just compute forward pass without gradients
      loss, (bm_metrics, final_states) = loss_fn(self.policy)


    return loss, bm_metrics, final_states

  def _step_value_function(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[Array, Metrics, RecurrentState]:
    """Single training/eval step for value function only."""
    def loss_fn(value_function):
      loss, metrics, final_states = self.value_loss_fn(
          value_function, bm_frames, initial_states, self.discount,
          delay=self.policy.delay + self.policy.frame_skip - 1)
      return jnp.mean(loss), (metrics, final_states)

    if train:
      # Compute gradients for value function
      (loss, (metrics, final_states)), value_grads = nnx.value_and_grad(
          loss_fn, has_aux=True)(self.value_function)

      # Apply gradients
      self.value_optimizer.update(self.value_function, value_grads)
    else:
      # Just compute forward pass without gradients
      loss, (metrics, final_states) = loss_fn(self.value_function)

    return loss, metrics, final_states

  def _step(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
      compile: Optional[bool] = None,
  ) -> tuple[dict, RecurrentState]:
    """Single training/eval step."""
    compile = self.compile if compile is None else compile

    policy_initial_states, value_initial_states = initial_states

    if compile and self.config.use_shard_map:
      if train:
        with jax.profiler.TraceAnnotation("sharded_train_policy"):
          policy_metrics, policy_final_states = self.sharded_train_policy(
              bm_frames, policy_initial_states, *self._awr_args(train))
        with jax.profiler.TraceAnnotation("sharded_train_value_function"):
          value_metrics, value_final_states = self.sharded_train_value_function(
              bm_frames, value_initial_states, discount=self.discount)
      else:
        with jax.profiler.TraceAnnotation("sharded_run_policy"):
          policy_metrics, policy_final_states = self.sharded_run_policy(
              bm_frames, policy_initial_states, *self._awr_args(train))
        with jax.profiler.TraceAnnotation("sharded_run_value_function"):
          value_metrics, value_final_states = self.sharded_run_value_function(
              bm_frames, value_initial_states, discount=self.discount)
    else:
      if compile:
        step_policy_fn = self.jit_step_policy
        step_value_fn = self.jit_step_value_function
      else:
        step_policy_fn = self._step_policy
        step_value_fn = self._step_value_function

      _, policy_metrics, policy_final_states = step_policy_fn(
          bm_frames, policy_initial_states, train=train)
      _, value_metrics, value_final_states = step_value_fn(
          bm_frames, value_initial_states, train=train)

    metrics = dict(
        policy=policy_metrics,
        value=value_metrics,
    )

    final_states = (policy_final_states, value_final_states)
    return metrics, final_states

  def step(
      self,
      frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
      compile: Optional[bool] = None,
      combined: Optional[bool] = None,
  ) -> tuple[dict, RecurrentState]:
    """Training/eval step.

    Args:
      frames: Batch of frames to train on.
      initial_states: Initial recurrent states.
      train: Whether to compute gradients and update parameters.
      compile: Whether to use JIT compilation.

    Returns:
      Tuple of (metrics dict, final recurrent states).
    """
    compile = self.compile if compile is None else compile
    combined = self.config.combined if combined is None else combined

    if combined:
      if not compile:
        logging.warning('Learner.combine only matters when compiling.')

      step_fn = self.jit_step if compile else self._step
      # If using jit_step, we don't need to compile the inner
      # step_{policy,value_function}
      return step_fn(frames, initial_states, train=train, compile=False)

    return self._step(
        frames,
        initial_states,
        train=train,
        compile=compile,
    )
