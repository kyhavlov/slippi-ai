
import dataclasses
import functools
from typing import Optional
import typing as tp
import types

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from slippi_ai.jax import offline_rl

from slippi_ai.data import Frames
from slippi_ai.jax.policies import Policy
from slippi_ai.jax.networks import RecurrentState
from slippi_ai.jax import jax_utils, optimizers
from slippi_ai.jax.experimental import matrix_optimizers
from slippi_ai.jax import sinksgd as sinksgd_lib
from slippi_ai.jax.jax_utils import swap_axes


Array = jax.Array

@dataclasses.dataclass
class LRDecayConfig:
  # Allow float for scientific notation at the command line.
  steps: tp.Optional[float] = None
  alpha: float = 0.1  # final lr multiplier

  def __post_init__(self):
    if self.steps is not None and not 1 <= self.steps < float('inf'):
      raise ValueError('lr_decay.steps must be finite and at least 1')
    if not 0 <= self.alpha <= 1:
      raise ValueError('lr_decay.alpha must be between 0 and 1')

@dataclasses.dataclass
class LearnerConfig:
  learning_rate: float = 1e-4
  policy_optimizer: str = "adamw"
  muon_learning_rate: float | None = None
  sinksgd: sinksgd_lib.Config = dataclasses.field(default_factory=sinksgd_lib.Config)
  lr_decay: LRDecayConfig = dataclasses.field(default_factory=LRDecayConfig)
  adam_beta1: float = 0.9
  adam_beta2: float = 0.999
  weight_decay: float = 0
  cautious_weight_decay: bool = False
  nesterov_momentum: bool = False
  use_shard_map: bool = True
  combined: bool = False
  explicit_pmean: bool = False
  smap_optimizer: bool = True
  pack_data: bool = False
  bf16: bool = False
  win_loss_weight: float = 1.0
  win_trunk_gradient_scale: float = 0.0

  def __post_init__(self):
    matrix_optimizers.validate(self)
    if not (0 <= self.adam_beta1 < 1 and 0 <= self.adam_beta2 < 1):
      raise ValueError('Adam betas must be in [0, 1)')
    if not 0 <= self.weight_decay < float('inf'):
      raise ValueError('weight_decay must be finite and nonnegative')
    for value in (self.win_loss_weight, self.win_trunk_gradient_scale):
      if not 0 <= value < float("inf"):
        raise ValueError("Win loss weight and gradient scale must be finite and nonnegative")

def learning_rate_schedule(config: LRDecayConfig, rate: float):
  if config.steps is None:
    return rate
  return optax.cosine_decay_schedule(rate, int(config.steps), alpha=config.alpha)


def make_policy_optimizer(policy: Policy, config: LearnerConfig, schedule):
  adamw = optimizers.adamw(
      schedule, b1=config.adam_beta1, b2=config.adam_beta2,
      weight_decay=config.weight_decay, cautious=config.cautious_weight_decay,
      nesterov=config.nesterov_momentum)
  if config.policy_optimizer == 'adamw':
    return adamw

  return matrix_optimizers.partition(
      policy, config, adamw, functools.partial(learning_rate_schedule, config.lr_decay))


# TODO: move to jax_utils
P = tp.ParamSpec('P')
T = tp.TypeVar('T')

def jit_method(
    method: tp.Callable,
    *,
    donate_argnums: Optional[int | tuple[int, ...]] = None,
    static_argnames: tp.Optional[tp.Iterable[str]] = None,
) -> tp.Callable:
  if not isinstance(method, types.MethodType):
    raise TypeError('jit_method can only be applied to methods.')

  if donate_argnums is None:
    donate_argnums = ()
  elif isinstance(donate_argnums, int):
    donate_argnums = (donate_argnums,)

  jitted = nnx.jit(
      donate_argnums=(0,) + tuple(i+1 for i in donate_argnums),
      static_argnames=static_argnames,
  )(method.__func__)

  return nnx.cached_partial(jitted, method.__self__)

Metrics = dict[str, tp.Any]

def _policy_loss_fn(
    policy: Policy, frames: Frames, initial_states: RecurrentState,
    awr_active=False, *, win_loss_weight=1.0, win_trunk_gradient_scale=0.0,
    batch_axis=None,
) -> tuple[jax_utils.Loss, Metrics, RecurrentState]:
  tm_frames: Frames = jax.tree.map(swap_axes, frames)
  tm_loss, tm_metrics, final_states = policy.imitation_loss(
      tm_frames, initial_states, win_loss_weight, win_trunk_gradient_scale,
      awr_active, batch_axis)
  if policy.frame_skip > 1:
    # Normalize by real controller targets, including partial action blocks.
    valid = tm_metrics['action_valid']
    if policy.awr_head is None:
      tm_loss = tm_loss * (tm_loss.size / jnp.maximum(valid.sum(), 1))
    else:
      # The action denominator and prefix weights refer to the same global batch.
      tm_loss = tm_loss * (offline_rl.sum_batch(jnp.ones_like(valid), batch_axis)
                           / jnp.maximum(offline_rl.sum_batch(valid, batch_axis), 1))
  bm_loss = jnp.mean(tm_loss, axis=0)
  if policy.awr_head is not None:
    awr = tm_metrics['awr']
    count = offline_rl.sum_batch(awr['eligible'], batch_axis)
    value_loss = awr['value_loss']
    prefixes = offline_rl.sum_batch(jnp.ones_like(value_loss), batch_axis)
    bm_loss = bm_loss + value_loss.mean(axis=0) * prefixes / jnp.maximum(count, 1)
  bm_metrics = jax.tree.map(swap_axes, tm_metrics)
  return bm_loss, bm_metrics, final_states


def policy_loss_fn(config: LearnerConfig, *, batch_axis=None):
  loss_fn = functools.partial(
      _policy_loss_fn, win_loss_weight=config.win_loss_weight,
      win_trunk_gradient_scale=config.win_trunk_gradient_scale,
      batch_axis=batch_axis)
  if config.bf16:
    baseline = jax_utils.with_compute_dtype(loss_fn, jnp.bfloat16)

    def mixed_precision(policy, *args):
      if policy.awr_head is None:
        return baseline(policy, *args)
      graph, value_params, params, other = nnx.split(
          policy, nnx.PathContains('awr_head'), nnx.Param, ...)
      params = jax_utils.cast_floats_to_dtype(params, jnp.bfloat16)
      return loss_fn(nnx.merge(graph, value_params, params, other), *args)

    return mixed_precision
  return loss_fn


class PolicyLearner(nnx.Module):

  def __init__(
      self,
      policy: Policy,
      config: LearnerConfig,
      mesh: tp.Optional[jax.sharding.Mesh] = None,
      compile: bool = True,
  ):
    self.policy = policy
    self.compile = compile
    self.config = config
    self.loss_fn = policy_loss_fn(config)

    schedule = learning_rate_schedule(config.lr_decay, config.learning_rate)
    self.learning_rate = schedule

    self.policy_optimizer = nnx.Optimizer(
        policy, make_policy_optimizer(policy, config, schedule), wrt=nnx.Param)

    self.jit_step = jit_method(self._step, static_argnames=('train',))

    if mesh is not None:
      jax_utils.replicate_module(self, mesh)

    if config.use_shard_map:
      if mesh is None:
        raise ValueError('mesh must be provided when use_shard_map is True.')

      self.sharded_train = jax_utils.data_parallel_train(
          module=self.policy,
          optimizer=self.policy_optimizer,
          loss_fn=self.loss_fn,
          mesh=mesh,
          explicit_pmean=config.explicit_pmean,
          smap_optimizer=config.smap_optimizer,
          pack_data=config.pack_data,
      )

      self.sharded_run = jax_utils.shard_map_loss_fn(
          module=self.policy,
          loss_fn=self.loss_fn,
          mesh=mesh,
      )

  def initial_state(self, batch_size: int, rngs: nnx.Rngs) -> RecurrentState:
    state = self.policy.initial_state(batch_size, rngs)
    return jax_utils.cast_floats_to_dtype(state, jnp.bfloat16) if self.config.bf16 else state

  def _step(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[Array, Metrics, RecurrentState]:
    """Single training/eval step for policy."""
    def loss_fn(policy: Policy):
      loss, metrics, final_states = self.loss_fn(policy, bm_frames, initial_states)
      return jnp.mean(loss), (metrics, final_states)

    if train:
      (loss, (bm_metrics, final_states)), grads = nnx.value_and_grad(
          loss_fn, has_aux=True)(self.policy)
      self.policy_optimizer.update(self.policy, grads)
    else:
      loss, (bm_metrics, final_states) = loss_fn(self.policy)

    return loss, bm_metrics, final_states

  def step(
      self,
      frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
      compile: Optional[bool] = None,
  ) -> tuple[dict, RecurrentState]:
    compile = self.compile if compile is None else compile

    if compile and self.config.use_shard_map:
      if train:
        with jax.profiler.TraceAnnotation("sharded_train_policy"):
          metrics, final_states = self.sharded_train(frames, initial_states)
      else:
        with jax.profiler.TraceAnnotation("sharded_run_policy"):
          metrics, final_states = self.sharded_run(frames, initial_states)
    elif compile:
      _, metrics, final_states = self.jit_step(frames, initial_states, train=train)
    else:
      _, metrics, final_states = self._step(frames, initial_states, train=train)

    return {'policy': metrics}, final_states
