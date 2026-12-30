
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
from slippi_ai.jax.experimental import keygap, latent, matrix_optimizers, multi_awr, normuon
from slippi_ai.jax import sinksgd as sinksgd_lib
from slippi_ai.jax.jax_utils import swap_axes


Array = jax.Array

@dataclasses.dataclass
class LRDecayConfig:
  # Allow float for scientific notation at the command line.
  steps: tp.Optional[float] = None
  alpha: float = 0.1  # final lr multiplier
  start_step: int = 0  # absolute completed updates, including any restored prefix

  def __post_init__(self):
    if self.start_step < 0 or (self.start_step and self.steps is None):
      raise ValueError('lr_decay.start_step requires a decay and must be nonnegative')
    if self.steps is not None and not 1 <= self.steps < float('inf'):
      raise ValueError('lr_decay.steps must be finite and at least 1')
    if not 0 <= self.alpha <= 1:
      raise ValueError('lr_decay.alpha must be between 0 and 1')

@dataclasses.dataclass
class LearnerConfig:
  learning_rate: float = 1e-4
  policy_optimizer: str = "adamw"
  # Disabled by default. Reject the entire step before clipping or taking
  # any optimizer, moment, teacher or actor EMA update.
  reject_grad_norm: float = 0.
  clip_grad_norm: float = 0.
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
    if not 0 <= self.clip_grad_norm <= self.reject_grad_norm < float('inf'):
      raise ValueError('Require 0 <= clip_grad_norm <= reject_grad_norm < infinity')
    if self.policy_optimizer == 'normuon':
      if self.muon_learning_rate is not None:
        raise ValueError('NorMuon requires a fixed 3x base rate multiplier')
    else:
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
  decay = optax.cosine_decay_schedule(rate, int(config.steps), alpha=config.alpha)
  if not config.start_step:
    return decay
  # Optax clamps at the floor. Subtract in signed integers before the cosine.
  return lambda count: decay(jnp.maximum(jnp.asarray(count, jnp.int32) - config.start_step, 0))


def make_policy_optimizer(policy: Policy, config: LearnerConfig, schedule):
  # NorMuon uses Adam's existing count, keeping constant-rate checkpoints loadable.
  scheduled_split = config.policy_optimizer == 'normuon' and callable(schedule)
  adamw = optimizers.adamw(
      1. if scheduled_split else schedule, b1=config.adam_beta1, b2=config.adam_beta2,
      weight_decay=config.weight_decay, cautious=config.cautious_weight_decay,
      nesterov=config.nesterov_momentum)
  if config.policy_optimizer == 'adamw':
    return adamw

  if config.policy_optimizer == 'normuon':
    if not getattr(policy.network, 'looped', False):
      raise ValueError('NorMuon here requires a looped policy')
    if scheduled_split:
      adamw = optimizers.with_learning_rate(adamw, config.learning_rate)
    return normuon.split(
        adamw, schedule, config.weight_decay, cautious=config.cautious_weight_decay)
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
    awr_active=False, completed=None, *, win_loss_weight=1.0, win_trunk_gradient_scale=0.0,
    batch_axis=None,
) -> tuple[jax_utils.Loss, Metrics, RecurrentState]:
  gap = sequence = auxiliary = None
  history_nll = alpha = None
  if isinstance(frames, keygap.HistoryBatch):
    frames, history_nll, ramp = frames
    if ramp is not None:
      if completed is None:
        raise ValueError('Missing completed learner steps for Keygap ramp')
      alpha = keygap.ramp_alpha(completed, *ramp)
  elif isinstance(frames, keygap.ScoredBatch):
    if frames.sequence is not None:
      sequence = tuple(x.T for x in frames.sequence)
    if frames.auxiliary is not None:
      auxiliary = frames.auxiliary.T
    frames, gap, eligible, two_level = frames[:4]
  tm_frames: Frames = jax.tree.map(swap_axes, frames)
  tm_loss, tm_metrics, final_states = policy.imitation_loss(
      tm_frames, initial_states, win_loss_weight, win_trunk_gradient_scale,
      awr_active, batch_axis, auxiliary)
  if history_nll is not None:
    gap = keygap.student_gap(history_nll.T, tm_metrics).T
    eligible, two_level = None, False
  if gap is not None:
    tm_loss = keygap.weight_actions(
        tm_loss, tm_metrics, gap.T, policy.frame_skip,
        None if eligible is None else eligible.T, two_level, sequence, alpha=alpha)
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
    if isinstance(policy.awr_head, multi_awr.Head):
      value_loss = multi_awr.VALUE_COEFFICIENT * value_loss
    prefixes = offline_rl.sum_batch(jnp.ones_like(value_loss), batch_axis)
    bm_loss = bm_loss + value_loss.mean(axis=0) * prefixes / jnp.maximum(count, 1)
  for key in ('movement', 'future', 'latent', 'outcome', 'belief'):
    if key in tm_metrics:
      bm_loss = bm_loss + tm_metrics[key]['objective'][0]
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
    if config.reject_grad_norm and config.use_shard_map:
      raise ValueError('Gradient protection requires a single-device policy learner')
    if isinstance(policy.awr_head, multi_awr.Head) and config.use_shard_map:
      raise ValueError('Multi-horizon moments require a single global batch')
    self.policy = policy
    self.compile = compile
    self.config = config
    self.loss_fn = policy_loss_fn(config)

    schedule = learning_rate_schedule(config.lr_decay, config.learning_rate)
    self.learning_rate = schedule

    self.policy_optimizer = nnx.Optimizer(
        policy, make_policy_optimizer(policy, config, schedule), wrt=nnx.Param)

    if getattr(policy.network, 'looped', False):
      from slippi_ai.jax.experimental import looped
      self.actor_ema = looped.actor_ema(policy)

    self.jit_step = jit_method(self._step, static_argnames=('train',))

    if mesh is not None:
      jax_utils.replicate_module(self, mesh)

    if config.use_shard_map:
      if mesh is None:
        raise ValueError('mesh must be provided when use_shard_map is True.')

      sharded_loss = (self.loss_fn if policy.awr_head is None
                      else policy_loss_fn(config, batch_axis=jax_utils.DATA_AXIS))
      self.sharded_train = jax_utils.data_parallel_train(
          module=self.policy,
          optimizer=self.policy_optimizer,
          loss_fn=sharded_loss,
          mesh=mesh,
          explicit_pmean=config.explicit_pmean,
          smap_optimizer=config.smap_optimizer,
          pack_data=config.pack_data,
      )

      self.sharded_run = jax_utils.shard_map_loss_fn(
          module=self.policy,
          loss_fn=sharded_loss,
          mesh=mesh,
      )

  def initial_state(self, batch_size: int, rngs: nnx.Rngs) -> RecurrentState:
    state = self.policy.initial_state(batch_size, rngs)
    return jax_utils.cast_floats_to_dtype(state, jnp.bfloat16) if self.config.bf16 else state

  def _advance_target(self):
    if hasattr(self, 'actor_ema'):
      from slippi_ai.jax.experimental import looped
      looped.update_ema(self.actor_ema, self.policy)
    for head in (self.policy.future_head, self.policy.latent_head):
      if isinstance(head, latent.Head):
        head.update(self.policy.network.interactions)

  def _awr_args(self, train):
    if self.policy.awr_head is None:
      return ()
    return (train & (self.policy_optimizer.step[...] >= offline_rl.AWR_WARMUP),)

  def _apply_update(self, grads, moments):
    self.policy_optimizer.update(self.policy, grads)
    if moments is not None:
      self.policy.awr_head.moments[...] = moments
    self._advance_target()

  def _guarded_update(self, grads, moments, loss, frames):
    # The check and optional clipping use the same FP32 norm across *both*
    # optimizer partitions, before either sees a gradient.
    norm = optax.global_norm(grads)
    ok = jnp.isfinite(loss) & (norm <= self.config.reject_grad_norm)
    if isinstance(frames, (keygap.HistoryBatch, keygap.ScoredBatch)):
      frames = frames.frames
    weight = frames.movement_weight
    if not isinstance(weight, tuple):
      ok &= jnp.all(jnp.isfinite(weight) & (weight > 0.))
    if self.config.clip_grad_norm:
      limit = self.config.clip_grad_norm
      scale = limit / jnp.maximum(norm, limit)
      grads = jax.tree.map(lambda g: g * scale, grads)
    nnx.cond(ok, PolicyLearner._apply_update, lambda *_: None, self, grads, moments)
    return dict(accepted=ok, grad_norm=norm, objective=loss)

  def _step(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[Array, Metrics, RecurrentState]:
    """Single training/eval step for policy."""
    awr_args = self._awr_args(train)
    if isinstance(bm_frames, keygap.HistoryBatch) and bm_frames.ramp is not None:
      awr_args += (self.policy_optimizer.step[...],)

    def loss_fn(policy: Policy):
      loss, metrics, final_states = self.loss_fn(policy, bm_frames, initial_states, *awr_args)
      return jnp.mean(loss), (metrics, final_states)

    if train:
      (loss, (bm_metrics, final_states)), grads = nnx.value_and_grad(
          loss_fn, has_aux=True)(self.policy)
      moments = (bm_metrics['awr'].pop('next_moments')
                 if isinstance(self.policy.awr_head, multi_awr.Head) else None)
      if self.config.reject_grad_norm:
        bm_metrics['guard'] = self._guarded_update(grads, moments, loss, bm_frames)
      else:
        self._apply_update(grads, moments)
    else:
      loss, (bm_metrics, final_states) = loss_fn(self.policy)
      if isinstance(self.policy.awr_head, multi_awr.Head):
        bm_metrics['awr'].pop('next_moments')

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
          metrics, final_states = self.sharded_train(frames, initial_states, *self._awr_args(train))
          self._advance_target()
      else:
        with jax.profiler.TraceAnnotation("sharded_run_policy"):
          metrics, final_states = self.sharded_run(frames, initial_states, *self._awr_args(train))
    elif compile:
      _, metrics, final_states = self.jit_step(frames, initial_states, train=train)
    else:
      _, metrics, final_states = self._step(frames, initial_states, train=train)

    if train and self.config.reject_grad_norm:
      guard = metrics['guard']
      # Do not allow a failed step to advance the data cursor or get saved.
      if not bool(guard['accepted']):
        step = int(self.policy_optimizer.step[...]) + 1
        raise FloatingPointError(f'Rejected policy update {step}: {jax.device_get(guard)}')
    return {'policy': metrics}, final_states
