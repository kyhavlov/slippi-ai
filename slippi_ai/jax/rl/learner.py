"""JAX RL learner implementing PPO."""

import dataclasses
import functools
import logging
import time
import typing as tp

import jax
import jax.numpy as jnp
import numpy as np
import optax
import melee
from flax import nnx

from slippi_ai import data, reward as reward_lib, utils
from slippi_ai.controller_lib import neutral_controller
from slippi_ai.evaluators import Trajectory
from slippi_ai.jax import jax_utils, embed, optimizers, rl_lib
from slippi_ai.jax.experimental import matrix_optimizers, normuon
from slippi_ai.jax import value_function as vf_lib
from slippi_ai.jax import win_probability as win_lib
from slippi_ai.jax.policies import Policy, UnrollOutputs, ControllerType
from slippi_ai.jax.rl import character_metrics, forecasts, runtime_controls, shared_critic
from slippi_ai.jax.networks import RecurrentState, enable_batched_lstm_gradients
from slippi_ai.jax.agents import DType

Array = jax.Array
field = lambda f: dataclasses.field(default_factory=f)


@dataclasses.dataclass
class PPOConfig:
  num_epochs: int = 1
  num_batches: int = 1
  epsilon: float = 1e-2
  beta: float = 0
  max_mean_actor_kl: float = 1e-4
  exact_first_update: bool = False

_DEFAULT_FP16_LOSS_SCALE = 1024

@dataclasses.dataclass
class LearnerConfig:
  learning_rate: float = 1e-4
  value_learning_rate: tp.Optional[float] = None
  optimizer: str = 'adam'
  adam_beta1: float = 0.9
  policy_gradient_weight: float = 1
  kl_teacher_weight: float = 1e-1
  character_kl_multipliers: dict = field(lambda: dict.fromkeys(
      ('fox', 'falco', 'sheik', 'cptfalcon', 'marth', 'yoshi', 'jigglypuff', 'peach'), 1.))
  kl_teacher_final_weight: tp.Optional[float] = None
  kl_teacher_anneal_updates: int = 0  # inclusive endpoints; excludes optimizer burn-in
  kl_teacher_anneal_start_update: int = 1
  kl_teacher_anneal_end_update: tp.Optional[int] = None
  reverse_kl_teacher_weight: float = 0
  entropy_weight: float = 0
  value_cost: float = 0.5
  shared_critic: bool = False
  forecast_weight: float = 0.
  sample_temperature: float = 1.
  reward_halflife: float = 4  # measured in seconds
  stalling_grace_frames: int = 0  # Consecutive live transitions, across PPO rollouts.
  return_calibration: bool = False
  reward: reward_lib.RewardConfig = field(reward_lib.RewardConfig)
  damage_final_ratio: tp.Optional[float] = None
  damage_anneal_start_update: int = 1  # one-based policy updates, excluding burn-in
  damage_anneal_end_update: tp.Optional[int] = None  # inclusive endpoint
  win_probability: win_lib.Config = field(win_lib.Config)
  ppo: PPOConfig = field(PPOConfig)
  fused: bool = False
  batched_lstm_gradients: bool = False

  optimizer_burnin_epochs: int = 1
  policy_warmup_updates: int = 0  # Linear ramp after any zero-LR optimizer burn-in.
  value_burnin_epochs: int = 1

  # 0 means no microbatching
  microbatch_size: int = 0
  teacher_mbs: int = 0
  value_mbs: int = 0

  teacher_dtype: DType = DType.FP32
  value_dtype: DType = DType.FP32
  policy_dtype: DType = DType.FP32

  policy_loss_scale: tp.Optional[float] = None
  value_loss_scale: tp.Optional[float] = None

  def __post_init__(self):
    if type(self.policy_warmup_updates) is not int or self.policy_warmup_updates < 0:
      raise ValueError('policy_warmup_updates must be a nonnegative integer')
    if type(self.stalling_grace_frames) is not int or not 0 <= self.stalling_grace_frames <= 0xffffffff:
      raise ValueError('Invalid stalling grace period')
    for character, multiplier in self.character_kl_multipliers.items():
      if (character.upper() not in melee.Character.__members__
          or melee.Character[character.upper()].value >= embed.embed_char.size
          or not np.isfinite(multiplier) or multiplier < 0):
        raise ValueError('Character KL multipliers require known characters and finite nonnegative values')
    if not 0 < self.sample_temperature < float('inf'):
      raise ValueError('sample_temperature must be finite and positive')
    if not 0 <= self.forecast_weight < float('inf'):
      raise ValueError('forecast_weight must be finite and nonnegative')
    if self.optimizer not in ('adam', 'muon', 'normuon'):
      raise ValueError('optimizer must be adam, muon or normuon')
    if not 0 <= self.adam_beta1 < 1:
      raise ValueError('adam_beta1 must be in [0, 1)')
    if self.damage_final_ratio is None:
      if self.damage_anneal_start_update != 1 or self.damage_anneal_end_update is not None:
        raise ValueError('Damage annealing requires damage_final_ratio')
    else:
      if (self.damage_anneal_start_update < 1 or self.damage_anneal_end_update is None
          or self.damage_anneal_end_update <= self.damage_anneal_start_update):
        raise ValueError('Damage annealing requires end update > start update >= 1')
      if not all(0 <= x < float('inf') for x in (
          self.reward.damage_ratio, self.damage_final_ratio)):
        raise ValueError('Damage annealing ratios must be finite and nonnegative')
    if self.kl_teacher_final_weight is None:
      if (self.kl_teacher_anneal_updates != 0 or
          self.kl_teacher_anneal_start_update != 1 or
          self.kl_teacher_anneal_end_update is not None):
        raise ValueError('KL annealing requires kl_teacher_final_weight')
    else:
      if self.kl_teacher_anneal_start_update < 1:
        raise ValueError('kl_teacher_anneal_start_update must be positive')
      if self.kl_teacher_anneal_end_update is None:
        if self.kl_teacher_anneal_updates < 2:
          raise ValueError('kl_teacher_anneal_updates must be at least 2')
      else:
        if self.kl_teacher_anneal_updates != 0:
          raise ValueError('Choose KL annealing end update or duration, not both')
        if self.kl_teacher_anneal_end_update <= self.kl_teacher_anneal_start_update:
          raise ValueError('KL annealing end update must exceed start update')
      if not all(0 <= w < float('inf') for w in (
          self.kl_teacher_weight, self.kl_teacher_final_weight)):
        raise ValueError('KL annealing weights must be finite and nonnegative')
    if self.policy_dtype is DType.FP16 and self.policy_loss_scale is None:
      self.policy_loss_scale = _DEFAULT_FP16_LOSS_SCALE
      logging.warning(f'Set default policy loss scale for FP16 to {self.policy_loss_scale} to stabilize training.')
    if self.value_dtype is DType.FP16 and self.value_loss_scale is None:
      self.value_loss_scale = _DEFAULT_FP16_LOSS_SCALE
      logging.warning(f'Set default value loss scale for FP16 to {self.value_loss_scale} to stabilize training.')

class LearnerState(tp.NamedTuple):
  teacher: RecurrentState
  value_function: RecurrentState


class NonfiniteActorKL(FloatingPointError):
  def __init__(self, diagnostics: dict):
    super().__init__('Nonfinite actor KL after PPO update')
    self.diagnostics = diagnostics


class NonfiniteValue(FloatingPointError):
  def __init__(self, diagnostics: dict):
    super().__init__('Nonfinite critic forward output; value update rejected')
    self.diagnostics = diagnostics


class LearnerOutputs(tp.NamedTuple):
  teacher: UnrollOutputs
  value: vf_lib.ValueOutputs


def get_frames(trajectory: Trajectory) -> data.Frames:
  """Gives time-major frames with actions taken."""
  state_action = data.StateAction(
      state=trajectory.states,
      action=(trajectory.actions.controller_state if isinstance(trajectory.value_actions, tuple)
              and not trajectory.value_actions else trajectory.value_actions),
      name=trajectory.name,
      teammate_name=trajectory.teammate_name,
  )
  return data.Frames(state_action, trajectory.is_resetting, trajectory.rewards)


def get_delayed_frames(trajectory: Trajectory) -> data.Frames:
  """Gives time-major frames with delayed actions, for teacher/policy unroll."""
  delay = len(trajectory.delayed_actions)

  actions = get_frames(trajectory).state_action.action
  if delay:
    delayed_cs = [jax.tree.map(lambda t: t[np.newaxis], sa.controller_state)
                  for sa in trajectory.delayed_actions]
    actions = jax.tree.map(lambda *ts: jnp.concatenate(ts, axis=0)[delay:],
                           trajectory.actions.controller_state, *delayed_cs)
  if not trajectory.policy_chunks and not (
      isinstance(trajectory.policy_seed, tuple) and not trajectory.policy_seed):
    actions = jax.tree.map(
        lambda current, seed: jnp.where(trajectory.policy_seed_mask, seed, current),
        actions, trajectory.policy_seed)

  state_action = data.StateAction(
      state=trajectory.states,
      action=actions,
      name=trajectory.name,
      teammate_name=trajectory.teammate_name,
  )
  return data.Frames(state_action, trajectory.is_resetting, trajectory.rewards)


def unroll_action_chunks(policy, trajectory, initial_state, length, *, return_features=False,
                         advance_all=False):
  """Score the actor's chunks at observation rows 0, S, 2S and so on.

  In the delayed action array, row t+1 ends the first transition of the
  chunk chosen at observation t. The actor supplies its original previous
  block and reset flags, including resets in the preceding rollout.
  """
  skip = policy.frame_skip
  context = trajectory.policy_chunks
  if not context:
    raise ValueError('Chunk scoring requires actor decision records')
  decisions = (length + skip - 1) // skip
  padded = decisions * skip
  state_action = get_delayed_frames(trajectory).state_action
  # The last decision may straddle the rollout boundary (19/4). Its
  # remaining commands are in delayed_actions. Only score executed rows.
  full = jax.tree.map(lambda x: x[1:padded + 1], state_action.action)
  targets = jax.tree.map(lambda x: x[:length], full)
  previous = [jax.tree.map(lambda x: x[:decisions, :, i], context.previous_actions)
              for i in range(-skip, 0)]
  target_blocks = [jax.tree.map(lambda x: x[i::skip], full) for i in range(skip)]
  if getattr(policy.network, 'looped', False):
    if not context.prefix or policy.movement_feedback or policy.decoder_source is not None:
      raise ValueError('Looped PPO requires observation history and an unconditioned actor')
    features, final_state = policy.network.rollout_features(
        state_action.state, context, decisions, initial_state, advance_all=advance_all)
  else:
    observe = slice(0, length, skip)
    inputs = data.StateAction(
        state=jax.tree.map(lambda x: x[observe], state_action.state),
        action=previous, name=state_action.name[observe],
        teammate_name=jax.tree.map(lambda x: x[observe], state_action.teammate_name))
    features, final_state = policy.network.unroll(
        inputs, context.is_resetting[:decisions], initial_state)
  distances = policy.controller_head.distance_outputs(features, previous, target_blocks)
  logits = jax.tree.map(
      lambda *x: jnp.stack(x, axis=1).reshape(padded, *x[0].shape[1:])[:length],
      *(output.logits for output in distances))
  if return_features:
    return logits, targets, final_state, features
  return logits, targets, final_state


def _chunk_rows(x, skip, fill=0):
  extra = -x.shape[0] % skip
  if extra:
    x = jnp.pad(x, ((0, extra), (0, 0)), constant_values=fill)
  return x.reshape(-1, skip, x.shape[1])


def chunk_policy_weights(trajectory, delay, skip):
  """Find the contiguous live interval of each action chunk and its weight."""
  counts = jnp.cumsum(trajectory.is_resetting, axis=0, dtype=jnp.int32)
  ends = _chunk_rows(counts[delay + 1:], skip, fill=-1)
  starts = counts[:counts.shape[0] - delay - 1:skip]
  eligible = ends == starts[:, None]
  weight = None
  if trajectory.loss_weights:
    weight = _chunk_rows(trajectory.loss_weights.policy[delay:-1], skip)
    eligible &= weight > 0
  # Only a teacher-forced opening may precede the first sampled slot.
  # Continue to reject gaps, resets and arbitrarily masked prefixes.
  context = trajectory.policy_chunks
  opening = False
  if context and not isinstance(context.scripted, tuple):
    forced = _chunk_rows(context.scripted[:len(counts) - delay - 1], skip)
    opening = jnp.cumprod(forced, axis=1, dtype=jnp.int32).astype(jnp.bool_)
    eligible &= ~forced
  prefix = jnp.cumprod(eligible | opening, axis=1, dtype=jnp.int32).astype(jnp.bool_)
  prefix &= eligible
  valid = prefix & ~jnp.any(eligible & ~prefix, axis=1, keepdims=True)
  if weight is not None:
    weight = jnp.where(valid, weight, 0.).sum(axis=1)
    weight /= jnp.maximum(valid.sum(axis=1), 1)
  return valid, weight


def update_rewards(
    trajectory: Trajectory,
    reward_config: reward_lib.RewardConfig,
    scenario_rewards: tp.Sequence[dict] = (),
    combo_scenarios: tp.Sequence[bool] = (),
    *, stalling_grace_frames: int = 0, stall_streaks=None, smash_stats=None,
    respawn_idle=None,
) -> Trajectory:
  frames = (trajectory.reward_data if isinstance(trajectory.reward_data, np.ndarray) else
            reward_lib.reward_frames(trajectory.states, trajectory.is_resetting))
  scenario_ids = trajectory.scenario_id if isinstance(trajectory.scenario_id, np.ndarray) else None
  if scenario_rewards and scenario_ids is None:
    raise ValueError('Scenario rewards require trajectory scenario IDs')
  baseline_configs = None
  if combo_scenarios:
    if len(combo_scenarios) != len(scenario_rewards) or scenario_ids is None:
      raise ValueError('Combo reward components require matching scenario metadata')
    baseline_configs = [{} if combo else overrides
                        for combo, overrides in zip(combo_scenarios, scenario_rewards)]
  outcome = trajectory.outcome
  rollout = dict(smash_stats=smash_stats, respawn_idle=respawn_idle)
  if stalling_grace_frames:
    rollout.update(stalling_grace_frames=stalling_grace_frames, stall_streaks=stall_streaks)
  live_terms = ('coordination_per_second', 'peach_downsmash_penalty', 'marth_fsmash_penalty',
                'needle_support_bonus', 'respawn_idle_penalty')
  if trajectory.loss_weights and (stalling_grace_frames
      or any(getattr(reward_config, k) for k in live_terms)
      or any(r.get(k) for r in scenario_rewards for k in live_terms)):
    # Transition t -> t+1 first belongs to the policy at the live handoff.
    rollout['live_weights'] = trajectory.loss_weights.value[:-1]
  result = reward_lib.native_reward.compute(
      frames, **dataclasses.asdict(reward_config),
      configs=scenario_rewards or None, scenario_ids=scenario_ids if scenario_rewards else None,
      is_resetting=trajectory.is_resetting,
      results=outcome.result if outcome else None,
      terminal=outcome.terminal if outcome else None,
      baseline_configs=baseline_configs, **rollout)
  if baseline_configs is None:
    rewards, combo_rewards = result, ()
  else:
    rewards, ordinary = result
    combo_rewards = rewards - ordinary
  if isinstance(trajectory.practice_credit, np.ndarray):
    # The native doubles reward prices each team stock at half the configured
    # stock scale. Only touch frames with an individual practice bonus.
    t, seat = np.nonzero(trajectory.practice_credit)
    if len(t):
      prices = []
      for overrides in scenario_rewards or ({},):
        scale = overrides.get('doubles_scale', reward_config.doubles_scale)
        stock = overrides.get('stock_scale', reward_config.stock_scale)
        prices.append(.5 * stock * (1. if scale is None else scale))
      price = (np.asarray(prices, np.float32)[scenario_ids[t, seat]]
               if scenario_rewards else prices[0])
      rewards[t, seat] += trajectory.practice_credit[t, seat] * price
  if trajectory.policy_chunks and trajectory.policy_chunks.device_states:
    # Keep the host observations available to rollout statistics. The
    # learner can use the same device inputs as the actor.
    trajectory = trajectory._replace(
        states=trajectory.policy_chunks.device_states,
        policy_chunks=trajectory.policy_chunks._replace(device_states=()))
  # The packed C input is host-only; retain just the scalar rewards for JAX.
  return trajectory._replace(rewards=rewards, reward_data=(), combo_rewards=combo_rewards,
                             practice_credit=())


def valid_policy_step_mask(is_resetting: Array, delay: int) -> Array:
  # Samples crossing a deferred reset cannot earn outcomes in their original
  # episode. This includes the action after the terminal observation.
  resets = jnp.asarray(is_resetting, jnp.int32)
  counts = jnp.cumsum(resets, axis=0)
  return counts[delay + 1:] == counts[:counts.shape[0] - delay - 1]


def warmup_schedule(burnin_steps: int, base_value: float):
  burnin = optax.constant_schedule(0)
  normal = optax.constant_schedule(base_value)
  return optax.join_schedules([burnin, normal], [burnin_steps])


class MBKwargs(tp.TypedDict):
  microbatch_size: int
  input_batch_dims: int | tuple
  output_batch_dims: int | tuple

class PPOInputs(tp.NamedTuple, tp.Generic[ControllerType]):
  teacher_logits: ControllerType
  advantages: jax.Array
  trajectory: Trajectory

Metrics = dict[str, tp.Any]
Advantage = jax.Array

# batch axes
_STATE_AXIS = 0
_METRICS_AXIS = 1
_TEACHER_LOGITS_AXIS = 1
_ADVANTAGES_AXIS = 1
_TRAJECTORY_AXES = Trajectory.batch_dims()

class Learner(nnx.Module, tp.Generic[ControllerType]):
  """Implements PPO for RL fine-tuning."""

  def __init__(
      self,
      config: LearnerConfig,
      policy: Policy[ControllerType],
      teacher: Policy[ControllerType],
      value_function: vf_lib.ValueFunction,
      scenario_rewards: tp.Sequence[dict] = (),
      combo_scenarios: tp.Sequence[bool] = (),
      character_modes: tuple[int, ...] = (),
  ) -> None:
    self._config = config
    self._scenario_rewards = tuple(scenario_rewards)
    self._combo_scenarios = tuple(combo_scenarios)
    self._character_modes = character_modes
    self.policy = policy
    self.teacher = teacher
    self.value_function = value_function
    if config.forecast_weight and (
        not getattr(policy.network, 'looped', False)
        or (policy.delay, policy.frame_skip) != (19, 4)
        or any(getattr(policy, name + '_head') is None for name in ('movement', 'latent', 'outcome'))
        or not config.ppo.exact_first_update or config.ppo.num_epochs != 1):
      raise ValueError('Forecasts require V92-style 19/4 heads and a single exact PPO epoch')
    if config.batched_lstm_gradients:
      enable_batched_lstm_gradients(self.policy, self.value_function)
    self._policy_win = config.win_probability.enabled and config.win_probability.source == 'policy'
    if self._policy_win and policy.frame_skip > 1:
      raise ValueError('Frameskip PPO requires a separate win predictor')
    if self._policy_win and config.ppo.num_batches % config.win_probability.target_batches:
      raise ValueError('win_probability.target_batches must divide ppo.num_batches')

    self._controller_embedding = policy.controller_head.controller_embedding
    self.kl_teacher_weight = nnx.Variable(jnp.array(config.kl_teacher_weight, jnp.float32))
    if config.policy_dtype is DType.FP16:
      self.policy_loss_scale = nnx.Variable(jnp.array(config.policy_loss_scale, jnp.float32))
      self.policy_scale_finite_steps = nnx.Variable(jnp.array(0, jnp.int32))
      self.policy_rejections = nnx.Variable(jnp.array(0, jnp.int32))

    # The policy update is accumulated across the trajectories in one epoch.
    # For the first value_burnin_epochs we don't train the policy at all.
    # Then for the next optimizer_burnin_epochs we train the policy for a
    # single epoch with learning_rate=0 to initialize the optimizer state.

    optimizer = (matrix_optimizers.rl_muon if config.optimizer == 'muon' else
                 functools.partial(optax.adam, b1=config.adam_beta1))
    self.policy_schedule = warmup_schedule(
        config.optimizer_burnin_epochs, config.learning_rate)
    if config.optimizer == 'normuon':
      # Same hidden matrices and 3x multiplier as IL, without weight decay.
      # current_learning_rate handles burn-in, ramp and live overrides for
      # both partitions. The independently trained critic stays on Adam.
      policy_tx = normuon.split(optimizer(1.), 1., 0.)
    else:
      policy_tx = optimizer(warmup_schedule(config.optimizer_burnin_epochs, 1.))
    self.policy_optimizer = nnx.Optimizer(
        policy, optimizers.with_learning_rate(policy_tx, config.learning_rate), wrt=nnx.Param)
    self.value_optimizer = nnx.Optimizer(
        value_function, optimizers.with_learning_rate(optimizer(1.),
            config.learning_rate if config.value_learning_rate is None
            else config.value_learning_rate), wrt=nnx.Param)
    self.value_loss_scale = nnx.Variable(jnp.array(config.value_loss_scale or 1., jnp.float32))
    self.value_scale_finite_steps = nnx.Variable(jnp.array(0, jnp.int32))
    self.value_rejections = nnx.Variable(jnp.array(0, jnp.int32))

    self.discount = rl_lib.discount_from_halflife(config.reward_halflife)
    character_kl = np.ones(embed.embed_char.size, np.float32)
    for character, multiplier in config.character_kl_multipliers.items():
      character_kl[melee.Character[character.upper()].value] = multiplier
    self._character_kl = tuple(float(x) for x in character_kl)
    self._use_character_kl = bool(np.any(character_kl != 1))
    # Negative entries use the launch configuration; values are dynamic under JIT.
    self.live_values = nnx.Variable(jnp.full(len(runtime_controls.NAMES), -1., jnp.float32))

    mbs = self._config.microbatch_size

    teacher_mbs = self._config.teacher_mbs or mbs
    teacher_mbkwargs = MBKwargs(
        microbatch_size=teacher_mbs,
        input_batch_dims=(_TRAJECTORY_AXES, _STATE_AXIS),
        output_batch_dims=(_TEACHER_LOGITS_AXIS, _STATE_AXIS),
    )
    unroll_teacher = jax_utils.with_compute_dtype(
        self._unroll_teacher, config.teacher_dtype.dtype)
    self._unroll_teacher_mb = jax_utils.microbatch_fn(
        jax_utils.no_loss(unroll_teacher),
        **teacher_mbkwargs
    )
    self.unroll_teacher = jax_utils.run_loss_fn(
        self.teacher, unroll_teacher,
        **teacher_mbkwargs,
    )

    value_mbkwargs = MBKwargs(
        microbatch_size=self._config.value_mbs or mbs,
        input_batch_dims=(_TRAJECTORY_AXES, _STATE_AXIS, 0),
        output_batch_dims=(_METRICS_AXIS, _STATE_AXIS, _ADVANTAGES_AXIS),
    )
    unroll_vf = jax_utils.with_compute_dtype(
        self._unroll_vf, config.value_dtype.dtype)
    self._unroll_vf_mb = jax_utils.microbatch_fn(
        self._unroll_vf, **value_mbkwargs)
    self.unroll_vf = jax_utils.run_loss_fn(
        self.value_function,
        unroll_vf,
        **value_mbkwargs,
    )
    self.train_vf = jax_utils.cached_partial(
        jax_utils.nnx_jit(Learner._train_value, donate_argnums=(2,)), self)

    predict_win = jax_utils.microbatch_fn(
        jax_utils.no_loss(jax_utils.with_compute_dtype(self._predict_win, config.policy_dtype.dtype)),
        microbatch_size=mbs,
        input_batch_dims=(_TRAJECTORY_AXES,), output_batch_dims=1)
    self.predict_win = jax_utils.cached_partial(jax_utils.nnx_jit(predict_win), self.policy)

    jit_ppo_epoch = jax_utils.nnx_jit(
        Learner[ControllerType].ppo_epoch,
        donate_argnums=0,
        static_argnames=['train', 'on_policy'])
    self.jit_ppo_epoch = jax_utils.cached_partial(jit_ppo_epoch, self)

    fused_ppo = jax_utils.nnx_jit(
        Learner[ControllerType]._ppo,
        donate_argnums=0,
        static_argnames=['num_epochs'],
    )
    self.fused_ppo = jax_utils.cached_partial(fused_ppo, self)

  def initial_state(
      self, batch_size: int, rngs: tp.Optional[nnx.Rngs] = None,
  ) -> LearnerState:
    if rngs is None:
      rngs = nnx.Rngs(0)

    teacher_state = jax_utils.cast_floats_to_dtype(
        self.teacher.initial_state(batch_size, rngs),
        dtype=self._config.teacher_dtype.dtype)

    value_state = jax_utils.cast_floats_to_dtype(
        self.value_function.initial_state(batch_size, rngs),
        dtype=self._config.value_dtype.dtype)

    return LearnerState(
        teacher=teacher_state,
        value_function=value_state,
    )

  def policy_variables(self, to_numpy: bool = True):
    """Returns policy state for actor update via evaluators.update_variables."""
    return self.policy.get_state(to_numpy=to_numpy)

  def _sum_leaves(self, embedding: embed.Embedding, struct) -> Array:
    return functools.reduce(jnp.add, embedding.flatten(struct))

  def _compute_kl(self, logits_p: ControllerType, logits_q: ControllerType) -> Array:
    """Computes total KL(P||Q) summed over all controller components."""
    kls = self._controller_embedding.map(
        lambda e, lp, lq: e.kl_divergence(lp, lq),
        logits_p, logits_q)
    return self._sum_leaves(self._controller_embedding, kls)

  def _compute_entropy(self, logits: ControllerType) -> Array:
    """Computes total entropy H(P) summed over all controller components."""
    entropies = self._controller_embedding.map(
        lambda e, l: e.entropy(l), logits)
    return self._sum_leaves(self._controller_embedding, entropies)

  def _get_log_prob(self, logits: ControllerType, action: ControllerType) -> Array:
    """Computes log P(action | logits) summed over all controller components."""
    distances = self._controller_embedding.map(
        lambda e, l, a: e.distance(l, a), logits, action)
    return -self._sum_leaves(self._controller_embedding, distances)

  def _unroll_teacher(
      self,
      teacher: Policy[ControllerType],
      trajectory: Trajectory,
      initial_state: RecurrentState,
  ) -> tuple[jax_utils.Loss, ControllerType, RecurrentState]:
    if teacher.frame_skip > 1:
      # Carry the teacher through all observations, including the last D
      # physical rows whose actions are still in the delay queue.
      length = trajectory.is_resetting.shape[0] - 1
      if getattr(teacher.network, 'looped', False):
        length -= teacher.delay
      logits, actions, final_state = unroll_action_chunks(
          teacher, trajectory, initial_state, length, advance_all=True)
      return -self._get_log_prob(logits, actions), logits, final_state

    teacher_frames = get_delayed_frames(trajectory)
    outputs = teacher.unroll(teacher_frames, initial_state)
    loss = -outputs.log_probs  # unused
    return loss, outputs.distances.logits, outputs.final_state

  def _unroll_vf(
      self,
      value_function: vf_lib.ValueFunction,
      trajectory: Trajectory,
      initial_state: RecurrentState,
      discount: Array,
  ) -> tuple[jax_utils.Loss, Metrics, RecurrentState, Advantage]:
    if self._config.shared_critic:
      return value_function.loss(trajectory, discount)
    value_frames = get_frames(trajectory)
    if trajectory.policy_chunks:
      # The reset transition discards the requested action.
      neutral = self._controller_embedding.from_state(neutral_controller(()))
      state_action = value_frames.state_action
      reset = trajectory.is_resetting
      if not isinstance(trajectory.policy_seed_mask, tuple):
        reset = reset & ~trajectory.policy_seed_mask
      actions = jax.tree.map(
          lambda neutral, action: jax_utils.where(reset, neutral, action),
          neutral, state_action.action)
      value_frames = value_frames._replace(state_action=state_action._replace(action=actions))
    context = (vf_lib.combo_context_mask(
        trajectory.scenario_id, self._combo_scenarios, trajectory.outcome)
        if getattr(value_function, 'combo_context', False) else ())
    outputs, final_state = value_function.loss(
        value_frames, initial_state, discount,
        outcome=trajectory.outcome,
        win_config=None if self._policy_win else self._config.win_probability,
        return_predictions=self._config.return_calibration,
        combo_context=context, combo_rewards=trajectory.combo_rewards)
    # b16 metrics are annoying to log and print
    metrics = utils.map_single_structure(
        lambda x: jnp.astype(x, jnp.float32), outputs.metrics)
    loss = outputs.loss
    if trajectory.loss_weights:
      weight = trajectory.loss_weights.value[:-1]
      loss = jnp.where(weight > 0, loss, 0) * weight
      metrics = jax.tree.map(lambda x: jnp.where(weight > 0, x, 0), metrics)
    return loss, metrics, final_state, outputs.advantages

  def _predict_win(self, policy, trajectory):
    frames = get_delayed_frames(trajectory)
    initial = jax_utils.cast_floats_to_dtype(
        trajectory.initial_state, jax_utils.module_dtype(policy))
    outputs, _ = policy.network.unroll(frames.state_action, frames.is_resetting, initial)
    predictions = jax.nn.sigmoid(win_lib.logits(
        policy.win_head, outputs, game=frames.state_action.state))
    return jnp.zeros_like(predictions), predictions

  def _predict_win_from_prefix(self, policy, trajectory, policy_outputs):
    """Finish the forecast sequence using PPO's existing recurrent prefix."""
    frames = get_delayed_frames(trajectory)
    start = policy_outputs.outputs.shape[0]
    tail, _ = policy.network.unroll(
        jax.tree.map(lambda x: x[start:], frames.state_action),
        frames.is_resetting[start:], policy_outputs.final_state)
    outputs = jnp.concatenate((policy_outputs.outputs, tail), axis=0)
    predictions = jax.lax.stop_gradient(jax.nn.sigmoid(win_lib.logits(
        policy.win_head, outputs, game=frames.state_action.state)))
    return predictions, win_lib.targets(predictions, trajectory.outcome, trajectory.is_resetting)

  def unroll(
      self,
      trajectory: Trajectory,
      initial_state: LearnerState,
      *, stall_streaks=None, respawn_idle=None,
  ):
    trajectory = jax.device_put(self.prepare_rewards(
        trajectory, stall_streaks, respawn_idle=respawn_idle))
    _, teacher_state = self.unroll_teacher(trajectory, initial_state.teacher)
    metrics, vf_state, _ = self.unroll_vf(
        trajectory, initial_state.value_function,
        jnp.broadcast_to(self.current_discount(), trajectory.rewards.shape[1:]))
    return metrics, LearnerState(teacher=teacher_state, value_function=vf_state)

  def ppo_loss(
      self,
      policy: Policy,
      advantages: jax.Array,
      teacher_logits: ControllerType,
      trajectory: Trajectory,
      win_targets=(),
      *,
      on_policy: bool = False,
  ) -> tp.Tuple[jax_utils.Loss, dict]:
    """Computes policy gradients for one PPO step.

    Value function outputs are for [0, U] while policy outputs are for
    [D, U+D]. This means we can only train on steps [D, U].

    Args:
      outputs: Pre-computed teacher and value function outputs.
      trajectory: The collected trajectory.

    Returns:
      Tuple of (gradients, metrics dict).
    """
    delay = policy.delay  # D
    skip = policy.frame_skip
    remove_first = lambda t: t[delay:] if delay > 0 else t
    remove_last = lambda t: t[:t.shape[0] - delay] if delay > 0 else t

    # Advantages from [0, U]: take [D, U] -> U-D steps.
    if self._config.shared_critic:
      labels = jax.lax.stop_gradient(advantages)
      advantages, critic_targets = labels[..., 0], labels[..., 1]
    elif trajectory.policy_chunks and not isinstance(trajectory.policy_chunks.scripted, tuple):
      first = shared_critic.action_rows(trajectory, delay, skip)
      advantages = jax.lax.stop_gradient(advantages[first, jnp.arange(advantages.shape[1])])
    else:
      advantages = jax.lax.stop_gradient(advantages[delay::skip])

    # A looped teacher already emits only the executed interval.
    length = trajectory.rewards.shape[0] - delay
    teacher_logits = utils.map_nt(lambda x: x[:length], teacher_logits)

    # Actor (old policy) logits and log probs for steps [D+1, U+1].
    actor_outputs = utils.map_single_structure(
        lambda t: t[1 + delay:], trajectory.actions)
    actor_logits = actor_outputs.logits
    policy_dtype = jax_utils.module_dtype(policy)
    initial_state = jax_utils.cast_floats_to_dtype(
        trajectory.initial_state, policy_dtype)
    compute_win_targets = self._policy_win and not win_targets
    if skip > 1:
      new_logits, actions, _, features = unroll_action_chunks(
          policy, trajectory, initial_state, length, return_features=True)
      # The actor and teacher logits store conditional distributions along
      # the same sampled autoregressive prefix. Reduce these in FP32.
      # Sampling applies temperature in FP32 but returns raw logits.
      # Replay all three distributions at that same temperature.
      temperature = self._config.sample_temperature
      new_logits, actor_logits, teacher_logits = jax.tree.map(
          lambda x: x.astype(jnp.float32) / temperature, (new_logits, actor_logits, teacher_logits))
      slots, weight = chunk_policy_weights(trajectory, delay, skip)
      valid = slots.any(axis=1)
      consumed = slots.reshape(-1, slots.shape[-1])[:length]
      actor_logits = jax.tree.map(
          lambda logits: jax_utils.where(consumed, logits, jnp.zeros((), logits.dtype)),
          actor_logits)
      new_log_probs = self._get_log_prob(new_logits, actions)

      def sum_slots(x):
        return jnp.where(slots, _chunk_rows(x, skip), 0.).sum(axis=1)
    else:
      # Policy frames: states [0, U-D+1], actions [D, U+1].
      policy_frames = data.Frames(
          state_action=data.StateAction(
              state=jax.tree.map(remove_last, trajectory.states),
              action=jax.tree.map(remove_last, get_delayed_frames(trajectory).state_action.action),
              name=remove_last(trajectory.name),
              teammate_name=jax.tree.map(remove_last, trajectory.teammate_name),
          ),
          is_resetting=remove_last(trajectory.is_resetting),
          reward=remove_first(trajectory.rewards),
      )
      policy_outputs = policy.unroll_with_outputs(policy_frames, initial_state)
      if compute_win_targets:
        if self._config.win_probability.target_batches != 1:
          raise ValueError('Computing win targets within PPO requires one-batch targets')
        win_predictions, win_targets = self._predict_win_from_prefix(
            policy, trajectory, policy_outputs)
      new_logits = policy_outputs.distances.logits
      new_log_probs = -policy_outputs.imitation_loss
      valid = valid_policy_step_mask(trajectory.is_resetting, delay)
      weight = None
      if trajectory.loss_weights:
        weight = trajectory.loss_weights.policy[delay:-1]
        valid &= weight > 0
      def sum_slots(x):
        return x

    actor_log_probs = jax.lax.stop_gradient(
        self._get_log_prob(actor_logits, actor_outputs.controller_state))

    # KL divergences (computed over full output distribution, not just sampled action).
    # Forward KL to teacher: incentivizes refining human actions over covering all of them.
    teacher_kl = self._compute_kl(new_logits, teacher_logits)
    # KL of old actor from new policy: used to abort excessive updates.
    actor_kl = self._compute_kl(actor_logits, new_logits)
    reverse_teacher_kl = self._compute_kl(teacher_logits, new_logits)
    entropy = self._compute_entropy(new_logits)

    # The actions in a block are one decision. Clip the joint likelihood ratio once.
    # Invalid actions are masked before exp to avoid 0*inf gradients.
    log_rhos = jnp.where(valid, sum_slots(new_log_probs - actor_log_probs), 0)
    if skip > 1:
      # Preserve the single-frame peak before reducing the block for PPO.
      peak_actor_kl = jnp.where(slots, _chunk_rows(actor_kl, skip), 0.).max(axis=1)
      # Keep KL, entropy and loss in per-frame units for existing settings.
      teacher_kl, actor_kl, reverse_teacher_kl, entropy = (
          sum_slots(x) / skip for x in (teacher_kl, actor_kl, reverse_teacher_kl, entropy))
    eps = self._config.ppo.epsilon
    if on_policy:
      # Before the first update both policies have identical weights. Use
      # the same score for the fixed denominator so FP16 replay roundoff
      # cannot clip the gradient. The actor KL has zero derivative here.
      log_prob = jnp.where(valid, sum_slots(new_log_probs), 0.)
      ratio = jnp.exp(log_prob - jax.lax.stop_gradient(log_prob))
      ppo_objective = ratio * advantages
    else:
      rhos = jnp.exp(log_rhos)
      clipped_rhos = jnp.exp(jnp.clip(log_rhos, -eps, eps))
      ppo_objective = jnp.minimum(rhos * advantages, clipped_rhos * advantages)
    if skip > 1:
      ppo_objective /= skip

    kl_teacher_weight = self.current_kl_weight()
    if self._use_character_kl:
      character = trajectory.states.p0.character[:length:skip]
      kl_teacher_weight = kl_teacher_weight * jnp.asarray(self._character_kl)[character]
    loss = (
        - self._config.policy_gradient_weight * ppo_objective
        + (0. if on_policy else self._config.ppo.beta * actor_kl)
        + kl_teacher_weight * teacher_kl
        + self._config.reverse_kl_teacher_weight * reverse_teacher_kl
        - self._config.entropy_weight * entropy
    )

    if self._config.shared_critic:
      # The head has its own optimizer. Only the actor trunk receives
      # this loss, at the same gradient scale used during imitation.
      prediction = self.value_function.head.predict(features)[..., -1]
      loss += self._config.value_cost * jnp.square(prediction - critic_targets)

    metrics = dict(
        total_loss=loss,
        ppo_objective=ppo_objective,
        teacher_kl=teacher_kl,
        entropy=entropy,
        actor_kl=actor_kl,
        reverse_teacher_kl=reverse_teacher_kl,
    )
    loss = jnp.where(valid, loss, 0)
    if weight is not None:
      loss *= weight
    metrics = jax.tree.map(lambda x: jnp.where(valid, x, 0), metrics)
    if on_policy and self._config.forecast_weight:
      auxiliary, metrics['forecast'] = forecasts.loss(policy, trajectory, features, slots)
      loss += self._config.forecast_weight * auxiliary
    metrics['valid_fraction'] = valid.astype(jnp.float32)
    if skip > 1:
      metrics['peak_actor_kl'] = peak_actor_kl
      metrics['log_ratio_squared'] = jnp.square(log_rhos)
      metrics['clipped'] = ((advantages > 0) & (log_rhos > eps)
                            | (advantages < 0) & (log_rhos < -eps))
    if self._policy_win:
      labels, known, win_valid = jax.tree.map(remove_last, win_targets)
      if trajectory.loss_weights:
        win_valid &= remove_last(trajectory.loss_weights.value[:-1]) > 0
      config = self._config.win_probability
      logits = win_lib.logits(policy.win_head, policy_outputs.outputs,
          config.trunk_gradient_scale,
          game=jax.tree.map(lambda x: x[:-1], policy_frames.state_action.state))
      win_loss = optax.sigmoid_binary_cross_entropy(logits, jax.lax.stop_gradient(labels))
      win_loss = jnp.where(win_valid, win_loss, 0)
      if trajectory.loss_weights:
        win_loss *= remove_last(trajectory.loss_weights.value[:-1])
      loss += config.loss_weight * win_loss
      metrics['win_probability'] = dict(
          loss=win_loss, valid_fraction=win_valid.astype(jnp.float32),
          outcome_target_fraction=(known & win_valid).astype(jnp.float32))
      if compute_win_targets:
        metrics['_win_predictions'] = win_predictions
        metrics['_win_targets'] = win_targets
    return loss, metrics

  def _apply_value_gradients(self, grads, forward_finite):
    all_finite = lambda tree: jax.tree.reduce(
        jnp.logical_and, jax.tree.map(lambda x: jnp.all(jnp.isfinite(x)), tree),
        initializer=jnp.array(True))
    gradients_finite = all_finite(grads)
    old_value = jax.tree.map(lambda x: x, nnx.state(self.value_function))
    old_optimizer = jax.tree.map(lambda x: x, nnx.state(self.value_optimizer))
    learning_rate = self.current_learning_rate(value=True)
    self.value_optimizer.update(self.value_function, grads, learning_rate=learning_rate)
    update_finite = all_finite((nnx.state(self.value_function), nnx.state(self.value_optimizer)))
    accepted = forward_finite & gradients_finite & update_finite
    select = lambda new, old: jnp.where(accepted, new, old)
    nnx.update(self.value_function,
               jax.tree.map(select, nnx.state(self.value_function), old_value))
    nnx.update(self.value_optimizer,
               jax.tree.map(select, nnx.state(self.value_optimizer), old_optimizer))
    scale = self.value_loss_scale[...]
    if self._config.value_dtype is DType.FP16:
      grow = self.value_scale_finite_steps[...] == 2000
      self.value_loss_scale[...] = jnp.where(accepted,
          jnp.where(grow, jnp.minimum(scale * 2, jnp.finfo(jnp.float32).max), scale),
          jnp.maximum(scale * .5, jnp.finfo(jnp.float32).tiny))
      self.value_scale_finite_steps[...] = jnp.where(
          grow | ~accepted, 0, self.value_scale_finite_steps[...] + 1)
    self.value_rejections[...] += (~accepted).astype(jnp.int32)
    return dict(learning_rate=learning_rate, skipped=(~accepted).astype(jnp.float32),
        forward_finite=forward_finite.astype(jnp.float32),
        gradients_finite=gradients_finite.astype(jnp.float32),
        update_finite=update_finite.astype(jnp.float32), loss_scale=scale,
        next_loss_scale=self.value_loss_scale[...], rejected_updates=self.value_rejections[...])

  def _train_value(self, trajectory, initial_state, discount):
    grad_fn = jax_utils.microbatched_grads(
        jax_utils.with_compute_dtype(self._unroll_vf, self._config.value_dtype.dtype),
        loss_scale=self.value_loss_scale[...],
        microbatch_size=self._config.value_mbs or self._config.microbatch_size,
        input_batch_dims=(_TRAJECTORY_AXES, _STATE_AXIS, 0),
        output_batch_dims=(_METRICS_AXIS, _STATE_AXIS, _ADVANTAGES_AXIS))
    grads, metrics, final_state, advantage = grad_fn(
        self.value_function, trajectory, initial_state, discount)
    forward_finite = jax.tree.reduce(jnp.logical_and,
        jax.tree.map(lambda x: jnp.all(jnp.isfinite(x)), (metrics, final_state, advantage)),
        initializer=jnp.array(True))
    metrics['grads'] = self._apply_value_gradients(grads, forward_finite)
    return metrics, final_state, advantage

  def _apply_policy_gradients(self, grads, max_grad_norm):
    learning_rate = self.current_learning_rate()
    if self._config.policy_dtype is not DType.FP16:
      self.policy_optimizer.update(self.policy, grads, learning_rate=learning_rate)
      if self._config.forecast_weight:
        self.policy.latent_head.update(self.policy.network.interactions)
      return dict(learning_rate=learning_rate)

    # Reuse the existing FP32 norms: any NaN/Inf gradient makes their max nonfinite.
    finite = jnp.isfinite(max_grad_norm)
    # Flax's AMP example selects the old state to avoid a GPU conditional branch.
    # Detach NNX's mutable wrappers, retaining the original device-array values.
    old_policy = jax.tree.map(lambda x: x, nnx.state(self.policy))
    old_optimizer = jax.tree.map(lambda x: x, nnx.state(self.policy_optimizer))
    self.policy_optimizer.update(self.policy, grads, learning_rate=learning_rate)
    if self._config.forecast_weight:
      self.policy.latent_head.update(self.policy.network.interactions)
    select = lambda new, old: jnp.where(finite, new, old)
    nnx.update(self.policy, jax.tree.map(select, nnx.state(self.policy), old_policy))
    nnx.update(self.policy_optimizer,
               jax.tree.map(select, nnx.state(self.policy_optimizer), old_optimizer))

    # Flax DynamicScale's growth/backoff rules, with NNX state and our norm check.
    # https://github.com/google/flax/blob/main/flax/training/dynamic_scale.py
    scale = self.policy_loss_scale[...]
    grow = self.policy_scale_finite_steps[...] == 2000
    increased = jnp.minimum(scale * 2, jnp.finfo(jnp.float32).max)
    decreased = jnp.maximum(scale * .5, jnp.finfo(jnp.float32).tiny)
    self.policy_loss_scale[...] = jnp.where(finite, jnp.where(grow, increased, scale), decreased)
    self.policy_scale_finite_steps[...] = jnp.where(
        grow | ~finite, 0, self.policy_scale_finite_steps[...] + 1)
    self.policy_rejections[...] += (~finite).astype(jnp.int32)
    return dict(learning_rate=learning_rate, skipped=(~finite).astype(jnp.float32), loss_scale=scale,
                next_loss_scale=self.policy_loss_scale[...],
                rejected_updates=self.policy_rejections[...])

  def ppo_epoch(
      self,
      advantages: list[jax.Array],
      teacher_logits: list[ControllerType],
      trajectories: list[Trajectory],
      win_targets=(),
      train: bool = True,
      on_policy: bool = False,
  ) -> dict:
    """One epoch of PPO: accumulate gradients over all trajectories."""

    if train and self._config.kl_teacher_final_weight is not None:
      self.update_teacher_kl_weight()

    # Instead of scanning over the trajectories we simply batch them and let
    # microbatching handle the scan.

    batch_size = advantages[0].shape[1]
    mbs = self._config.microbatch_size or batch_size

    batched_advantages = utils.map_nt(
        lambda *xs: jnp.concatenate(xs, _ADVANTAGES_AXIS),
        *advantages)
    batched_logits = utils.map_nt(
        lambda *xs: jnp.concatenate(xs, _TEACHER_LOGITS_AXIS),
        *teacher_logits)
    batched_trajectories = utils.map_nt(
        lambda axis, *substructs: jax.tree.map(
            lambda *xs: jnp.concatenate(xs, axis), *substructs),
        _TRAJECTORY_AXES, *trajectories)
    batched_win_targets = (jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=1), *win_targets)
                           if win_targets else ())

    ppo_loss = jax_utils.with_compute_dtype(
        functools.partial(self.ppo_loss, on_policy=on_policy), self._config.policy_dtype.dtype)

    mbkwargs = MBKwargs(
        microbatch_size=mbs,
        input_batch_dims=(_ADVANTAGES_AXIS, _TEACHER_LOGITS_AXIS, _TRAJECTORY_AXES, 1),
        output_batch_dims=1,  # metrics are time-major
    )

    if train:
      loss_scale = (self.policy_loss_scale[...] if self._config.policy_dtype is DType.FP16
                    else self._config.policy_loss_scale)
      grad_fn = jax_utils.microbatched_grads(
          ppo_loss, loss_scale=loss_scale, **mbkwargs)

      grads, metrics = grad_fn(
          self.policy,
          batched_advantages,
          batched_logits,
          batched_trajectories,
          batched_win_targets)

      grads_dict = nnx.to_pure_dict(grads)
      grad_norms = jax.tree.map(jnp.linalg.norm, grads_dict)
      max_grad_norm = jax.tree.reduce(jnp.maximum, grad_norms)

      metrics['grads'] = dict(
          norms=grad_norms,
          max_norm=max_grad_norm,
      )

      metrics['grads'].update(self._apply_policy_gradients(grads, max_grad_norm))
    else:
      run_ppo = jax_utils.microbatch_fn(
          jax_utils.no_loss(ppo_loss),
          **mbkwargs)
      (metrics,) = run_ppo(self.policy, batched_advantages, batched_logits,
                           batched_trajectories, batched_win_targets)

    actor_kl = metrics['actor_kl']
    if self.policy.frame_skip > 1:
      slots, weight = chunk_policy_weights(
          batched_trajectories, self.policy.delay, self.policy.frame_skip)
      kl_weight = 1. if weight is None else weight
      used_fraction = slots.mean(axis=1)
      kl_count = jnp.sum(kl_weight * used_fraction)
      valid_weight = kl_weight * slots.any(axis=1)
      valid_count = jnp.sum(valid_weight)
      clip_count = jnp.sum(valid_weight * metrics.pop('clipped'))
      squared_error = jnp.sum(valid_weight * metrics.pop('log_ratio_squared'))
      replay_clip = clip_count / jnp.where(valid_count > 0, valid_count, 1.)
      metrics['chunk_clip_fraction'] = jnp.zeros_like(replay_clip) if on_policy else replay_clip
      if on_policy:
        metrics['replay_clip_fraction'] = replay_clip
      metrics['chunk_log_ratio_rms'] = jnp.sqrt(
          squared_error / jnp.where(valid_count > 0, valid_count, 1.))
      metrics['consumed_slot_fraction'] = used_fraction.mean()
      if self._character_modes and not train:
        skip = self.policy.frame_skip
        stop = slots.shape[0] * skip
        metrics['_character_sums'] = character_metrics.policy_sums(
            self._character_modes, batched_trajectories.scenario_id[:stop:skip],
            batched_trajectories.states.p0.character[:stop:skip],
            batched_trajectories.states.p0.stocks_left[:stop:skip], slots,
            metrics['teacher_kl'], metrics['entropy'])
      for key in ('teacher_kl', 'reverse_teacher_kl', 'entropy'):
        metrics[key] = jnp.sum(metrics[key] * kl_weight) / jnp.where(kl_count > 0, kl_count, 1.)
      max_actor_kl = jnp.max(metrics.pop('peak_actor_kl'))
    else:
      kl_weight = (batched_trajectories.loss_weights.policy[self.policy.delay:-1]
                   if batched_trajectories.loss_weights else jnp.ones_like(actor_kl))
      kl_count = jnp.maximum(jnp.sum(kl_weight), 1.)
      max_actor_kl = jnp.max(actor_kl)
    metrics['actor_kl'] = dict(
        mean=jnp.sum(actor_kl * kl_weight) / jnp.where(kl_count > 0, kl_count, 1.),
        max=max_actor_kl,
    )
    metrics['kl_teacher_weight'] = self.current_kl_weight()
    return metrics

  def _ppo(
      self,
      trajectories: list[Trajectory],
      initial_state: LearnerState,
      num_epochs: int,
      # set jit to false to jit-trace the whole thing
      jit: bool = False,
  ) -> tp.Tuple[LearnerState, dict]:
    assert len(trajectories) == self._config.ppo.num_batches

    if jit:
      unroll_teacher = self.unroll_teacher
      train_vf = self.train_vf
      ppo_epoch = self.jit_ppo_epoch
    else:
      unroll_teacher = jax_utils.partial(self._unroll_teacher_mb, self.teacher)
      train_vf = self._train_value
      ppo_epoch = self.ppo_epoch

    timings: dict[str, float] = {}

    # Unroll teacher + value function, training value function.
    # NOTE: when using sim-envs with large batch sizes, we typically set
    # num_batches = 1, which means that there isn't any benefit from fusing
    # the loop over trajectories with a scan.

    start = time.perf_counter()
    teacher_state = initial_state.teacher
    teacher_logits: list[ControllerType] = []
    for trajectory in trajectories:
      logits, teacher_state = unroll_teacher(trajectory, teacher_state)
      teacher_logits.append(logits)
    timings['teacher'] = time.perf_counter() - start

    start = time.perf_counter()
    value_state = initial_state.value_function
    advantages: list[Advantage] = []
    value_metrics_list: list[Metrics] = []
    win_predictions = []
    return_predictions = []
    for trajectory in trajectories:
      metrics, value_state, advantage = train_vf(
          trajectory, value_state,
          jnp.broadcast_to(self.current_discount(), trajectory.rewards.shape[1:]))
      if self._config.return_calibration:
        return_predictions.append(metrics.pop('_return_predictions'))
      if self._config.win_probability.enabled and not self._policy_win:
        win_predictions.append(metrics.pop('_win_predictions'))
      advantages.append(advantage)
      value_metrics_list.append(metrics)

    # Keep metrics on device while the policy update is being submitted.
    value_metrics = utils.map_nt(
        lambda *xs: jnp.stack(xs).mean(), *value_metrics_list)
    value_metrics['grads'] = dict(value_metrics_list[-1]['grads'])
    value_metrics['grads']['skipped'] = sum(m['grads']['skipped'] for m in value_metrics_list)
    for key in ('forward_finite', 'gradients_finite', 'update_finite'):
      value_metrics['grads'][key] = jnp.stack([m['grads'][key] for m in value_metrics_list]).min()
    if self._config.win_probability.enabled and not self._policy_win:
      stats = value_metrics['win_probability']
      valid_fraction = jnp.maximum(stats['valid_fraction'], 1e-8)
      for key in ('loss', 'prediction', 'prediction_squared', 'advantage',
                  'advantage_squared', 'outcome_target_fraction'):
        stats[key] /= valid_fraction
      stats['prediction_std'] = jnp.sqrt(jnp.maximum(
          stats.pop('prediction_squared') - stats['prediction'] ** 2, 0))
      stats['advantage_rms'] = jnp.sqrt(stats.pop('advantage_squared'))

    timings['vf'] = time.perf_counter() - start

    win_targets = ()
    reuse_win_predictions = (self._policy_win and num_epochs > 0 and
        self._config.win_probability.target_batches == 1 and
        not self._config.win_probability.advantage_weight)
    if reuse_win_predictions:
      timings['win_prediction'] = 0.  # Remaining forecast work runs inside PPO.
    if self._policy_win and not reuse_win_predictions:
      start = time.perf_counter()
      if jit:
        predictions = [self.predict_win(t)[0] for t in trajectories]
      else:
        predict = jax_utils.with_compute_dtype(self._predict_win, self._config.policy_dtype.dtype)
        predictions = [predict(self.policy, t)[1] for t in trajectories]
      win_predictions = [p[:-1] for p in predictions]
      outcomes = [t.outcome for t in trajectories]
      resets = [t.is_resetting for t in trajectories]
      win_targets = win_lib.batch_targets(
          predictions, outcomes, resets, self._config.win_probability.target_batches)
      short_targets = win_lib.batch_targets(predictions, outcomes, resets, 1)
      if self._config.win_probability.advantage_weight:
        advantages = [a + self._config.win_probability.advantage_weight *
                      jnp.where(v, label - p, 0)
                      for a, p, (label, _, v) in zip(advantages, win_predictions, win_targets)]
      timings['win_prediction'] = time.perf_counter() - start

    # Checkpoint policy state for potential reverting.
    # checkpoint = jax_utils.get_module_state(self.policy)

    ppo_epoch = self.jit_ppo_epoch if jit else self.ppo_epoch

    # PPO epochs with gradient updates.
    per_epoch_metrics = []
    for i in range(num_epochs):
      start = time.perf_counter()
      epoch_metrics = ppo_epoch(
          advantages, teacher_logits, trajectories, win_targets, train=True,
          on_policy=(i == 0 and self._config.ppo.exact_first_update))
      if reuse_win_predictions and i == 0:
        predictions = jnp.split(epoch_metrics.pop('_win_predictions'), len(trajectories), axis=1)
        win_predictions = [p[:-1] for p in predictions]
        parts = [jnp.split(x, len(trajectories), axis=1)
                 for x in epoch_metrics.pop('_win_targets')]
        win_targets = list(zip(*parts))
        short_targets = win_targets
      per_epoch_metrics.append(epoch_metrics)
      timings[f'ppo_{i}'] = time.perf_counter() - start

    if self._policy_win:
      value_metrics['win_probability'] = dict(
          outcome_target_fraction=jnp.stack([x[1] for x in win_targets]).mean(),
          one_batch_outcome_target_fraction=jnp.stack([x[1] for x in short_targets]).mean(),
          prediction=jnp.stack(win_predictions).mean(),
          prediction_std=jnp.stack(win_predictions).std())

    # Final eval epoch (no gradient update) to measure post-update KL.
    start = time.perf_counter()
    final_metrics = ppo_epoch(advantages, teacher_logits, trajectories, win_targets, train=False)
    character_sums = final_metrics.pop('_character_sums', None)
    per_epoch_metrics.append(final_metrics)
    timings['ppo_eval'] = time.perf_counter() - start

    metrics = dict(
        ppo_step={str(i): m for i, m in enumerate(per_epoch_metrics)},
        post_update=final_metrics,
        value=value_metrics,
    )
    if character_sums is not None:
      metrics['_character_sums'] = character_sums
    if self._config.policy_dtype is DType.FP16 and num_epochs:
      # Device references only; copied to the host only after a rejected update.
      metrics['_ppo_inputs'] = dict(advantages=advantages, teacher_logits=teacher_logits,
                                    win_targets=win_targets)
    if self._config.win_probability.enabled:
      metrics['_win_predictions'] = win_predictions
    if self._config.return_calibration:
      metrics['_return_predictions'] = return_predictions

    if jit:
      metrics['timing'] = timings

    hidden_state = LearnerState(
        teacher=teacher_state,
        value_function=value_state,
    )

    return hidden_state, metrics

  def ppo(
      self,
      trajectories: list[Trajectory],
      initial_state: LearnerState,
      step: int,
      jit: bool = True,
      *,
      synchronized: bool = False,
      stall_streaks=None, respawn_idle=None,
  ) -> tp.Tuple[LearnerState, dict]:
    """Multi-epoch PPO update.

    Note: this runs in python, not under jit.

    Args:
      trajectories: List of trajectories (one per PPO batch).
      initial_state: Initial recurrent states for teacher and value function.

    Returns:
      Tuple of (new hidden state, metrics dict).
    """

    if self._config.ppo.exact_first_update and not synchronized:
      raise ValueError('Exact first update requires a synchronized rollout')

    # Compute rewards on the host, then share one device trajectory across
    # teacher, value, policy-gradient, and post-update evaluation passes.
    reward_config = self.get_reward_config()
    discount = self.current_discount()
    # Count the acting learner only, before reward packets leave the host.
    moves = ('peach_downsmash', 'marth_fsmash')
    track = any(getattr(reward_config, m + '_penalty') or
                any(r.get(m + '_penalty') for r in self._scenario_rewards) for m in moves)
    smash = reward_lib.native_reward.SmashCounters() if track else None
    if respawn_idle is not None:
      respawn_idle.clear_counts()
    trajectories = [self.prepare_rewards(t, stall_streaks, smash, respawn_idle) for t in trajectories]
    trajectories = [jax.device_put(t) for t in trajectories]

    if step < self._config.value_burnin_epochs:
      num_epochs = 0
    elif step < self._config.value_burnin_epochs + self._config.optimizer_burnin_epochs:
      num_epochs = 1
    else:
      num_epochs = self._config.ppo.num_epochs

    if self._config.fused:
      final_state, metrics = self.fused_ppo(
          trajectories, initial_state, num_epochs)
    else:
      final_state, metrics = self._ppo(
          trajectories, initial_state, num_epochs, jit=jit)

    if respawn_idle is not None:
      metrics['respawn_idle'] = dict(
          occurrences=respawn_idle.occurrences, frames=respawn_idle.frames, cost=respawn_idle.cost)
    if smash is not None:
      metrics['smashes'] = {
          move: dict(frames=row.frames, entries=row.entries, clanks=row.refunds,
                     cost=row.cost, uses_per_minute=row.entries * 3600 / max(1, row.frames))
          for move, row in zip(moves, smash)}
    metrics['damage_ratio'] = reward_config.damage_ratio
    metrics['reward_weights'] = {name: getattr(reward_config, name) or 0.
                                for name in runtime_controls.REWARD_NAMES}
    metrics['discount'] = discount
    metrics['critic_only'] = float(num_epochs == 0)
    if self._config.return_calibration:
      metrics['_return_rewards'] = [t.rewards for t in trajectories]
    final_metrics = metrics['post_update']
    ppo_inputs = metrics.pop('_ppo_inputs', None)

    value_grads = metrics.get('value', {}).get('grads', {})
    if float(value_grads.get('forward_finite', 1)) != 1:
      raise NonfiniteValue(dict(step=step, capture_stage='critic_forward',
          trajectories=jax.device_get(trajectories), metrics=jax.device_get(metrics),
          learner_state=self.get_state(), final_recurrent_state=jax.device_get(final_state),
          pre_update_state_available=False))
    if float(value_grads.get('skipped', 0)):
      logging.warning('Rejected critic update at step %d; loss scale %s -> %s',
          step, float(value_grads['loss_scale']), float(value_grads['next_loss_scale']))
      if int(value_grads['rejected_updates']) == 1:
        metrics['_rejected_value_update'] = dict(step=step,
            capture_stage='rejected_value_update', pre_update_state_available=False,
            trajectories=jax.device_get(trajectories), metrics=jax.device_get(metrics),
            learner_state=self.get_state(), final_recurrent_state=jax.device_get(final_state))

    # Abort before publishing a policy that moved too far from the actor.
    if not np.isfinite(float(final_metrics['actor_kl']['mean'])):
      # Snapshot only after failure. Incoming teacher/value recurrent buffers
      # may already have been donated; this is not an exact pre-update replay.
      raise NonfiniteActorKL(dict(
          step=step,
          trajectories=jax.device_get(trajectories),
          metrics=jax.device_get(metrics),
          learner_state=self.get_state(),
          final_recurrent_state=jax.device_get(final_state),
          capture_stage='post_update',
          pre_update_state_available=False,
      ))
    if final_metrics['actor_kl']['mean'] > self._config.ppo.max_mean_actor_kl:
      raise ValueError(f"Mean actor KL after PPO update is too high: {final_metrics['actor_kl']['mean']}")

    # The post-update KL check above has already synchronized the learner.
    for epoch, epoch_metrics in metrics['ppo_step'].items():
      grads = epoch_metrics.get('grads', {})
      if not float(grads.get('skipped', 0)):
        continue
      logging.warning('Rejected PPO epoch %s at step %d; loss scale %s -> %s',
                      epoch, step, float(grads['loss_scale']), float(grads['next_loss_scale']))
      if int(grads['rejected_updates']) == 1:
        metrics['_rejected_update'] = dict(
            step=step, epoch=epoch, capture_stage='rejected_policy_update',
            replay_scope='policy_epoch', pre_update_state_available=False,
            pre_update_policy_state_available=num_epochs == 1,
            loss_scale=float(grads['loss_scale']),
            trajectories=jax.device_get(trajectories), ppo_inputs=jax.device_get(ppo_inputs),
            learner_state=self.get_state(),
            failed_epoch_metrics=jax.device_get(epoch_metrics))
      # Preserve invalid values in the diagnostic dump, not the JSON metric stream.
      metrics['ppo_step'][epoch] = jax.tree.map(
          lambda x: np.nan_to_num(np.asarray(x), nan=0., posinf=0., neginf=0.), epoch_metrics)

    return final_state, metrics

  def set_live_values(self, values):
    self.live_values.set_value(jnp.asarray([
        (0. if values[name] is None else values[name]) if name in values else -1.
        for name in runtime_controls.NAMES], jnp.float32))

  def current_learning_rate(self, *, value=False):
    config = self._config
    name = 'value_learning_rate' if value else 'learning_rate'
    initial = (config.value_learning_rate if value and config.value_learning_rate is not None
               else config.learning_rate)
    override = self.live_values[runtime_controls.NAMES.index(name)]
    rate = jnp.where(override >= 0, override, initial)
    if not value:
      # Only accepted actor steps advance the ramp, including across resumes.
      step = self.policy_optimizer.step[...]
      if config.policy_warmup_updates:
        # NNX counts in uint32, so subtract only after casting.
        update = step.astype(jnp.int32) - config.optimizer_burnin_epochs + 1
        rate *= jnp.clip(update / config.policy_warmup_updates, 0., 1.)
      rate = jnp.where(step < config.optimizer_burnin_epochs, 0., rate)
    return rate

  def current_kl_weight(self):
    initial = (self.kl_teacher_weight[...] if self._config.kl_teacher_final_weight is not None
               else self._config.kl_teacher_weight)
    value = self.live_values[runtime_controls.NAMES.index('kl_teacher_weight')]
    return jnp.where(value >= 0, value, initial)

  def current_discount(self):
    half = self.live_values[runtime_controls.NAMES.index('reward_halflife')]
    discount = jnp.where(half == 0, 1., .5 ** (1 / (60 * jnp.maximum(half, 1e-6))))
    return jnp.where(half >= 0, discount, self.discount)

  def prepare_rewards(self, trajectory, stall_streaks=None, smash_stats=None, respawn_idle=None):
    return update_rewards(trajectory, self.get_reward_config(), self._scenario_rewards,
        self._combo_scenarios if getattr(self.value_function, 'combo_context', False) else (),
        stalling_grace_frames=self._config.stalling_grace_frames, stall_streaks=stall_streaks,
        smash_stats=smash_stats, respawn_idle=respawn_idle)

  def get_reward_config(self) -> reward_lib.RewardConfig:
    config = self._config
    changes = {name: float(value) for name, value in
               zip(runtime_controls.NAMES, np.asarray(self.live_values[...]))
               if name in runtime_controls.REWARD_NAMES and value >= 0}
    # Preserve the older damage schedule for archived runs without a live override.
    if config.damage_final_ratio is not None and 'damage_ratio' not in changes:
      update = max(int(np.asarray(self.policy_optimizer.step)) - config.optimizer_burnin_epochs, 0) + 1
      progress = min(max((update - config.damage_anneal_start_update) / (
          config.damage_anneal_end_update - config.damage_anneal_start_update), 0.), 1.)
      changes['damage_ratio'] = config.reward.damage_ratio + progress * (
          config.damage_final_ratio - config.reward.damage_ratio)
    return dataclasses.replace(config.reward, **changes) if changes else config.reward

  def update_teacher_kl_weight(self) -> Array:
    config = self._config
    # Coefficient for the upcoming one-based policy update; burn-in is excluded.
    update = jnp.maximum(
        self.policy_optimizer.step[...].astype(jnp.int32) - config.optimizer_burnin_epochs, 0) + 1
    start = config.kl_teacher_anneal_start_update
    end = config.kl_teacher_anneal_end_update
    if end is None:
      end = start + config.kl_teacher_anneal_updates - 1
    progress = jnp.clip((update - start) / (end - start), 0., 1.)
    weight = config.kl_teacher_weight + progress * (
        config.kl_teacher_final_weight - config.kl_teacher_weight)
    self.kl_teacher_weight[...] = weight
    return weight

  def get_state(self) -> dict:
    return jax_utils.get_module_state(self)

  def restore_from_imitation(self, state_dict: dict, *, restore_optimizers: bool = True):
    # Assumes policy/value function + optimizers have the same keys as in
    # imitation checkpoints. There is no teacher state but that's ok since
    # nn.update only needs the updates to be a subset of the state.
    if restore_optimizers and 'lr_frames' in state_dict:
      raise ValueError('Frame-based LR decay is retired; use archived sources to resume training')
    if not restore_optimizers:
      # A policy-only teacher leaves the new critic at its initial weights.
      weights = dict(policy=state_dict['policy'])
      if 'value_function' in state_dict and not self._config.shared_critic:
        weights['value_function'] = state_dict['value_function']
      state_dict = weights
    if 'live_values' in state_dict:
      values = state_dict['live_values']
      if values.shape[0] < len(runtime_controls.NAMES):
        # LR controls were appended; older checkpoints retain configured LRs.
        state_dict = dict(state_dict, live_values=jnp.pad(values,
            (0, len(runtime_controls.NAMES) - values.shape[0]), constant_values=-1.))
    jax_utils.set_module_state(self, state_dict)
