"""JAX RL training loop — single-agent version."""

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import copy
import itertools
import json
import time
import tomllib
import logging
import os
import pickle
import typing as tp

import melee
import numpy as np
import wandb
import jax
import jax.numpy as jnp
from flax import nnx

from slippi_ai import observations, controller_nerfs as execution_lib
from slippi_ai import (
    dolphin as dolphin_lib,
    eval_lib,
    evaluators,
    flag_utils,
    nametags,
    reward,
    saving as generic_saving,
    utils,
)
from slippi_ai.policy_types import OpponentType
from slippi_ai.jax.agents import DType
from slippi_ai.jax import jax_utils
from slippi_ai.jax import train_vf
from slippi_ai.jax import saving as jax_saving
from slippi_ai.jax import train_lib, train_policy
from slippi_ai.jax import win_probability as win_lib
from slippi_ai.jax.rl import learner as learner_lib
from slippi_ai.jax.rl import character_metrics, runtime_controls
from slippi_ai.types import Game
from slippi_ai.sim_env import scenarios as scenario_lib
from slippi_ai.sim_env.layout import Layout

field = lambda f: dataclasses.field(default_factory=f)


@dataclasses.dataclass
class RuntimeConfig:
  expt_root: str = 'experiments/jax/rl'
  expt_dir: tp.Optional[str] = None
  tag: tp.Optional[str] = None

  max_step: tp.Optional[int] = 10  # None runs until explicitly stopped.
  max_policy_updates: tp.Optional[int] = None  # Successful updates, excluding optimizer burnin.
  max_runtime: tp.Optional[int] = None
  log_interval: int = 10   # seconds between logging
  save_interval: int = 300  # seconds between saving to disk
  save_every_policy_updates: int = 0  # retain numbered checkpoints; excludes burnin
  save_at_policy_updates: list[int] = field(list)  # additional numbered checkpoints
  save_every_value_updates: int = 0  # periodic, including during policy training
  character_metrics: bool = False  # Aggregate full-game outcomes and executed policy frames.
  save_after_value_burnin: bool = False  # retain a snapshot before the first policy update

  reset_every_n_steps: tp.Optional[int] = None
  burnin_steps_after_reset: int = 0

  def should_save_policy(self, previous: int, current: int) -> bool:
    """Count successful policy updates only, including across a resume."""
    interval = self.save_every_policy_updates
    return ((interval > 0 and current // interval > previous // interval)
            or any(previous < step <= current for step in self.save_at_policy_updates))


@dataclasses.dataclass
class ActorConfig:
  rollout_length: int = 64
  num_envs: int = 1
  async_envs: bool = False
  num_env_steps: int = 0
  inner_batch_size: int = 1
  sim_window: int = 1
  gpu_inference: bool = True
  use_fake_envs: bool = False
  use_sim_envs: bool = False
  scenarios: str = '[{"type":"1v1"}]'  # JSON scenario list or @path, resolved into the checkpoint.
  sim_character_pool: str = 'fox,falco'
  sim_max_game_frames: int = 28800
  seed: int = 0

  def build_layout(self, reward_config=None, infinite_time=False, train_opponent=False):
    reward_config = reward_config or reward.RewardConfig()
    scenarios = []
    for spec in scenario_lib.parse(self.scenarios):
      scenarios.append(dataclasses.replace(spec,
          policies=tuple('main' if role == 'opponent' and train_opponent else role for role in spec.policies),
          # These drills own their live deadlines relative to the recorded handoff.
          max_frames=(spec.max_frames
                      if spec.max_frames is not None or spec.type in ('target_switch', 'puff_wake')
                      else -1 if infinite_time else self.sim_max_game_frames),
          adjudicate_timeouts=(spec.adjudicate_timeouts if spec.adjudicate_timeouts is not None else
                               spec.reward.get('win_reward', reward_config.win_reward) != 0)))
    return Layout.allocate(scenarios, self.num_envs,
                           self.inner_batch_size if self.async_envs else 1)

@dataclasses.dataclass
class JaxAgentConfig:
  pack_args: bool = True
  dtype: DType = DType.FP32

@dataclasses.dataclass
class AgentConfig:
  path: tp.Optional[str] = None  # Only used for static opponents
  compile: bool = True
  name: list[str] = field(lambda: [nametags.DEFAULT_NAME])
  name_allowlist: str = ''  # Native reset-time sampling, e.g. ALL:Master Player,FOX:Cody
  char: tp.Optional[list[melee.Character]] = None
  batch_steps: int = 0
  async_inference: bool = False
  jax: JaxAgentConfig = field(JaxAgentConfig)

  def __post_init__(self):
    if not self.name_allowlist and self.char is not None and len(self.char) != len(self.name):
      raise ValueError(
          f'Number of characters {len(self.char)} does not match '
          f'number of names {len(self.name)}')

  def get_kwargs(self) -> dict:
    kwargs: dict[str, tp.Any] = dict(
        compile=self.compile,
        batch_steps=self.batch_steps,
        async_inference=self.async_inference,
        platform='jax',
        jax_param_dtype=self.jax.dtype.value,
        pack_args=self.jax.pack_args,
    )
    if self.path:
      state = generic_saving.load_state_from_disk(self.path)
      self.check_allowed_chars(state)
      kwargs['state'] = state
    return kwargs

  def check_allowed_chars(self, state: dict):
    allowed_chars = eval_lib.allowed_characters(state['config'])
    if allowed_chars is None:
      if self.char is None:
        raise ValueError('Character must be specified if teacher allows all.')
      return
    if self.char is None:
      self.char = allowed_chars
      logging.info(f'Training on {[c.name for c in self.char]}')
    else:
      for char in self.char:
        if char not in allowed_chars:
          raise ValueError(f'Character {char} not in {allowed_chars}')


@dataclasses.dataclass
class OpponentConfig:
  type: OpponentType = OpponentType.CPU
  other: AgentConfig = field(AgentConfig)

  update_interval: tp.Optional[int] = None
  pool_interval: int = 0  # Accepted policy updates per frozen snapshot, zero disables.
  train: bool = False

  def should_update(self, step: int):
    if self.type is not OpponentType.SELF:
      return False
    if self.train:
      return True
    if self.update_interval is None:
      return False
    return step % self.update_interval == 0

  def should_train(self):
    return self.type is OpponentType.SELF and self.train


@dataclasses.dataclass
class Config:
  runtime: RuntimeConfig = field(RuntimeConfig)

  dolphin: dolphin_lib.DolphinConfig = field(dolphin_lib.DolphinConfig)
  learner: learner_lib.LearnerConfig = field(learner_lib.LearnerConfig)
  actor: ActorConfig = field(ActorConfig)
  agent: AgentConfig = field(AgentConfig)
  opponent: OpponentConfig = field(OpponentConfig)
  controller_nerfs: execution_lib.Override = field(execution_lib.Override)

  # One of these must be set.
  teacher: tp.Optional[str] = None
  restore: tp.Optional[str] = None

  # Will override a value function in the teacher checkpoint. Necessary if the
  # teacher has no value function i.e. was produced by policy-only training.
  value_function: tp.Optional[str] = None

  override_delay: tp.Optional[int] = None
  # Without an explicit override, honor the teacher or resumed checkpoint.
  animation: tp.Optional[observations.AnimationConfig] = None


def read_run(path):
  """Read RL TOML without initializing the flag parser, W&B or the actor."""
  with open(path, 'rb') as stream:
    run = tomllib.load(stream)
  settings = run['config']
  settings.setdefault('runtime', {}).setdefault('max_step', None)
  actor = settings.get('actor', {})
  if isinstance(actor.get('scenarios'), list):
    actor['scenarios'] = json.dumps(actor['scenarios'])
  learner = settings.get('learner', {})
  for key in ('policy_dtype', 'teacher_dtype', 'value_dtype'):
    if key in learner:
      learner[key] = DType(learner[key])
  opponent = settings.get('opponent', {})
  if 'type' in opponent:
    opponent['type'] = OpponentType(opponent['type'])
  for agent in (settings.get('agent', {}), opponent.get('other', {})):
    options = agent.get('jax', {})
    if 'dtype' in options:
      options['dtype'] = DType(options['dtype'])
  return settings, run.get('wandb', {})


def config_from_dict(values):
  values = copy.deepcopy(values)
  values['actor'] = scenario_lib.migrate_actor(values.get('actor', {}))
  if isinstance(values.get('animation'), dict):
    values['animation'] = observations.AnimationConfig(**values['animation'])
  learner = values.setdefault('learner', {})
  rewards = learner.setdefault('reward', {})
  for old, new in (('stock_reward_scale', 'stock_scale'), ('win_reward', 'win_reward')):
    if old in learner:
      if new in rewards and rewards[new] != learner[old]:
        raise ValueError(f'Conflicting saved reward settings for {new}')
      rewards[new] = learner.pop(old)
  return flag_utils.dataclass_from_dict(Config, values)


DEFAULT_CONFIG = Config()
DEFAULT_CONFIG.dolphin.console_timeout = 30

cast_floats = jax_utils.jit(
  jax_utils.cast_floats_to_dtype,
  static_argnames='dtype')

class LearnerManager:

  def __init__(
      self,
      learner: learner_lib.Learner,
      config: Config,
      build_actor: tp.Callable[[], evaluators.RolloutWorker],
      port: int,
      enemy_port: int,
      layout: Layout | None = None,
  ):
    self._config = config
    self._learner = learner
    self._build_actor = build_actor
    self.characters = character_metrics.CharacterMetrics(layout) if config.runtime.character_metrics else None
    self._unroll_length = config.actor.rollout_length
    self._port = port
    self._enemy_port = enemy_port
    self._num_ppo_batches = config.learner.ppo.num_batches
    self._burnin_steps_after_reset = config.runtime.burnin_steps_after_reset

    self._agent_dtype = config.agent.jax.dtype.dtype
    self._learner_dtype = jnp.float32

    if config.actor.use_sim_envs:
      batch_size = len(layout.agent_indices['main'])
    else:
      batch_size = config.actor.num_envs * (2 if config.opponent.should_train() else 1)
    self._hidden_state = learner.initial_state(batch_size)
    # Per-perspective simulator state. Only native reward computation advances
    # these counters, once per transition and before any PPO minibatch shuffle.
    self._stall_streaks = (np.zeros((batch_size, 4), np.uint32)
                           if config.learner.stalling_grace_frames else None)
    track_idle = config.learner.reward.respawn_idle_penalty or (
        layout is not None and any(g.scenario.reward.get('respawn_idle_penalty') for g in layout.groups))
    self._respawn_idle = reward.native_reward.RespawnIdle(batch_size) if track_idle else None
    self.win_calibration = (win_lib.Calibration(batch_size)
                            if config.learner.win_probability.enabled else None)
    self.return_calibration = None

    self.update_profiler = utils.Profiler(burnin=0)
    self.learner_profiler = utils.Profiler()
    self.rollout_profiler = utils.Profiler()
    self.reset_profiler = utils.Profiler(burnin=0)

    with self.reset_profiler:
      self.actor = self._build_actor()
      self.actor.start()
      if config.learner.return_calibration:
        from slippi_ai.jax.rl.return_calibration import Calibration
        layout = self.actor.layout
        modes = np.empty(layout.num_players, object)
        practice_roles = np.full(layout.num_players, -1)
        for group in layout.groups:
          modes[group.player_slice] = group.name
          if group.scenario.is_practice:
            practice_roles[group.player_slice] = np.repeat(
                [0] + [1] * (group.num_players - 1), group.num_envs)
        info = next(info for info in self.actor._agents if port in info.ports)
        self.return_calibration = Calibration(modes[info.env_slice],
            practice_roles=practice_roles[info.env_slice])

      for _ in range(self._burnin_steps_after_reset):
        self.unroll()

  def reset_env(self):
    with self.reset_profiler:
      self.actor.reset_env()
      if self._stall_streaks is not None:
        self._stall_streaks.fill(0)
      if self._respawn_idle is not None:
        self._respawn_idle.state.fill(0)
      for _ in range(self._burnin_steps_after_reset):
        self.unroll()

  def _rollout(self) -> tuple[evaluators.Trajectory, dict]:
    trajectories, timings = self.actor.rollout(self._unroll_length)

    # The sim-env rollout worker directly returns batched trajectories.
    if (not self._config.actor.use_sim_envs and
        self._config.opponent.should_train() and len(trajectories) == 2):
      ports = [self._port, self._enemy_port]
      trajectory = evaluators.Trajectory.batch(
          [trajectories[p] for p in ports])
    else:
      trajectory = trajectories[self._port]

    if (self._learner_dtype != self._agent_dtype
        and getattr(self.actor, 'learner_policy', None) is None):
      trajectory = trajectory._replace(
        initial_state=cast_floats(
          trajectory.initial_state, dtype=self._learner_dtype))

    return trajectory, timings

  def unroll(self):
    """Advance hidden state without training (e.g. for burnin)."""
    trajectory, _ = self._rollout()
    _, self._hidden_state = self._learner.unroll(
        trajectory, self._hidden_state, stall_streaks=self._stall_streaks,
        respawn_idle=self._respawn_idle)

  def step(
      self,
      step: int,
      submit_stats=None,
  ) -> tuple[list[evaluators.Trajectory], dict]:
    with self.update_profiler:
      if getattr(self.actor, 'learner_policy', None) is None:
        variables = {self._port: self._learner.policy_variables(to_numpy=False)}
        if (self._config.opponent.should_update(step) and
            not (self._config.actor.use_sim_envs and self._config.opponent.should_train())):
          variables[self._enemy_port] = self._learner.policy_variables(to_numpy=False)
        self.actor.update_variables(variables)

    with self.rollout_profiler:
      trajectories = []
      actor_metrics = []
      for _ in range(self._num_ppo_batches):
        trajectory, timings = self._rollout()
        trajectories.append(trajectory)
        actor_metrics.append(timings)

      for metrics in actor_metrics:
        completed = metrics.pop('completed_games', ())
        if self.characters is not None:
          self.characters.games(completed)
      actor_metrics = utils.map_nt(
          lambda *xs: np.mean(xs), *actor_metrics)

    # Host observations are immutable until the next rollout. Compute
    # the existing NumPy statistics while the GPU works on this batch.
    stats = submit_stats(trajectories) if submit_stats is not None else None
    with self.learner_profiler:
      # The native main actor was refreshed immediately before collecting
      # every batch above. No learner update occurs during collection.
      self._hidden_state, metrics = self._learner.ppo(
          trajectories, self._hidden_state, step=step,
          synchronized=self._config.actor.use_sim_envs, stall_streaks=self._stall_streaks,
          respawn_idle=self._respawn_idle)
      if self.characters is not None:
        self.characters.sums += np.asarray(metrics.pop('_character_sums'))
      if self.return_calibration is not None:
        predictions = metrics.pop('_return_predictions')
        rewards = metrics.pop('_return_rewards')
        for trajectory, prediction, reward_values in zip(trajectories, predictions, rewards):
          valid = trajectory.loss_weights.value[:-1] > 0
          self.return_calibration.update(prediction, reward_values, trajectory.outcome,
              trajectory.is_resetting, valid, float(metrics['discount']), step, games=trajectory.states)
      if self.win_calibration is not None:
        for trajectory, prediction in zip(trajectories, metrics.pop('_win_predictions')):
          valid = ~trajectory.is_resetting[1:]
          if trajectory.loss_weights:
            valid &= trajectory.loss_weights.value[:-1] > 0
          self.win_calibration.update(
              prediction, trajectory.outcome, trajectory.is_resetting, valid,
              games=trajectory.states)

    report = dict(learner=metrics, actor=actor_metrics)
    if stats is not None:
      report.update(stats.result())
    return trajectories, report


class Logger:

  def __init__(self):
    self.buffer: list[dict] = []

  def record(self, to_log):
    to_log = utils.map_single_structure(np.mean, to_log)
    self.buffer.append(to_log)
    return to_log

  def flush(self, step: int, extras: dict = {}) -> tp.Optional[dict]:
    if not self.buffer:
      return None

    to_log = utils.map_nt(
        lambda *xs: np.mean(xs), *self.buffer)
    to_log.update(extras)
    train_policy.log_stats(to_log, step)
    self.buffer.clear()
    return to_log


def concise_name(name: str) -> str:
  if name == 'Master Player':
    return 'MP'
  return name

class NonfiniteMetrics(FloatingPointError):
  def __init__(self, record):
    self.record = record
    self.fields = [jax.tree_util.keystr(path) for path, value in jax.tree.leaves_with_path(record)
                   if not np.isfinite(np.asarray(value)).all()]
    super().__init__('Nonfinite logged metrics: ' + ', '.join(self.fields))


def _json_metrics(record):
  try:
    return json.dumps(record, allow_nan=False) + '\n'
  except ValueError:
    raise NonfiniteMetrics(record) from None


def _dump_nonfinite_update(expt_dir: str, payload: dict, kind='ppo'):
  path = os.path.join(expt_dir, f'{kind}_failure_step_{payload["step"]:09d}.pkl')
  try:
    with open(path + '.tmp', 'wb') as stream:
      pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + '.tmp', path)
  except Exception:
    logging.exception('Could not save nonfinite %s diagnostics to %s', kind, path)
  else:
    logging.error('Saved nonfinite %s diagnostics to %s', kind, path)


def _validate_pool_restore(previous_interval, interval, checkpoint, *, in_place):
  if previous_interval == interval:
    return
  if (previous_interval > 0 and interval > 0 and
      checkpoint.get('opponent_pool', {}).get('interval') == previous_interval):
    logging.info('Keeping existing opponents, changing rotation from %s to %s',
                 previous_interval, interval)
    return
  # An explicit fork from a critic-only warmup has no actor history to migrate.
  if (not in_place and previous_interval == 0 and interval > 0 and
      'opponent_pool' not in checkpoint and
      int(checkpoint['state']['policy_optimizer']['step']) == 0):
    logging.info('Initializing a new opponent pool from a pre-policy checkpoint')
    return
  raise ValueError('Cannot change the opponent pool schedule when resuming a run')


def run(config: Config):
  if config.runtime.max_policy_updates is not None and config.runtime.max_policy_updates < 1:
    raise ValueError('runtime.max_policy_updates must be positive')
  if (config.agent.name_allowlist or config.opponent.other.name_allowlist) and not config.actor.use_sim_envs:
    raise ValueError('Dynamic character/name assignment requires native simulator environments')
  sim_layout = None
  pool = None
  if config.opponent.pool_interval:
    from slippi_ai.jax.rl import opponent_pool
    opponent_pool.validate(config)
  if config.actor.use_sim_envs:
    sim_layout = config.actor.build_layout(config.learner.reward, config.dolphin.infinite_time,
                                            config.opponent.should_train())
    config.actor.scenarios = scenario_lib.serialize(g.scenario for g in sim_layout.groups)
    if config.opponent.type == OpponentType.CPU:
      raise ValueError('Sim env only supports AI-vs-AI opponents')
    if sim_layout.uses_replay and (config.actor.use_fake_envs or not config.actor.async_envs):
      raise ValueError('Practice and captured endgames require real async simulator environments')
    owners = sim_layout.agent_indices
    if 'main' not in owners:
      raise ValueError('At least one scenario player must train the main policy')
    trained = len(owners['main'])
    for group in sim_layout.groups:
      effective = dataclasses.replace(config.learner.reward, **group.scenario.reward)
      if group.scenario.type == 'combo' and effective.handoff_damage_ratio != 0:
        raise ValueError('Combo practice requires zero handoff bonus')
    for name, size, batch in (
        ('microbatch_size', config.learner.microbatch_size, trained * config.learner.ppo.num_batches),
        ('teacher_mbs', config.learner.teacher_mbs or config.learner.microbatch_size, trained),
        ('value_mbs', config.learner.value_mbs or config.learner.microbatch_size, trained)):
      if size < 0 or (size and batch % size):
        raise ValueError(f'learner.{name}={size} must divide the scenario training player batch {batch}')
  tag = config.runtime.tag or train_policy.get_experiment_tag()
  expt_dir = config.runtime.expt_dir
  if expt_dir is None:
    expt_dir = os.path.join(config.runtime.expt_root, tag)
  os.makedirs(expt_dir, exist_ok=True)
  logging.info('experiment directory: %s', expt_dir)

  if config.agent.path is not None:
    raise ValueError('Main agent path is not used, use `restore` instead')

  # Restore from existing checkpoint if it exists.
  restore_path = None
  restore_from_checkpoint = False
  pickle_path = os.path.join(expt_dir, 'latest.pkl')
  if os.path.exists(pickle_path):
    logging.info('Restoring from checkpoint %s', pickle_path)
    restore_path = pickle_path
    restore_from_checkpoint = True
  elif config.restore:
    restore_path = config.restore

  if config.teacher and config.restore:
    raise ValueError('Must pass exactly one of "teacher" and "restore".')

  if restore_path:
    rl_state = jax_saving.load_state_from_disk(restore_path)
    if rl_state['rl_config']['learner'].get('gae_lambda', 1.0) != 1.0:
      raise ValueError('GAE training has been retired; this checkpoint is still usable for inference.')

    if rl_state['rl_config']['learner'].get('lr_decay', {}).get('frames') is not None:
      raise ValueError('Frame-based LR decay is retired; use archived sources to resume training')
    if rl_state['rl_config'].get('actor', {}).get('sim_curriculum_envs', 0):
      raise ValueError('Captured-punish curriculum is retired; use archived sources to resume training')

    previous_config = config_from_dict(rl_state['rl_config'])
    _validate_pool_restore(previous_config.opponent.pool_interval,
                           config.opponent.pool_interval, rl_state,
                           in_place=restore_from_checkpoint)

    if config.learner.shared_critic != previous_config.learner.shared_critic:
      raise ValueError('Resuming RL requires the checkpoint critic architecture')
    if config.learner.optimizer != previous_config.learner.optimizer:
      raise ValueError('Resuming RL requires the checkpoint optimizer; start from IL to change it')

    if (restore_from_checkpoint and previous_config.restore
        and previous_config.restore != config.restore):
      raise ValueError(
          'Requested restore path does not match checkpoint: '
          f'{config.restore} (requested) != {previous_config.restore} (checkpoint)')

    previous_teacher = previous_config.teacher
    assert previous_teacher is not None

    if config.teacher and config.teacher != previous_teacher:
      assert restore_from_checkpoint
      raise ValueError(
          'Requested teacher does not match checkpoint: '
          f'{config.teacher} (requested) != {previous_teacher} (checkpoint)')

    logging.info(f'Using teacher: {previous_teacher}')
    config.teacher = previous_teacher  # for saving
    teacher_state = jax_saving.load_state_from_disk(previous_teacher)

    rl_delay = rl_state['config']['policy']['delay']
    teacher_delay = teacher_state['config']['policy']['delay']
    if rl_delay != teacher_delay:
      raise ValueError(
          'Teacher delay does not match RL state delay: '
          f'{teacher_delay} != {rl_delay}.')

    step = rl_state['step']
    logging.info('Restored at step %d', step)
  elif config.teacher:
    logging.info(f'Initializing from teacher: {config.teacher}')
    teacher_state = jax_saving.load_state_from_disk(config.teacher)
    rl_state = teacher_state
    step = 0
  else:
    raise ValueError('Must pass exactly one of "teacher" and "restore".')

  rl_state = execution_lib.configure_training(rl_state, config.controller_nerfs)

  if not restore_path and config.value_function:
    vf_state = jax_saving.load_state_from_disk(config.value_function)
    errors = train_vf.check_compatibility(vf_state, rl_state)
    if errors:
      raise ValueError('Incompatible Policy and VF:\n' + '\n'.join(errors))

    # TODO: share code with the merge_checkpoints script
    for key in vf_state['state']:
      if key in rl_state['state']:
        logging.warning(f'State "{key}" is being overridden from {config.value_function}')

    rl_state['state'].update(vf_state['state'])  # key names are compatible
    rl_state['config']['value_function'] = dict(
        separate_network_config=True,
        network=vf_state['config']['network'],
    )

  if 'value_function' not in teacher_state['config']:
    raise ValueError('teacher was not trained with a value function')

  # This is a bit hacky, pretraining could be policy-only i.e. from
  # train_policy instead of train_lib but it works in practice.
  pretraining_config = flag_utils.dataclass_from_dict(
      train_lib.Config, rl_state['config'])
  if pretraining_config.policy.win_probability:
    config.learner.win_probability.enabled = True
    config.learner.win_probability.source = 'policy'
  policy_win = config.learner.win_probability.enabled and config.learner.win_probability.source == 'policy'
  if config.learner.win_probability.enabled and not policy_win:
    pretraining_config.value_function.win_probability = True
  if pretraining_config.value_function.win_probability:
    config.learner.win_probability.enabled = True
    if not config.actor.use_sim_envs or config.actor.use_fake_envs:
      raise ValueError('Win-probability training requires real native simulator outcomes')
    if not policy_win and 'win_head' not in rl_state['state']['value_function']:
      logging.info('Grafting a win-probability head; preserving existing parameters and optimizer state')
  if pretraining_config.value_function.combo_context and sim_layout is None:
    raise ValueError('Combo critic context requires native scenarios')

  if config.override_delay is not None:
    for state in [rl_state, teacher_state]:
      state['config']['policy']['delay'] = config.override_delay

  # PPO and its frozen teacher score the same observed states. A resumed
  # policy carries its filter even when the original IL checkpoint differs.
  animation = config.animation
  if animation is None and restore_path:
    animation = previous_config.animation
    config.animation = animation
  if animation is not None:
    for state in [rl_state, teacher_state]:
      current = observations.config_from_checkpoint(state['config'])
      state['config']['observation'] = dataclasses.asdict(
          dataclasses.replace(current, animation=animation))

  if (observations.config_from_checkpoint(teacher_state['config']) !=
      observations.config_from_checkpoint(rl_state['config'])):
    raise ValueError('Actor and teacher observation configurations must match')

  teacher = jax_saving.load_policy_from_state(teacher_state)
  if policy_win:
    if not config.actor.use_sim_envs or config.actor.use_fake_envs:
      raise ValueError('Win-probability training requires real native simulator outcomes')
    rl_state['config']['policy']['win_probability'] = True
  policy = jax_saving.load_policy_from_state(rl_state)
  if policy.frame_skip != teacher.frame_skip or policy.delay != teacher.delay:
    raise ValueError('Actor and teacher policy timing must match')
  if policy.frame_skip > 1:
    if not config.actor.use_sim_envs:
      raise ValueError('Frameskip RL requires native matches')
    if config.agent.batch_steps:
      raise ValueError('Frameskip RL requires agent.batch_steps=0')
    if config.agent.jax.dtype is not config.learner.policy_dtype:
      raise ValueError('Frameskip actor and learner must use the same policy dtype')
    length = config.actor.rollout_length
    if length <= policy.delay or length % policy.frame_skip:
      raise ValueError('Frameskip rollout length must be divisible by frame_skip and exceed delay')
    if getattr(policy.network, 'looped', False) != getattr(teacher.network, 'looped', False):
      raise ValueError('Actor and teacher must agree on looped observation history')
    if policy.offline_rl.return_conditioning or teacher.offline_rl.return_conditioning:
      raise ValueError('Frameskip RL does not support return-conditioned checkpoints')

  if config.learner.sample_temperature != 1. and policy.frame_skip == 1:
    raise ValueError('PPO temperature scaling requires an action-chunk policy')
  if config.learner.forecast_weight and config.actor.rollout_length < policy.delay + policy.frame_skip:
    raise ValueError('Forecasts require at least one complete action chunk')
  if config.learner.shared_critic:
    from slippi_ai.jax.rl.shared_critic import SharedCritic
    if (config.value_function or config.learner.win_probability.enabled
        or config.learner.return_calibration or pretraining_config.value_function.combo_context):
      raise ValueError('Shared critic cannot use a separate critic or its auxiliary heads')
    value_function = SharedCritic(policy)
  else:
    value_function = train_lib.value_function_from_config(
        pretraining_config, rngs=nnx.Rngs(0))

  if config.runtime.character_metrics and (sim_layout is None or policy.frame_skip == 1):
    raise ValueError('Character metrics require native action-chunk rollouts')
  learner = learner_lib.Learner(
      config=config.learner,
      character_modes=(character_metrics.scenario_modes(sim_layout)
                       if config.runtime.character_metrics else ()),
      teacher=teacher,
      policy=policy,
      value_function=value_function,
      scenario_rewards=(() if sim_layout is None else [g.scenario.reward for g in sim_layout.groups]),
      combo_scenarios=(() if sim_layout is None else
                       [g.scenario.is_practice for g in sim_layout.groups]),
  )

  params = jax.tree.map(jnp.asarray, rl_state['state'])
  learner.restore_from_imitation(params, restore_optimizers=bool(restore_path))
  controls = runtime_controls.Controls(os.path.join(expt_dir, 'runtime_controls.json'),
      rl_state.get('runtime_controls', {}) if restore_path else {})
  update = max(int(np.asarray(learner.policy_optimizer.step)) - config.learner.optimizer_burnin_epochs, 0) + 1
  controls.poll(update)
  if restore_path:
    old = rl_state['rl_config']['learner']
    if old.get('discount_final') is not None and 'reward_halflife' not in controls.settings:
      raise ValueError('discount_final schedule is retired; set reward_halflife explicitly in runtime_controls.json')
  learner.set_live_values(controls.values(update))
  checkpoint_config = copy.deepcopy(rl_state['config'])
  checkpoint_config['value_function']['win_probability'] = pretraining_config.value_function.win_probability
  checkpoint_config['policy']['delay'] = policy.delay

  PORT = 1
  ENEMY_PORT = 2

  batch_size = config.actor.num_envs
  matchmaking = None

  main_players = [dolphin_lib.AI() for _ in range(batch_size)]
  if config.opponent.type == OpponentType.CPU:
    opponent_players = [dolphin_lib.CPU() for _ in range(batch_size)]
  else:
    opponent_players = [dolphin_lib.AI() for _ in range(batch_size)]

  main_agent_kwargs = config.agent.get_kwargs()
  if not config.actor.use_sim_envs:
    config.agent.check_allowed_chars(rl_state)
  main_agent_kwargs['state'] = rl_state
  agent_kwargs = {PORT: main_agent_kwargs}

  if config.opponent.type == OpponentType.CPU:
    names = itertools.islice(itertools.cycle(config.agent.name), batch_size)
    main_agent_kwargs['name'] = list(names)
    if config.agent.char is not None:
      chars = itertools.islice(itertools.cycle(config.agent.char), batch_size)
      for char, player in zip(chars, main_players):
        player.character = char
  else:
    if config.opponent.type == OpponentType.SELF:
      opponent_kwargs = main_agent_kwargs.copy()
      opponent_names = config.agent.name
      opponent_chars = config.agent.char
    elif config.opponent.type == OpponentType.OTHER:
      opponent_kwargs = config.opponent.other.get_kwargs()
      if sim_layout is not None and any(g.scenario.is_practice for g in sim_layout.groups):
        opponent_kwargs['state'] = execution_lib.configure_training(
            opponent_kwargs['state'], config.controller_nerfs)
      opponent_names = config.opponent.other.name
      opponent_chars = config.opponent.other.char
    else:
      raise ValueError(f'Unknown opponent type: {config.opponent.type}')

    name_combinations = list(itertools.product(
        config.agent.name, opponent_names))
    name_combination_batch = list(itertools.islice(
        itertools.cycle(name_combinations), batch_size))

    main_agent_names, opp_names = zip(*name_combination_batch)
    main_agent_kwargs['name'] = list(main_agent_names)
    opponent_kwargs['name'] = list(opp_names)

    agent_kwargs[ENEMY_PORT] = opponent_kwargs

    main_chars = [None] if config.agent.char is None else config.agent.char
    opp_chars_list = [None] if opponent_chars is None else opponent_chars

    char_combinations = list(itertools.product(main_chars, opp_chars_list))
    char_combination_batch = list(itertools.islice(
        itertools.cycle(char_combinations), batch_size))

    main_agent_chars, opp_agent_chars = zip(*char_combination_batch)
    for player, char in zip(main_players, main_agent_chars):
      if char is not None:
        player.character = char
    for player, char in zip(opponent_players, opp_agent_chars):
      if char is not None:
        player.character = char

  dolphin_kwargs = [
      dict(
          players={
              PORT: main_players[i],
              ENEMY_PORT: opponent_players[i],
          },
          **config.dolphin.to_kwargs(),
      ) for i in range(batch_size)
  ]

  env_kwargs: dict[str, tp.Any] = dict(swap_ports=False)
  if config.actor.async_envs:
    env_kwargs.update(
        num_steps=config.actor.num_env_steps,
        inner_batch_size=config.actor.inner_batch_size,
    )

  build_actor = lambda: evaluators.RolloutWorker(
      agent_kwargs=agent_kwargs,
      dolphin_kwargs=dolphin_kwargs,
      env_kwargs=env_kwargs,
      num_envs=config.actor.num_envs,
      async_envs=config.actor.async_envs,
      use_gpu=config.actor.gpu_inference,
      use_fake_envs=config.actor.use_fake_envs,
  )

  if config.actor.use_sim_envs:
    if config.opponent.type == OpponentType.CPU:
      raise ValueError('Sim env only supports AI-vs-AI opponents.')
    if config.actor.async_envs and not any(g.scenario.scripted_chunks for g in sim_layout.groups):
      if config.actor.num_envs % config.actor.inner_batch_size:
        raise ValueError(
            f'num_envs={config.actor.num_envs} must be divisible by '
            f'inner_batch_size={config.actor.inner_batch_size} for sim RL.')
    if config.agent.batch_steps > policy.delay:
      raise ValueError(
          f'agent.batch_steps={config.agent.batch_steps} exceeds policy delay '
          f'{policy.delay} for sim RL.')
    if config.actor.rollout_length % max(1, config.agent.batch_steps):
      raise ValueError('agent.batch_steps must divide rollout_length for sim RL.')

    from slippi_ai.sim_env import env as sim_env
    from slippi_ai.sim_env import jax_rollout
    if len(sim_layout.groups) > 1 and not config.actor.async_envs:
      raise ValueError('Mixed scenarios require actor.async_envs=True')
    character_pool = tuple(
        melee.Character[name.strip().upper()] for name in config.actor.sim_character_pool.split(','))
    if not character_pool:
      raise ValueError('sim_character_pool must not be empty')
    allowed = eval_lib.allowed_characters(rl_state['config'])
    other_config = config.agent if config.opponent.type == OpponentType.SELF else config.opponent.other
    policy_configs = {'main': config.agent, 'opponent': other_config, 'teacher': config.agent}
    role_ids = {'main': PORT, 'opponent': ENEMY_PORT, 'teacher': 3}
    owners = sim_layout.agent_indices
    indices = {role_ids[name]: rows for name, rows in owners.items()}
    if config.opponent.pool_interval:
      frozen = opponent_pool.frozen_rows(sim_layout)
      pool = opponent_pool.OpponentPool(
          config.opponent.pool_interval, config.actor.seed, update - 1, rl_state.pop('opponent_pool', None))
      indices = {PORT: owners['main'], ENEMY_PORT: frozen}
      agent_kwargs[ENEMY_PORT] = dict(config.agent.get_kwargs(), opponent_pool=pool,
          state=execution_lib.configure_training(teacher_state, config.controller_nerfs))
      logging.info('Frozen opponent pool: %d slots × %d seats', opponent_pool.SLOTS,
                   len(frozen) // opponent_pool.SLOTS)
    elif 'teacher' in owners:
      agent_kwargs[3] = dict(config.agent.get_kwargs(),
          state=execution_lib.configure_training(teacher_state, config.controller_nerfs))
    # A nameless policy still needs fresh character matchups at resets.
    unconditioned = getattr(policy.network, 'looped', False) and not rl_state.get('name_map')
    dynamic = (unconditioned or config.agent.name_allowlist or other_config.name_allowlist or
               any(g.scenario.is_practice for g in sim_layout.groups))
    matchmaking = {} if dynamic else None
    row_names = np.empty(sim_layout.num_players, object)
    rng = np.random.default_rng(config.actor.seed)
    from slippi_ai.sim_env.matchmaking import Matchmaking
    for group in sim_layout.groups:
      spec = group.scenario
      characters = tuple(melee.Character(c) for c in spec.characters) if spec.characters else character_pool
      if any(c not in sim_env.SUPPORTED_CHARACTERS or (allowed is not None and c not in allowed)
             for c in characters):
        raise ValueError(f'{spec.name}: character pool is outside the simulator or policy domain')
      if spec.type == 'ledge_save':
        from slippi_ai.sim_env.experimental.ledge_openings import TAGS
        if not set(TAGS) <= {c.value for c in characters}:
          raise ValueError('Ledge saves require the full ten-character policy roster')
      elif spec.type in scenario_lib.OBJECTIVE_TEAMS and not spec.bank:
        required = {'armada_shine': {1, 22}, 'tech_chase': {1, 7, 22}}.get(
            spec.type, {15, *(spec.characters or scenario_lib.CHARACTERS)})
        if not required <= {c.value for c in characters}:
          raise ValueError(f'{spec.name}: missing practice character in policy pool')
      practice = spec.combo or spec.edgeguard
      if practice is not None:
        required = set(practice.defenders) | set(practice.attackers or (1, 7))
        if not required <= {c.value for c in characters}:
          raise ValueError(f'{spec.name}: practice characters must belong to its character pool')
      assignments = rng.integers(len(characters), size=(group.num_envs, group.num_players))
      for kwargs, assignment in zip(dolphin_kwargs[group.start:group.stop], assignments):
        kwargs['players'] = {port: dolphin_lib.AI(characters[index])
                             for port, index in enumerate(assignment, 1)}
      configs = [policy_configs[role] for role in spec.policies]
      if dynamic:
        defaults = tuple(['unconditioned'] if unconditioned and c is config.agent else c.name
                         for c in configs)
        match = Matchmaking.build(characters, tuple(c.name_allowlist for c in configs), defaults)
        matchmaking[group.name] = match
      for port, role in enumerate(spec.policies):
        start = group.player_start + port * group.num_envs
        names = (main_agent_names if role in ('main', 'teacher') else opp_names)
        row_names[start:start + group.num_envs] = (match.names[match.for_port(port, group.num_players)[0][0]]
                                                  if dynamic else names[group.start:group.stop])
    rollout_agent_kwargs = {}
    for key, rows in indices.items():
      kwargs = agent_kwargs[key].copy()
      kwargs['name'] = row_names[rows].tolist()
      kwargs['sample_temperature'] = config.learner.sample_temperature
      rollout_agent_kwargs[key] = kwargs
    logging.info('Scenarios (name, environments): %s; trained players: %d',
                 [(g.name, g.num_envs) for g in sim_layout.groups], len(owners['main']))

    def build_actor():
      return jax_rollout.JaxSimRolloutWorker(
          agent_kwargs=rollout_agent_kwargs, agent_indices=indices,
          learner_policy=(learner.policy if (len(indices) == 1 or pool is not None) and config.agent.compile
                          and config.agent.jax.pack_args and getattr(policy.network, 'looped', False)
                          else None),
          learner_port=PORT if pool is not None else None,
          dolphin_kwargs=dolphin_kwargs, layout=sim_layout,
          num_envs=config.actor.num_envs, rollout_length=config.actor.rollout_length,
          use_fake_envs=config.actor.use_fake_envs, async_envs=config.actor.async_envs,
          inner_batch_size=config.actor.inner_batch_size, sim_window=config.actor.sim_window,
          copy_data=config.learner.ppo.num_batches > 1,
          keep_agent_outputs_on_device=True, seed=config.actor.seed,
          matchmaking=matchmaking,
          scenario_log_dir=os.path.join(expt_dir, 'scenarios'),
          max_game_frames=config.actor.sim_max_game_frames,
          collect_policy_chunks=policy.frame_skip > 1,
          collect_features=config.learner.shared_critic)

  learner_manager = LearnerManager(
      config=config,
      learner=learner,
      port=PORT,
      enemy_port=ENEMY_PORT,
      build_actor=build_actor,
      layout=sim_layout,
  )

  step_profiler = utils.Profiler()

  MINUTES_PER_FRAME = 60 * 60

  if config.opponent.type == OpponentType.SELF:
    rev = lambda x: x[::-1]
    ordered_name_combinations: list[tuple[str, str]] = []
    for i, n1 in enumerate(config.agent.name):
      for j, n2 in enumerate(config.agent.name):
        if i < j:
          ordered_name_combinations.append((n1, n2))

    ordered_name_combination_indices: dict[tuple[str, str], list[int]] = {
        nc: [] for nc in ordered_name_combinations
    }
    reversed_name_combination_indices: dict[tuple[str, str], list[int]] = {
        nc: [] for nc in ordered_name_combinations
    }

    for i, nc in enumerate(name_combination_batch):
      if nc in ordered_name_combination_indices:
        ordered_name_combination_indices[nc].append(i)
      elif rev(nc) in reversed_name_combination_indices:
        reversed_name_combination_indices[rev(nc)].append(i)

    def get_name_matchup_stats(states: Game) -> dict:
      tm_kos = reward.ko_diff(states)  # [T, P, B]
      bm_kos = tm_kos.mean(axis=(0, 1))  # [B]
      stats = {}
      for nc, indices in ordered_name_combination_indices.items():
        key = '_'.join(map(concise_name, nc))
        ko_diff = np.concatenate([
            bm_kos[indices],
            -bm_kos[reversed_name_combination_indices[nc]],
        ], axis=0).mean() * MINUTES_PER_FRAME
        stats[key] = dict(ko_diff=ko_diff)
      return stats

  def get_log_data(
      trajectories: list[evaluators.Trajectory],
      metrics: dict,
  ) -> dict:
    # Practice outcomes are logged once per interval, pooled across scenarios.
    # Raw attempts and detailed summaries remain in the scenario directories.
    for key in ('scenarios', 'combo_practice', 'team_holds'):
      metrics['actor'].pop(key, None)
    step_time = step_profiler.mean_time()
    sps = 1 / step_time
    frames_per_rollout = config.actor.num_envs * config.actor.rollout_length
    fps = len(trajectories) * frames_per_rollout * sps
    if config.actor.use_sim_envs:
      fps *= metrics['actor']['live_env_fraction']
    if sim_layout is not None:
      # Replay lead-ins can have one, two or more learning seats. Weight their
      # warmup per scenario, independently of the number of frozen seats.
      live_players = sum(
          g.num_envs * g.scenario.learning_players
          * (1 - metrics['actor']['modes'][g.name]['warmup_fraction'])
          for g in sim_layout.groups)
      player_fps = len(trajectories) * config.actor.rollout_length * live_players * sps
    else:
      player_fps = fps * (2 if config.opponent.should_train() else 1)
    if pool is not None:
      metrics['actor']['opponent_pool'] = pool.stats()
    mps = fps / (60 * 60)

    timings = dict(
        rollout=learner_manager.rollout_profiler.mean_time(),
        learner_total=learner_manager.learner_profiler.mean_time(),
        reset=learner_manager.reset_profiler.mean_time(),
        total=step_time,
        sps=sps,
        fps=fps,
        policy_fps=player_fps,
        mps=mps,
        latest_total=step_profiler.last_time,
        latest_rollout=learner_manager.rollout_profiler.last_time,
        latest_learner=learner_manager.learner_profiler.last_time,
    )
    timings['actor'] = utils.map_nt(
        lambda x: x * 1000, metrics['actor'].pop('timing'))

    # non-fused learner
    if 'timing' in metrics['learner']:
      timings['learner'] = metrics['learner'].pop('timing')

    metrics['timings'] = timings
    return metrics

  def trajectory_stats(trajectories):
    metrics = {}
    states: Game = utils.map_nt(
        lambda *xs: (np.expand_dims(xs[0], axis=1) if len(xs) == 1
                     else np.stack(xs, axis=1)),
        *[t.states for t in trajectories])

    p0_stats = reward.player_stats(
        states.p0, states.p2, states.stage,
        stalling_threshold=config.learner.reward.stalling_threshold)

    if config.opponent.type == OpponentType.SELF and sim_layout is None and matchmaking is None:
      deduplicated_states = utils.map_single_structure(
          lambda x: x[:, :, :batch_size], states)
      metrics['by_name'] = get_name_matchup_stats(deduplicated_states)
    else:
      metrics['ko_diff'] = reward.ko_diff(states) * MINUTES_PER_FRAME

    metrics['p0'] = p0_stats
    return metrics

  logger = Logger()
  steps_per_epoch = config.learner.ppo.num_batches
  frames_per_step = config.actor.num_envs * config.actor.rollout_length

  def flush(epoch: int):
    total_steps = epoch * steps_per_epoch
    total_frames = total_steps * frames_per_step
    extras = dict(
        total_frames=total_frames,
    )
    if sim_layout is not None:
      practice = dict(combo_practice=learner_manager.actor.combo_interval(),
                      edgeguard_practice=learner_manager.actor.edgeguard_interval(),
                      team_holds=learner_manager.actor.team_hold_interval())
      objectives = {g.name for g in sim_layout.groups
                    if g.scenario.type in scenario_lib.OBJECTIVE_TEAMS}
      if objectives:
        intervals = learner_manager.actor.scenario_interval()
        practice['objectives'] = {name: intervals[name]['all'] for name in sorted(objectives)}
        extras['objectives'] = practice['objectives']
      with open(os.path.join(expt_dir, 'practice_metrics.jsonl'), 'a') as f:
        f.write(_json_metrics(dict(step=epoch, time=time.time(), **practice)))
      extras['team_holds'] = practice['team_holds']
      for kind in ('combo_practice', 'edgeguard_practice'):
        extras[kind] = {key: values for key, values in practice[kind].items()
                        if key == 'all' or key.startswith('defender_policy/')}
    if learner_manager.win_calibration is not None:
      calibration = learner_manager.win_calibration.flush()
      extras['win_probability'] = calibration
      with open(os.path.join(expt_dir, 'win_probability.jsonl'), 'a') as f:
        f.write(_json_metrics(dict(step=epoch, time=time.time(), **calibration)))
    if learner_manager.return_calibration is not None:
      calibration = learner_manager.return_calibration.flush()
      with open(os.path.join(expt_dir, 'return_calibration.jsonl'), 'a') as f:
        f.write(_json_metrics(dict(step=epoch, time=time.time(), forecasts=calibration)))
      for role in ('attacker', 'defender'):
        key = f'practice_terminal/{role}'
        if key in calibration:
          values = calibration[key]
          extras.setdefault('practice_terminal', {})[role] = dict(
              prediction=values['target_mean'] + values['bias'], mae=values['mae'])

    if learner_manager.characters is not None and logger.buffer:
      by_char = learner_manager.characters.flush()
      extras['characters'] = by_char
      with open(os.path.join(expt_dir, 'character_metrics.jsonl'), 'a') as f:
        f.write(_json_metrics(dict(step=epoch, time=time.time(), characters=by_char)))
    metrics = logger.flush(total_steps, extras=extras)
    if metrics is None:
      return

    for profiler in [
        step_profiler, learner_manager.rollout_profiler,
        learner_manager.learner_profiler, learner_manager.reset_profiler,
    ]:
      profiler.reset()

    print('\nStep:', epoch)

    timings: dict = metrics['timings']
    timings = utils.map_nt(lambda v: f'{v:.3f}', timings)
    print(timings)

    learner_metrics = metrics['learner']
    post_update = learner_metrics['post_update']
    mean_actor_kl = post_update['actor_kl']['mean']
    max_actor_kl = post_update['actor_kl']['max']
    print(f'actor_kl: mean={mean_actor_kl:.3g} max={max_actor_kl:.3g}')
    teacher_kl = post_update['teacher_kl']
    print(f'teacher_kl: {teacher_kl:.3g}')
    if 'kl_teacher_weight' in post_update:
      print(f'teacher_kl_weight: {float(post_update["kl_teacher_weight"]):.8g}')
    if 'damage_ratio' in learner_metrics:
      print(f'damage_ratio: {float(learner_metrics["damage_ratio"]):.8g}')
    print(f'uev: {learner_metrics["value"]["uev"]:.3f}')
    if config.opponent.type is not OpponentType.SELF:
      print(f'ko_diff: {metrics["ko_diff"]:.3f}')

  maybe_flush = utils.Periodically(flush, config.runtime.log_interval)

  rl_config_dict = dataclasses.asdict(config)
  if matchmaking is not None and wandb.run is not None:
    wandb.config.update(rl_config_dict, allow_val_change=True)

  def save(step: int, policy_updates: int | None = None, value_updates: int | None = None):
    combined_state = dict(
        state=learner.get_state(),
        config=checkpoint_config,
        name_map=teacher_state['name_map'],
        step=step,
        rl_config=rl_config_dict,
        runtime_controls=controls.settings,
    )
    if pool is not None:
      combined_state['opponent_pool'] = pool.checkpoint()
    pickled_state = pickle.dumps(combined_state)
    paths = [pickle_path]
    if policy_updates is not None:
      paths.append(os.path.join(expt_dir, f'policy_{policy_updates:06d}.pkl'))
    if value_updates is not None:
      paths.append(os.path.join(expt_dir, f'value_{value_updates:06d}.pkl'))
    for path in paths:
      logging.info('saving state to %s', path)
      temporary_path = path + '.tmp'
      with open(temporary_path, 'wb') as f:
        f.write(pickled_state)
      os.replace(temporary_path, path)

  maybe_save = utils.Periodically(save, config.runtime.save_interval)

  reset_interval = config.runtime.reset_every_n_steps
  if reset_interval:
    reset_interval = reset_interval // steps_per_epoch

  if not config.dolphin.infinite_time:
    logging.info('Finite time mode, disabling env resets')
    reset_interval = None
  elif config.actor.use_sim_envs:
    logging.info('Sim envs, disabling env resets')
    reset_interval = None

  previous_policy_updates = max(
      int(np.asarray(learner.policy_optimizer.step)) - config.learner.optimizer_burnin_epochs, 0)
  previous_value_updates = int(np.asarray(learner.value_optimizer.step))
  trajectories = ()
  stats_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rollout-stats')
  try:
    iterations = itertools.count() if config.runtime.max_step is None else range(config.runtime.max_step)
    for i in iterations:
      if (config.runtime.max_policy_updates is not None and
          previous_policy_updates >= config.runtime.max_policy_updates):
        break
      with step_profiler:
        update = previous_policy_updates + 1
        controls.poll(update)
        learner.set_live_values(controls.values(update))
        if i > 0 and reset_interval and i % reset_interval == 0:
          logging.info('Resetting environments')
          learner_manager.reset_env()

        if step == 0 and config.learner.ppo.num_epochs == 0:
          logging.info('Critic-only training; policy and policy optimizer remain frozen')
        elif step == config.learner.optimizer_burnin_epochs + config.learner.value_burnin_epochs:
          logging.info('Burnin complete, starting policy updates')
          # metrics change shape b/c ppo steps goes from 1 to 2
          flush(step-1)
        elif step == config.learner.value_burnin_epochs:
          logging.info('Policy optimizer burnin')
          save(step, 0)
          # metrics change shape b/c ppo steps goes from 0 to 1
          flush(step-1)
        elif step == 0:
          logging.info('Value function burnin')

        try:
          trajectories, metrics = learner_manager.step(
              step, lambda rows: stats_pool.submit(trajectory_stats, rows))
          rejected_value = metrics['learner'].pop('_rejected_value_update', None)
          if rejected_value is not None:
            _dump_nonfinite_update(expt_dir, dict(rejected_value, config=checkpoint_config,
                rl_config=rl_config_dict, name_map=teacher_state['name_map'],
                captured_at=time.time()), kind='value')
          rejected = metrics['learner'].pop('_rejected_update', None)
          if rejected is not None:
            _dump_nonfinite_update(expt_dir, dict(
                rejected, config=checkpoint_config, rl_config=rl_config_dict,
                name_map=teacher_state['name_map'], captured_at=time.time()))
        except learner_lib.NonfiniteValue as error:
          _dump_nonfinite_update(expt_dir, dict(error.diagnostics,
              config=checkpoint_config, rl_config=rl_config_dict,
              name_map=teacher_state['name_map'], captured_at=time.time()), kind='value')
          raise
        except learner_lib.NonfiniteActorKL as error:
          _dump_nonfinite_update(expt_dir, dict(
              error.diagnostics,
              config=checkpoint_config,
              rl_config=rl_config_dict,
              name_map=teacher_state['name_map'],
              captured_at=time.time(),
          ))
          raise

      logged = logger.record(get_log_data(trajectories, metrics))
      record = utils.map_single_structure(lambda x: float(np.asarray(x)), logged)
      record.update(step=step, time=time.time(),
                    env_frames=config.actor.num_envs * config.actor.rollout_length * steps_per_epoch,
                    policy_optimizer_step=int(np.asarray(learner.policy_optimizer.step)),
                    value_optimizer_step=int(np.asarray(learner.value_optimizer.step)))
      with open(os.path.join(expt_dir, 'metrics.jsonl'), 'a') as f:
        f.write(_json_metrics(record))
      maybe_flush(step)

      policy_updates = max(
          record['policy_optimizer_step'] - config.learner.optimizer_burnin_epochs, 0)
      if pool is not None:
        pool.advance(policy_updates, learner.policy_variables)
      value_updates = record['value_optimizer_step']
      value_interval = config.runtime.save_every_value_updates
      end_of_burnin = step + 1 == config.learner.value_burnin_epochs
      periodic_value_save = (
          value_interval > 0 and value_updates // value_interval > previous_value_updates // value_interval)
      if config.runtime.should_save_policy(previous_policy_updates, policy_updates):
        save(step + 1, policy_updates)
      elif (config.runtime.save_after_value_burnin and end_of_burnin) or periodic_value_save:
        save(step + 1, value_updates=value_updates)
      else:
        maybe_save(step + 1)
      previous_policy_updates = policy_updates
      previous_value_updates = value_updates
      step += 1

    save(step)
    flush(step)

  except NonfiniteMetrics as error:
    _dump_nonfinite_update(expt_dir, dict(step=step, fields=error.fields,
        record=error.record, learner_state=learner.get_state(),
        trajectories=jax.device_get(trajectories), config=checkpoint_config,
        rl_config=rl_config_dict, name_map=teacher_state['name_map'],
        captured_at=time.time()), kind='metrics')
    raise
  finally:
    stats_pool.shutdown()
    learner_manager.actor.stop()
