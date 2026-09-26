"""JAX RL training loop — single-agent version."""

import dataclasses
import copy
import enum
import itertools
import json
import time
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
from slippi_ai.jax.agents import DType
from slippi_ai.jax import jax_utils
from slippi_ai.jax import train_vf
from slippi_ai.jax import saving as jax_saving
from slippi_ai.jax import train_lib, train_policy
from slippi_ai.jax import win_probability as win_lib
from slippi_ai.jax.rl import learner as learner_lib
from slippi_ai.jax.rl import runtime_controls
from slippi_ai.types import Game

field = lambda f: dataclasses.field(default_factory=f)


@dataclasses.dataclass
class RuntimeConfig:
  expt_root: str = 'experiments/jax/rl'
  expt_dir: tp.Optional[str] = None
  tag: tp.Optional[str] = None

  max_step: tp.Optional[int] = 10  # None runs until explicitly stopped.
  max_runtime: tp.Optional[int] = None
  log_interval: int = 10   # seconds between logging
  save_interval: int = 300  # seconds between saving to disk
  save_every_policy_updates: int = 0  # retain numbered checkpoints; excludes burnin
  save_every_value_updates: int = 0  # retain critic warmup checkpoints

  reset_every_n_steps: tp.Optional[int] = None
  burnin_steps_after_reset: int = 0


@dataclasses.dataclass
class ActorConfig:
  rollout_length: int = 64
  num_envs: int = 1
  async_envs: bool = False
  num_env_steps: int = 0
  inner_batch_size: int = 1
  gpu_inference: bool = True
  use_fake_envs: bool = False
  use_sim_envs: bool = False
  num_players: int = 2
  sim_character_pool: str = 'fox,falco'
  sim_env_mix: str = ''  # e.g. 1v1:2,2v1:1,2v2:2
  sim_2v1_stocks: int = 1
  sim_endgame_capacity: int = 32
  sim_endgame_warmup_frames: int = 128
  sim_combo_practice: bool = False
  sim_combo_practice_fraction: float = 1  # Fraction of three-player environments.
  sim_combo_defender_pool: str = ''  # Empty selects all eight practice defenders.
  sim_combo_attacker_pool: str = ''  # Empty keeps Fox/Sheik; otherwise sample both independently.
  sim_combo_attacker_max_percent: int = 0
  sim_combo_defender_high_percent_probability: float = 0
  sim_combo_defender_nerfs: tp.Optional[bool] = None  # None inherits the controlling policy's setting.
  sim_combo_frozen_defender_fraction: float = 0  # Imitation teacher controls these combo defenders.
  sim_max_game_frames: int = 28800
  seed: int = 0

  def sim_counts(self):
    from slippi_ai.sim_env.layout import mix_counts
    return mix_counts(self.sim_env_mix, self.num_envs,
                      self.inner_batch_size if self.async_envs else 1, self.num_players)

  def sim_frozen_defender_envs(self):
    fraction = self.sim_combo_frozen_defender_fraction
    if not 0 <= fraction <= 1:
      raise ValueError('sim_combo_frozen_defender_fraction must be in [0, 1]')
    count = self.sim_combo_envs()
    size = self.inner_batch_size if self.async_envs else 1
    workers = count // size * fraction
    if workers != int(workers):
      raise ValueError('Frozen combo defenders must occupy a whole number of workers')
    return int(workers) * size

  def sim_combo_envs(self):
    fraction = self.sim_combo_practice_fraction
    if not 0 <= fraction <= 1:
      raise ValueError('sim_combo_practice_fraction must be in [0, 1]')
    size = self.inner_batch_size if self.async_envs else 1
    workers = dict(self.sim_counts()).get(3, 0) // size * fraction if self.sim_combo_practice else 0
    if not np.isclose(workers, round(workers), rtol=0, atol=1e-8):
      raise ValueError('Combo environments must occupy a whole number of workers')
    return round(workers) * size

  def sim_training_players(self, train_opponent):
    from slippi_ai.sim_env.observations import TEAM_IDS
    team = 1 if self.sim_combo_practice else 0
    return sum(n * (p if train_opponent else TEAM_IDS[p].count(team))
               for p, n in self.sim_counts()) - self.sim_frozen_defender_envs()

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


class OpponentType(enum.Enum):
  CPU = 'cpu'
  SELF = 'self'
  OTHER = 'other'


@dataclasses.dataclass
class OpponentConfig:
  type: OpponentType = OpponentType.CPU
  other: AgentConfig = field(AgentConfig)

  update_interval: tp.Optional[int] = None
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
  ):
    self._config = config
    self._learner = learner
    self._build_actor = build_actor
    self._unroll_length = config.actor.rollout_length
    self._port = port
    self._enemy_port = enemy_port
    self._num_ppo_batches = config.learner.ppo.num_batches
    self._burnin_steps_after_reset = config.runtime.burnin_steps_after_reset

    self._agent_dtype = config.agent.jax.dtype.dtype
    self._learner_dtype = jnp.float32

    if config.actor.use_sim_envs:
      batch_size = config.actor.sim_training_players(config.opponent.should_train())
    else:
      batch_size = config.actor.num_envs * (2 if config.opponent.should_train() else 1)
    self._hidden_state = learner.initial_state(batch_size)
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
        for group in layout.groups:
          modes[group.player_slice] = group.name
        info = next(info for info in self.actor._agents if port in info.ports)
        self.return_calibration = Calibration(modes[info.env_slice])

      for _ in range(self._burnin_steps_after_reset):
        self.unroll()

  def reset_env(self):
    with self.reset_profiler:
      self.actor.reset_env()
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

    if self._learner_dtype != self._agent_dtype:
      trajectory = trajectory._replace(
        initial_state=cast_floats(
          trajectory.initial_state, dtype=self._learner_dtype))

    return trajectory, timings

  def unroll(self):
    """Advance hidden state without training (e.g. for burnin)."""
    trajectory, _ = self._rollout()
    _, self._hidden_state = self._learner.unroll(
        trajectory, self._hidden_state)

  def step(
      self,
      step: int,
  ) -> tuple[list[evaluators.Trajectory], dict]:
    with self.update_profiler:
      # Note: the parameters returned with to_numpy=False will be invalidated
      # by jax buffer donation on the next learner update, but we don't need to
      # make a copy because we use them only for the next rollout.
      # TODO: we could also avoid the update entirely by sharing the Policy
      # object and its parameters between the learner and actor.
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
        metrics.pop('completed_games', None)
      actor_metrics = utils.map_nt(
          lambda *xs: np.mean(xs), *actor_metrics)

    with self.learner_profiler:

      self._hidden_state, metrics = self._learner.ppo(
          trajectories, self._hidden_state, step=step)
      if self.return_calibration is not None:
        predictions = metrics.pop('_return_predictions')
        rewards = metrics.pop('_return_rewards')
        for trajectory, prediction, reward_values in zip(trajectories, predictions, rewards):
          valid = trajectory.loss_weights.value[:-1] > 0
          self.return_calibration.update(prediction, reward_values, trajectory.outcome,
              trajectory.is_resetting, valid, float(metrics['discount']), step)
      if self.win_calibration is not None:
        for trajectory, prediction in zip(trajectories, metrics.pop('_win_predictions')):
          valid = ~trajectory.is_resetting[1:]
          if trajectory.loss_weights:
            valid &= trajectory.loss_weights.value[:-1] > 0
          self.win_calibration.update(
              prediction, trajectory.outcome, trajectory.is_resetting, valid,
              games=trajectory.states)

    return trajectories, dict(learner=metrics, actor=actor_metrics)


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

def _dump_nonfinite_ppo(expt_dir: str, payload: dict):
  path = os.path.join(expt_dir, f'ppo_failure_step_{payload["step"]:09d}.pkl')
  try:
    with open(path + '.tmp', 'wb') as stream:
      pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + '.tmp', path)
  except Exception:
    logging.exception('Could not save nonfinite PPO diagnostics to %s', path)
  else:
    logging.error('Saved nonfinite PPO diagnostics to %s', path)


def run(config: Config):
  if (config.agent.name_allowlist or config.opponent.other.name_allowlist) and not config.actor.use_sim_envs:
    raise ValueError('Dynamic character/name assignment requires native simulator environments')
  if config.actor.sim_env_mix and not config.actor.use_sim_envs:
    raise ValueError('sim_env_mix requires use_sim_envs=True')
  if config.actor.sim_combo_practice and not config.actor.use_sim_envs:
    raise ValueError('Combo practice requires native simulator environments')
  if config.actor.sim_combo_frozen_defender_fraction and not config.actor.use_sim_envs:
    raise ValueError('Frozen combo defenders require native simulator environments')
  combo_defender_characters = None
  combo_attacker_characters = None
  if config.actor.use_sim_envs:
    counts = config.actor.sim_counts()
    frozen_defender_envs = config.actor.sim_frozen_defender_envs()
    if config.actor.sim_combo_frozen_defender_fraction and (
        not config.actor.sim_combo_practice or not config.opponent.should_train()):
      raise ValueError('A frozen combo defender fraction requires combo practice with shared self-play')
    trained = config.actor.sim_training_players(config.opponent.should_train())
    if config.actor.sim_combo_practice:
      from slippi_ai.sim_env.combo_practice import CHARACTERS
      combo_defender_characters = (tuple(dict.fromkeys(
          melee.Character[c.strip().upper()].value
          for c in config.actor.sim_combo_defender_pool.split(',')))
          if config.actor.sim_combo_defender_pool else CHARACTERS)
      if not set(combo_defender_characters).issubset(CHARACTERS):
        raise ValueError('Unsupported combo practice defender character')
      if config.actor.sim_combo_attacker_pool:
        combo_attacker_characters = tuple(dict.fromkeys(
            melee.Character[c.strip().upper()].value
            for c in config.actor.sim_combo_attacker_pool.split(',')))
        if not set(combo_attacker_characters).issubset(CHARACTERS):
          raise ValueError('Unsupported combo practice attacker character')
      attackers = (1, 7) if combo_attacker_characters is None else combo_attacker_characters
      pool = {melee.Character[c.strip().upper()].value for c in config.actor.sim_character_pool.split(',')}
      if (not dict(counts).get(3)
          or config.opponent.type not in (OpponentType.OTHER, OpponentType.SELF)
          or config.actor.sim_endgame_capacity
          or config.actor.sim_2v1_stocks != 1 or config.actor.use_fake_envs or not config.actor.async_envs
          or not {*attackers, *combo_defender_characters}.issubset(pool)
          or config.learner.reward.handoff_damage_ratio != 0):
        raise ValueError('Combo practice requires fresh 2v1 lanes, an AI opponent, '
                         'the selected attackers and defenders in the character pool, '
                         'one stock, and zero handoff bonus')
    for name, size, batch in (
        ('microbatch_size', config.learner.microbatch_size, trained * config.learner.ppo.num_batches),
        ('teacher_mbs', config.learner.teacher_mbs or config.learner.microbatch_size, trained),
        ('value_mbs', config.learner.value_mbs or config.learner.microbatch_size, trained)):
      if size < 0 or (size and batch % size):
        raise ValueError(f'learner.{name}={size} must divide the mixed training player batch {batch}')
    if not 1 <= config.actor.sim_2v1_stocks <= 255:
      raise ValueError('sim_2v1_stocks must be in 1..255')
    if config.actor.sim_endgame_capacity < 0:
      raise ValueError('sim_endgame_capacity cannot be negative')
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

    previous_config = flag_utils.dataclass_from_dict(
        Config, rl_state['rl_config'])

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
  value_function = train_lib.value_function_from_config(
      pretraining_config, rngs=nnx.Rngs(0))

  if config.override_delay is not None:
    for state in [rl_state, teacher_state]:
      state['config']['policy']['delay'] = config.override_delay

  if (observations.config_from_checkpoint(teacher_state['config']) !=
      observations.config_from_checkpoint(rl_state['config'])):
    raise ValueError('Actor and teacher observation configurations must match')

  teacher = jax_saving.load_policy_from_state(teacher_state)
  if policy_win:
    if not config.actor.use_sim_envs or config.actor.use_fake_envs:
      raise ValueError('Win-probability training requires real native simulator outcomes')
    rl_state['config']['policy']['win_probability'] = True
  policy = jax_saving.load_policy_from_state(rl_state)

  learner = learner_lib.Learner(
      config=config.learner,
      teacher=teacher,
      policy=policy,
      value_function=value_function,
  )

  params = jax.tree.map(jnp.asarray, rl_state['state'])
  learner.restore_from_imitation(params, restore_optimizers=bool(restore_path))
  controls = runtime_controls.Controls(os.path.join(expt_dir, 'runtime_controls.json'),
      rl_state.get('runtime_controls', {}) if restore_path else {})
  update = max(int(np.asarray(learner.policy_optimizer.step)) - config.learner.optimizer_burnin_epochs, 0) + 1
  controls.poll(update)
  if restore_path:
    old = rl_state['rl_config']['learner']
    for retired, replacement in (('discount_final', 'reward_halflife'),
                                 ('shaping_final_scale', 'shaping_scale')):
      if old.get(retired) is not None and replacement not in controls.settings:
        raise ValueError(f'{retired} schedule is retired; set {replacement} explicitly in runtime_controls.json')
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
      if config.actor.sim_combo_practice:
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
    if config.actor.async_envs:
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
    from slippi_ai.sim_env.observations import TEAM_IDS

    from slippi_ai.sim_env.layout import Layout
    counts = config.actor.sim_counts()
    if len(counts) > 1 and not config.actor.async_envs:
      raise ValueError('Mixed sim training requires actor.async_envs=True')
    pool = tuple(melee.Character[name.strip().upper()]
                 for name in config.actor.sim_character_pool.split(','))
    if not pool or any(character not in sim_env.SUPPORTED_CHARACTERS for character in pool):
      raise ValueError('sim_character_pool contains unsupported characters')
    allowed = eval_lib.allowed_characters(rl_state['config'])
    if allowed is not None and any(character not in allowed for character in pool):
      raise ValueError('sim_character_pool is outside the policy character domain')
    other_config = config.agent if config.opponent.type == OpponentType.SELF else config.opponent.other
    main_team = 1 if config.actor.sim_combo_practice else 0
    team_configs = (other_config, config.agent) if main_team else (config.agent, other_config)
    if config.agent.name_allowlist or other_config.name_allowlist or config.actor.sim_combo_practice:
      from slippi_ai.sim_env.matchmaking import Matchmaking
      matchmaking = Matchmaking.build(pool,
          tuple(c.name_allowlist for c in team_configs),
          tuple(c.name for c in team_configs))
      for team, agent_config in enumerate(team_configs):
        agent_config.name = list(dict.fromkeys(matchmaking.names[n]
            for names in matchmaking.allowed[team] for n in names))
      logging.info('Dynamic character/name assignment: %s', dataclasses.asdict(matchmaking))
    rng = np.random.default_rng(config.actor.seed)
    stocks = []
    offset = 0
    for num_players, num_envs in counts:
      assignments = rng.integers(len(pool), size=(num_envs, num_players))
      for kwargs, assignment in zip(dolphin_kwargs[offset:offset + num_envs], assignments):
        kwargs['players'] = {
            port: dolphin_lib.AI(pool[index]) for port, index in enumerate(assignment, 1)
        }
      stocks.extend([config.actor.sim_2v1_stocks if num_players == 3 else 4] * num_envs)
      offset += num_envs
    sim_layout = Layout([kwargs['players'] for kwargs in dolphin_kwargs],
                        combo_practice=config.actor.sim_combo_practice,
                        combo_frozen_defender_envs=frozen_defender_envs,
                        combo_practice_envs=config.actor.sim_combo_envs())
    row_names = np.where(sim_layout.teams == main_team,
                         np.asarray(main_agent_names)[sim_layout.env_indices],
                         np.asarray(opp_names)[sim_layout.env_indices])
    if config.opponent.should_train():
      frozen = np.zeros(sim_layout.num_players, bool)
      for group in sim_layout.groups:
        if group.name == 'combo_frozen':
          frozen[group.player_start:group.player_start + group.num_envs] = True
      indices = {PORT: np.flatnonzero(~frozen)}
      if frozen.any():
        indices[ENEMY_PORT] = np.flatnonzero(frozen)
        agent_kwargs[ENEMY_PORT] = dict(config.agent.get_kwargs(),
            state=execution_lib.configure_training(teacher_state, config.controller_nerfs))
    else:
      indices = {key: np.flatnonzero(sim_layout.teams == team)
                 for team, key in ((main_team, PORT), (1 - main_team, ENEMY_PORT))}
    rollout_agent_kwargs = {}
    for key, rows in indices.items():
      kwargs = agent_kwargs[key].copy()
      kwargs['name'] = row_names[rows].tolist()
      if matchmaking is not None:
        kwargs['name'] = [matchmaking.names[matchmaking.allowed[int(team)][0][0]]
                          for team in sim_layout.teams[rows]]
      rollout_agent_kwargs[key] = kwargs
    logging.info('Sim environment counts (players, environments): %s; policy batch: %d',
                 counts, sim_layout.num_players)

    def build_actor():
      return jax_rollout.JaxSimRolloutWorker(
          agent_kwargs=rollout_agent_kwargs,
          agent_indices=indices,
          dolphin_kwargs=dolphin_kwargs,
          num_envs=config.actor.num_envs,
          rollout_length=config.actor.rollout_length,
          use_fake_envs=config.actor.use_fake_envs,
          async_envs=config.actor.async_envs,
          inner_batch_size=config.actor.inner_batch_size,
          copy_data=config.learner.ppo.num_batches > 1,
          keep_agent_outputs_on_device=True,
          seed=config.actor.seed,
          stocks=stocks if config.actor.async_envs else stocks[0],
          matchmaking=matchmaking,
          endgame_capacity=(config.actor.sim_endgame_capacity
                            if {3, 4}.issubset(dict(counts)) else 0),
          endgame_warmup=config.actor.sim_endgame_warmup_frames,
          combo_practice=config.actor.sim_combo_practice,
          combo_frozen_defender_envs=frozen_defender_envs,
          combo_practice_envs=config.actor.sim_combo_envs(),
          adjudicate_timeouts=config.learner.win_reward != 0,
          combo_defender_characters=combo_defender_characters,
          combo_attacker_characters=combo_attacker_characters,
          combo_attacker_max_percent=config.actor.sim_combo_attacker_max_percent,
          combo_defender_high_percent_probability=config.actor.sim_combo_defender_high_percent_probability,
          combo_defender_nerfs=config.actor.sim_combo_defender_nerfs,
          combo_practice_log_dir=os.path.join(expt_dir, 'combo_practice'),
          max_game_frames=config.actor.sim_max_game_frames,
      )

  learner_manager = LearnerManager(
      config=config,
      learner=learner,
      port=PORT,
      enemy_port=ENEMY_PORT,
      build_actor=build_actor,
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
    step_time = step_profiler.mean_time()
    sps = 1 / step_time
    frames_per_rollout = config.actor.num_envs * config.actor.rollout_length
    fps = len(trajectories) * frames_per_rollout * sps
    if config.actor.use_sim_envs:
      fps *= metrics['actor']['live_env_fraction']
    trained_players = (len(indices[PORT]) / config.actor.num_envs
                       if config.actor.use_sim_envs else
                       (2 if config.opponent.should_train() else 1))
    mps = fps / (60 * 60)

    timings = dict(
        rollout=learner_manager.rollout_profiler.mean_time(),
        learner_total=learner_manager.learner_profiler.mean_time(),
        reset=learner_manager.reset_profiler.mean_time(),
        total=step_time,
        sps=sps,
        fps=fps,
        policy_fps=fps * trained_players,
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

    states: Game = utils.map_nt(
        lambda *xs: (np.expand_dims(xs[0], axis=1) if len(xs) == 1
                     else np.stack(xs, axis=1)),
        *[t.states for t in trajectories])

    p0_stats = reward.player_stats(
        states.p0, states.p2, states.stage,
        stalling_threshold=config.learner.reward.stalling_threshold)

    if config.opponent.type == OpponentType.SELF and not config.actor.sim_env_mix and matchmaking is None:
      deduplicated_states = utils.map_single_structure(
          lambda x: x[:, :, :batch_size], states)
      metrics['by_name'] = get_name_matchup_stats(deduplicated_states)
    else:
      metrics['ko_diff'] = reward.ko_diff(states) * MINUTES_PER_FRAME

    metrics.update(
        timings=timings,
        p0=p0_stats,
    )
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
    if config.actor.sim_combo_practice:
      extras['combo_practice'] = learner_manager.actor.combo_practice_interval()
      extras['combo_practice_cumulative'] = learner_manager.actor.combo_practice_summary()
    if learner_manager.win_calibration is not None:
      calibration = learner_manager.win_calibration.flush()
      extras['win_probability'] = calibration
      with open(os.path.join(expt_dir, 'win_probability.jsonl'), 'a') as f:
        f.write(json.dumps(dict(step=epoch, time=time.time(), **calibration),
                           allow_nan=False) + '\n')
    if learner_manager.return_calibration is not None:
      calibration = learner_manager.return_calibration.flush()
      with open(os.path.join(expt_dir, 'return_calibration.jsonl'), 'a') as f:
        f.write(json.dumps(dict(step=epoch, time=time.time(), forecasts=calibration),
                           allow_nan=False) + '\n')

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
  try:
    iterations = itertools.count() if config.runtime.max_step is None else range(config.runtime.max_step)
    for i in iterations:
      with step_profiler:
        update = previous_policy_updates + 1
        controls.poll(update)
        learner.set_live_values(controls.values(update))
        if i > 0 and reset_interval and i % reset_interval == 0:
          logging.info('Resetting environments')
          learner_manager.reset_env()

        if step == config.learner.optimizer_burnin_epochs + config.learner.value_burnin_epochs:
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
          trajectories, metrics = learner_manager.step(step)
          rejected = metrics['learner'].pop('_rejected_update', None)
          if rejected is not None:
            _dump_nonfinite_ppo(expt_dir, dict(
                rejected, config=checkpoint_config, rl_config=rl_config_dict,
                name_map=teacher_state['name_map'], captured_at=time.time()))
        except learner_lib.NonfiniteActorKL as error:
          _dump_nonfinite_ppo(expt_dir, dict(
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
        f.write(json.dumps(record, allow_nan=False) + '\n')
      maybe_flush(step)

      policy_updates = max(
          record['policy_optimizer_step'] - config.learner.optimizer_burnin_epochs, 0)
      interval = config.runtime.save_every_policy_updates
      value_updates = record['value_optimizer_step']
      value_interval = config.runtime.save_every_value_updates
      if interval > 0 and policy_updates // interval > previous_policy_updates // interval:
        save(step + 1, policy_updates)
      elif value_interval > 0 and value_updates // value_interval > previous_value_updates // value_interval:
        save(step + 1, value_updates=value_updates)
      else:
        maybe_save(step + 1)
      previous_policy_updates = policy_updates
      previous_value_updates = value_updates
      step += 1

    save(step)
    flush(step)

  finally:
    learner_manager.actor.stop()
