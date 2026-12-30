"""Train a policy network via imitation learning - JAX version."""

import collections
import contextlib
import dataclasses
import datetime
import json
import os
import pickle
import secrets
import time
import typing as tp

from absl import logging

import jax
import numpy as np
import optax
from flax import nnx

import wandb

import melee

from slippi_ai import (
    flag_utils,
    nametags,
    utils,
    data as data_lib,
    observations as obs_lib,
)
from slippi_ai.policies import Platform

from slippi_ai.jax.experimental import keygap as keygap_lib, keygap_cache, matrix_optimizers
from slippi_ai.jax import (
    networks, controller_heads,
    jax_utils, saving,
    embed as embed_lib,
    policy_learner as learner_lib,
    policies as policies_lib,
)


def normuon_rates(schedule, completed):
  """Rates used by the most recent successful update, indexed from zero."""
  base = float(schedule(max(0, int(completed) - 1))) if callable(schedule) else schedule
  return base, 3 * base


def get_experiment_tag():
  today = datetime.date.today()
  return f'{today.year}-{today.month}-{today.day}_{secrets.token_hex(8)}'


def imitated_characters(meta: data_lib.ChunkMeta):
  return np.take_along_axis(
      np.stack([getattr(meta.info.meta, f'p{i}').character for i in range(4)], axis=-1),
      meta.info.main_player_index[..., None], axis=-1)[..., 0]


class WinMetrics:
  """Frame-weighted outcome scores; unknown results contribute only to coverage."""

  def __init__(self):
    self.sums = collections.defaultdict(lambda: np.zeros(4, np.float64))

  def add(self, metrics, meta):
    valid, bce, brier = (np.asarray(metrics[key]) for key in ('valid', 'loss', 'brier'))
    characters = imitated_characters(meta)
    singles = np.asarray(meta.info.meta.is_singles)
    frames = np.asarray(meta.start)[:, None] + np.arange(valid.shape[1])[None]
    groups = {'all': np.ones(valid.shape, bool),
              'mode/singles': singles[:, None], 'mode/doubles': ~singles[:, None],
              'phase/first_minute': frames < 3600,
              'phase/minutes_1_to_3': (frames >= 3600) & (frames < 10800),
              'phase/after_3_minutes': frames >= 10800}
    for character in np.unique(characters):
      groups[f'character/{melee.Character(int(character)).name.lower()}'] = (characters == character)[:, None]
    for name, mask in groups.items():
      mask = np.broadcast_to(mask, valid.shape)
      self.sums[name] += (np.sum(valid * mask), np.sum(mask),
                          np.sum(bce * mask), np.sum(brier * mask))

  def report(self):
    return {name: dict(known_frames=int(known), frames=int(total),
                       coverage=known / total if total else 0,
                       bce=bce / known if known else None,
                       brier=brier / known if known else None)
            for name, (known, total, bce, brier) in self.sums.items()}


def _packed_transfer():
  """Stage a fixed replay batch in one buffer per dtype, then rebuild its tree on the GPU."""
  packer = jax_utils.ArgPacker()
  unpack = jax.jit(packer.unpack)

  def transfer(frames):
    if not packer.needs_init and jax.tree.structure(frames) != packer.structure:
      raise ValueError('Prefetched replay batch structure changed')
    return unpack(jax.device_put(packer.pack(frames)))

  return transfer


class TrainManager:

  def __init__(
      self,
      learner: learner_lib.PolicyLearner,
      data_source: data_lib.AbstractDataSource,
      step_kwargs={},
      prefetch: int = 0,
      rngs: tp.Optional[nnx.Rngs] = None,
      data_sharding: tp.Optional[jax.sharding.NamedSharding] = None,
      epoch_offset: float = 0,
      overlap_updates: bool = False,
      pack_prefetch: bool = False,
  ):
    self.learner = learner
    self.data_source = data_source
    self.rngs = rngs or nnx.Rngs(0)
    self.step_kwargs = step_kwargs
    self.overlap_updates = overlap_updates
    self._pending_stats = None
    self.score_batch = None
    self.save_scores = None
    self.data_profiler = utils.Profiler()
    self.step_profiler = utils.Profiler()
    self.data_sharding = data_sharding
    self.epoch_offset = epoch_offset
    self.last_epoch = epoch_offset
    self.win_metrics = WinMetrics()

    hidden_state = learner.initial_state(data_source.batch_size, self.rngs)
    if data_sharding is not None:
      hidden_state = jax_utils.device_put(hidden_state, data_sharding)
    self.hidden_state = hidden_state

    self._encode_state_action = learner.policy.encode_state_action

    if pack_prefetch and (prefetch <= 0 or data_sharding is not None):
      raise ValueError('pack_prefetch requires single-device prefetch')
    self._transfer = _packed_transfer() if pack_prefetch else None
    self.prefetch = prefetch

    def iter_batches():
      while True:
        yield self.fetch_batch()

    self.batch_iterator = iter_batches()

    self.cleanup_fns = []

    if prefetch > 0:
      self.batch_iterator = data_lib.PrefetchDataIterator(self.batch_iterator, prefetch)
      self.cleanup_fns.append(self.batch_iterator.close)

  def fetch_batch(self) -> tuple[data_lib.Batch, float, data_lib.Frames]:
    batch_with_meta, epoch = next(self.data_source)
    epoch += self.epoch_offset
    batch = batch_with_meta.frames

    if np.any(batch.is_resetting[:, 1:]):
      raise ValueError("Unexpected mid-episode reset.")

    frames = batch._replace(
        state_action=self._encode_state_action(batch.state_action),
        outcome=np.broadcast_to(
            np.asarray(batch_with_meta.meta.info.outcome, np.float32)[:, None],
            batch.is_resetting.shape),
    )

    if batch.attention_history:
      history, seen = batch.attention_history
      frames = frames._replace(attention_history=(self.learner.policy.encode_game(history), seen))

    if self.prefetch > 0:
      frames = (self._transfer(frames) if self._transfer is not None
                else jax_utils.device_put(frames, self.data_sharding))

    return (batch_with_meta, epoch, frames)

  def finish_update(self) -> float:
    """Drain the last dispatched step at a boundary and return the extra wait."""
    if self._pending_stats is None:
      return 0.
    start = time.perf_counter()
    pending, self._pending_stats = self._pending_stats, None
    jax.block_until_ready(pending)
    return time.perf_counter() - start

  def stop(self):
    try:
      self.finish_update()
    finally:
      for fn in self.cleanup_fns:
        fn()

  def step(self) -> tuple[dict, data_lib.Batch]:
    stats = {}

    with self.data_profiler:
      batch, epoch, frames = next(self.batch_iterator)

    self.last_epoch = epoch

    with self.step_profiler:
      if self.score_batch is not None:
        frames = self.score_batch(frames, batch)
      learner_stats, self.hidden_state = self.learner.step(
          frames, self.hidden_state, **self.step_kwargs)
      if self.overlap_updates:
        # JAX dependencies serialize parameter updates. Let Python enqueue
        # this step before waiting on the last one, with at most one pending.
        self.finish_update()
        self._pending_stats = learner_stats
      else:
        jax.block_until_ready(learner_stats)
      if self.save_scores is not None:
        self.save_scores(batch, frames.gap)
      stats.update(learner_stats)

    if 'win' in stats['policy']:
      self.win_metrics.add(stats['policy']['win'], batch.meta)

    return stats, batch


def mean(value):
  if isinstance(value, jax.Array):
    value = np.asarray(value)
  if isinstance(value, np.ndarray):
    value = value.mean().item()
  return value


def log_stats(
    stats: dict,
    step: tp.Optional[int] = None,
    take_mean: bool = True,
):
  if take_mean:
    stats = utils.map_nt(mean, stats)
  wandb.log(data=stats, step=step)


_field = utils.field


@dataclasses.dataclass
class RuntimeConfig:
  max_runtime: int = 1 * 60 * 60  # maximum runtime in seconds
  max_step: tp.Optional[int] = None  # maximum number of training steps
  save_interval: int = 300
  save_every_n_steps: int = 0
  extra_save_steps: tuple[int, ...] = ()
  log_interval: int = 10  # seconds between logging

  num_evals_per_epoch: float = 1  # number evaluations per training epoch
  eval_every_n: int = 0  # overrides epoch cadence when positive
  num_eval_epochs: float = 1  # number of epochs per evaluation
  max_eval_steps: tp.Optional[int] = None  # for testing
  eval_at_start: bool = False

  compile: bool = True  # whether to JIT compile the training step
  multi_device: bool = True  # whether to use multi-device data parallelism
  prefetch: int = 1  # number of batches to prefetch in data loader
  overlap_updates: bool = False  # overlap host dispatch with the previous training step
  pack_prefetch: bool = False  # batch single-device transfers by dtype

  profile_server_port: tp.Optional[int] = None
  profile_trace_dir: tp.Optional[str] = None

  def save_numbered(self, step: int) -> bool:
    return step in self.extra_save_steps or (
        self.save_every_n_steps > 0 and step % self.save_every_n_steps == 0)


@dataclasses.dataclass
class Config:
  runtime: RuntimeConfig = _field(RuntimeConfig)
  keygap: keygap_lib.Config = _field(keygap_lib.Config)

  dataset: data_lib.DatasetConfig = _field(data_lib.DatasetConfig)
  data: data_lib.DataConfig = _field(data_lib.DataConfig)
  observation: obs_lib.ObservationConfig = _field(obs_lib.ObservationConfig)

  learner: learner_lib.LearnerConfig = _field(learner_lib.LearnerConfig)

  network: dict = _field(networks.default_network_config)
  controller_head: dict = _field(controller_heads.default_config)

  embed: embed_lib.EmbedConfig = _field(embed_lib.EmbedConfig)

  policy: policies_lib.PolicyConfig = _field(policies_lib.PolicyConfig)

  max_names: int = 16
  name_whitelist: str = ''

  expt_root: str = 'experiments/jax'
  expt_dir: tp.Optional[str] = None
  tag: tp.Optional[str] = None

  restore_path: tp.Optional[str] = None

  seed: int = 0
  version: int = saving.VERSION
  platform: str = Platform.JAX.value


def _mean_loss(metrics, valid_key):
  loss = np.asarray(metrics['loss'])
  if valid_key in metrics:
    count = np.asarray(metrics[valid_key]).sum()
    return float(loss.sum(dtype=np.float64) / count) if count else float("nan")
  return float(loss.mean())


def _action_slot_totals(metrics, frame_skip):
  loss = np.asarray(metrics['loss']).reshape(-1, frame_skip)
  valid = np.asarray(metrics['action_valid'], dtype=bool).reshape(-1, frame_skip)
  return np.stack((loss.sum(axis=0, where=valid, dtype=np.float64), valid.sum(axis=0)))


def _action_slot_losses(totals):
  return {str(slot): float(loss / count)
          for slot, (loss, count) in enumerate(totals.T, start=1) if count}


def train(config: Config):
  with contextlib.ExitStack() as exit_stack:
    _train(config, exit_stack)


def _train(config: Config, exit_stack: contextlib.ExitStack, make_learner=None, corpus_run=None):
  offline = config.policy.offline_rl
  if config.policy.multi_horizon_awr and (
      not config.keygap.student_reference or config.runtime.multi_device):
    raise ValueError('Multi-horizon AWR requires live Keygap on one device')
  if offline.enabled and (corpus_run is None or make_learner is None):
    raise ValueError('HAL offline objectives require the Arrow imitation trainer')
  if offline.return_conditioning and offline.inference_return is None:
    raise ValueError('Set policy.offline_rl.inference_return from the corpus calibration')

  if config.runtime.profile_server_port is not None:
    jax.profiler.start_server(config.runtime.profile_server_port)

  tag = config.tag or get_experiment_tag()
  expt_dir = config.expt_dir
  if expt_dir is None:
    expt_dir = os.path.join(config.expt_root, tag)
  os.makedirs(expt_dir, exist_ok=True)
  config.expt_dir = expt_dir
  logging.info('experiment directory: %s', expt_dir)

  pickle_path = os.path.join(expt_dir, 'latest.pkl')

  if corpus_run is not None and os.path.exists(pickle_path) and not corpus_run['resume']:
    raise FileExistsError(f'{pickle_path} already exists. Set resume = true to continue it.')
  restored = False
  combined_state: tp.Optional[dict] = None
  if config.restore_path:
    logging.info('restoring from %s', config.restore_path)
    with open(config.restore_path, 'rb') as f:
      combined_state = pickle.load(f)
    restored = True
  elif os.path.exists(pickle_path):
    logging.info('restoring from %s', pickle_path)
    with open(pickle_path, 'rb') as f:
      combined_state = pickle.load(f)
    restored = True
  else:
    logging.info('not restoring any params')

  if config.name_whitelist:
    config.max_names = len(nametags.parse_name_whitelist(config.name_whitelist))

  step = 0
  train_time = 0.0
  best_eval_loss = float('inf')
  total_frames = 0
  train_epoch = 0.0

  if restored:
    assert isinstance(combined_state, dict)
    counters: dict = combined_state['counters']

    step = counters['step']
    best_eval_loss = counters['best_eval_loss']
    train_time = counters['train_time']
    total_frames: int = counters['total_frames']
    train_epoch = counters.get('train_epoch', 0.0)

    restore_config = flag_utils.dataclass_from_dict(
        type(config), saving.upgrade_config(combined_state['config']))
    restore_config.observation = obs_lib.config_from_checkpoint(combined_state['config'])
    config.observation = restore_config.observation
    config.name_whitelist = restore_config.name_whitelist

    if restore_config.policy.delay != config.policy.delay:
      logging.warning(
          f'Changing delay from {restore_config.policy.delay} to {config.policy.delay}.')
      best_eval_loss = float('inf')

    keygap_lib.validate_restore(config, restore_config, step)
    matrix_optimizers.validate_restore(config.learner, restore_config.learner)
    if config.learner.policy_optimizer == 'normuon':
      previous_decay = restore_config.learner.lr_decay
      if previous_decay.steps is not None and previous_decay != config.learner.lr_decay:
        raise ValueError('Keep the saved NorMuon decay schedule on resume')

    keys = ['network', 'controller_head', 'embed', 'max_names']
    if hasattr(config, 'value_function'):
      keys.append('value_function')
    if config.policy.offline_rl != restore_config.policy.offline_rl:
      raise ValueError('Offline objectives and inference target must match the restored checkpoint')
    if (config.policy.frame_skip != restore_config.policy.frame_skip or
        config.policy.win_probability != restore_config.policy.win_probability or
        config.policy.win_probability_state != restore_config.policy.win_probability_state or
        config.policy.opponent_pooling != restore_config.policy.opponent_pooling or
        config.policy.multi_horizon_awr != restore_config.policy.multi_horizon_awr or
        config.policy.awr_trunk_gradient_scale != restore_config.policy.awr_trunk_gradient_scale or
        config.policy.doubles_adapter_width != restore_config.policy.doubles_adapter_width or
        config.policy.future_objective != restore_config.policy.future_objective or
        config.policy.future_loss_weight != restore_config.policy.future_loss_weight or
        config.policy.latent_loss_weight != restore_config.policy.latent_loss_weight or
        config.policy.outcome_loss_weight != restore_config.policy.outcome_loss_weight or
        config.policy.movement_feedback != restore_config.policy.movement_feedback or
        config.policy.movement_loss_weight != restore_config.policy.movement_loss_weight or
        config.policy.interaction_width != restore_config.policy.interaction_width or
        config.policy.temporal_interactions != restore_config.policy.temporal_interactions or
        config.policy.hide_teammate != restore_config.policy.hide_teammate or
        config.policy.teammate_name_conditioning != restore_config.policy.teammate_name_conditioning):
      raise ValueError('Policy architecture must match the restored checkpoint')
    for key in keys:
      current = getattr(config, key)
      previous = getattr(restore_config, key)
      if current != previous:
        if config.restore_path is None:
          raise ValueError(
              f'Requested {key} config doesn\'t match existing config.')
        logging.warning(
            f'Requested {key} config doesn\'t match, overriding from checkpoint.')
        setattr(config, key, previous)

  logging.info("Network configuration")
  for comp in ['network', 'controller_head']:
    logging.info(f'Using {comp}: {getattr(config, comp)["name"]}')

  def saved_config():
    settings = dataclasses.asdict(config)
    if corpus_run is not None:
      for key in ('dataset', 'sampling', 'device', 'wandb', 'resume'):
        settings[key] = corpus_run[key]
    return settings

  wandb.config.update(saved_config(), allow_val_change=True)

  runtime = config.runtime
  mesh: tp.Optional[jax.sharding.Mesh] = None
  data_sharding = None
  num_devices = jax_utils.num_devices()
  if runtime.multi_device:
    if num_devices == 1:
      logging.warning(
          'Multi-device training requested but only 1 device available.')
    else:
      logging.info('Multi-device training enabled with %d devices', num_devices)
    if config.data.batch_size % num_devices != 0:
      raise ValueError(
          f'Batch size {config.data.batch_size} must be divisible by '
          f'num_devices {num_devices}')
    mesh = jax_utils.get_mesh()
    data_sharding = jax_utils.data_sharding(mesh)
  else:
    if num_devices > 1:
      logging.warning(
          'Multiple devices detected but multi-device training not enabled.')
    if config.learner.use_shard_map:
      logging.warning(
          'Learner.use_shard_map enabled without multi-device training; disabling.')
      config.learner.use_shard_map = False
    logging.info('Single-device training')

  rngs = nnx.Rngs(config.seed)

  policy = saving.policy_from_configs(
      network_config=config.network,
      controller_head_config=config.controller_head,
      embed_config=config.embed,
      policy_config=config.policy,
      max_name=config.max_names,
      rngs=rngs,
  )

  make_learner = make_learner or learner_lib.PolicyLearner
  learner = make_learner(
      policy=policy,
      config=config.learner,
      mesh=mesh,
  )

  if restored:
    assert isinstance(combined_state, dict)
    jax_utils.set_module_state(learner, combined_state['state'])
    if config.learner.policy_optimizer == 'normuon' and config.learner.lr_decay.steps:
      optimizer = learner.policy_optimizer
      if not step == int(optimizer.step[...]) == int(optimizer.opt_state[0].count[...]):
        raise ValueError('Restored NorMuon count does not match training step')
      logging.info('NorMuon decay from %d over %d updates. Next base LR %.9g, matrix LR %.9g',
                   config.learner.lr_decay.start_step, config.learner.lr_decay.steps,
                   *normuon_rates(learner.learning_rate, step + 1))
    logging.info('Restored optimizer and weights at step %d.', step)

  ### Dataset Creation ###
  name_map: tp.Optional[dict[str, int]] = None
  if restored:
    assert isinstance(combined_state, dict)
    name_map = combined_state['name_map']

  train_data_config = config.data
  if train_data_config.unroll_length % policy.frame_skip:
    raise ValueError('data.unroll_length must be a multiple of policy.frame_skip')
  test_data_config = dataclasses.replace(
      train_data_config,
      num_workers=2 * train_data_config.num_workers,
  )

  if corpus_run is None:
    train_data, test_data, name_map = data_lib.build_sources(
        dataset_config=config.dataset,
        train_data_config=train_data_config,
        test_data_config=test_data_config,
        name_map=name_map,
        max_names=config.max_names,
        extra_frames=policy.delay + policy.frame_skip,
        random_offset=policy.frame_skip if policy.frame_skip > 1 else 0,
        observation_config=config.observation,
        name_whitelist=config.name_whitelist,
    )
    exit_stack.callback(train_data.close)
    exit_stack.callback(test_data.close)
  else:
    from slippi_ai.corpus_data import CorpusSource

    if name_map is None:
      name_map = nametags.create_name_map((), config.max_names, config.name_whitelist)
    reward_config = dataclasses.asdict(config.learner.reward)
    kwargs = dict(
        run=corpus_run, name_map=name_map, observation_config=config.observation,
        reward_config=reward_config)
    train_data = CorpusSource(**kwargs, test=False)
    exit_stack.callback(train_data.close)
    if restored:
      same_schedule = combined_state['counters'].get('corpus_schedule_id') == train_data.schedule_id
      if not same_schedule and config.keygap.reference and config.keygap.start_with_adam_reset_after:
        raise ValueError('Cannot change the data schedule at a frozen Keygap branch')
      train_epoch = train_data.resume(train_epoch, same_schedule)
      if not same_schedule:
        best_eval_loss = float('inf')
      logging.info('Resume corpus at epoch %.6f (same schedule: %s).', train_epoch, same_schedule)
    test_data = CorpusSource(**kwargs, test=True)
    exit_stack.callback(test_data.close)
    logging.info('Corpus windows per epoch: %s train, %s holdout',
                 f'{train_data.draws:,}', f'{test_data.draws:,}')
    runtime.prefetch = train_data_config.prefetch_buffer

  logging.info(name_map)
  name_map_path = os.path.join(expt_dir, 'name_map.json')
  with open(name_map_path, 'w') as f:
    json.dump(name_map, f)
  wandb.save(name_map_path, policy='now')

  num_codes = nametags.max_name_code(name_map) + 1

  if runtime.prefetch > 0 and config.learner.pack_data:
    logging.warning('Packing data, disabling prefetch')
    runtime.prefetch = 0

  manager_kwargs = dict(rngs=rngs, data_sharding=data_sharding)

  train_manager = TrainManager(
      learner, train_data, dict(train=True, compile=runtime.compile),
      epoch_offset=train_epoch if corpus_run is None else 0.,
      prefetch=runtime.prefetch, overlap_updates=runtime.overlap_updates,
      pack_prefetch=runtime.pack_prefetch, **manager_kwargs)
  train_manager.last_epoch = train_epoch
  if config.keygap != keygap_lib.Config():
    if corpus_run is None:
      raise ValueError('Keygap requires the Arrow corpus trainer')
    cache = keygap_cache.open_cache(config, train_data.schedule_id, step, exit_stack)
    score_batch = keygap_lib.scorer(config, train_data.schedule_id, cache, completed=step)
    boundary = config.keygap.start_with_adam_reset_after
    if not boundary or step > boundary:
      train_manager.score_batch = score_batch
    if config.keygap.save_scores:
      train_manager.save_scores = cache.write
  test_manager = TrainManager(
      learner, test_data, dict(train=False, compile=runtime.compile),
      prefetch=min(runtime.prefetch, 1) if corpus_run is not None else runtime.prefetch,
      **manager_kwargs)

  exit_stack.callback(train_manager.stop)
  exit_stack.callback(test_manager.stop)

  def flush_train():
    nonlocal train_time
    # A drain completes a step already counted by the profiler.
    waited = train_manager.finish_update()
    train_manager.step_profiler.cumtime += waited
    train_time += waited

  def save(eval_loss=None, path=pickle_path):
    nonlocal best_eval_loss
    flush_train()
    state = jax_utils.get_module_state(learner)

    counters = dict(
        step=step,
        total_frames=total_frames,
        train_time=train_time,
        best_eval_loss=eval_loss if eval_loss is not None else best_eval_loss,
        train_epoch=train_manager.last_epoch,
    )
    if corpus_run is not None:
      counters['corpus_schedule_id'] = train_data.schedule_id

    combined = dict(
        state=state,
        step=step,
        config=saved_config(),
        name_map=name_map,
        counters=counters,
    )
    pickled_state = pickle.dumps(combined)

    logging.info('saving state to %s', path)
    with open(path + '.tmp', 'wb') as f:
      f.write(pickled_state)
    os.replace(path + '.tmp', path)


  FRAMES_PER_MINUTE = 60 * 60
  FRAMES_PER_STEP = config.data.batch_size * config.data.unroll_length

  step_tracker = utils.Tracker(step)
  epoch_tracker = utils.Tracker(train_manager.last_epoch)
  log_tracker = utils.Tracker(time.time())

  @utils.periodically(runtime.log_interval)
  def maybe_log(train_stats: dict):
    """Do a test step, then log both train and test stats."""
    flush_train()
    test_stats, _ = test_manager.step()

    elapsed_time = log_tracker.update(time.time())
    total_steps = step
    steps = step_tracker.update(total_steps)
    num_frames = steps * FRAMES_PER_STEP

    epoch = train_manager.last_epoch
    delta_epoch = epoch_tracker.update(epoch)

    sps = steps / elapsed_time
    mps = num_frames / FRAMES_PER_MINUTE / elapsed_time
    eph = delta_epoch / elapsed_time * 60 * 60
    data_time = train_manager.data_profiler.mean_time()
    step_time = train_manager.step_profiler.mean_time()

    timings = dict(
        sps=sps,
        mps=mps,
        eph=eph,
        data=data_time,
        step=step_time,
    )

    learning_rate = learner.learning_rate
    matrix_lr = None
    if config.learner.policy_optimizer == 'normuon':
      learning_rate, matrix_lr = normuon_rates(
          learning_rate, learner.policy_optimizer.opt_state[0].count[...])
    elif callable(learning_rate):
      is_schedule = lambda state: isinstance(state, optax.ScaleByScheduleState)
      schedule_state = next(
          state for state in jax.tree.leaves(learner.policy_optimizer.opt_state, is_leaf=is_schedule)
          if is_schedule(state))
      learning_rate = float(learning_rate(schedule_state.count.get_value()))

    all_stats = dict(
        train=train_stats,
        test=test_stats,
        timings=timings,
        num_frames=num_frames,
        total_frames=total_frames,
        train_time=train_time,
        learning_rate=learning_rate,
    )
    if matrix_lr is not None:
      all_stats['normuon_learning_rate'] = matrix_lr
    if train_manager.win_metrics.sums:
      all_stats['train_win'] = train_manager.win_metrics.report()
      train_manager.win_metrics = WinMetrics()
    train_loss = _mean_loss(train_stats['policy'], 'action_valid')
    test_loss = _mean_loss(test_stats['policy'], 'action_valid')
    reduced = utils.map_nt(mean, all_stats)
    for label, stats, loss in (('train', train_stats, train_loss), ('test', test_stats, test_loss)):
      reduced[label]['policy']['loss'] = loss
      if policy.frame_skip > 1:
        reduced[label]['policy']['action_loss'] = _action_slot_losses(
            _action_slot_totals(stats['policy'], policy.frame_skip))
      if 'value' in stats:
        reduced[label]['value']['loss'] = _mean_loss(stats['value'], 'valid')
      if 'awr' in stats['policy']:
        awr = stats['policy']['awr']
        report = reduced[label]['policy']['awr']
        eligible = np.asarray(awr['eligible'], dtype=bool)
        if eligible.any():
          weights = np.asarray(awr['weight'])[eligible]
          report.update(
              value_loss=np.asarray(awr['value_loss'])[eligible].mean(),
              weight=weights.mean(), weight_max=weights.max(),
              effective_sample_fraction=weights.mean() ** 2 / np.square(weights).mean(),
              capped=np.asarray(awr['capped'])[eligible].mean(),
              advantage=np.asarray(awr['advantage'])[eligible].mean())
    log_stats(reduced, total_steps, take_mean=False)

    print(f'step={total_steps} epoch={epoch:.3f}')
    print(f'sps={sps:.2f} mps={mps:.2f} eph={eph:.2e}')
    print(f'losses: train={train_loss:.4f} test={test_loss:.4f}')
    if corpus_run is not None and 'value' in train_stats:
      value = train_stats['value']
      print(f'value: loss={reduced["train"]["value"]["loss"]:.4f} '
            f'recorded_returns={np.sum(value["recorded_return"]) / max(1, np.sum(value["valid"])):.1%}')
    print(f'timing:'
          f' data={data_time:.3f}'
          f' step={step_time:.3f} lr={learning_rate:.9g}'
          + (f' normuon_lr={matrix_lr:.9g}' if matrix_lr is not None else ''))
    print()

  allowed_characters = data_lib.chars_from_string(
      config.dataset.allowed_characters)
  if allowed_characters is None:
    allowed_characters = list(melee.Character)

  last_train_epoch_evaluated = train_epoch
  needs_initial_eval = runtime.eval_at_start

  def maybe_eval():
    nonlocal best_eval_loss, last_train_epoch_evaluated
    nonlocal needs_initial_eval

    train_epoch = train_manager.last_epoch
    due = (step > 0 and step % runtime.eval_every_n == 0
           if runtime.eval_every_n else
           (train_epoch - last_train_epoch_evaluated) * runtime.num_evals_per_epoch >= 1)
    if not due and not needs_initial_eval:
      return
    flush_train()
    last_train_epoch_evaluated = train_epoch
    needs_initial_eval = False

    test_manager.win_metrics = WinMetrics()
    per_step_eval_stats: list[dict] = []
    metas: list[data_lib.ChunkMeta] = []
    eval_name_codes = []
    action_slot_totals = np.zeros((2, policy.frame_skip), dtype=np.float64)

    def time_mean(x: jax.Array) -> np.ndarray:
      assert x.shape[0] == config.data.batch_size
      return np.mean(np.asarray(x), axis=1)

    def add_eval_stats(stats):
      per_step_eval_stats.append(utils.map_single_structure(time_mean, stats))
      if policy.frame_skip > 1:
        action_slot_totals[:] += _action_slot_totals(stats['policy'], policy.frame_skip)

    start_time = time.perf_counter()
    initial_test_epoch = test_manager.last_epoch
    test_stats_jax = None
    eval_steps = 0
    while (
      test_manager.last_epoch - initial_test_epoch < runtime.num_eval_epochs
      and (runtime.max_eval_steps is None or eval_steps < runtime.max_eval_steps)
    ):
      if test_stats_jax is not None:
        add_eval_stats(test_stats_jax)

      test_stats_jax, batch = test_manager.step()

      metas.append(batch.meta)
      eval_name_codes.append(batch.frames.state_action.name[:, 0].copy())
      eval_steps += 1

    assert test_stats_jax is not None
    add_eval_stats(test_stats_jax)

    eval_time = time.perf_counter() - start_time

    eval_stats = utils.batch_nest_nt(per_step_eval_stats)

    data_time = test_manager.data_profiler.mean_time()
    step_time = test_manager.step_profiler.mean_time()

    sps = len(per_step_eval_stats) / eval_time
    frames_per_step = test_data.batch_size * config.data.unroll_length
    mps = sps * frames_per_step / FRAMES_PER_MINUTE

    train_epoch = epoch_tracker.last
    counters = dict(
        total_frames=total_frames,
        train_epoch=train_epoch,
        train_time=train_time,
    )

    timings = dict(
        sps=sps,
        mps=mps,
        data=data_time,
        step=step_time,
        total=eval_time,
        num_batches=len(per_step_eval_stats),
    )

    to_log = dict(
        counters,
        eval=utils.map_nt(mean, eval_stats),
        eval_timings=timings,
    )

    if test_manager.win_metrics.sums:
      to_log['eval_win'] = test_manager.win_metrics.report()

    eval_loss = _mean_loss(eval_stats['policy'], 'action_valid')
    to_log['eval']['policy']['loss'] = eval_loss
    if 'awr' in eval_stats['policy']:
      awr = eval_stats['policy']['awr']
      to_log['eval']['policy']['awr']['value_loss'] = (
          _mean_loss(dict(loss=awr['value_loss'], eligible=awr['eligible']), 'eligible'))
    if policy.frame_skip > 1:
      to_log['eval']['policy']['action_loss'] = _action_slot_losses(action_slot_totals)
    if 'value' in eval_stats:
      to_log['eval']['value']['loss'] = _mean_loss(eval_stats['value'], 'valid')

    print(f'EVAL step={step} epoch={train_epoch:.3f} loss={eval_loss:.4f}')
    print(f'sps={sps:.2f} mps={mps:.2f}'
          f' data={data_time:.3f} step={step_time:.3f}'
          f' total={eval_time:.1f}'
          f' num_batches={len(per_step_eval_stats)}')
    print()

    if eval_loss < best_eval_loss:
      logging.info('New best eval loss: %f (previous: %f)', eval_loss, best_eval_loss)
      best_eval_loss = eval_loss
      save(eval_loss=best_eval_loss, path=os.path.join(expt_dir, 'best.pkl'))

    loss = eval_stats['policy']['loss']
    valid = eval_stats['policy'].get('action_valid')
    if valid is None:
      counts = np.ones(loss.shape, dtype=np.uint32)
    else:
      loss = loss * config.data.unroll_length
      counts = np.rint(valid * config.data.unroll_length).astype(np.uint32)
    assert loss.shape == (len(per_step_eval_stats), test_data.batch_size)

    meta = utils.batch_nest_nt(metas)

    encoded_name = np.stack(eval_name_codes)
    assert encoded_name.shape == loss.shape

    loss_sums_and_counts = []
    for i in range(num_codes):
      mask = encoded_name == i
      loss_sums_and_counts.append((np.sum(loss * mask), np.sum(counts * mask)))

    losses, name_counts = zip(*loss_sums_and_counts)
    to_log['eval_names'] = dict(
        losses=np.array(losses, dtype=np.float32),
        counts=np.array(name_counts, dtype=np.uint32),
    )

    if len(allowed_characters) > 1:
      characters = imitated_characters(meta)
      per_character_loss_sums = {}
      per_character_loss_counts = {}
      for character in allowed_characters:
        mask = character.value == characters
        name = character.name.lower()
        per_character_loss_sums[name] = np.sum(loss * mask)
        per_character_loss_counts[name] = np.sum(counts * mask)

      to_log['eval_characters'] = dict(
          losses=per_character_loss_sums,
          counts=per_character_loss_counts,
      )

    log_stats(to_log, step, take_mean=False)

  start_time = time.time()

  train_profiler = utils.Profiler(burnin=0)

  if config.runtime.profile_trace_dir is not None:
    if config.runtime.max_step is None:
      raise ValueError('max_step must be set when profile_trace_dir is set to limit the trace size.')
    jax.profiler.start_trace(config.runtime.profile_trace_dir)

  maybe_save = utils.periodically(runtime.save_interval)(save)
  if runtime.eval_at_start:
    maybe_eval()
  while (time.time() - start_time < runtime.max_runtime
         and (runtime.max_step is None or step < runtime.max_step)):
    # The numbered boundary checkpoint stays pre-reset. Restoring that
    # checkpoint repeats the transition, later checkpoints already include it.
    if step and step == config.keygap.start_with_adam_reset_after:
      flush_train()
      keygap_lib.reset_student_adam(learner, step)
      train_manager.score_batch = score_batch
      logging.info('%s Keygap enabled after %d steps, Adam reset, AWR step preserved.',
                   'Student' if config.keygap.student_reference else 'Frozen', step)
    with train_profiler:
      train_stats, _ = train_manager.step()

    step += 1
    total_frames += FRAMES_PER_STEP
    train_time += train_profiler.last_time

    maybe_log(train_stats)
    maybe_eval()
    maybe_save()
    if runtime.save_numbered(step):
      save(path=os.path.join(expt_dir, f'step_{step:09d}.pkl'))

    if config.runtime.max_step is not None and step >= config.runtime.max_step:
      logging.info('Reached max step %d, stopping training.', step)
      break

  if config.runtime.profile_trace_dir is not None:
    flush_train()
    jax.profiler.stop_trace()

  save()
