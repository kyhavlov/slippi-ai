"""Frozen action predictors for the Keygap imitation experiments.

Only the training manager holds these models. They never enter the student's
optimizer, recurrent state, checkpoints or evaluation/inference graph.
"""

import dataclasses
import pickle
from typing import NamedTuple

from flax import nnx
import jax
import jax.numpy as jnp

from slippi_ai.jax import jax_utils
from slippi_ai.jax.experimental.keygap_history import History


@dataclasses.dataclass
class Config:
  reference: str = ''
  history: str = ''
  blind_reference: str = ''
  two_level: bool = False
  save_scores: str = ''
  load_scores: str = ''
  sequence_scores: str = ''
  sequence_fingerprint: str = ''
  weight_auxiliaries: bool = False
  student_reference: bool = False
  # A positive boundary enables student scoring after this many ordinary
  # updates, with fresh Adam moments and bias correction on the first one.
  start_with_adam_reset_after: int = 0
  ramp_start: int = 0
  ramp_steps: int = 0


class HistoryBatch(NamedTuple):
  """Complete the gap inside the learner with this step's raw controller NLL."""
  frames: object
  history_nll: jax.Array  # [batch, targets]
  ramp: tuple[int, int] | None = None


def ramp_alpha(completed, start, duration):
  # The optimizer step can be unsigned. Subtract in float before clipping.
  return jnp.clip((jnp.asarray(completed, jnp.float32) - start) / duration, 0., 1.)


def student_gap(history_nll, metrics):
  # The loss returned by imitation_loss already includes AWR. Only the
  # controller metric is the unweighted joint NLL for the same input frame.
  raw = metrics['loss']
  if history_nll.shape != raw.shape:
    raise ValueError('History and student scores must align')
  gap = jax.lax.stop_gradient(history_nll - raw)
  return jnp.where(metrics['action_valid'].astype(bool), gap, 0.)


class ScoredBatch(NamedTuple):
  frames: object
  gap: jax.Array  # [batch, targets] in execution order, before ranking
  eligible: object = None  # Optional mask, same shape as the gap.
  two_level: bool = False
  sequence: tuple | None = None  # Raw gap and complete-sequence mask, batch-major.
  auxiliary: jax.Array | None = None  # One pure frame-factor mean per decision.


def _rank(gap, valid):
  """Midrank among valid targets across the entire batch, excluding padding."""
  values = jnp.where(valid, gap, jnp.inf).ravel()
  keys, order = jax.lax.sort_key_val(values, jnp.arange(values.size))
  i = jnp.arange(keys.size)
  starts = jnp.r_[True, keys[1:] != keys[:-1]]
  ends = jnp.r_[starts[1:], True]
  lo = jax.lax.cummax(jnp.where(starts, i, 0))
  hi = jax.lax.cummin(jnp.where(ends, i, keys.size - 1), reverse=True)
  ranks = jnp.zeros_like(keys).at[order].set((lo + hi) * 0.5)
  p = jnp.where(valid.sum() > 1, ranks / jnp.maximum(valid.sum() - 1, 1), 0.5)
  # Same cutoff as topk(n // 4). Include ties and require a positive gap
  # *after* finding the threshold over all eligible frames.
  n = valid.sum()
  k = n // 4
  threshold = keys[jnp.minimum(n - k, keys.size - 1)]
  top = valid & (k > 0) & (gap >= threshold) & (gap > 0)
  return jnp.where(valid, p.reshape(valid.shape), 0.), top


def percentiles(gap, valid):
  return _rank(gap, valid)[0]


def frame_factor(p):
  return 0.6 + 2.4 * p ** 5


def sequence_factor(gap, complete):
  p = jnp.where(gap > 0., percentiles(gap, complete), 0.)
  return jnp.where(complete, 0.75 + 1.5 * p ** 5, 1.)


@jax.jit
def auxiliary_factor(gap, valid):
  """Pure frame weights on valid controls, with no AWR or future inputs."""
  valid = valid.astype(bool)
  # Both reductions use the same time-major layout as weight_actions.
  raw = frame_factor(percentiles(gap.T, valid.T)).T
  entries = valid.reshape(valid.shape[0], -1, 6)
  n = entries.sum(-1)
  total = jnp.where(valid, raw, 0.).reshape(entries.shape).sum(-1)
  return jax.lax.stop_gradient(jnp.where(n > 0, total / jnp.maximum(n, 1), 1.))


def weight_actions(loss, metrics, gap, skip, eligible=None, two_level=False,
                   sequence=None, *, alpha=None):
  """Use the existing AWR distribution as the base measure. Time-major."""
  valid = metrics['action_valid'].astype(bool)
  if gap.shape != loss.shape or valid.shape != loss.shape:
    raise ValueError('Keygap and valid controller targets must align')
  if eligible is not None:
    valid = valid & eligible
  gap = jax.lax.stop_gradient(gap)
  p, top = _rank(gap, valid)
  raw = jnp.where(two_level, jnp.where(top, 1.6, 0.8), frame_factor(p))
  if sequence is not None:
    code_gap, complete = sequence
    if code_gap.shape != valid.shape or complete.shape != valid.shape:
      raise ValueError('Sequence score and target shapes must match')
    raw = raw * sequence_factor(code_gap, valid & complete)
  if alpha is not None:
    raw = 1. + alpha * (raw - 1.)
  count = jnp.maximum(valid.sum(), 1)
  awr = metrics['awr']
  if 'next_moments' in awr:
    # Frame-level AWR has not been applied yet. Cap the product before its
    # only normalization, retaining the Keygap weight on censored frames.
    product = awr['weight'] * raw
    awr['capped'] = (valid & (product >= 5.)).astype(jnp.float32)
    clipped = jnp.where(valid, jnp.minimum(product, 5.), 0.)
    mass = valid.sum().astype(jnp.float32)
    weights = factor = clipped * mass / jnp.maximum(clipped.sum(), 1e-20)
  else:
    base = jnp.where(valid, jnp.repeat(awr['weight'], skip, axis=0), 0.)
    # Preserve total AWR mass on actual targets, even with partial chunks.
    mass = base.sum()
    weighted_mass = (raw * base).sum()
    factor = raw * mass / jnp.where(weighted_mass > 0, weighted_mass, 1.)
    weights = factor * base
  metrics['keygap'] = jax.tree.map(lambda x: x[None, None], dict(
      eligible_count=valid.sum(),
      top_quarter_fraction=top.sum() / count,
      top_quarter_mass=jnp.where(top, weights, 0.).sum() / jnp.maximum(mass, 1e-20),
      gap_mean=jnp.where(valid, gap, 0.).sum() / count,
      positive_fraction=(valid & (gap > 0)).sum() / count,
      weight_max=weights.max(),
      effective_sample_fraction=mass**2 / jnp.maximum(count * (weights**2).sum(), 1e-20),
      top_decile_mass=jnp.where(p >= .9, weights, 0.).sum() / jnp.maximum(mass, 1e-20)))
  if alpha is not None:
    metrics['keygap']['alpha'] = alpha[None, None]
  # In the teammate variant, leave every other AWR-weighted action alone.
  factor = jnp.where(valid, factor, 1.)
  return jnp.where(metrics['action_valid'].astype(bool), loss * jax.lax.stop_gradient(factor), 0.)


def reference_loss(model, frames):
  tm = jax.tree.map(jax_utils.swap_axes, frames)
  initial = model.initial_state(frames.is_resetting.shape[0])
  initial = jax_utils.cast_floats_to_dtype(initial, jnp.bfloat16)
  _, metrics, _ = model.imitation_loss(tm, initial, awr_active=False)
  return metrics['loss'].T


@nnx.jit
def score(reference, history, frames):
  # Exact window and phase, including teacher forcing within each chunk.
  # The Arrow loader resets every window and rejects mid-window resets.
  first = reference.delay + reference.frame_skip
  history_loss = history.nll(frames.state_action.action, first)
  gap = history_loss - reference_loss(reference, frames)
  return jnp.where(frames.action_valid[:, first:], gap, 0.)


def has_teammate(game, skip, unroll):
  # Decide eligibility using the observation available for the whole chunk.
  prefix = slice(skip - 1, unroll, skip)
  present = game.is_teams[:, prefix] & (game.p1.stocks_left[:, prefix] > 0)
  return jnp.repeat(present, skip, axis=1)


@nnx.jit
def teammate_score(reference, blind, frames):
  gap = reference_loss(blind, frames) - reference_loss(reference, frames)
  eligible = has_teammate(frames.state_action.state, reference.frame_skip, gap.shape[1])
  return gap, eligible


def load_history(path, schedule):
  with open(path, 'rb') as f:
    saved = pickle.load(f)
  if saved['schedule'] != schedule:
    raise ValueError('Keygap history and student schedules differ')
  history = History(nnx.Rngs(0))
  jax_utils.set_module_state(history, saved['params'])
  return history


@nnx.jit
def history_nll(history, action):
  return history.nll(action, 24)  # 18 committed frames + one six-frame block


@nnx.jit
def history_nll_four(history, action):
  # The history-only reference always uses 18 preceding inputs. The first
  # target moves to row 23, and its dedicated history fit follows that draw.
  return history.nll(action, 23)


def reset_student_adam(learner, completed):
  """Restart Adam while retaining the learner step used by AWR."""
  opt = learner.policy_optimizer
  if int(opt.step[...]) != completed or int(opt.opt_state[0].count[...]) != completed:
    raise ValueError('Expected the original Adam state at the Keygap boundary')
  fresh = nnx.Optimizer(learner.policy, opt.tx, wrt=nnx.Param)
  nnx.update(opt.opt_state, nnx.state(fresh.opt_state))


def validate_restore(config, saved, step):
  current = config.keygap
  if current == saved.keygap:
    return
  # Only a pre-reset student checkpoint can become its own fixed reference.
  boundary = current.start_with_adam_reset_after
  if (not current.reference or current.reference != config.restore_path
      or not boundary or boundary != step or not current.history
      or current != Config(history=current.history, reference=current.reference,
                           start_with_adam_reset_after=boundary)
      or saved.keygap != dataclasses.replace(current, reference='', student_reference=True)):
    raise ValueError('Keygap predictors must match the restored checkpoint')


def frozen_forward(config):
  # Use the learner's actual parameter casts inside its compiled forward.
  # Precasting the checkpoint to bf16 outside jit changes frame rankings.
  from slippi_ai.jax import policy_learner
  loss_fn = policy_learner.policy_loss_fn(config)

  @nnx.jit
  def forward(policy, batch, initial):
    _, metrics, _ = loss_fn(policy, batch, initial, True)
    return student_gap(batch.history_nll, metrics)

  return forward


def scorer(config, schedule, cache=None, *, completed=0):
  from slippi_ai.jax import tf_checkpoint
  kg = config.keygap
  four = ((config.policy.delay, config.policy.frame_skip) == (19, 4)
          and config.network['name'] == 'looped' and kg.student_reference)
  if (config.max_names or ((config.policy.delay, config.policy.frame_skip) != (18, 6) and not four)
      or config.policy.hide_teammate or not config.policy.offline_rl.awr
      or config.policy.offline_rl.return_conditioning or config.runtime.multi_device
      or config.value_function.enabled):
    raise ValueError('Keygap supports the single-device, unconditioned V49 imitation recipe')

  boundary = kg.start_with_adam_reset_after
  ramp = None
  if kg.ramp_start or kg.ramp_steps:
    if not kg.student_reference or boundary or kg.ramp_start < 0 or kg.ramp_steps <= 0:
      raise ValueError('A Keygap ramp requires live student scoring without an Adam reset')
    ramp = (kg.ramp_start, kg.ramp_steps)
  if boundary and (boundary < 0 or config.learner.policy_optimizer != 'adamw'
                   or config.learner.lr_decay.steps is not None):
    raise ValueError('A staged start requires constant-rate AdamW')
  if boundary and not kg.student_reference:
    if (not kg.history or not kg.reference or not config.learner.bf16 or completed < boundary
        or kg != Config(history=kg.history, reference=kg.reference, start_with_adam_reset_after=boundary)
        or (completed == boundary and config.restore_path != kg.reference)):
      raise ValueError('A fixed staged scorer must branch from the boundary checkpoint')
  if kg.student_reference:
    expected = Config(history=kg.history, student_reference=True, start_with_adam_reset_after=boundary,
                      ramp_start=kg.ramp_start, ramp_steps=kg.ramp_steps)
    if not kg.history or kg != expected or cache is not None:
      raise ValueError('Student Keygap uses only a frozen history predictor')
    history = load_history(kg.history, schedule)

    def score_student(frames, batch=None):
      score = history_nll_four if four else history_nll
      return HistoryBatch(frames, score(history, frames.state_action.action), ramp)

    return score_student

  if not kg.reference or bool(kg.history) == bool(kg.blind_reference):
    raise ValueError('Keygap requires a full reference and exactly one comparison predictor')
  if kg.sequence_scores or kg.weight_auxiliaries or kg.sequence_fingerprint:
    if not kg.load_scores or kg.two_level or kg.blind_reference or (
        kg.sequence_scores and kg.weight_auxiliaries):
      raise ValueError('Choose one addition to cached continuous frame Keygap')
    if bool(kg.sequence_scores) != bool(kg.sequence_fingerprint):
      raise ValueError('Sequence cache and scoring fingerprint must be supplied together')
  if kg.load_scores:
    if cache is None:
      raise ValueError('A score reader is required')
    def cached(frames, batch):
      gap = cache.read(batch)
      sequence = cache.sequence.read(batch) if kg.sequence_scores else None
      auxiliary = None
      if kg.weight_auxiliaries:
        first = config.policy.delay + config.policy.frame_skip
        auxiliary = auxiliary_factor(gap, frames.action_valid[:, first:])
      return ScoredBatch(frames, gap, two_level=kg.two_level, sequence=sequence, auxiliary=auxiliary)
    return cached

  def load(path, hidden):
    with open(path, 'rb') as f:
      state = pickle.load(f)
    if state['counters']['corpus_schedule_id'] != schedule:
      raise ValueError('Keygap reference and student schedules differ')
    settings = dataclasses.asdict(config)
    settings['policy']['hide_teammate'] = hidden
    for name in ('embed', 'policy', 'observation', 'controller_head', 'max_names'):
      stored = state['config'][name]
      if name == 'policy':
        # Reference checkpoints predate some optional policy fields.
        # Use their disabled defaults without overriding any recorded setting.
        stored = {**dataclasses.asdict(type(config.policy)()), **stored}
      if settings[name] != stored:
        raise ValueError(f'Keygap reference mismatch in {name}')
    if boundary:
      if state['step'] != boundary or state['counters']['step'] != boundary:
        raise ValueError('Fixed scorer must be the exact pre-reset step')
      from slippi_ai.jax import networks, saving
      policy = saving.load_policy_from_state(state)
      if config.learner.batched_lstm_gradients:
        networks.enable_batched_lstm_gradients(policy)
      return policy, boundary
    return tf_checkpoint.load_policy_from_tf_state(state, param_dtype='bfloat16'), state['step']

  reference, step = load(kg.reference, False)
  if kg.blind_reference:
    blind, other_step = load(kg.blind_reference, True)
    if step != other_step:
      raise ValueError('Keygap reference policies must use matching training steps')

    def score_teams(frames, batch=None):
      gap, eligible = teammate_score(reference, blind, frames)
      return ScoredBatch(frames, gap, eligible, kg.two_level)

    return score_teams

  history = load_history(kg.history, schedule)
  # On the branch's very first update, the training graph already evaluates
  # the exact frozen policy. Reuse its raw NLL to avoid a duplicate forward
  # and bf16 rounding differences before the first Adam bias correction.
  if boundary:
    forward = frozen_forward(config.learner)
    initial = jax_utils.cast_floats_to_dtype(
        reference.initial_state(config.data.batch_size), jnp.bfloat16)
  share_first = bool(boundary and completed == boundary)
  def score_history(frames, batch=None):
    nonlocal share_first
    if boundary:
      entry = HistoryBatch(frames, history_nll(history, frames.state_action.action))
      if share_first:
        share_first = False
        return entry
      return ScoredBatch(frames, forward(reference, entry, initial))
    gap = score(reference, history, frames)
    if cache is not None:
      # Start the host copy without stalling the learner.
      gap.copy_to_host_async()
    return ScoredBatch(frames, gap, two_level=kg.two_level)

  return score_history
