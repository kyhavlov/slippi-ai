"""Causality, masking, and loss isolation for both Keygap curves."""
import io
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai import data, offline_returns, types
from slippi_ai.action_space.custom_v1 import ControllerV1
from slippi_ai.jax import embed, policy_learner
from slippi_ai.jax.experimental import keygap, keygap_cache
from slippi_ai.jax.experimental.keygap_history import contexts, History
from tests.imitation_jax_test import make_policy
from tests.offline_imitation_test import config_for


class KeygapTest(unittest.TestCase):
  def test_score_cache_resume_and_alignment(self):
    fp = io.BytesIO()
    keys = SimpleNamespace(slp_md5=['a', 'b'])
    info = SimpleNamespace(meta=keys, main_player_index=[0, 1],
                           teammate_index=[2, 3], opponent_order=([1, 0], [3, 2]))
    meta = SimpleNamespace(info=info, start=[3, 5], end=[111, 113])
    batch = SimpleNamespace(meta=meta, frames=SimpleNamespace(action_valid=np.ones((2, 108), bool)))
    shape = (2, 84)
    gap = np.arange(168, dtype=np.float32).reshape(shape)
    def cache(step=0, writing=False, schedule='A'):
      fp.seek(0)
      return keygap_cache.GapFile(fp, dict(schedule=schedule), step, shape, writing)
    writer = cache(writing=True)
    writer.write(batch, gap)
    writer.write(batch, gap + 1)
    np.testing.assert_array_equal(cache().read(batch), gap)
    np.testing.assert_array_equal(cache(step=1).read(batch), gap + 1)
    with self.assertRaises(ValueError):
      cache(step=2).read(batch)
    with self.assertRaises(ValueError):
      cache(schedule='B')
    meta.start[0] += 6
    with self.assertRaises(ValueError):
      cache().read(batch)
    meta.start[0] -= 6
    fp.seek(-5, 2)
    fp.write(b'bad!')
    with self.assertRaises(ValueError):
      cache(step=1).read(batch)

  def test_history_and_causal_joint_prediction(self):
    x = jnp.arange(108, dtype=jnp.uint16)[None]
    indexed = contexts(x, 24)
    for t in range(24, 108):
      np.testing.assert_array_equal(indexed[0, t-24], np.arange(t-18, t))
    net = History(nnx.Rngs(2))
    action = ControllerV1(x, x % 10)
    b, s = net.logits(action, 24)
    # Swap stick labels from t onward, buttons from t+1 onward.
    other = ControllerV1(x.at[:, 55:].set(0), (x % 10).at[:, 54:].set(0))
    b2, s2 = net.logits(other, 24)
    np.testing.assert_array_equal(b[:, :31], b2[:, :31])
    np.testing.assert_array_equal(s[:, :31], s2[:, :31])
    self.assertFalse(np.array_equal(s[:, 31:], s2[:, 31:]))

  def test_ties_padding_and_partial_chunks(self):
    gap = jnp.array([[0., 5.], [1., 0.], [-3., 900.], [4., 2.]])
    valid = jnp.array([[1, 1], [1, 1], [1, 0], [0, 1]], bool)
    p = keygap.percentiles(gap, valid)
    np.testing.assert_allclose(p, [[.3, 1.], [.6, .3], [0., 0.], [0., .8]])
    awr = jnp.array([[.5, 1.], [1.5, 1.]])
    def loss(x, g):
      m = {'action_valid': valid, 'awr': {'weight': awr}}
      return keygap.weight_actions(x * jnp.repeat(awr, 2, axis=0), m, g, 2).sum()
    grad, prop = jax.grad(loss, argnums=(0, 1))(jnp.ones_like(gap), gap)
    base = np.repeat(np.asarray(awr), 2, axis=0) * np.asarray(valid)
    expected = base * (.6 + 2.4 * np.asarray(p) ** 5)
    np.testing.assert_allclose(grad, expected * (base.sum() / expected.sum()), rtol=1e-6)
    np.testing.assert_array_equal(prop, 0.)
    for mask in (valid, jnp.zeros_like(valid), valid.at[:].set(False).at[1, 0].set(True)):
      m = {'action_valid': mask, 'awr': {'weight': awr}}
      same = keygap.weight_actions(jnp.ones_like(gap), m, jnp.zeros_like(gap), 2)
      np.testing.assert_allclose(same, mask, atol=1e-6)

  def test_two_level_topk_uses_all_valid_inputs_before_filtering_positive_gaps(self):
    valid = np.ones((5, 3), bool)
    valid[-1] = False
    awr = np.linspace(.5, 2., 15, dtype=np.float32).reshape(5, 3)
    @jax.jit
    def run(gap, mask, enabled):
      metrics = dict(action_valid=mask, awr=dict(weight=awr))
      return keygap.weight_actions(awr, metrics, gap, 1, two_level=enabled)

    for values in (np.arange(-7., 5.), [-3.] * 8 + [1., 1., 2., 3.],
                   [-1.] * 9 + [0., 0., 1.], [0.] * 12):
      gap = np.array([*values, 999., 999., 999.], np.float32).reshape(5, 3)
      threshold = np.sort(gap[valid])[-(valid.sum() // 4)]
      raw = np.where((gap >= threshold) & (gap > 0), 1.6, .8)
      expected = raw * awr * valid
      expected *= awr[valid].sum() / expected.sum()
      np.testing.assert_allclose(run(gap, valid, True), expected, rtol=1e-6)
    np.testing.assert_array_equal(run(gap, np.zeros_like(valid), True), 0.)

  def test_freeze_only_at_matching_student_boundary(self):
    old = SimpleNamespace(keygap=keygap.Config(
        history='h', student_reference=True, start_with_adam_reset_after=25000))
    kg = keygap.Config(history='h', reference='parent', start_with_adam_reset_after=25000)
    new = SimpleNamespace(keygap=kg, restore_path='parent')
    keygap.validate_restore(new, old, 25000)
    keygap.validate_restore(new, new, 26000)
    for step in (24999, 25001):
      with self.assertRaises(ValueError):
        keygap.validate_restore(new, old, step)
    with self.assertRaises(ValueError):
      keygap.validate_restore(old, new, 25000)
    for field in ('history', 'reference', 'load_scores'):
      bad = SimpleNamespace(keygap=keygap.Config(**{**vars(kg), field: 'different'}),
                            restore_path='parent')
      with self.assertRaises(ValueError):
        keygap.validate_restore(bad, old, 25000)

  def test_student_reset_keeps_awr_clock_and_restarts_adam(self):
    cfg = config_for(awr=True)
    policy = make_policy(cfg)
    learner = policy_learner.PolicyLearner(policy, policy_learner.LearnerConfig(use_shard_map=False))
    opt = learner.policy_optimizer
    opt.step[...] = jnp.uint32(25000)
    adam = opt.opt_state[0]
    adam.count[...] = jnp.int32(25000)
    for tree in (adam.mu, adam.nu):
      nnx.update(tree, jax.tree.map(jnp.ones_like, nnx.state(tree)))
    before = nnx.state(policy).to_pure_dict()
    keygap.reset_student_adam(learner, 25000)
    self.assertEqual(int(opt.step[...]), 25000)
    self.assertTrue(learner._awr_args(True)[0])
    self.assertFalse(learner._awr_args(False)[0])
    for a in jax.tree.leaves(nnx.state(opt.opt_state)):
      np.testing.assert_array_equal(a, 0)
    jax.tree.map(np.testing.assert_array_equal, before, nnx.state(policy).to_pure_dict())
    with self.assertRaises(ValueError):
      keygap.reset_student_adam(learner, 25000)

  def test_live_ramp_uses_completed_updates(self):
    steps = jnp.uint32([0, 1499, 1500, 1501, 3000, 4095, 4096, 4500, 50000])
    alpha = jax.jit(keygap.ramp_alpha)(steps, 1500, 3000)
    np.testing.assert_allclose(alpha, [0, 0, 0, 1/3000, .5, 2595/3000, 2596/3000, 1, 1])

  def test_ramp_gradients_and_awr_mass(self):
    valid = jnp.array([[1, 1], [1, 1], [1, 0], [0, 1]], bool)
    awr = jnp.array([[.5, 1.], [2., .2]])
    base = jnp.repeat(awr, 2, axis=0) * valid
    x = jnp.array([[2., 1.2], [3., 4.], [5., 6.], [7., 8.]])
    h = jnp.array([[5., 2.], [2., 6.], [8., 0.], [2., 5.]])
    def weighted(raw, alpha):
      m = dict(awr=dict(weight=awr), action_valid=valid, loss=raw)
      gap = keygap.student_gap(h, m)
      return keygap.weight_actions(raw*base, m, gap, 2, alpha=alpha).sum()
    ordinary = jax.grad(weighted)(x, None)
    for step in (0, 1500, 3000, 4096, 4500, 50000):
      alpha = keygap.ramp_alpha(step, 1500, 3000)
      result, grad = jax.value_and_grad(weighted)(x, alpha)
      factor = keygap.frame_factor(keygap.percentiles(h-x, valid))
      expected = base * ((1-alpha) + alpha*factor)
      expected *= base.sum()/expected.sum()
      np.testing.assert_allclose(grad, expected, rtol=1e-6)
      np.testing.assert_allclose(grad.sum(), base.sum(), rtol=1e-6)
      np.testing.assert_allclose(result, (x*expected).sum(), rtol=1e-6)
      if step<=1500:
        np.testing.assert_array_equal(grad, base)
      if step>=4500:
        np.testing.assert_array_equal(grad, ordinary)

  def test_student_gap_is_detached_and_padding_is_neutral(self):
    x = jnp.array([[7., 2.], [3., 9.]])
    valid = jnp.array([[1., 0.], [1., 1.]])
    gap = lambda h, n: keygap.student_gap(h, dict(loss=n, action_valid=valid))
    self.assertTrue(np.array_equal(gap(x, x.T), [[0., 0.], [1., 0.]]))
    grads = jax.grad(lambda a, b: gap(a, b).sum(), argnums=(0, 1))(x, x.T)
    np.testing.assert_array_equal(np.stack(grads), 0.)
    with self.assertRaises(ValueError):
      gap(x[0], x)

  def test_frame_order_weighting_and_unchanged_value_head(self):
    config = config_for(awr=True)
    config.embed.controller.type = embed.ControllerType.CUSTOM_V1.value
    policy = make_policy(config)
    shape = (2, 108)
    raw = types._zeros_for_type(types.Game, shape)
    sa = policy.encode_state_action(data.StateAction(raw, raw.p0.controller, np.zeros(shape, np.int32)))
    rows = np.arange(216).reshape(shape).astype(np.uint16)
    action = ControllerV1(rows % 32, rows % 8)
    valid = (rows % 108 >= 24) & (rows % 11 != 7)
    frames = data.Frames(
        sa._replace(action=action), np.broadcast_to(np.arange(108)==0, shape),
        np.zeros((2, 107), np.float32), action_valid=valid,
        offline_returns=offline_returns.Labels(
            np.broadcast_to(np.array([[-1.], [1.]], np.float32), (2, 14)), (), ()))
    zero = policy.initial_state(2)
    hist = History(nnx.Rngs(0))
    gap = keygap.score(policy, hist, frames)
    baseline, metrics, _ = policy_learner._policy_loss_fn(policy, frames, zero, True)
    expected_gap = np.where(valid[:, 24:], hist.nll(action, 24) - metrics['loss'], 0.)
    np.testing.assert_allclose(gap, expected_gap, atol=1e-4)
    scored = keygap.ScoredBatch(frames, gap)
    result, other, _ = policy_learner._policy_loss_fn(policy, scored, zero, True)
    for k in metrics['awr']:
      np.testing.assert_array_equal(metrics['awr'][k], other['awr'][k])
    np.testing.assert_array_equal(metrics['loss'], other['loss'])
    np.testing.assert_array_equal(metrics['action_valid'], valid[:, 24:])
    weight = np.repeat(np.asarray(metrics['awr']['weight']), 6, axis=1) * valid[:, 24:]
    change = weight * (0.6 + 2.4 * np.asarray(keygap.percentiles(gap, valid[:, 24:]))**5)
    delta = ((change * (weight.sum() / change.sum()) - weight) * metrics['loss']).sum()
    self.assertAlmostEqual(float((result - baseline).mean()), float(delta / valid.sum()), places=4)
    self.assertTrue(np.isfinite(np.asarray(result)).all())

    history_nll = keygap.history_nll(hist, action)
    for active in (True, False):
      dynamic = keygap.HistoryBatch(frames, history_nll)
      ordinary = keygap.ScoredBatch(frames, jnp.where(valid[:, 24:], history_nll - metrics['loss'], 0.))
      expected, e, _ = policy_learner._policy_loss_fn(policy, ordinary, zero, active)
      actual, a, _ = policy_learner._policy_loss_fn(policy, dynamic, zero, active)
      np.testing.assert_allclose(actual, expected, rtol=1e-6)
      for key in ('keygap', 'awr'):
        jax.tree.map(np.testing.assert_array_equal, e[key], a[key])
      np.testing.assert_array_equal(a['loss'], metrics['loss'])
      ramped = dynamic._replace(ramp=(1500, 3000))
      start, _, _ = policy_learner._policy_loss_fn(policy, ramped, zero, active, 0)
      plain, _, _ = policy_learner._policy_loss_fn(policy, frames, zero, active)
      np.testing.assert_array_equal(start, plain)
      end, end_metrics, _ = policy_learner._policy_loss_fn(policy, ramped, zero, active, 4500)
      np.testing.assert_array_equal(end, actual)
      np.testing.assert_array_equal(end_metrics['keygap']['alpha'], 1.)
    self.assertNotIn('keygap', metrics)

    tiered = scored._replace(two_level=True)
    result2, other2, _ = policy_learner._policy_loss_fn(policy, tiered, zero, True)
    for k in metrics['awr']:
      np.testing.assert_array_equal(metrics['awr'][k], other2['awr'][k])
    g = np.asarray(gap)
    cutoff = np.sort(g[valid[:, 24:]])[-(int(valid.sum()) // 4)]
    w2 = weight * np.where((g > 0) & (g >= cutoff), 1.6, 0.8)
    d2 = ((w2 * (weight.sum() / w2.sum()) - weight) * metrics['loss']).sum()
    self.assertAlmostEqual(float((result2 - baseline).mean()), float(d2 / valid.sum()), places=4)
    self.assertNotEqual(float(result.mean()), float(result2.mean()))


if __name__ == '__main__':
  unittest.main()
