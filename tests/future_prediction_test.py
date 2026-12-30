import dataclasses
import math
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai import data, offline_returns
from slippi_ai.jax import jax_utils, policy_learner, saving, tf_checkpoint
from slippi_ai.jax.experimental import future, latent, movement, trajectory
from tests.movement_test import fixture
from tests.offline_imitation_test import config_for


def config(kind):
  cfg = config_for(awr=True)
  cfg.embed.player.with_speeds = True
  cfg.policy.opponent_pooling.enabled = True
  cfg.policy.opponent_pooling.mode = 'process_set'
  cfg.policy.opponent_pooling.k = 16
  cfg.policy.interaction_width = 16
  cfg.policy.future_objective = kind
  cfg.policy.future_loss_weight = .13 if kind else 0.
  cfg.learner.use_shard_map = False
  return cfg


def batch(policy):
  g = fixture()
  g.p3.stocks_left[:, 0] = 3
  g.p3.x[:, 0] = np.arange(108)
  g.p3.character[:, 0] = 18
  g.p0.character[:] = 1
  s = policy.encode_state_action(data.StateAction(g, g.p0.controller, np.zeros((108, 2), np.int32)))
  return data.Frames(s, np.broadcast_to(np.arange(108)[:, None] == 0, (108, 2)),
                     np.zeros((107, 2), np.float32), action_valid=np.ones((108, 2), bool),
                     offline_returns=offline_returns.Labels(
                         np.ones((14, 2), np.float32), (), ()),
                     movement_weight=np.array([[5., 1.]], np.float32))


class FuturePredictionTest(unittest.TestCase):
  def test_labels_timing_and_mask(self):
    g = fixture()
    g.p0.x[24:, 0] = 20.
    g.p0.x[42:, 0] = 30.
    g.p0.x[60:, 0] = 50.
    g.p2.y[41, 0] = 12.
    valid = jnp.ones((84, 2), bool)
    rows = future.indices(g, valid, 18, 6)
    self.assertEqual((int(rows.obs[0]), int(rows.anchor[0])), (5, 23))
    np.testing.assert_array_equal(rows.end[0], [41, 59, 77])
    np.testing.assert_array_equal(rows.valid[:, 0, :, 0].sum(0), [12, 9, 6])
    y, m = trajectory.labels(g, rows)
    np.testing.assert_allclose(y[0, 0, :, 0] * trajectory.UNIT, [20, 30, 50])
    np.testing.assert_allclose(y[0, 0, :, 8] * trajectory.UNIT, [-20, -30, -50])
    self.assertAlmostEqual(float(y[0, 0, 0, 9]), (math.hypot(100, 12) - 80) / 30, places=5)
    np.testing.assert_array_equal(m[0, :, 0].sum(-1), [9, 5])
    query = future.player_queries(g, rows.obs)
    g.p0.x[23, 0] = 19.
    np.testing.assert_array_equal(future.player_queries(g, rows.obs)[0], query[0])
    self.assertAlmostEqual(float(trajectory.labels(g, rows)[0][0, 0, 0, 0]), 1 / 30)
    g.p1.is_dead[48, 0] = True
    g.p2.stocks_left[60:, 0] = 1
    g.p0.stocks_left[66:, 0] = 1
    rows = future.indices(g, valid.at[18, 1].set(False), 18, 6)
    np.testing.assert_array_equal(rows.valid[0, 0, 1], [True, False, True, False])
    np.testing.assert_array_equal(rows.valid[0, 0, 2], False)
    np.testing.assert_array_equal(rows.valid[0, 1, :, 0], [True, False, False])
    np.testing.assert_array_equal(rows.valid[1, 1], False)
    np.testing.assert_array_equal(rows.valid[4, 1, :, 0], True)
    np.testing.assert_array_equal(rows.valid[-2:], False)

  def test_focal_motion_uses_fixed_references(self):
    g = fixture()
    g.p0.x[24:, 0] = 10.
    g.p0.x[42:, 0] = 25.
    g.p0.y[60:, 0] = -5.
    valid = jnp.ones((84, 2), bool)
    obs, y, mask = trajectory.focal_labels(g, valid, 18, 6)
    self.assertEqual(int(obs[0]), 5)
    np.testing.assert_array_equal(mask[0, :, 0].sum(-1), [4, 3])
    np.testing.assert_allclose(y[0, 0, :, :2] * trajectory.UNIT, [[10, 0], [25, 0], [25, -5]])
    np.testing.assert_allclose(y[0, 0, 0] * trajectory.UNIT, [10, 0, 10, -10, 0])
    self.assertAlmostEqual(float(y[0, 0, 2, 2]), (80 - math.hypot(55, 5)) / 30, places=5)
    # Move, then KO the reference after +0. The first decision stays identical.
    g.p1.x[24:, 0] = -300.
    g.p1.y[24:, 0] = 50.
    g.p1.is_dead[32:, 0] = True
    g.p1.stocks_left[32:, 0] -= 1
    _, changed, new_mask = trajectory.focal_labels(g, valid, 18, 6)
    np.testing.assert_array_equal(changed[0], y[0])
    np.testing.assert_array_equal(new_mask[0], mask[0])
    self.assertFalse(bool(new_mask[2, 0, :, 2].any()))
    # A focal death or gap still removes affected horizons, including XY.
    g.p0.stocks_left[60:, 0] -= 1
    valid = valid.at[18, 1].set(False)
    _, _, m = trajectory.focal_labels(g, valid, 18, 6)
    np.testing.assert_array_equal(m[0].sum(-1), [[4, 4, 0], [3, 0, 0]])
    np.testing.assert_array_equal(m[-2:], False)
    _, _, reference = movement.examples(g, valid, 18, 6)
    np.testing.assert_array_equal(m[..., 2:], jnp.swapaxes(reference, -1, -2))
    g.p2.stocks_left[:, 1] = 0
    np.testing.assert_array_equal(trajectory.focal_labels(g, valid, 18, 6)[2][:, 1], False)

  def test_focal_joint_weights_match_movement(self):
    p = saving.policy_from_config_dict(dataclasses.asdict(config('focal_trajectory')))
    f = batch(p)
    g = f.state_action.state
    g.p1.stocks_left[39:, 0] = 0
    valid = jnp.asarray(f.action_valid[24:]).at[63, 1].set(False)
    h = jax.random.normal(jax.random.key(3), (14, 2, p.network.output_size))
    _, _, reference = movement.examples(g, valid, 18, 6)
    obs, y, mask = trajectory.focal_labels(g, valid, 18, 6)
    np.testing.assert_array_equal(mask[..., 2:], jnp.swapaxes(reference, -1, -2))
    np.testing.assert_array_equal(mask[0, 0].sum(-1), [5, 5, 5])
    pred = p.future_head(h, future.player_queries(g, obs))
    swapped = p.future_head(h, future.player_queries(g._replace(p2=g.p3, p3=g.p2), obs))
    np.testing.assert_array_equal(pred[0], swapped[0])
    for orig, perm in zip(pred[1:], swapped[1:]):
      np.testing.assert_allclose(orig[..., [0, 1, 2, 4, 3], :], perm, atol=2.e-6)
    loss = trajectory.joint_nll(*pred, y, mask)[0]
    weight = reference.sum((-1, -2)) * f.movement_weight
    expected = (weight * loss).sum(0) * 2 / weight.sum()
    result, stats = future.objective(p.future_head, p.network, h, f, valid, 18, 6, None)
    np.testing.assert_allclose(result, expected, rtol=2.e-6)
    self.assertEqual(int(stats['targets'][0, 0]), int(reference.sum()))

  def test_one_joint_choice_and_finite_extremes(self):
    # Component 0 gets the first horizon right, component 1 the second.
    # Selecting the best alternative at each horizon would lose the error.
    logits = jnp.zeros(2)
    mu = jnp.array([[[0., 4.]], [[4., 0.]]])
    scale = jnp.ones_like(mu)
    y = jnp.zeros((2, 1))
    mask = jnp.ones_like(y, bool)
    loss, resp = trajectory.joint_nll(logits, mu, scale, y, mask)
    self.assertAlmostEqual(float(loss), .5 * math.log(2 * math.pi) + 4, places=5)
    np.testing.assert_allclose(resp, [.5, .5])
    blank = trajectory.joint_nll(logits, mu, scale, y, ~mask)[0]
    self.assertEqual(float(blank), 0.)
    masked = mask.at[1].set(False)
    self.assertAlmostEqual(float(trajectory.joint_nll(logits, mu, scale, y, masked)[0]),
                           .5 * math.log(2 * math.pi) - math.log(.5 + .5 * math.exp(-8)), places=5)
    def objective(raw):
      a, b = trajectory.distribution(raw)
      return trajectory.joint_nll(jnp.array([-1000., 1000.]), a, b, y + 1e8, mask)[0]
    raw = jnp.array([[[1., 0., -1.e4, 1.e4]], [[0., 2., 0., -1.]]])
    self.assertTrue(np.isfinite(objective(raw)))
    self.assertTrue(np.isfinite(jax.grad(objective)(raw)).all())
    sigma = trajectory.distribution(raw)[1]
    self.assertTrue((sigma >= trajectory.MIN_SCALE).all() and (sigma <= trajectory.MAX_SCALE).all())

  def test_equivariance_masks_and_gradients(self):
    for kind in ('trajectory', 'focal_trajectory', 'latent'):
      policy = saving.policy_from_config_dict(dataclasses.asdict(config(kind)))
      f = batch(policy)
      g = f.state_action.state
      h = jax.random.normal(jax.random.key(1), (14, 2, policy.network.output_size))
      def loss(head, x, game, valid=f.action_valid[24:]):
        ff = f._replace(state_action=f.state_action._replace(state=game))
        return future.objective(head, policy.network, x, ff, valid, 18, 6, None)
      head = policy.future_head
      a, stats = loss(head, h, g)
      # Three anchors for doubles and one for singles. XY adds no extra mass.
      share = 15/16 if kind == 'focal_trajectory' else 5/6
      self.assertAlmostEqual(float(stats['upweighted_mass'][0, 0]), share, places=5)
      b, _ = loss(head, h, g._replace(p2=g.p3, p3=g.p2))
      np.testing.assert_allclose(a, b, atol=3.e-6)
      blank, st = loss(head, h, g, jnp.zeros((84, 2), bool))
      np.testing.assert_array_equal(blank, 0.)
      self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(st)))
      grads, dx = nnx.grad(lambda net, x: loss(net, x, g)[0].mean(), argnums=(0, 1))(head, h)
      self.assertGreater(float(jnp.linalg.norm(dx)), 0.)
      np.testing.assert_array_equal(dx[-2:], 0.)
      self.assertTrue(np.isfinite(dx).all())
      self.assertGreater(float(jnp.linalg.norm(grads['features']['trunk']['kernel'][...])), 0.)
      if kind == 'latent':
        self.assertNotIn('teacher', grads)
        self.assertFalse(nnx.state(head.teacher, nnx.Param))
        target = head.targets(policy.network, g, h.dtype)
        swapped = head.targets(policy.network, g._replace(p2=g.p3, p3=g.p2), h.dtype)
        np.testing.assert_allclose(swapped, target[:, :, [0, 1, 3, 2]], atol=2.e-6)
        gradient = jax.grad(lambda x: head.targets(policy.network,
            g._replace(p0=g.p0._replace(x=x)), h.dtype).sum())(jnp.asarray(g.p0.x))
        np.testing.assert_array_equal(gradient, 0.)

  def test_old_policy_and_actor_remain_identical(self):
    cfg = dataclasses.asdict(config(''))
    base = saving.policy_from_config_dict(cfg)
    f = batch(base)
    def score(p, frames):
      return p.imitation_loss(frames, p.initial_state(2), awr_active=True)
    old = score(base, f)
    for kind in ('trajectory', 'focal_trajectory', 'latent'):
      model = saving.policy_from_config_dict(dataclasses.asdict(config(kind)))
      a = score(model, f)
      for x, y in zip(jax.tree.leaves(old), jax.tree.leaves((
          a[0], {k:v for k,v in a[1].items() if k != 'future'}, a[2])), strict=True):
        np.testing.assert_array_equal(x, y)
      self.assertTrue('future' in a[1] and 'movement' not in a[1])
      state = model.get_state()
      state.pop('future_head')
      jax_utils.set_module_state(base, state)
      np.testing.assert_array_equal(score(base, f)[0], a[0])
    cfg['policy'].pop('future_objective')
    cfg['policy'].pop('future_loss_weight')
    self.assertIsNone(saving.policy_from_config_dict(cfg).future_head)

  def test_ema_update_checkpoint_and_evaluation(self):
    cfg = config('latent')
    cfg.learner.bf16 = True
    p = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    f = jax.tree.map(jax_utils.swap_axes, batch(p))
    learner = policy_learner.PolicyLearner(p, cfg.learner)
    def target(model):
      return jax_utils.get_module_state(model.future_head.teacher)
    def online(model):
      return jax_utils.get_module_state(latent.context_modules(model.network.interactions))
    before = target(p)
    jax.tree.map(np.testing.assert_array_equal, before, online(p))
    # The zero-initialized residual projection delays message gradients.
    p.network.interactions.project.kernel[...] += .125
    for train in (False, True, False):
      m, _ = learner.step(f, learner.initial_state(2, nnx.Rngs(2)), train=train)
      self.assertTrue(np.isfinite(m['policy']['future']['objective']).all())
      if train:
        want = jax.tree.map(lambda old, new: old + .01 * (new - old), before, online(p))
        jax.tree.map(lambda x,y: np.testing.assert_allclose(x,y,atol=1e-6), want, target(p))
        self.assertTrue(any(np.any(x != y) for x,y in zip(
            jax.tree.leaves(before), jax.tree.leaves(target(p)), strict=True)))
      else:
        jax.tree.map(np.testing.assert_array_equal, before, target(p))
      before = target(p)
    copy = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    restored = policy_learner.PolicyLearner(copy, cfg.learner)
    jax_utils.set_module_state(restored, jax_utils.get_module_state(learner))
    jax.tree.map(np.testing.assert_array_equal, target(copy), before)
    jax.tree.map(np.testing.assert_array_equal, online(copy), online(p))
    self.assertEqual(int(restored.policy_optimizer.step[...]), 1)
    loaded = tf_checkpoint.load_policy_from_tf_state(
        dict(config=dataclasses.asdict(cfg), state=dict(policy=p.get_state())))
    jax.tree.map(np.testing.assert_array_equal, target(loaded), before)


if __name__ == '__main__':
  unittest.main()
