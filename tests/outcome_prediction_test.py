"""Outcome supervision at the action boundary, with no inference dependency."""
import dataclasses
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai import data
from slippi_ai.jax import saving, tf_checkpoint
from slippi_ai.jax.experimental import future, outcomes
from tests.future_prediction_test import config, batch
from tests.movement_test import fixture


def frames():
  g = fixture()
  for i, p in enumerate(g[:4]):
    p.status.port[:] = np.where(p.stocks_left > 0, i+1, 0)
    p.timing.available[:] = p.stocks_left > 0
    p.action[:] = 14
  return data.Frames(data.StateAction(g, g.p0.controller, ()),
                     np.zeros((108, 2), bool), (), outcome_window=np.array([[107, 107], [0, 0]]))


class OutcomeTest(unittest.TestCase):
  def test_underpredicted_damage_still_trains(self):
    raw = jnp.array([-10., 0., 0., 0., 0.])
    y = jnp.array([13., 0., 0., 0., 0.])
    self.assertEqual(float(outcomes.predictions(raw)[0]), 0.)
    self.assertEqual(float(jax.grad(lambda z: outcomes.errors(z, y).sum())(raw)[0]), -1.)

  def test_alignment_and_states(self):
    f = frames()
    p = f.state_action.state.p0
    p.percent[23:, 0] = 40
    p.percent[24:, 0] = 50
    p.percent[30:, 0] = 49
    p.percent[41:, 0] = 55
    p.percent[42:, 0] = 67
    p.timing.hitlag[24:30, 0] = 5
    p.timing.hitstun[40:42, 0] = [2, 1]
    p.action[40, 0] = 224
    p.action[45, 0] = 217
    p.action[48, 0] = 229
    p.action[54, 0] = 239
    p.action[59, 0] = 228
    r = outcomes.labels(f, 18, 6)
    self.assertEqual(int(r.obs[0]), 5)
    np.testing.assert_allclose(r.value[0, 0, :, 0], [
        [16, 1, 0, 0, 2/18], [28, 0, 1, 0, 3/36], [28, 0, 0, 0, 3/54]])
    np.testing.assert_array_equal(r.mask[:, 1, :, 0, 0].sum(0), [12, 9, 6])
    np.testing.assert_array_equal(r.mask[0, 1, 0, :, 0], [True, False, True, False])
    np.testing.assert_array_equal(r.mask[0, 0, 0, :, 0], [True, True, True, False])
    np.testing.assert_array_equal(outcomes.captured(jnp.arange(212, 244)),
        np.isin(np.arange(212, 244), [223, 224, 225, 226, 227, 228, 231, 232]))

  def test_death_padding_terminal_and_delay(self):
    f = frames()
    g = f.state_action.state
    g.p0.percent[24:34, 0] = 11
    g.p0.action[33:38, 0] = 4
    g.p0.stocks_left[34:, 0] -= 1
    g.p0.percent[40:, 0] = 61  # respawn
    g.p1.stocks_left[20:, 0] -= 1  # before control
    g.p2.stocks_left[42:, 0] -= 1
    g.p2.timing.hitstun[40:42, 0] = 1
    r = outcomes.labels(f,18,6)
    np.testing.assert_array_equal(r.mask[0, 0, :, 0], [[1,0,0,1,1]] * 3)
    np.testing.assert_array_equal(r.value[0, 0, :, 0], [[11,0,0,1,0]] * 3)
    np.testing.assert_array_equal(r.mask[0, 0, :, 1], False)
    np.testing.assert_array_equal(r.value[0, 0, :, 2, 3], [0,1,1])
    np.testing.assert_array_equal(r.value[0, 0, :, 2, 1], [1,0,0])
    np.testing.assert_array_equal(r.value[6, 0, :, 0, 3], 0)
    g.p0.status.port[34:, 1] = 0
    g.p0.stocks_left[34:, 1] = 0
    f.outcome_window[0] = 34
    r = outcomes.labels(f,18,6)
    np.testing.assert_array_equal(r.mask[0, 0, :, 0, 3], True)
    np.testing.assert_array_equal(r.mask[0, 1], False)
    f.outcome_window[1, 1] = 1
    r = outcomes.labels(f,18,6)
    np.testing.assert_array_equal(r.value[0, 1, :, 0, 3], 1)
    np.testing.assert_array_equal(r.mask[0, 1, :, 2, 3], True)
    np.testing.assert_array_equal(r.value[0, 1, :, 2, 3], 0)
    np.testing.assert_array_equal(r.mask[0, 1, :, 2, 1:3], False)

  def test_gaps_reset_and_stock_donation(self):
    f = frames()
    g = f.state_action.state
    g.p0.stocks_left[30:, 0] -= 1
    g.p1.stocks_left[30:, 0] += 1
    g.p2.timing.available[36, 1] = False
    f.is_resetting[39, 1] = True
    g.p0.action[39, 1] = 0
    r = outcomes.labels(f,18,6)
    np.testing.assert_array_equal(r.mask[0, 0, :, 0], True)
    np.testing.assert_array_equal(r.value[0, 0, :, 0, 3], 0)
    np.testing.assert_array_equal(r.mask[0, 1], False)
    f.is_resetting[39, 1] = False
    r = outcomes.labels(f,18,6)
    np.testing.assert_array_equal(r.value[0, 1, :, 0, 3], 1)
    np.testing.assert_array_equal(r.mask[0, 1, :, 2], False)
    g.p2.action[36, 1] = 255
    np.testing.assert_array_equal(outcomes.labels(f,18,6).mask[0, 1, :, 2], True)

  def test_symmetry_gradient_and_actor(self):
    cfg = config('outcomes')
    cfg.embed.player.with_timing = cfg.embed.player.with_status = True
    p = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    f = batch(p)._replace(outcome_window=np.array([[107, 107], [0, 0]]))
    g = f.state_action.state
    for i, q in enumerate(g[:4]):
      q.action[:] = 14
      q.status.port[:] = np.where(q.stocks_left > 0, i+1, 0)
      q.timing.available[:] = q.stocks_left > 0
    g.p2.action[41, 0] = 224
    h = jax.random.normal(jax.random.key(3), (14, 2, p.network.output_size))
    def loss(head, x, game):
      ff = f._replace(state_action=f.state_action._replace(state=game))
      return future.objective(head, p.network, x, ff, f.action_valid[24:], 18, 6, None)
    a, m = loss(p.future_head, h, g)
    self.assertAlmostEqual(float(m['upweighted_mass'][0, 0]), 5/6, places=5)
    b, _ = loss(p.future_head, h, g._replace(p2=g.p3, p3=g.p2))
    np.testing.assert_allclose(a, b, atol=2.e-6)
    grad, dx = nnx.grad(lambda head, x: loss(head,x,g)[0].mean(), argnums=(0,1))(p.future_head,h)
    self.assertTrue(np.isfinite(dx).all())
    self.assertGreater(float(jnp.linalg.norm(dx)), 0.)
    self.assertTrue(np.isfinite(grad['out']['kernel'][...]).all())
    np.testing.assert_array_equal(dx[-2:], 0.)
    def action(model):
      return model.imitation_loss(f, model.initial_state(2), awr_active=True)[0]
    restored = tf_checkpoint.load_policy_from_tf_state(
        dict(config=dataclasses.asdict(cfg), state=dict(policy=p.get_state())))
    np.testing.assert_array_equal(action(restored), action(p))
    cfg.policy.future_objective = ''
    cfg.policy.future_loss_weight = 0.
    baseline = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    np.testing.assert_array_equal(action(baseline), action(p))


if __name__ == '__main__':
  unittest.main()
