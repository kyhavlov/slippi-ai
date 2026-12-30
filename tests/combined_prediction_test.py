"""Ablation invariants when composing train-only auxiliary objectives."""
import dataclasses
import unittest

from flax import nnx
import jax
import numpy as np

from slippi_ai.jax import jax_utils, policy_learner, saving, tf_checkpoint
from slippi_ai.jax.experimental import latent
from tests.future_prediction_test import batch, config


def recipe(lw, ow):
  cfg = config('')
  cfg.embed.player.with_timing = cfg.embed.player.with_status = True
  cfg.policy.movement_loss_weight = cfg.policy.awr_trunk_gradient_scale = .1
  cfg.policy.latent_loss_weight = lw
  cfg.policy.outcome_loss_weight = ow
  return cfg


def sample(p):
  f = batch(p)._replace(outcome_window=np.array([[107, 107], [0, 0]]))
  for i, player in enumerate(f.state_action.state[:4]):
    player.action[:] = 14
    player.status.port[:] = np.where(player.stocks_left > 0, i + 1, 0)
    player.timing.available[:] = player.stocks_left > 0
  return f


class CombinedPredictionTest(unittest.TestCase):

  def test_shared_initialization_and_no_forecast_inputs(self):
    p = saving.policy_from_config_dict(dataclasses.asdict(recipe(.31, .2)))
    state = p.get_state()
    f = sample(p)
    def raw_loss(model):
      return model.imitation_loss(f, model.initial_state(2), awr_active=False)[1]['loss']
    original = raw_loss(p)
    for lw, ow in [(0., 0.), (.31, 0.), (0., .2)]:
      other = saving.policy_from_config_dict(dataclasses.asdict(recipe(lw, ow)))
      expected = state.copy()
      if not lw:
        del expected['latent_head']
      if not ow:
        del expected['outcome_head']
      jax.tree.map(np.testing.assert_array_equal, expected, other.get_state())
      np.testing.assert_array_equal(original, raw_loss(other))
    # Later states and outcome validity can alter supervision but must not
    # enter any of the first six controls predicted from observation row 5.
    g = f.state_action.state
    g.p1.x[23:] = 80.
    g.p0.percent[24:] = 150
    f.outcome_window[0, :] = 27
    np.testing.assert_array_equal(original[:6], raw_loss(p)[:6])

  def test_reduction_and_checkpoint(self):
    cfg = recipe(.31, .2)
    p = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    learner = policy_learner.PolicyLearner(p, cfg.learner)
    f = jax.tree.map(jax_utils.swap_axes, sample(p))
    h = learner.initial_state(2, nnx.Rngs(2))
    loss, m, _ = learner.loss_fn(p, f, h, False)
    aw = m['awr']
    expected = m['loss'].sum() / m['action_valid'].sum()
    expected += aw['value_loss'].sum() / aw['eligible'].sum()
    for key in ('movement', 'latent', 'outcome'):
      self.assertGreater(float(m[key]['objective'].mean()), 0.)
      expected += m[key]['objective'].mean()
    np.testing.assert_allclose(loss.mean(), expected, rtol=1e-6)
    target = jax_utils.get_module_state(p.latent_head.teacher)
    p.network.interactions.project.kernel[...] += .125
    learner.step(f, h, train=True)
    source = jax_utils.get_module_state(latent.context_modules(p.network.interactions))
    want = jax.tree.map(lambda old, new: old + .01 * (new - old), target, source)
    learner.step(f, h, train=False)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-6),
                 want, jax_utils.get_module_state(p.latent_head.teacher))
    loaded = tf_checkpoint.load_policy_from_tf_state(
        dict(config=dataclasses.asdict(cfg), state=dict(policy=p.get_state())))
    jax.tree.map(np.testing.assert_array_equal, p.get_state(), loaded.get_state())


if __name__ == '__main__':
  unittest.main()
