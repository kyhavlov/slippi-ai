"""Single-device imitation safety checks with both NorMuon and AdamW leaves."""

import dataclasses
import unittest
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.jax import jax_utils, policy_learner
from slippi_ai.jax.experimental import future, keygap, movement
from tests.looped_test import policy


class GuardTest(unittest.TestCase):

  def test_reject_and_clip_before_optimizer(self):
    cfg, p, f = policy()
    c = dataclasses.replace(cfg.learner, policy_optimizer='normuon',
                            reject_grad_norm=20., clip_grad_norm=1.)
    bm = jax.tree.map(jax_utils.swap_axes, f)

    def linear_loss(model, frames, initial, *_):
      # A 3-4-5 gradient, split across matrix and bias optimizers.
      layer = model.outcome_head.out
      gain, offset = frames.history_nll
      loss = (layer.kernel[0, 0] * 3 + layer.bias[0] * 4) * gain + offset
      return loss, {}, initial
    with mock.patch.object(policy_learner, 'policy_loss_fn', return_value=linear_loss):
      learner = policy_learner.PolicyLearner(p, c)
    h = learner.initial_state(2, nnx.Rngs(7))

    def run(gain=1., offset=0., weight=1.):
      batch = bm._replace(movement_weight=jnp.full((2, 1), weight))
      return learner.step(keygap.HistoryBatch(batch, jnp.array([gain, offset])), h)[0]
    guard = run()['policy']['guard']
    self.assertAlmostEqual(float(guard['grad_norm']), 5.)
    state = jax_utils.get_module_state(learner)
    opt = state['policy_optimizer']
    self.assertEqual(int(opt['step']), 1)
    mu = opt['opt_state'][0]['mu']['outcome_head']['out']
    self.assertAlmostEqual(float(mu['kernel'][0, 0]), .05 * .6, places=6)
    self.assertAlmostEqual(float(mu['bias'][0]), (1 - c.adam_beta1) * .8, places=6)
    for kwargs in [dict(gain=1e12), dict(gain=np.inf), dict(offset=np.nan),
                   dict(weight=-1.), dict(weight=np.nan)]:
      with self.assertRaisesRegex(FloatingPointError, 'Rejected policy update 2'):
        run(**kwargs)
      # Includes the optimizer counters and moments, latent teacher and actor EMA.
      jax.tree.map(np.testing.assert_array_equal, state, jax_utils.get_module_state(learner))
    run(gain=.1)
    next_state = jax_utils.get_module_state(learner)
    self.assertEqual(int(next_state['policy_optimizer']['step']), 2)
    jax_utils.set_module_state(learner, state)
    run(gain=.1)
    jax.tree.map(np.testing.assert_array_equal, next_state, jax_utils.get_module_state(learner))

  def test_safe_auxiliary_reductions(self):
    _, p, f = policy()
    valid = f.action_valid[24:]
    class Head:
      def loss(self, net, x, frames, valid, delay, skip, axis):
        return x, jnp.ones_like(x), {}
    def objectives(x, weights):
      frames = f._replace(movement_weight=weights)
      aux = future.objective(Head(), None, x, frames, valid, 18, 6, None)[0]
      shape = movement.examples(f.state_action.state, valid, 18, 6)[1].shape
      logits = jnp.broadcast_to(x[..., None, None, None], (*shape, 7))
      move = movement.objective(None, None, frames, valid, 18, 6, None, logits)[0]
      return (aux + move).mean()
    x = jnp.ones((14, 2))
    value_grad = jax.value_and_grad(objectives)
    one = jnp.ones((1, 2))
    normal = value_grad(x, one)
    tiny = value_grad(x, one * 1e-19)
    for a, b in zip(normal, tiny):
      np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
    for v in value_grad(x, one * 0):
      np.testing.assert_array_equal(v, jnp.zeros_like(v))

  def test_guard_settings(self):
    for clip, reject in [(1., 0.), (-1., 2.), (0., np.inf), (2., np.nan)]:
      with self.assertRaises(ValueError):
        policy_learner.LearnerConfig(clip_grad_norm=clip, reject_grad_norm=reject)


if __name__ == '__main__':
  unittest.main()
