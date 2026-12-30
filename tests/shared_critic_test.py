"""Delayed returns, actor isolation and optimizer state for looped PPO."""
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.evaluators import GameOutcome, PolicyChunkContext, Trajectory
from slippi_ai.jax.rl import learner, shared_critic
from tests.looped_timing_test import setup


class SharedCriticTest(unittest.TestCase):
  def test_frame_alignment_and_resets(self):
    reset = np.zeros((85, 3), bool)
    reset[22, 1] = True
    rewards = np.zeros((84, 3), np.float32)
    rewards[18:21] = np.array([100., 1., 2.])[:, None]
    rewards[24, 1] = 1000.
    rewards[83] = 5.
    values = np.zeros((69, 3), np.float32)
    values[3] = .25  # V(19)
    values[-2:] = np.array([1., 4.])[:, None]  # V(83), V(84)
    cut = np.zeros_like(reset)
    cut[21, 2] = True
    values[5, 2] = 8.
    outcome = GameOutcome(np.zeros_like(reset), np.zeros_like(reset), cut)
    t = Trajectory((), (), (), rewards, reset, (), [], outcome=outcome)
    _, stats, _, labels = shared_critic.aligned_loss(t, .5, jnp.asarray(values), 16, 4)
    self.assertEqual(labels.shape, (17, 3, 2))
    np.testing.assert_allclose(labels[0, :, 0], [1.75, 1.75, 3.75])
    np.testing.assert_allclose(labels[-1, :, 0], 6.)
    self.assertFalse(stats['valid'][7, 1])  # decision 4, V(23) after reset
    self.assertTrue(stats['valid'][-1, 1])

  def test_actor_is_frozen_during_critic_burnin(self):
    _, policy, _ = setup()
    critic = shared_critic.SharedCritic(policy)
    features = jax.random.normal(jax.random.key(2), (6, 4, policy.network.output_size))
    original = policy.awr_head(features)
    for pred in jnp.moveaxis(critic.head.predict(features), -1, 0):
      np.testing.assert_allclose(pred, original, rtol=1e-5, atol=1e-6)
    cfg = learner.LearnerConfig(shared_critic=True, microbatch_size=2, value_learning_rate=1e-4)
    model = learner.Learner(cfg, policy, nnx.clone(policy), critic)
    t = Trajectory((), (), (), jnp.ones((24, 4)), jnp.zeros((25, 4), bool), (), [],
                   policy_chunks=PolicyChunkContext((), (), features=features))
    before = policy.get_state()
    model.restore_from_imitation(dict(policy=before), restore_optimizers=False)
    model.train_vf(t, (), jnp.full((4,), .9))
    self.assertEqual(int(model.policy_optimizer.step[...]), 0)
    self.assertEqual(int(model.value_optimizer.step[...]), 1)
    jax.tree.map(np.testing.assert_array_equal, before, policy.get_state())
    self.assertFalse(np.allclose(critic.head.predict(features)[..., -1], original))

  def test_normuon_ramp_live_rate_and_resume(self):
    class Actor(nnx.Module):
      def __init__(self):
        self.hidden = nnx.Linear(3, 5, rngs=nnx.Rngs(1))
        self.controller_head = type('Head', (), {'controller_embedding': None})()

    def make_agent():
      policy = Actor()
      cfg = learner.LearnerConfig(optimizer='normuon', optimizer_burnin_epochs=1,
                                  learning_rate=.002, policy_warmup_updates=2)
      return learner.Learner(cfg, policy, nnx.clone(policy), nnx.Linear(3, 1, rngs=nnx.Rngs(2)))

    @nnx.jit
    def update(agent):
      grads = jax.tree.map(jnp.ones_like, nnx.state(agent.policy, nnx.Param))
      return agent._apply_policy_gradients(grads, 1.)['learning_rate']

    agent = make_agent()
    before = agent.get_state()['policy']
    self.assertEqual(float(update(agent)), 0.)
    jax.tree.map(np.testing.assert_array_equal, agent.get_state()['policy'], before)
    self.assertIn((1, 5), [x.shape for x in jax.tree.leaves(agent.get_state()['policy_optimizer'])])
    restored = make_agent()
    restored.restore_from_imitation(agent.get_state())
    for model in (agent, restored):
      model.set_live_values({'learning_rate': .004})
      self.assertAlmostEqual(float(update(model)), .002)
      self.assertAlmostEqual(float(update(model)), .004)
    jax.tree.map(np.testing.assert_array_equal, agent.get_state(), restored.get_state())
    self.assertFalse(np.array_equal(agent.policy.hidden.kernel[...], before['hidden']['kernel']))
