import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.jax import agents, jax_utils
from slippi_ai.jax.policy_batch import PolicyBatch, ActivePolicyBatch
from tests.imitation_jax_test import tiny_config, make_policy


class PolicyBatchTest(unittest.TestCase):
  def test_matches_independent_checkpoints_with_resets_and_distinct_weights(self):
    config = tiny_config()
    policy = make_policy(config)
    policies = [policy, nnx.clone(policy)]
    params = nnx.state(policies[1], nnx.Param)
    nnx.update(policies[1], jax.tree.map(lambda x: x + .03, params))
    batch = PolicyBatch(policies)
    inputs = policies[0].network.dummy((6,))
    inputs = inputs._replace(name=jnp.array([0, 1, 0, 1, 0, 1]))
    hidden = batch.initial_state(6)
    rng = nnx.Rngs(123)
    reference_rng = nnx.Rngs(123)
    for t in range(3):
      resets = jnp.array([t == 1, False, False, False, t == 2, False])
      keys = reference_rng.fork(split=2)
      graph, rng_state = nnx.split(keys)
      expected = []
      for i, policy in enumerate(policies):
        expected.append(policy.sample(
            nnx.merge(graph, jax.tree.map(lambda x: x[i], rng_state)),
            jax.tree.map(lambda x: x[i*3:(i+1)*3], inputs),
            jax.tree.map(lambda x: x[i*3:(i+1)*3], hidden), resets[i*3:(i+1)*3]))
      actual = nnx.jit(lambda p, r, x, h, reset: p.sample(r, x, h, reset))(
          batch, rng, inputs, hidden, resets)
      expected = jax.tree.map(lambda *xs: jnp.concatenate(xs), *expected)
      for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(got, want, atol=2e-6, rtol=2e-5)
      hidden = actual[1]
      inputs = inputs._replace(action=actual[0].controller_state)

  def test_batched_temporal_agent_and_validation(self):
    config = tiny_config()
    policy = make_policy(config)
    batch = PolicyBatch([policy, nnx.clone(policy)])
    agent = agents.BasicAgent(batch, 6, [0, 1, 0, 1, 0, 1], pack_args=True)
    game = policy.network.dummy((2, 6)).state
    outputs = agent.multi_step_encoded((game, np.zeros((2, 6), bool)))
    self.assertEqual(len(outputs), 2)
    self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(outputs)))
    with self.assertRaisesRegex(ValueError, 'divide evenly'):
      batch.initial_state(5)
    with self.assertRaisesRegex(ValueError, 'at least one'):
      PolicyBatch([])

  def test_compaction_preserves_survivor_actions_hidden_state_and_rng(self):
    policy = make_policy(tiny_config())
    full = ActivePolicyBatch([policy, nnx.clone(policy)], 8)
    packed = ActivePolicyBatch([nnx.clone(policy), nnx.clone(policy)], 8)
    reference = agents.BasicAgent(full, 8, 0, seed=921, pack_args=True, dtype='float16')
    compact = agents.BasicAgent(packed, 8, 0, seed=921, pack_args=True, dtype='float16')
    game = policy.network.dummy((8, 8)).state
    alive = np.ones(8, bool)
    for indices in [list(range(8)), [1, 5, 7], [5], [5]]:
      alive[:] = False
      alive[indices] = True
      rows = packed.set_active(alive)
      self.assertLessEqual(rows, 2 * len(indices))
      inputs = (game, np.zeros((8, 8), bool))
      expected = reference.multi_step_encoded(inputs)
      actual = compact.multi_step_encoded(inputs)
      for a,b in zip(actual,expected):
        for got,want in zip(jax.tree.leaves(a.controller_state),jax.tree.leaves(b.controller_state)):
          np.testing.assert_array_equal(np.asarray(got)[alive],np.asarray(want)[alive])
      for got,want in zip(jax.tree.leaves(compact.hidden_state()),jax.tree.leaves(reference.hidden_state())):
        np.testing.assert_allclose(np.asarray(got)[alive],np.asarray(want)[alive],atol=.003,rtol=.003)


if __name__ == '__main__':
  unittest.main()
