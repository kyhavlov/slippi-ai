import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai import data
from slippi_ai.evaluators import LossWeights, Trajectory
from slippi_ai.jax import controller_heads, embed, jax_utils, networks, policies, value_function
from slippi_ai.jax.rl import learner


class JaxRlLearnerTest(unittest.TestCase):
  def test_reset_discards_delayed_and_post_terminal_actions(self):
    rng = np.random.default_rng(17)
    for delay in (0, 1, 2, 21):
      resets = rng.random((delay + 24, 3)) < .2
      expected = np.array([
          ~resets[t + 1:t + delay + 2].any(axis=0)
          for t in range(len(resets) - delay - 1)])
      np.testing.assert_array_equal(
          learner.valid_policy_step_mask(resets, delay), expected)

  def test_recorded_actions_cannot_overflow_masked_ppo_gradients(self):
    config = embed.EmbedConfig()
    network = networks.build_embed_network(nnx.Rngs(1), config, 1,
        dict(name='mlp', mlp=dict(depth=1, width=4), embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.Independent(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding()))
    agent = learner.Learner(learner.LearnerConfig(), policy, nnx.clone(policy),
                            value_function.FakeValueFunction())
    outputs = policy.controller_head.dummy_sample_outputs((5, 1))
    logits = jax.tree.map(lambda x: jnp.zeros_like(x).at[1, :, 1:].set(1000), outputs.logits)
    outputs = outputs._replace(logits=logits,
        controller_state=jax.tree.map(jnp.zeros_like, outputs.controller_state))
    weight = np.ones((5, 1), np.float32)
    weight[0] = 0
    trajectory = Trajectory(states=network.dummy((5, 1)).state,
        name=np.zeros((5, 1), np.int32), actions=outputs,
        rewards=np.zeros((4, 1), np.float32), is_resetting=np.zeros((5, 1), bool),
        initial_state=policy.initial_state(1, nnx.Rngs(3)), delayed_actions=[],
        loss_weights=LossWeights(weight, weight))
    teacher_logits = jax.tree.map(lambda x: jnp.zeros_like(x[:-1]), logits)
    def loss(p, t):
      return agent.ppo_loss(p, -jnp.ones((4, 1)), teacher_logits, t)[0].sum()
    self.assertFalse(np.isfinite(loss(policy, trajectory._replace(loss_weights=()))))
    self.assertTrue(np.isfinite(loss(policy, trajectory)))
    grads = nnx.grad(lambda p: loss(p, trajectory))(policy)
    self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(grads)))
    self.assertTrue(any(np.any(x != 0) for x in jax.tree.leaves(grads)))

  def test_numpy_checkpoint_restores_device_weights(self):
    model = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
    saved = jax_utils.get_module_state(model)
    jax_utils.set_module_state(model, saved)
    self.assertEqual(jax_utils.module_dtype(model), np.dtype('float32'))
    self.assertTrue(all(isinstance(x, jax.Array) for x in jax.tree.leaves(nnx.state(model))))
    jax.tree.map(np.testing.assert_array_equal, saved, jax_utils.get_module_state(model))

  def test_value_returns_stop_at_episode_reset(self):
    vf = value_function.ValueFunction(
        nnx.Rngs(0), num_names=1, embed_config=embed.EmbedConfig(),
        network_config=dict(name='mlp', mlp=dict(depth=1, width=4),
                            embed=dict(name='simple', simple={})))
    vf.value_head.kernel[...] = jnp.zeros_like(vf.value_head.kernel[...])
    vf.value_head.bias[...] = jnp.full_like(vf.value_head.bias[...], 10)
    frames = data.Frames(
        vf.network.dummy((5, 1)),
        np.array([[True], [False], [True], [False], [False]]),
        np.array([[1], [2], [3], [4]], dtype=np.float32))
    output, _ = vf.loss(frames, vf.initial_state(1, nnx.Rngs(1)), .5)
    np.testing.assert_allclose(output.returns[:, 0], [2, 2, 7.5, 9])


if __name__ == '__main__':
  unittest.main()
