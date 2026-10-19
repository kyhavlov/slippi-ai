import pickle
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai import data, reward
from slippi_ai.evaluators import GameOutcome, Trajectory
from slippi_ai.jax import controller_heads, embed, jax_utils, networks, policies
from slippi_ai.jax import train_lib, value_function
from slippi_ai.jax.rl import learner


NETWORK = dict(name='lstm', lstm=dict(hidden_size=2),
               embed=dict(name='simple', simple={}))


class FeatureNetwork(nnx.Module):
  def unroll(self, inputs, resets, state):
    return inputs.state, state

  def step_with_reset(self, inputs, reset, state):
    return inputs.state, state


class ComboValueContextTest(unittest.TestCase):
  def critic(self, context=True):
    return value_function.ValueFunction(nnx.Rngs(7), NETWORK, 1,
        embed.EmbedConfig(), combo_context=context)

  def test_zero_context_head_preserves_predictions_and_saved_state(self):
    original, adjusted = self.critic(False), self.critic()
    features = jnp.arange(12, dtype=jnp.float32).reshape(3, 2, 2)
    baseline = original.predict(features)
    for mask in [jnp.zeros((3, 2), bool), jnp.ones((3, 2), bool)]:
      np.testing.assert_array_equal(adjusted.predict(features, mask), baseline)
    old = jax_utils.get_module_state(original)
    new = jax_utils.get_module_state(adjusted)
    for key in old:
      jax.tree.map(np.testing.assert_array_equal, old[key], new[key])
    adjusted.combo_value_head.bias[...] = jnp.array([3.])
    saved = pickle.loads(pickle.dumps(jax_utils.get_module_state(adjusted)))
    restored = self.critic()
    jax_utils.set_module_state(restored, saved)
    mask = jnp.array([[True, False]] * 3)
    np.testing.assert_array_equal(restored.predict(features, mask), baseline + 3 * mask)
    with self.assertRaisesRegex(ValueError, 'prediction shape'):
      restored.predict(features)
    config = train_lib.Config()
    config.value_function.combo_context = True
    self.assertTrue(train_lib.value_function_from_config(config, nnx.Rngs(0)).combo_context)

  def test_context_excludes_cuts_and_results_but_resumes_for_new_attempt(self):
    from slippi_ai.sim_env.scenarios import Scenario
    ids = jnp.tile(jnp.array([0, 1, 2]), (4, 1))
    terminal = jnp.zeros_like(ids, bool).at[2, 1].set(True)
    cut = jnp.zeros_like(ids, bool).at[1, 0].set(True)
    outcome = GameOutcome(jnp.zeros_like(ids), terminal, cut)
    scenarios = [Scenario(type=kind) for kind in ('combo', 'edgeguard_2v1', '2v2')]
    actual = value_function.combo_context_mask(ids, tuple(s.is_practice for s in scenarios), outcome)
    np.testing.assert_array_equal(actual, [[1, 1, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]])
    with self.assertRaisesRegex(ValueError, 'scenario IDs'):
      value_function.combo_context_mask((), (True,), outcome)

  def test_cut_retains_incoming_bonus_and_only_ordinary_continuation(self):
    critic = self.critic()
    critic.network = FeatureNetwork()
    critic.value_head.kernel[...] = jnp.array([[1.], [0.]])
    critic.value_head.bias[...] = jnp.zeros(1)
    critic.combo_value_head.kernel[...] = jnp.array([[0.], [1.]])
    # Ordinary value is 2; an intentionally huge context correction catches
    # accidental continuation of the practice bonus after a cut.
    states = jnp.tile(jnp.array([2., 100.]), (3, 1, 1))
    frames = data.Frames(data.StateAction(states, (), ()),
        jnp.array([[False], [False], [True]]), jnp.array([[1.], [0.]]))
    outcome = GameOutcome(jnp.zeros((3, 1)), jnp.zeros((3, 1), bool),
                          jnp.array([[False], [True], [False]]))
    context = value_function.combo_context_mask(jnp.zeros((3, 1), int), (True,), outcome)
    output, _ = critic.loss(frames, (), .9, outcome=outcome,
                           combo_context=context, combo_rewards=frames.reward,
                           return_predictions=True)
    np.testing.assert_allclose(output.returns[:, 0], [2.8, 2.])
    np.testing.assert_allclose(output.advantages[0], 2.8 - 102.)
    # The same cut at the end of an unroll must use the same ordinary value.
    short = data.Frames(data.StateAction(states[:2], (), ()),
                        frames.is_resetting[:2], frames.reward[:1])
    short_outcome = GameOutcome(*(x[:2] for x in outcome[:3]))
    short_output, _ = critic.loss(short, (), .9, outcome=short_outcome,
                                 combo_context=context[:2], combo_rewards=short.reward)
    np.testing.assert_allclose(short_output.returns[0], output.returns[0])
    terminal = short_outcome._replace(terminal=jnp.array([[False], [True]]),
                                     truncated=jnp.zeros((2, 1), bool))
    won, _ = critic.loss(short._replace(reward=jnp.array([[6.]])), (), .9,
                        outcome=terminal, combo_context=context[:2], combo_rewards=short.reward)
    np.testing.assert_array_equal(won.returns, [[6.]])

  def test_practice_reward_is_one_per_ko_plus_terminal_and_doubles_unchanged(self):
    from slippi_ai.sim_env.scenarios import Scenario
    # Attacker/defender viewpoints in combo, edgeguard, then doubles.
    scenarios = [Scenario(type=kind, reward=overrides) for kind, overrides in
                 [('combo', {'stock_scale': 2}), ('edgeguard_2v1', {'stock_scale': 2}), ('2v2', {})]]
    overrides = tuple(s.reward for s in scenarios)
    practice = tuple(s.is_practice for s in scenarios)
    frames = np.zeros((3, 6), reward.native_reward.FRAME_DTYPE)
    frames['is_teams'] = True
    for port in (0, 2):
      p = frames['players'][..., port]
      p['present'] = p['stocks'] = 1
      p['team'] = port // 2
      p['action'] = 14
    for column, victim in enumerate([2, 0, 2, 0, 2, 0]):
      frames['players'][1:, column, victim]['action'] = 0
    reset = np.zeros((3, 6), bool); reset[2] = True
    result = np.tile([1., 0., 1., 0., 1., 0.], (3, 1))
    terminal = np.zeros((3, 6), bool); terminal[1] = True
    ids = np.tile([0, 0, 1, 1, 2, 2], (3, 1)).astype(np.uint32)
    t = Trajectory((), (), (), (), reset, (), [], reward_data=frames,
        scenario_id=ids, outcome=GameOutcome(result, terminal, np.zeros_like(terminal)))
    shared = reward.RewardConfig(damage_ratio=0, stock_scale=0, win_reward=5,
        approaching_factor=0, ledge_grab_penalty=0, stalling_penalty=0, zelda_penalty=0)
    separated = learner.update_rewards(t, shared, overrides, practice)
    actual = separated.rewards
    np.testing.assert_array_equal(actual, [[6, -6, 6, -6, 5, -5], [0, 0, 0, 0, 0, 0]])
    np.testing.assert_array_equal(separated.combo_rewards, [[1, -1, 1, -1, 0, 0], [0, 0, 0, 0, 0, 0]])
    # Pending death-entry cuts still receive the event reward immediately.
    cut = t._replace(outcome=GameOutcome(result, np.zeros_like(terminal), terminal))
    np.testing.assert_array_equal(learner.update_rewards(cut, shared, overrides, practice).rewards,
        [[1, -1, 1, -1, 0, 0], [0, 0, 0, 0, 0, 0]])

  def test_critic_update_learns_context_without_changing_actor_or_teacher(self):
    config = embed.EmbedConfig()
    network = networks.build_embed_network(nnx.Rngs(1), config, 1, NETWORK)
    policy = policies.Policy(network, controller_heads.Independent(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding()))
    critic = self.critic()
    agent = learner.Learner(learner.LearnerConfig(value_mbs=1), policy,
        nnx.clone(policy), critic, combo_scenarios=(True, False))
    states = jax.tree.map(np.asarray, network.dummy((5, 2)).state)
    reset = np.zeros((5, 2), bool)
    terminal = np.zeros_like(reset); terminal[-1] = True
    t = Trajectory(states, np.zeros((5, 2), np.int32),
        policy.controller_head.dummy_sample_outputs((5, 2)),
        np.ones((4, 2), np.float32), reset, policy.initial_state(2, nnx.Rngs(4)), [],
        outcome=GameOutcome(np.ones((5, 2)), terminal, np.zeros_like(reset)),
        scenario_id=np.tile([0, 1], (5, 1)),
        combo_rewards=np.tile([1., 0.], (4, 1)).astype(np.float32))
    before = agent.get_state()
    agent.train_vf(t, agent.initial_state(2).value_function, jnp.ones(2))
    after = agent.get_state()
    for key in ('policy', 'teacher', 'policy_optimizer'):
      jax.tree.map(np.testing.assert_array_equal, before[key], after[key])
    self.assertTrue(any(np.any(x) for x in
        jax.tree.leaves(after['value_function']['combo_value_head'])))

  def test_bonus_error_does_not_directly_train_ordinary_head(self):
    critic = self.critic()
    critic.network = FeatureNetwork()
    critic.value_head.kernel[...] = jnp.zeros((2, 1))
    critic.value_head.bias[...] = jnp.array([5.])
    frames = data.Frames(data.StateAction(jnp.ones((2, 1, 2)), (), ()),
        jnp.zeros((2, 1), bool), jnp.array([[6.]]))
    outcome = GameOutcome(jnp.ones((2, 1)), jnp.array([[False], [True]]),
                          jnp.zeros((2, 1), bool))
    def loss(module):
      result, _ = module.loss(frames, (), 1., outcome=outcome,
          combo_context=jnp.array([[True], [False]]), combo_rewards=jnp.array([[1.]]))
      return result.loss.mean()
    grads = nnx.grad(loss)(critic)
    for x in jax.tree.leaves(grads['value_head']):
      np.testing.assert_array_equal(x, 0)
    self.assertTrue(any(np.any(x) for x in jax.tree.leaves(grads['combo_value_head'])))


if __name__ == '__main__':
  unittest.main()
