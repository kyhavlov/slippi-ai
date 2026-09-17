import unittest

import jax
import numpy as np
from flax import nnx

from slippi_ai import data, eval_lib, utils, observations
from slippi_ai.jax import agents, controller_heads, embed, jax_utils, networks, policies
from slippi_ai.jax import value_function
from slippi_ai.jax.rl import learner as rl_learner
from slippi_ai.evaluators import LossWeights, Trajectory


class AgentBatchTest(unittest.TestCase):
  def test_ppo_reproduces_seeded_actor_logits_across_delayed_resets(self):
    for forced_steps in (0, 3):
      with self.subTest(forced_steps=forced_steps):
        self.check_seeded_replay_logits(forced_steps)

  def check_seeded_replay_logits(self, forced_steps):
    config = embed.EmbedConfig()
    network = networks.build_embed_network(nnx.Rngs(1), config, 1,
        dict(name='lstm', lstm=dict(hidden_size=8), embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.AutoRegressive(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding(),
        residual_size=8, component_depth=0), delay=2)
    actor = agents.BasicAgent(nnx.clone(policy), 2, 0, seed=3)
    states = network.dummy((13, 2)).state
    resets = np.zeros((13, 2), bool)
    resets[0] = True
    resets[6, 0] = resets[4, 1] = True
    seed = jax.tree.map(lambda x: np.ones((13, *x.shape), x.dtype), actor._prev_controller)
    last_reset = np.maximum.accumulate(np.where(resets, np.arange(13)[:, None], 0), axis=0)
    forced = np.arange(13)[:, None] - last_reset < forced_steps
    initial = actor.hidden_state()
    samples = actor.multi_step_encoded((policy.encode_game(states), resets,
        seed, forced, seed, resets))
    physical = [actor.dummy_sample_outputs((2,))] * 3 + samples
    trajectory = Trajectory(states=policy.encode_game(states), name=np.zeros((13, 2), np.int32),
        actions=utils.map_nt(lambda *x: np.stack(x), *physical[:13]),
        rewards=np.zeros((12, 2), np.float32), is_resetting=resets, initial_state=initial,
        delayed_actions=physical[13:15], policy_seed=seed, policy_seed_mask=resets)
    weights = np.ones((13, 2), np.float32)
    weights[2:-1] = ~forced[:10]
    trajectory = trajectory._replace(loss_weights=LossWeights(weights, weights))
    agent = rl_learner.Learner(rl_learner.LearnerConfig(learning_rate=0,
        kl_teacher_weight=0, optimizer_burnin_epochs=0), policy, nnx.clone(policy),
        value_function.FakeValueFunction())
    teacher = utils.map_nt(lambda *x: np.stack(x), *[s.logits for s in samples[:12]])
    _, metrics = agent.ppo_loss(policy, np.zeros((12, 2), np.float32), teacher, trajectory)
    self.assertLess(float(np.max(np.abs(metrics['actor_kl']))), 1e-6)
    if not forced_steps:
      _, broken = agent.ppo_loss(policy, np.zeros((12, 2), np.float32), teacher,
          trajectory._replace(policy_seed=(), policy_seed_mask=()))
      self.assertGreater(float(np.max(broken['actor_kl'])), 1e-5)

  def test_reset_seeds_previous_controller_without_forcing_the_next_action(self):
    config = embed.EmbedConfig()
    network = networks.build_embed_network(nnx.Rngs(1), config, 1,
        dict(name='lstm', lstm=dict(hidden_size=8),
             embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.AutoRegressive(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding(),
        residual_size=8, component_depth=0))
    expected = agents.BasicAgent(nnx.clone(policy), 2, 0, seed=3)
    delayed = eval_lib.JaxDelayedAgent.__new__(eval_lib.JaxDelayedAgent)
    delayed.observation_filter = observations.ObservationFilter(observations.NULL_OBSERVATION_CONFIG)
    delayed._agent = agents.BasicAgent(nnx.clone(policy), 2, 0, seed=3)
    delayed._policy = delayed._agent._policy
    delayed._batch_steps = 4
    delayed._input_buffers = delayed._forced_buffers = None
    delayed._forced_compiled = False
    delayed._input_index = 0
    delayed._map_fn = jax_utils.fast_map
    delayed._output_queue = utils.PeekableQueue()
    delayed.step_profiler = utils.Profiler()
    states = policy.network.dummy((4, 2)).state
    resets = np.zeros((4, 2), bool)
    resets[0] = True
    # Production warms ordinary inference before the first replay batch.
    expected.multi_step_encoded((policy.network.encode_game(states), resets))
    delayed._agent.multi_step_encoded((policy.network.encode_game(states), resets))
    seed = jax.tree.map(np.ones_like, expected._prev_controller)
    expected._prev_controller = seed
    reference = expected.multi_step_encoded((policy.network.encode_game(states), resets))
    for t in range(4):
      delayed.push(utils.map_nt(lambda x: x[t], states), resets[t],
                   forced=(seed, np.zeros(2, bool), seed, np.full(2, t == 0)))
    for sample in reference:
      actual = delayed._output_queue.get()
      jax.tree.map(np.testing.assert_array_equal, sample.controller_state, actual.controller_state)
    ordinary = expected.multi_step_encoded((policy.network.encode_game(states), resets))
    for t in range(4):
      delayed.push(utils.map_nt(lambda x: x[t], states), resets[t])
    for sample in ordinary:
      jax.tree.map(np.testing.assert_array_equal, sample.controller_state,
                   delayed._output_queue.get().controller_state)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-6),
                 expected.hidden_state(), delayed.hidden_state)

  def test_names_follow_each_observation_across_buffered_resets(self):
    config = embed.EmbedConfig()
    network = networks.build_embed_network(nnx.Rngs(1), config, 3,
        dict(name='lstm', lstm=dict(hidden_size=8),
             embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.Independent(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding()))
    names = np.array([[0, 1], [0, 1], [2, 1], [2, 1],
                      [2, 1], [2, 0], [2, 0], [2, 0]], data.NAME_DTYPE)
    resets = np.zeros((8, 2), bool)
    resets[0] = True
    resets[2, 0] = resets[5, 1] = True
    states = policy.network.dummy((8, 2)).state
    states.p0.x[:] = np.arange(8)[:, None]
    for dtype in ('float32', 'float16'):
      with self.subTest(dtype=dtype):
        delayed = eval_lib.JaxDelayedAgent.__new__(eval_lib.JaxDelayedAgent)
        delayed.observation_filter = observations.ObservationFilter(observations.NULL_OBSERVATION_CONFIG)
        delayed._agent = agents.BasicAgent(nnx.clone(policy), 2, 0, seed=3,
                                           pack_args=True, dtype=dtype)
        delayed._policy = delayed._agent._policy
        delayed._batch_steps = 4
        delayed._input_buffers = delayed._forced_buffers = None
        delayed._forced_compiled = False
        delayed._input_index = 0
        delayed._map_fn = jax_utils.fast_map
        delayed._output_queue = utils.PeekableQueue()
        delayed.step_profiler = utils.Profiler()
        initial = delayed.hidden_state
        recorded = jax.tree.map(np.ones_like, delayed._agent._prev_controller)
        previous = jax.tree.map(lambda first, rest: np.concatenate([
            np.asarray(first)[None], np.broadcast_to(rest, (7, *rest.shape))]),
            delayed._agent._prev_controller, recorded)
        for t in range(8):
          mutable_names = names[t].copy()
          delayed.set_name_code(mutable_names)
          delayed.push(jax.tree.map(lambda x: np.array(x[t]), states), resets[t],
                       forced=(recorded, np.ones(2, bool)))
          mutable_names[:] = 0
        def unroll(policy, inputs, reset, state):
          output, final = policy.network.unroll(inputs, reset, state)
          return policy.controller_head.logits(output, inputs.action, inputs.action), final
        if dtype == 'float16':
          unroll = jax_utils.with_compute_dtype(unroll, np.float16)
        logits, expected = unroll(delayed._policy,
            data.StateAction(states, previous, names), resets, initial)
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-6),
                     delayed.hidden_state, expected)
        samples = [delayed._output_queue.get() for _ in range(8)]
        actual = jax.tree.map(lambda *xs: np.stack(xs), *[sample.logits for sample in samples])
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-6), actual, logits)
        wrong, _ = unroll(delayed._policy,
            data.StateAction(states, previous, np.broadcast_to(names[-1], names.shape)),
            resets, initial)
        self.assertTrue(any(np.max(np.abs(a - b)) > .01
                            for a, b in zip(jax.tree.leaves(logits), jax.tree.leaves(wrong))))
        np.testing.assert_array_equal(delayed._input_buffers[2], names[4:])

  def test_encoded_batch_owns_inputs_and_matches_raw_batch(self):
    config = embed.EmbedConfig(items=embed.ItemsConfig(type='mlp'))
    network = networks.build_embed_network(
        nnx.Rngs(1), config, 1,
        dict(name='lstm', lstm=dict(hidden_size=8),
             embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.AutoRegressive(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding(),
        residual_size=8, component_depth=0))
    for dtype in ('float32', 'float16'):
      reference = agents.BasicAgent(
          nnx.clone(policy), 2, 0, seed=3, pack_args=True, dtype=dtype)
      delayed = eval_lib.JaxDelayedAgent.__new__(eval_lib.JaxDelayedAgent)
      delayed.observation_filter = observations.ObservationFilter(observations.NULL_OBSERVATION_CONFIG)
      delayed._agent = agents.BasicAgent(
          nnx.clone(policy), 2, 0, seed=3, pack_args=True, dtype=dtype)
      delayed._policy = delayed._agent._policy
      delayed._batch_steps = 4
      delayed._input_buffers = None
      delayed._forced_buffers = None
      delayed._forced_compiled = False
      delayed._input_index = 0
      delayed._map_fn = jax_utils.fast_map
      delayed._output_queue = utils.PeekableQueue()
      delayed.step_profiler = utils.Profiler()
      game = policy.network.dummy((2,)).state
      resets = np.zeros(2, dtype=bool)
      for batch in range(2):
        inputs = []
        for t in range(4):
          game.p0.x[:] = batch * 4 + t
          resets[:] = (t == 2, t == 0)
          inputs.append(jax.tree.map(np.copy, (game, resets)))
          delayed.push(game, resets)
          game.p0.x[:] = -999
          resets[:] = False
        expected = reference.multi_step(inputs)
        actual = [delayed._output_queue.get() for _ in range(4)]
        jax.tree.map(np.testing.assert_array_equal, expected, actual)
        jax.tree.map(np.testing.assert_array_equal,
                     reference.hidden_state(), delayed.hidden_state)

  def test_forced_batch_warms_recurrence_with_recorded_previous_actions(self):
    config = embed.EmbedConfig()
    network = networks.build_embed_network(
        nnx.Rngs(1), config, 1,
        dict(name='lstm', lstm=dict(hidden_size=8),
             embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.AutoRegressive(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding(),
        residual_size=8, component_depth=0))
    agent = agents.BasicAgent(policy, 2, 0, seed=3)
    delayed = eval_lib.JaxDelayedAgent.__new__(eval_lib.JaxDelayedAgent)
    delayed.observation_filter = observations.ObservationFilter(observations.NULL_OBSERVATION_CONFIG)
    delayed._agent = agents.BasicAgent(nnx.clone(policy), 2, 0, seed=3)
    delayed._policy = delayed._agent._policy
    delayed._batch_steps = 4
    delayed._input_buffers = delayed._forced_buffers = None
    delayed._forced_compiled = False
    delayed._input_index = 0
    delayed._map_fn = jax_utils.fast_map
    delayed._output_queue = utils.PeekableQueue()
    delayed.step_profiler = utils.Profiler()
    states = policy.network.dummy((4, 2)).state
    reset = np.zeros((4, 2), bool)
    reset[0] = True
    recorded = jax.tree.map(np.ones_like, agent._prev_controller)
    forced = jax.tree.map(lambda x: np.broadcast_to(x, (4, *x.shape)), recorded)
    previous = jax.tree.map(lambda x, y: np.concatenate([np.asarray(x)[None], y[:-1]]),
                            agent._prev_controller, forced)
    initial = agent.hidden_state()
    samples = agent.multi_step_encoded((states, reset, forced, np.ones((4, 2), bool)))
    for sample in samples:
      jax.tree.map(np.testing.assert_array_equal, sample.controller_state, recorded)
    _, expected = network.unroll(data.StateAction(states, previous, np.zeros((4, 2), np.int32)),
                                 reset, initial)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-6),
                 agent.hidden_state(), expected)
    # Compare the delayed wrapper's ordinary/recorded switching with always
    # passing recorded inputs, including immediate reuse of caller buffers.
    for dtype in ('float32', 'float16'):
      delayed._agent = agents.BasicAgent(nnx.clone(policy), 2, 0, seed=3, dtype=dtype, pack_args=True)
      delayed._policy = delayed._agent._policy
      delayed._input_buffers = delayed._forced_buffers = None
      delayed._forced_compiled = False
      agent = agents.BasicAgent(nnx.clone(policy), 2, 0, seed=3, dtype=dtype, pack_args=True)
      for batch, mask in enumerate((np.zeros((4, 2), bool), np.ones((4, 2), bool),
                   np.zeros((4, 2), bool), np.eye(4, 2, dtype=bool),
                   np.zeros((4, 2), bool))):
        reset[:] = False
        if batch == 0:
          reset[0] = True
        encoded = policy.network.encode_game(states)
        expected_samples = agent.multi_step_encoded((encoded, reset, forced, mask))
        for t in range(4):
          inputs = jax.tree.map(lambda x: np.array(x[t]), states)
          chosen = jax.tree.map(np.copy, recorded)
          delayed.push(inputs, reset[t].copy(), forced=(chosen, mask[t].copy()))
          jax.tree.map(lambda x: x.fill(0), chosen)
        actual_samples = [delayed._output_queue.get() for _ in range(4)]
        jax.tree.map(np.testing.assert_array_equal, expected_samples, actual_samples)
        jax.tree.map(np.testing.assert_array_equal, agent.hidden_state(), delayed.hidden_state)


if __name__ == '__main__':
  unittest.main()
