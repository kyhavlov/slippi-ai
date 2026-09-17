import unittest

import jax
import numpy as np
from flax import nnx

from slippi_ai import data, eval_lib, utils, observations
from slippi_ai.jax import agents, controller_heads, embed, jax_utils, networks, policies


class AgentBatchTest(unittest.TestCase):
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
