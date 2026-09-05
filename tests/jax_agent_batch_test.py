import unittest

import jax
import numpy as np
from flax import nnx

from slippi_ai import eval_lib, utils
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
      delayed._agent = agents.BasicAgent(
          nnx.clone(policy), 2, 0, seed=3, pack_args=True, dtype=dtype)
      delayed._policy = delayed._agent._policy
      delayed._batch_steps = 4
      delayed._input_buffers = None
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


if __name__ == '__main__':
  unittest.main()
