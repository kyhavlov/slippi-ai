import dataclasses
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from slippi_ai.discordbot.domain import ModelDescriptor
from slippi_ai.discordbot.inference.protocol import InferenceRequest, RegisterPolicySession
from slippi_ai.discordbot.inference.shared_memory import ObservationToken, SharedExchange
from slippi_ai.discordbot.inference.model_host import ModelHost


class ModelHostTest(unittest.TestCase):
    def test_tensorflow_sessions(self):
        model = ModelDescriptor(
            'demo', 'demo', str(Path('slippi_ai/data/checkpoints/demo').resolve()),
            None, 21, None, (), 'Master Player')
        self.check_sessions(model, compile=False)

    def check_sessions(self, model, compile):
        host = ModelHost(15, compile, False, 1.0, None, 3)
        exchanges = [SharedExchange.create(size) for size in (1, 2)]
        try:
            with mock.patch.object(host, '_warm_runner', wraps=host._warm_runner) as warm:
                host.warm_model(model)
                host.warm_model(model)
                warm.assert_called_once()
                for index, exchange in enumerate(exchanges):
                    registration = host.register(RegisterPolicySession(
                        str(index), model, (model.default_playstyle,) * exchange.spec.batch_size,
                        exchange.spec))
                    self.assertEqual(registration.initial_action.shoulder.shape,
                                     (exchange.spec.batch_size,))
                    exchange.observation_slots[0].mark(1, 1, -123)
                self.assertEqual(warm.call_count, 1)

            self.assertIsNot(host._sessions['0'].observation_filter,
                             host._sessions['1'].observation_filter)
            untouched = host._sessions['1'].runtime_state.previous_controller
            self.assertFalse(host._sessions['1'].observation_filter._state)
            result = host.infer(InferenceRequest(
                '0', ObservationToken(0, 1, 1, -123), 0, 1,
                np.ones(1, dtype=np.bool_)))
            exchanges[0].action_slots[result.action.slot].validate(1, 1, -123)
            self.assertIs(host._sessions['1'].runtime_state.previous_controller, untouched)
            self.assertFalse(host._sessions['1'].observation_filter._state)
            host.infer(InferenceRequest(
                '1', ObservationToken(0, 1, 1, -123), 0, 1,
                np.ones(2, dtype=np.bool_)))
            self.assertEqual(host.stats()['registered_sessions'], 2)
            self.assertEqual(host.stats()['loaded_models'][0]['compiled_batch_sizes'], [3])
        finally:
            host.close()
            for exchange in exchanges:
                exchange.close(unlink=True)

    def test_jax_sessions_and_reset(self):
        import jax
        from flax import nnx
        from slippi_ai.jax import embed, jax_utils, tf_checkpoint
        from slippi_ai.discordbot.inference.backends import JaxRunner

        from slippi_ai import observations

        config = dict(
            observation=dataclasses.asdict(observations.ObservationConfig()),
            embed=dataclasses.asdict(embed.EmbedConfig()), max_names=1,
            policy=dict(delay=21),
            network=dict(name='lstm', lstm=dict(hidden_size=8),
                         embed=dict(name='simple', simple={})),
            controller_head=dict(name='autoregressive',
                                 autoregressive=dict(residual_size=8, component_depth=0)))
        policy = tf_checkpoint.policy_from_tf_config(config)
        checkpoint = dict(config=config, name_map={'test': 0},
                          state=dict(policy=jax_utils.get_module_state(policy)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'jax.pkl'
            with path.open('wb') as stream:
                pickle.dump(checkpoint, stream)
            model = ModelDescriptor('jax', 'jax', str(path), None, 21,
                                    None, ('test',), 'test')
            self.check_sessions(model, compile=True)
            self.check_sessions(model, compile=False)

        runner = JaxRunner(checkpoint, 3, 1.0, True, False)
        initial = runner.initial_state(12)
        other = runner.initial_state(13)
        self.assertEqual(runner.compute_dtype, 'float16')
        for leaf in jax.tree.leaves(initial.hidden_state):
            self.assertEqual(leaf.dtype, np.float16)
        for leaf in jax.tree.leaves(nnx.state(runner.policy, nnx.Param)):
            self.assertEqual(leaf.dtype, np.float32)
        self.assertFalse(np.array_equal(jax.random.key_data(initial.rng),
                                        jax.random.key_data(other.rng)))
        game = runner.policy.network.dummy((3,)).state
        names = np.zeros(3, np.int32)
        reset = np.ones(3, np.bool_)
        first = runner.step(game, initial, names, reset)
        for leaf in jax.tree.leaves(first.hidden_state):
            self.assertEqual(leaf.dtype, np.float16)
            self.assertTrue(np.isfinite(leaf).all())
        runner.step(game, other, names, reset)
        repeated = runner.step(game, initial, names, reset)
        jax.tree.map(np.testing.assert_array_equal, first.previous_controller,
                     repeated.previous_controller)
        np.testing.assert_array_equal(jax.random.key_data(first.rng),
                                      jax.random.key_data(repeated.rng))
        dirty = first._replace(hidden_state=jax.tree.map(
            lambda x: x + 100, first.hidden_state))
        reset_dirty = runner.step(game, dirty, names, reset)
        reset_clean = runner.step(game, first, names, reset)
        jax.tree.map(np.testing.assert_array_equal, reset_dirty.hidden_state,
                     reset_clean.hidden_state)
        self.assertFalse(np.array_equal(jax.random.key_data(first.rng),
                                        jax.random.key_data(initial.rng)))


if __name__ == '__main__':
    unittest.main()
