from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from slippi_ai.discordbot.domain import ModelDescriptor
from slippi_ai.discordbot.inference.protocol import InferenceRequest, RegisterPolicySession
from slippi_ai.discordbot.inference.shared_memory import ObservationToken, SharedExchange
from slippi_ai.discordbot.inference.tensorflow_host import TensorFlowModelHost


class TensorFlowHostTest(unittest.TestCase):
    def test_one_warmed_runner_serves_different_session_sizes(self):
        model = ModelDescriptor(
            'demo', 'demo', str(Path('slippi_ai/data/checkpoints/demo').resolve()),
            None, 21, None, (), 'Master Player')
        host = TensorFlowModelHost(15, False, False, 1.0, None, 3)
        exchanges = [SharedExchange.create(size) for size in (1, 2)]
        try:
            with mock.patch.object(host, '_warm_runner', wraps=host._warm_runner) as warm:
                host.warm_model(model)
                host.warm_model(model)
                warm.assert_called_once()
                for index, exchange in enumerate(exchanges):
                    registration = host.register(RegisterPolicySession(
                        str(index), model, ('Master Player',) * exchange.spec.batch_size,
                        exchange.spec))
                    self.assertEqual(registration.initial_action.shoulder.shape,
                                     (exchange.spec.batch_size,))
                    exchange.observation_slots[0].mark(1, 1, -123)
                self.assertEqual(warm.call_count, 1)

            untouched = host._sessions['1'].previous_controller
            result = host.infer(InferenceRequest(
                '0', ObservationToken(0, 1, 1, -123), 0, 1,
                np.ones(1, dtype=np.bool_)))
            exchanges[0].action_slots[result.action.slot].validate(1, 1, -123)
            self.assertIs(host._sessions['1'].previous_controller, untouched)
            host.infer(InferenceRequest(
                '1', ObservationToken(0, 1, 1, -123), 0, 1,
                np.ones(2, dtype=np.bool_)))
            self.assertEqual(host.stats()['registered_sessions'], 2)
            self.assertEqual(host.stats()['loaded_models'][0]['compiled_batch_sizes'], [3])
        finally:
            host.close()
            for exchange in exchanges:
                exchange.close(unlink=True)


if __name__ == '__main__':
    unittest.main()
