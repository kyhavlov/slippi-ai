import unittest
from unittest import mock

import numpy as np

from slippi_ai import eval_lib


class EvalLibTest(unittest.TestCase):

  def test_backend_detection_uses_parameters_not_config_version(self):
    for version in (1, 2, 5):
      for params, expected in (({}, 'jax'), ([], 'tf'), ((), 'tf')):
        with self.subTest(version=version, platform=expected):
          state = dict(config=dict(version=version, embed={}), state=dict(policy=params))
          self.assertEqual(eval_lib.resolve_platform(state), expected)

  def test_auto_backend_dispatches_to_matching_agent(self):
    for params, class_name in (({}, 'JaxDelayedAgent'), ([], 'DelayedAgent')):
      with self.subTest(class_name=class_name), mock.patch.object(eval_lib, class_name) as agent:
        result = eval_lib.build_delayed_agent(
            state=dict(state=dict(policy=params)), console_delay=0, batch_size=1)
        self.assertIs(result, agent.return_value)
        agent.assert_called_once()

  def test_explicit_jax_can_still_load_tensorflow_checkpoint(self):
    with mock.patch.object(eval_lib, 'JaxDelayedAgent') as agent:
      eval_lib.build_delayed_agent(
          state=dict(state=dict(policy=[])), console_delay=0, platform='jax')
      agent.assert_called_once()

  def test_explicit_tensorflow_rejects_jax_before_config_upgrade(self):
    with self.assertRaisesRegex(ValueError, 'JAX checkpoint requires'):
      eval_lib.build_delayed_agent(
          state=dict(state=dict(policy={})), console_delay=0, platform='tf')

  def test_auto_tensorflow_preserves_threaded_worker(self):
    with mock.patch.object(eval_lib, 'ThreadedDelayedAgent') as agent:
      eval_lib.build_delayed_agent(
          state=dict(state=dict(policy=[])), console_delay=0, threaded_inference=True)
      agent.assert_called_once()

  def test_get_name_code_empty_map_defaults_to_zero(self):
    state = dict(name_map={})
    self.assertEqual(eval_lib.get_name_code(state, 'anything'), 0)

  def test_get_name_code_missing_name_map_defaults_to_zero(self):
    state = {}
    self.assertEqual(eval_lib.get_name_code(state, 'anything'), 0)

  def test_get_name_code_exact_match(self):
    state = dict(name_map={'Master Player': 3})
    self.assertEqual(eval_lib.get_name_code(state, 'Master Player'), 3)

  def test_get_name_code_normalized_match(self):
    state = dict(name_map={'Mang0': 7})
    self.assertEqual(eval_lib.get_name_code(state, 'mang'), 7)

  def test_get_name_code_unknown_raises_for_nonempty_map(self):
    state = dict(name_map={'Master Player': 0})
    with self.assertRaises(ValueError):
      eval_lib.get_name_code(state, 'Unknown')

  def test_get_name_from_rl_state_empty_string_returns_none(self):
    state = dict(rl_config=dict(agent=dict(name='')))
    self.assertIsNone(eval_lib.get_name_from_rl_state(state))

  def test_get_name_from_rl_state_empty_list_returns_none(self):
    state = dict(rl_config=dict(agent=dict(name=[])))
    self.assertIsNone(eval_lib.get_name_from_rl_state(state))

  def test_get_name_from_rl_state_filters_blank_entries(self):
    state = dict(rl_config=dict(agent=dict(name=['', '  ', 'Master Player'])))
    self.assertEqual(eval_lib.get_name_from_rl_state(state), ['Master Player'])

  def _threaded_agent(self, worker_agent, delay):
    agent = object.__new__(eval_lib.ThreadedDelayedAgent)
    agent.observation_filter = eval_lib.observations.ObservationFilter(
        eval_lib.observations.NULL_OBSERVATION_CONFIG)
    agent._agent = worker_agent
    agent._inference_lock = None
    agent._input_queue = eval_lib.queue.Queue()
    agent._output_queue = eval_lib.utils.PeekableQueue()
    agent._worker_thread = None
    agent._batch_steps = 0
    agent.step_profiler = eval_lib.utils.Profiler(burnin=0)
    dummies = [object() for _ in range(delay)]
    for dummy in dummies:
      agent._output_queue.put(dummy)
    agent.pop = agent._output_queue.get
    agent.peek_n = agent._output_queue.peek_n
    return agent, dummies

  def test_threaded_delayed_agent_preserves_output_order(self):
    class CountingAgent:

      def __init__(self):
        self.calls = 0

      def step(self, game, needs_reset):
        del game, needs_reset
        self.calls += 1
        return self.calls

    agent, dummies = self._threaded_agent(CountingAgent(), delay=2)
    agent.start()
    try:
      self.assertIs(agent.step(None, np.array([False])), dummies[0])
      self.assertIs(agent.step(None, np.array([False])), dummies[1])
      self.assertEqual(agent.step(None, np.array([False])), 1)
      self.assertEqual(agent.step(None, np.array([False])), 2)
    finally:
      agent.stop()

  def test_threaded_delayed_agent_propagates_worker_error(self):
    error = RuntimeError('inference failed')

    class FailingAgent:

      def step(self, game, needs_reset):
        del game, needs_reset
        raise error

    agent, dummies = self._threaded_agent(FailingAgent(), delay=1)
    agent.start()
    try:
      self.assertIs(agent.step(None, np.array([False])), dummies[0])
      with self.assertRaisesRegex(RuntimeError, 'inference failed'):
        agent.step(None, np.array([False]))
    finally:
      agent.stop()

  def test_threaded_delayed_agent_batches_consecutive_inputs(self):
    class BatchingAgent:

      def __init__(self):
        self.batches = []

      def multi_step(self, inputs):
        self.batches.append(inputs)
        return [10 + i for i in range(len(inputs))]

    worker = BatchingAgent()
    agent, dummies = self._threaded_agent(worker, delay=2)
    agent._batch_steps = 2
    agent.start()
    try:
      self.assertIs(agent.step('a', np.array([False])), dummies[0])
      self.assertIs(agent.step('b', np.array([False])), dummies[1])
      self.assertEqual(agent.step('c', np.array([False])), 10)
      self.assertEqual(agent.step('d', np.array([False])), 11)
      self.assertEqual(
          [game for game, _ in worker.batches[0]],
          ['a', 'b'],
      )
    finally:
      agent.stop()


if __name__ == '__main__':
  unittest.main(failfast=True)
