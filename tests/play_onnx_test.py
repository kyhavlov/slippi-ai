"""Offline seat routing. The ordinary project test env doesn't require ONNX Runtime."""
import itertools
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import melee

import slippi_ai
from scripts import play_onnx
from slippi_ai import dolphin


class PortTest(unittest.TestCase):
  def test_all_adapter_combinations(self):
    fighters = ['fox', 'falco', 'sheik', 'marth']
    for bots in itertools.product((False, True), repeat=4):
      ports = [c if enabled else 'human' for c, enabled in zip(fighters, bots)]
      with self.subTest(ports=ports):
        args = SimpleNamespace(ports=ports, seed=5, model=Path(__file__), device='cpu', threads=1)
        api = mock.Mock()
        api.Agent.width = 3
        api.session.return_value.get_providers.return_value = ['CPUExecutionProvider']
        api.model_config.return_value = {'characters': fighters}
        with mock.patch.object(slippi_ai, 'onnx_policy', api, create=True):
          players, groups, _ = play_onnx.build_seats(args)
        self.assertEqual(api.session.call_count, int(any(bots)))
        expected = []
        for port, enabled in enumerate(bots, 1):
          player = players[port]
          if enabled:
            expected.append(port)
            self.assertIsInstance(player, dolphin.AI)
            self.assertEqual(player.character.name.lower(), fighters[port - 1])
          else:
            self.assertEqual(player.controller_type(), melee.ControllerType.GCN_ADAPTER)
        self.assertEqual([p for group in groups for p in group['ports']], expected)
        self.assertEqual(len(groups), (len(expected) + 2) // 3)
        for group, call in zip(groups, api.Agent.call_args_list, strict=True):
          self.assertIs(call.kwargs['runtime'], api.session.return_value)
          self.assertEqual(group['batch_size'], 3)
          self.assertLessEqual(len(group['ports']), 3)
          self.assertEqual(tuple(group['senders']), group['ports'])
          for p, sender in group['senders'].items():
            self.assertEqual(sender.port, p)

  def test_launcher_waits_for_frames_without_a_pause_deadline(self):
    args = SimpleNamespace(ports=['human'] * 4, dolphin=Path(__file__),
                           iso=Path(__file__), check=False)
    with mock.patch('scripts.eval_doubles.run_fused') as run:
      play_onnx.play(args)
    options = run.call_args.args[2]
    self.assertIsNone(options['console_timeout'])
    self.assertTrue(options['blocking_input'])
    self.assertIsNotNone(options['local_session'])

  def test_unsupported_character_cannot_start(self):
    args = SimpleNamespace(ports=['human', 'marth', 'human', 'fox'],
                           model=Path(__file__), device='cpu', threads=1)
    api = mock.Mock()
    api.model_config.return_value = {'characters': ['fox', 'sheik']}
    with mock.patch.object(slippi_ai, 'onnx_policy', api, create=True):
      with self.assertRaisesRegex(ValueError, 'fox, sheik'):
        play_onnx.build_seats(args)
    api.Agent.assert_not_called()


if __name__ == '__main__':
  unittest.main()
