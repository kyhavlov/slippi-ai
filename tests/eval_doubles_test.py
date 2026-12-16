import types
import unittest
from unittest import mock

import melee
import numpy as np

from scripts import eval_doubles
from slippi_ai import dolphin, eval_lib
from slippi_ai.controller_lib import neutral_controller


class FusedBackendTest(unittest.TestCase):
  def test_fused_worker_uses_detected_backend(self):
    for params, platform in (({}, 'jax'), ([], 'tf')):
      with self.subTest(platform=platform):
        state = dict(config={}, state=dict(policy=params))
        flags = {port: types.SimpleNamespace(value=dict(ai=dict(
            path='checkpoint.pkl', name=f'player{port}', platform='auto',
            async_inference=False))) for port in (1, 2, 3, 4)}
        agent = types.SimpleNamespace(batch_steps=1, delay=1)
        stop = RuntimeError('stop before starting Dolphin')
        with (mock.patch.object(eval_doubles, 'PLAYERS', flags),
              mock.patch.object(eval_doubles, 'DOLPHIN', types.SimpleNamespace(value=dict(online_delay=0))),
              mock.patch.object(eval_lib, 'load_state', return_value=state),
              mock.patch.object(eval_lib, 'build_delayed_agent', return_value=agent) as build,
              mock.patch.object(eval_lib, 'update_character'),
              mock.patch.object(dolphin.DolphinConfig, 'kwargs_from_flags', return_value={}),
              mock.patch.object(dolphin, 'Dolphin', side_effect=stop)):
          with self.assertRaisesRegex(RuntimeError, 'stop before starting Dolphin'):
            eval_doubles._run_fused_loop({p: dolphin.AI() for p in (1, 2, 3, 4)})
        build.assert_called_once()
        self.assertEqual(build.call_args.kwargs['platform'], platform)
        self.assertEqual(build.call_args.kwargs['threaded_inference'], platform == 'tf')
        self.assertEqual(build.call_args.kwargs['batch_size'], 4)

  def test_fused_groups_honor_observation_compatibility(self):
    game = melee.GameState()
    game.frame = 500
    game.stage = melee.Stage.YOSHIS_STORY
    for port in (1, 2, 3, 4):
      player = melee.PlayerState()
      player.stock = 4
      player.character = melee.Character.FOX
      player.action = melee.Action.STANDING
      game.players[port] = player
    game.projectiles = [types.SimpleNamespace(
        type=types.SimpleNamespace(value=1), subtype=2,
        speed=types.SimpleNamespace(x=0., y=0.), owner=1, spawn_id=42,
        position=types.SimpleNamespace(x=3.0, y=4.0))]
    flags = {port: types.SimpleNamespace(value=dict(ai=dict(
        path='checkpoint.pkl', name=f'player{port}', platform='auto',
        async_inference=False, legacy_observation_compat=port in (1, 4))))
        for port in (1, 2, 3, 4)}
    agents = []

    def build(**kwargs):
      controller = neutral_controller([kwargs['batch_size']])
      agent = mock.Mock(batch_steps=1, delay=21)
      agent.step.return_value = types.SimpleNamespace(controller_state=controller)
      agent.embed_controller.decode.side_effect = lambda value: value
      agents.append(agent)
      return agent

    console = mock.Mock()
    console.step.side_effect = [game, StopIteration('finished test frame')]
    console.controllers = {port: mock.Mock() for port in (1, 2, 3, 4)}
    with (mock.patch.object(eval_doubles, 'PLAYERS', flags),
          mock.patch.object(eval_doubles, 'DOLPHIN', types.SimpleNamespace(value=dict(online_delay=0))),
          mock.patch.object(eval_lib, 'load_state', return_value=dict(config={}, state=dict(policy={}))),
          mock.patch.object(eval_lib, 'build_delayed_agent', side_effect=build),
          mock.patch.object(eval_lib, 'update_character'),
          mock.patch.object(dolphin.DolphinConfig, 'kwargs_from_flags', return_value={}),
          mock.patch.object(dolphin, 'Dolphin', return_value=console),
          mock.patch('builtins.print')):
      eval_doubles._run_fused_loop({p: dolphin.AI() for p in (1, 2, 3, 4)})
    self.assertEqual(len(agents), 2)
    legacy, modern = [agent.step.call_args.args[0] for agent in agents]
    np.testing.assert_array_equal(legacy.items.item_0.exists, [False, False])
    np.testing.assert_array_equal(legacy.randall.x, [0, 0])
    np.testing.assert_array_equal(modern.items.item_0.exists, [True, True])
    np.testing.assert_array_equal(modern.items.item_0.x, [3, 3])
    self.assertTrue(np.all(modern.randall.x != 0))


if __name__ == '__main__':
  unittest.main()
