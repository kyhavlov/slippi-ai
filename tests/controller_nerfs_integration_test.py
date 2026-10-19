import multiprocessing as mp
import unittest
from unittest import mock
from types import SimpleNamespace

import melee
import numpy as np

from slippi_ai.sim_env.scenarios import Scenario, Capture

from slippi_ai import controller_nerfs as execution
from slippi_ai import dolphin, sim_env, utils
from slippi_ai.sim_env.endgames import EndgameBank, ReplayInputs, copy_controller
from slippi_ai.sim_env.observations import build_trajectory_buffer


class NativeExecutionTest(unittest.TestCase):

  def test_discord_model_switch_passes_execution_config_once_per_game(self):
    from slippi_ai import controller_lib
    from slippi_ai.discordbot.inference.protocol import InitialAction
    from slippi_ai.discordbot.session.dolphin_worker import DolphinWorker
    from slippi_ai.discordbot.session.frame_pipeline import FrameActionCache
    worker = DolphinWorker.__new__(DolphinWorker)
    worker.bot_slot = 1
    worker.batch_row = 0
    worker._game_epoch = 1
    worker._last_state = SimpleNamespace(frame=0, menu_state=melee.Menu.IN_GAME)
    worker._controller_sender = None
    worker._controller_sender_epoch = None
    worker._controller = mock.Mock()
    worker._action_cache = FrameActionCache()
    worker._is_game_over = lambda state: False
    worker._maybe_stock_steal = mock.Mock()
    worker._player_order = (1, 2, 3, 4)
    worker._player_stock = lambda state, port: 4
    config = execution.Config(enabled=True, shared_delay_probability=1, independent_delay_probability=1)
    request = controller_lib.neutral_controller([1])
    request.main_stick.x[:] = .7
    delivery = InitialAction(request, 1, 0, config)
    worker._apply_action_delivery(delivery, 1, 0)
    sender = worker._controller_sender
    self.assertEqual(sender.config, config)
    snapshot = sender.execution.snapshot(0)
    worker._apply_action_delivery(delivery, 1, 0)
    np.testing.assert_array_equal(snapshot, sender.execution.snapshot(0))
    with self.assertRaisesRegex(ValueError, 'inside a game'):
      worker._apply_action_delivery(InitialAction(request, 1, 0, execution.Config()), 1, 0)
    worker._game_epoch = 2
    worker._last_state.frame = -123
    worker._action_cache.clear()
    worker._apply_action_delivery(InitialAction(request, 2, -123, execution.Config()), 2, -123)
    self.assertIsNone(worker._controller_sender.execution)

  def test_multiprocess_shards_keep_the_same_execution_streams(self):
    cfg = execution.Config(enabled=True)
    players = {p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)}
    kwargs = dict(num_envs=4, players=[players]*4, stage=[melee.Stage.FINAL_DESTINATION]*4,
                  seed_offset=11, controller_nerfs={p: cfg for p in players})
    reference = sim_env.AsyncSimBatchedEnvironment(**kwargs)
    parallel = None
    try:
      parallel = sim_env.MultiprocessSimEnvironment(inner_batch_size=2, **kwargs)
      controls = {p: sim_env.neutral_controllers(4) for p in players}
      rng = np.random.default_rng(91)
      for _ in range(40):
        utils.map_nt(np.testing.assert_array_equal, reference.pop(), parallel.pop())
        for c in controls.values():
          c.main_stick.x[:] = rng.random(4)
          c.main_stick.y[:] = rng.random(4)
          c.buttons.R[:] = rng.integers(0, 2, 4)
        reference.push(controls)
        parallel.push(controls)
      utils.map_nt(np.testing.assert_array_equal, reference.pop(), parallel.pop())
    finally:
      if parallel is not None:
        parallel.stop()
      reference.stop()

  def test_reset_is_owned_by_environment_and_legacy_port_is_exact(self):
    config = execution.Config(enabled=True, shared_delay_probability=1,
                              independent_delay_probability=1)
    env = sim_env.SimBatchedEnvironment(num_envs=2, max_frame_id=1,
                                       controller_nerfs={1: config})
    try:
      controllers = {p: sim_env.neutral_controllers(2) for p in (1, 2)}
      controllers[1].main_stick.x[:] = .7
      controllers[2].main_stick.x[:] = .7
      env.advance(controllers)
      np.testing.assert_array_equal(env._last_controllers[1].main_stick.x, .5)
      np.testing.assert_array_equal(env._last_controllers[2].main_stick.x, controllers[2].main_stick.x)
      env.reset([1])
      np.testing.assert_array_equal(env._execution.states[1]['tick'], [1, 0])
      for _ in range(130):
        reset = env.advance(controllers)
        if reset.any():
          np.testing.assert_array_equal(env._execution.states[1]['tick'][reset], 0)
          np.testing.assert_array_equal(env._last_controllers[1].main_stick.x[reset], .5)
    finally:
      env.stop()

  def test_natural_endgame_replays_intent_and_continues_pending_execution(self):
    cfg = execution.Config(enabled=True, shared_delay_probability=1,
                           independent_delay_probability=1)
    bank = EndgameBank(mp.get_context('spawn'), 1, 32, controller_nerfs=True)
    source = sim_env.SimBatchedEnvironment(num_envs=1,
        players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)},
        scenario=Scenario(type='2v2', name='source', stocks=1, capture=Capture(bank.capacity, bank.prefix)), endgame_bank=bank, frame_buffer_length=16,
        controller_nerfs={p: cfg for p in range(1, 5)})
    receiver = None
    try:
      controls = {p: sim_env.neutral_controllers(1) for p in range(1, 5)}
      controls[2].main_stick.x[:] = 1  # Forces a nontrivial physical-port permutation.
      for t in range(3000):
        controls[1].c_stick.x[:] = .5 + .1 * (t % 4 < 2)
        controls[1].main_stick.y[:] = .5 + (t % 2) / 160
        source.advance(controls)
        if bank.stats()['admitted']:
          break
      self.assertEqual(bank.stats()['admitted'], 1)
      entry = bank.sample(np.random.default_rng(0))
      self.assertTrue(np.any(entry.controllers['players']['c_stick_x'] !=
                             entry.execution.requested['players']['c_stick_x']))
      self.assertTrue(entry.execution.states['pending'].any())
      receiver = sim_env.SimBatchedEnvironment(num_envs=1,
          players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 4)},
          scenario=Scenario(type='2v1', source='source'), endgame_bank=bank, action_delay=3, frame_buffer_length=16,
          controller_nerfs={p: cfg for p in range(1, 4)})
      state = receiver._execution.snapshot(0)
      replay = build_trajectory_buffer(ReplayInputs, 3, 1).slots[0]
      live = {p: sim_env.neutral_controllers(1) for p in range(1, 4)}
      for age in range(bank.prefix):
        receiver.write_replay_inputs(replay)
        expected = sim_env.neutral_controllers(3)
        copy_controller(expected, entry.execution.requested[age]['players'][entry.sources[:3]])
        utils.map_nt(np.testing.assert_array_equal, replay.previous, expected)
        if age + 3 < bank.prefix:
          copy_controller(expected, entry.execution.requested[age + 4]['players'][entry.sources[:3]])
          utils.map_nt(np.testing.assert_array_equal, replay.future, expected)
        receiver.advance(live)
        np.testing.assert_array_equal(receiver._execution.snapshot(0), state)
        np.testing.assert_array_equal(source._env.current_frame, receiver._env.current_frame)
      for t in range(20):
        live[1].main_stick.x[:] = .7 if t % 3 else .5
        live[2].c_stick.y[:] = .6 if t % 2 else .5
        original = {p: sim_env.neutral_controllers(1) for p in range(1, 5)}
        for logical, physical in enumerate(entry.sources[:3], 1):
          original[int(physical) + 1] = live[logical]
        source.advance(original)
        receiver.advance(live)
        np.testing.assert_array_equal(source._env.current_frame, receiver._env.current_frame)
        for logical, physical in enumerate(entry.sources[:3], 1):
          np.testing.assert_array_equal(source._execution.states[int(physical) + 1],
                                        receiver._execution.states[logical])
    finally:
      if receiver is not None:
        receiver.stop()
      source.stop()

  def test_eliminated_enabled_player_does_not_enable_legacy_survivors(self):
    bank = EndgameBank(mp.get_context('spawn'), 1, 16, controller_nerfs=True)
    source = sim_env.SimBatchedEnvironment(num_envs=1,
        players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)},
        scenario=Scenario(type='2v2', name='source', stocks=1, capture=Capture(bank.capacity, bank.prefix)), endgame_bank=bank, frame_buffer_length=16,
        controller_nerfs={2: execution.Config(enabled=True)})
    receiver = None
    try:
      controls = {p: sim_env.neutral_controllers(1) for p in range(1, 5)}
      controls[2].main_stick.x[:] = 1
      for _ in range(3000):
        source.advance(controls)
        if bank.stats()['admitted']:
          break
      self.assertEqual(bank.stats()['admitted'], 1)
      receiver = sim_env.SimBatchedEnvironment(num_envs=1,
          players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 4)},
          scenario=Scenario(type='2v1', source='source'), endgame_bank=bank, action_delay=3, frame_buffer_length=16)
      self.assertIsNone(receiver._execution)
      self.assertIs(receiver._scenario.receiver.requests, receiver._scenario.receiver.controllers)
      np.testing.assert_array_equal(source._env.current_frame, receiver._env.current_frame)
    finally:
      if receiver is not None:
        receiver.stop()
      source.stop()


if __name__ == '__main__':
  unittest.main()
