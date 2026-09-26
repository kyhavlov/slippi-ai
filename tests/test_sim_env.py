import unittest
from unittest import mock
import queue

import melee
from melee_sim import dtypes
import numpy as np

from slippi_ai import controller_nerfs, dolphin, sim_env, utils


class SimEnvTest(unittest.TestCase):
  def test_default_league_stages_are_valid_for_doubles(self):
    from scripts.checkpoint_league import STAGES

    stages = tuple(melee.Stage[name.upper()] for name in STAGES.split(','))
    self.assertEqual(set(stages), set(sim_env.DOUBLES_STAGES))
    players = {p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)}
    env = sim_env.SimBatchedEnvironment(len(stages), players=players, stage=stages)
    try:
      np.testing.assert_array_equal(env.stages, stages)
    finally:
      env.stop()

  def test_fountain_is_singles_only_for_regular_games_and_combo_practice(self):
    from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker

    for count, combo in ((3, False), (3, True), (4, False)):
      players = {p: dolphin.AI(melee.Character.FOX) for p in range(1, count + 1)}
      with self.subTest(players=count, combo=combo):
        with self.assertRaisesRegex(ValueError, 'Fountain of Dreams is only available for 1v1'):
          sim_env.SimBatchedEnvironment(num_envs=1, players=players,
              stage=melee.Stage.FOUNTAIN_OF_DREAMS, stocks=1, combo_practice=combo)
        with self.assertRaisesRegex(ValueError, 'Fountain of Dreams is only available for 1v1'):
          JaxSimRolloutWorker(agent_kwargs={}, num_envs=1, rollout_length=80,
              dolphin_kwargs=dict(players=players, stage=melee.Stage.FOUNTAIN_OF_DREAMS),
              combo_practice=combo)

    env = sim_env.SimBatchedEnvironment(num_envs=1, stage=melee.Stage.FOUNTAIN_OF_DREAMS)
    try:
      env.write_current_game(env.game_batch_buffers)
      np.testing.assert_array_equal(env.game_batch_buffers.game.stage,
                                    melee.Stage.FOUNTAIN_OF_DREAMS.value)
    finally:
      env.stop()

  def test_completed_records_wait_for_published_feeder_messages(self):
    env = sim_env.MultiprocessSimEnvironment.__new__(sim_env.MultiprocessSimEnvironment)
    env._completed_counts = [2]
    env._completed_received = 0
    records = [{'env_id': 0}, {'env_id': 1}]
    env._completed_queue = mock.Mock()
    env._completed_queue.get.side_effect = [queue.Empty, records]
    env._completed_queue.get_nowait.side_effect = queue.Empty
    env._check_worker_errors = mock.Mock()
    self.assertEqual(env.pop_completed_games(), records)
    self.assertEqual(env._completed_received, 2)
    env._check_worker_errors.assert_called_once_with()
    self.assertEqual(env.pop_completed_games(), [])
    self.assertEqual(env._completed_queue.get.call_count, 2)

  def test_singles_sentinels_and_doubles_perspectives(self):
    characters = (melee.Character.FOX, melee.Character.FALCO,
                  melee.Character.MARTH, melee.Character.SHEIK)
    for count in (2, 4):
      env = sim_env.SimBatchedEnvironment(
          num_envs=2, players={port: dolphin.AI(characters[port - 1])
                              for port in range(1, count + 1)})
      try:
        env.write_current_game(env.game_batch_buffers)
        batch = env.game_batch_buffers.game
        self.assertEqual(batch.p0.character.shape, (2 * count,))
        np.testing.assert_array_equal(batch.p0.character[::2],
                                      [c.value for c in characters[:count]])
        np.testing.assert_array_equal(batch.is_teams, count == 4)
        if count == 2:
          self.assertTrue(batch.p1.is_dead.all())
          self.assertTrue(batch.p3.is_dead.all())
          self.assertTrue((batch.p1.stocks_left == 0).all())
          np.testing.assert_array_equal(batch.p2.character[::2],
                                        [characters[1].value, characters[0].value])
        else:
          np.testing.assert_array_equal(batch.p1.character[::2],
                                        [characters[i].value for i in (3, 2, 1, 0)])
          np.testing.assert_array_equal(batch.p2.character[::2],
                                        [characters[i].value for i in (1, 0, 0, 1)])
        for port, game in env.current_state().gamestates.items():
          view = utils.map_nt(lambda x: x[(port - 1) * 2:port * 2], batch)
          utils.map_nt(np.testing.assert_array_equal, view, game)
      finally:
        env.stop()

  def test_terminal_frame_precedes_reset(self):
    env = sim_env.SimBatchedEnvironment(num_envs=1, max_frame_id=1, collect_combat_stats=True)
    controllers = {port: sim_env.neutral_controllers(1) for port in (1, 2)}
    try:
      for _ in range(124):
        self.assertFalse(env.advance(controllers).any())
      self.assertTrue(env.last_step_info.terminal['done'].all())
      self.assertEqual(env._env.current_frame['frame_id'][0], 1)
      completed = env.pop_completed_games()
      self.assertEqual(len(completed), 1)
      self.assertEqual(completed[0]['episode_id'], 0)
      self.assertEqual(len(completed[0]['combat']), 2)
      self.assertTrue(all(value == 0 for player in completed[0]['combat'] for value in player.values()))
      self.assertTrue(env.advance(controllers).all())
      self.assertEqual(env._env.current_frame['frame_id'][0], -123)
      self.assertEqual(env.episode_ids[0], 1)
      self.assertEqual(env.pop_completed_games(), [])
    finally:
      env.stop()

  def test_multiprocess_matches_single_process_across_resets(self):
    players = [{port: dolphin.AI(melee.Character.FOX) for port in (1, 2, 3, 4)}] * 4
    stages = [melee.Stage.BATTLEFIELD] * 4
    kwargs = dict(num_envs=4, players=players, stage=stages,
                  frame_buffer_length=16, runahead=2, max_frame_id=1,
                  seed_offset=17)
    single = sim_env.AsyncSimBatchedEnvironment(**kwargs)
    multi = None
    try:
      multi = sim_env.MultiprocessSimEnvironment(inner_batch_size=2, **kwargs)
      for _ in range(260):
        expected, actual = single.pop(), multi.pop()
        utils.map_nt(np.testing.assert_array_equal, expected, actual)
        np.testing.assert_array_equal(single.reward_data, multi.reward_data)
        np.testing.assert_array_equal(single.outcome, multi.outcome)
        controllers = {port: sim_env.neutral_controllers(4) for port in (1, 2, 3, 4)}
        single.push(controllers)
        multi.push(controllers)
    finally:
      single.stop()
      if multi is not None:
        multi.stop()

  def test_worker_exit_is_reported(self):
    env = sim_env.MultiprocessSimEnvironment(
        num_envs=2, inner_batch_size=1, frame_buffer_length=16, runahead=2,
        players=[{1: dolphin.AI(), 2: dolphin.AI()}] * 2,
        stage=[melee.Stage.FINAL_DESTINATION] * 2)
    try:
      env.pop()
      env._processes[0].terminate()
      env._processes[0].join(timeout=5)
      with self.assertRaisesRegex(RuntimeError, 'exited with code'):
        env._wait_obs_written(1, clear=True)
    finally:
      env.stop()

  def test_stock_stealing_waits_pulses_and_resets_per_lane(self):
    env = sim_env.SimBatchedEnvironment(4, players={
        p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)}, stocks=2)
    try:
      slots = env._env.current_frame['slots']
      for lane, source in enumerate(range(4)):
        slots['stocks'][lane, slots['source_player'][lane] == source] = 0
        slots['present'][lane, slots['source_player'][lane] == source] = 0
      # Lane 1 has only one teammate stock; enemies still have two.
      slots['stocks'][1, slots['source_player'][1] == 2] = 1
      env._env._step_mask = np.array([True, True, False, False])
      def inputs():
        raw = env._env._inputs_for_frame(0)
        return (dtypes.view_raw(raw, dtypes.input_dtype())['players']['buttons'] & 0x1000) != 0
      for _ in range(119):
        self.assertFalse(inputs().any())
      expected = np.zeros((4, 4), bool)
      expected[0, 0] = True
      np.testing.assert_array_equal(inputs(), expected)
      self.assertFalse(inputs().any())
      np.testing.assert_array_equal(inputs(), expected)
      np.testing.assert_array_equal(env._env._dead_frames[2:], 0)
      env.reset([0])
      np.testing.assert_array_equal(env._env._dead_frames[0], 0)
      self.assertFalse(env._env._pressed[0].any())
      # A donor becoming eligible after the wait should trigger immediately.
      slots['stocks'][1, slots['source_player'][1] == 2] = 2
      expected[:] = False
      expected[1, 1] = True
      np.testing.assert_array_equal(inputs(), expected)
      slots['stocks'][1, slots['source_player'][1] == 1] = 1
      self.assertFalse(inputs().any())
      np.testing.assert_array_equal(env._env._dead_frames[1], 0)
    finally:
      env.stop()

  def test_stock_stealing_matches_multiprocess_for_every_teammate(self):
    for count, recipients in ((4, (1, 2, 3, 4)), (3, (2, 3))):
      with self.subTest(players=count):
        n = len(recipients)
        players = {p: dolphin.AI(melee.Character.FOX) for p in range(1, count + 1)}
        kwargs = dict(num_envs=n, players=[players]*n, stocks=2,
            stage=[melee.Stage.FINAL_DESTINATION]*n, frame_buffer_length=16,
            runahead=2, seed_offset=17,
            controller_nerfs={p: controller_nerfs.Config(enabled=True) for p in players})
        single = sim_env.AsyncSimBatchedEnvironment(**kwargs)
        multi = None
        try:
          multi = sim_env.MultiprocessSimEnvironment(inner_batch_size=2, **kwargs)
          controls = {p: sim_env.neutral_controllers(n) for p in players}
          for lane, port in enumerate(recipients):
            controls[port].main_stick.x[lane] = 0
          deaths, shares = {}, {}
          for tick in range(1000):
            expected, actual = single.pop(), multi.pop()
            utils.map_nt(np.testing.assert_array_equal, expected, actual)
            np.testing.assert_array_equal(single.reward_data, multi.reward_data)
            np.testing.assert_array_equal(single.outcome, multi.outcome)
            for lane, port in enumerate(recipients):
              row = (port - 1)*n + lane
              stock = int(expected.game.p0.stocks_left[row])
              if stock == 0:
                deaths.setdefault(lane, tick)
              elif lane in deaths and lane not in shares:
                self.assertEqual(stock, 1)
                self.assertEqual(int(expected.game.p1.stocks_left[row]), 1)
                self.assertEqual(tick - deaths[lane], 120)
                shares[lane] = tick
                controls[port].main_stick.x[lane] = .5
            if len(shares) == n:
              break
            single.push(controls)
            multi.push(controls)
          self.assertEqual(len(shares), n)
        finally:
          single.stop()
          if multi is not None:
            multi.stop()


if __name__ == '__main__':
  unittest.main()
