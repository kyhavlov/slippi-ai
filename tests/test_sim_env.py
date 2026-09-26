import unittest
from unittest import mock
import queue

import melee
import numpy as np

from slippi_ai import dolphin, sim_env, utils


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


if __name__ == '__main__':
  unittest.main()
