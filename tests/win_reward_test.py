import dataclasses
import unittest
from unittest import mock

import jax.numpy as jnp
import melee
import numpy as np

from slippi_ai.sim_env.scenarios import Scenario

from slippi_ai import dolphin, reward, sim_env
from slippi_ai.evaluators import GameOutcome, Trajectory
from slippi_ai.jax.rl import learner
from slippi_ai.jax.rl.return_calibration import Calibration
from slippi_ai.sim_env.observations import timeout_winners, OUTCOME_DTYPE
from slippi_ai.sim_env.observations import _slots_by_source


class WinRewardTest(unittest.TestCase):
  def test_stock_damage_and_terminal_win_are_independent(self):
    frames = np.zeros((4, 2), dtype=reward.native_reward.FRAME_DTYPE)
    for p in (0, 2):
      frames['players'][:, :, p]['present'] = 1
      frames['players'][:, :, p]['stocks'] = 1
      frames['players'][:, :, p]['team'] = p // 2
      frames['players'][:, :, p]['action'] = 14
    frames['players'][1:, :, 2]['percent'] = 40
    frames['players'][2:, :, 2]['action'] = 0
    result = np.ones((4, 2), np.float32)
    result[:, 1] = 0
    terminal = np.zeros((4, 2), bool)
    terminal[2:] = True  # Reset transition must not duplicate a terminal reward.
    resets = np.zeros((4, 2), bool)
    resets[3] = True
    t = Trajectory(states=(), name=(), actions=(), rewards=(), initial_state=(),
        delayed_actions=[], is_resetting=resets, reward_data=frames,
        outcome=GameOutcome(result, terminal, np.zeros_like(terminal)))
    config = reward.RewardConfig(damage_ratio=.0025)
    base = learner.update_rewards(t, config).rewards
    actual = learner.update_rewards(t, dataclasses.replace(config, damage_ratio=0, win_reward=5)).rewards
    np.testing.assert_allclose(base[0], [.1, .1])
    np.testing.assert_allclose(actual[0], 0)
    np.testing.assert_allclose(actual[1], [6, -4])
    np.testing.assert_allclose(actual[2], 0)
    np.testing.assert_allclose(learner.update_rewards(t, dataclasses.replace(config, stock_scale=0,
        damage_ratio=.00125, win_reward=0)).rewards[0], [.05, .05])

  def test_timeout_rules_use_live_team_size_percent_and_physical_port(self):
    for count in (2, 3, 4):
      with self.subTest(count=count):
        env = sim_env.SimBatchedEnvironment(4,
            {p: dolphin.AI(melee.Character.FOX) for p in range(1, count + 1)},
            scenario=Scenario(type={2:'1v1',3:'2v1',4:'2v2'}[count], stocks=1, adjudicate_timeouts=True))
        try:
          slots = env._env.current_frame['slots']
          slots[:, :count]['percent'] = 10
          slots[:, :count]['stocks'] = 1
          players = _slots_by_source(slots, count)
          if count == 2:
            slots[1, 1]['stocks'] = 2
            slots[2, 0]['percent'] = 10.25
            expected = [0, 1, 1, 0]
          elif count == 3:
            slots[:, 0]['stocks'] = 4
            expected = [1, 1, 1, 1]
          else:
            players[0][1]['stocks'] = 0  # 2v1 overrides the other team's extra stocks.
            players[3][1]['stocks'] = 4
            players[0][2]['percent'] = 11
            players[3][3]['stocks'] = 2
            expected = [0, 1, 1, 0]
          np.testing.assert_array_equal(timeout_winners(env._env.current_frame, count), expected)
          env.last_step_info.terminal['done'] = 1
          env.last_step_info.terminal['max_frame_reached'] = 1
          output = np.zeros(count * 4, OUTCOME_DTYPE)
          env.write_outcomes(output, np.zeros(4, bool))
          self.assertTrue(output['terminal'].all())
          self.assertFalse(output['truncated'].any())
        finally:
          env.stop()

  def test_calibration_uses_real_returns_and_discards_censored_games(self):
    result = np.zeros((5, 2), np.float32)
    terminal, truncated = np.zeros((5, 2), bool), np.zeros((5, 2), bool)
    terminal[2, 0] = terminal[4, 0] = True
    truncated[2, 1] = True
    resets = np.zeros((5, 2), bool)
    resets[0] = resets[3] = True
    outcome = GameOutcome(result, terminal, truncated)
    rewards = np.array([[2, 1], [4, 1], [999, 999], [8, 8.]])
    predictions = np.array([[3, 7], [0, 0], [0, 0], [8, 9.]])
    valid = np.ones((4, 2), bool)
    whole = Calibration(['1v1', 'combo'], ages=(0,))
    split = Calibration(['1v1', 'combo'], ages=(0,))
    whole.update(predictions, rewards, outcome, resets, valid, .5, 0)
    for start, stop in ((0, 2), (2, 4)):
      split.update(predictions[start:stop], rewards[start:stop],
          GameOutcome(*(x[start:stop + 1] for x in outcome[:3])),
          resets[start:stop + 1], valid[start:stop], .5, 0)
    stats = whole.flush()
    self.assertEqual(stats, split.flush())
    self.assertEqual(set(stats), {'1v1/age_0/batch_000000'})
    measured = stats['1v1/age_0/batch_000000']
    self.assertEqual(measured['count'], 2)
    self.assertEqual(measured['mse'], .5)
    self.assertEqual(measured['zero_mse'], 40)

  def test_calibration_groups_completed_returns_by_forecast_character_and_clock(self):
    monitor = Calibration(['1v1', '1v1', 'combo'], ages=(0,))
    terminal = np.zeros((3, 3), bool)
    terminal[-1, :2] = True
    truncated = np.zeros_like(terminal)
    truncated[-1, 2] = True
    resets = np.zeros_like(terminal)
    resets[0] = True
    games = mock.Mock()
    games.p0.character = np.tile([melee.Character.FOX.value,
        melee.Character.PEACH.value, melee.Character.MARTH.value], (3, 1))
    games.match_time = np.tile([.1, .8, .5], (3, 1))
    monitor.update(np.zeros((2, 3)), np.array([[0, 0, 0], [5, 0, 99]]),
        GameOutcome(np.zeros((3, 3)), terminal, truncated), resets,
        np.ones((2, 3), bool), 1, 0, games)
    stats = monitor.flush()
    self.assertEqual(stats['1v1/character_fox/clock_quarter_0']['target_mean'], 5)
    self.assertEqual(stats['1v1/character_peach/clock_quarter_3']['target_mean'], 0)
    self.assertEqual(stats['1v1/age_0/batch_000000']['count'], 2)
    self.assertFalse(any(key.startswith('combo/') for key in stats))

  def test_combo_ko_cuts_at_death_entry_and_resets_on_the_following_frame(self):
    env = sim_env.SimBatchedEnvironment(3,
        {p: dolphin.AI(melee.Character.FOX) for p in (1, 2, 3)},
        stocks=1, scenario=Scenario(type='combo'))
    try:
      controls = {p: sim_env.neutral_controllers(3) for p in (1, 2, 3)}
      env.advance(controls)
      practice = env._scenario.practice
      terminal = env.last_step_info.terminal.copy()
      terminal['done'] = True
      terminal['match_ended'] = False
      practice.status['end_reason'] = 1
      env._env.current_frame['slots'][:, 0]['action_id'] = [0, 1, 3]
      with mock.patch('slippi_ai.sim_env.practice.native_scenarios.status'):
        done, rows = practice.finish_step(env._env, np.ones(3, bool), terminal, env.episode_ids)
      np.testing.assert_array_equal(done, [0, 1, 2])
      self.assertTrue(all(row['ko'] for row in rows))
      self.assertEqual([row['ko_direction'] for row in rows], ['bottom', 'side', 'top'])
      env._env.truncate(done)
      env.last_step_info.terminal['done'][done] = True
      output = np.zeros(9, OUTCOME_DTYPE)
      env.write_outcomes(output, np.zeros(3, bool))
      self.assertTrue(output['truncated'].all())
      self.assertFalse(output['terminal'].any())
      self.assertFalse(output['episode_terminal'].any())
      reset = env.advance(controls)
      self.assertTrue(reset.all())
      env.write_outcomes(output, reset)
      self.assertFalse(output['terminal'].any())
      self.assertFalse(output['truncated'].any())
    finally:
      env.stop()

  def test_ko_cut_keeps_stock_reward_and_bootstrap_without_terminal_win(self):
    from slippi_ai.jax.value_function import combat_returns
    frames = np.zeros((4, 1), dtype=reward.native_reward.FRAME_DTYPE)
    for p in (0, 2):
      frames['players'][:, :, p]['present'] = 1
      frames['players'][:, :, p]['stocks'] = 1
      frames['players'][:, :, p]['team'] = p // 2
      frames['players'][:, :, p]['action'] = 14
    cut = np.zeros((4, 1), bool)
    cut[1] = True
    resets = np.zeros_like(cut)
    resets[2] = True
    frames['is_resetting'][2] = True
    trajectory = Trajectory(states=(), name=(), actions=(), rewards=(), initial_state=(),
        delayed_actions=[], is_resetting=resets, reward_data=frames,
        outcome=GameOutcome(np.ones((4, 1)), np.zeros_like(cut), cut))
    for action in (0, 1, 3, 4):
      with self.subTest(death_action=action):
        frames['players'][1, :, 2]['action'] = action
        changed = learner.update_rewards(trajectory, reward.RewardConfig(win_reward=5))
        np.testing.assert_array_equal(changed.rewards[:, 0], [1, 0, 0])
        values = jnp.array([[0.], [4.], [999.], [0.]])
        discounts = jnp.array([[.5], [0.], [.5]])
        targets = combat_returns(changed.rewards, discounts, values, trajectory.outcome)
        np.testing.assert_array_equal(targets[:, 0], [3, 4, 0])


if __name__ == '__main__':
  unittest.main()
