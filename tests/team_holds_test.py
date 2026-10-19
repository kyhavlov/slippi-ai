import unittest
from types import SimpleNamespace

import numpy as np

from slippi_ai.sim_env import team_holds
from slippi_ai.sim_env.practice import Metrics as PracticeMetrics


class TrackerTest(unittest.TestCase):
  def setUp(self):
    self.slots = np.zeros((2, 4), dtype=[('stocks', 'u1'), ('action_id', 'u2'),
        ('char_id', 'u1'), ('action_frame', 'f4'), ('hitlag', 'f4')])
    self.slots['stocks'] = 1
    self.slots['action_id'] = 14
    self.slots['char_id'] = 9
    self.slots[0, 1]['char_id'] = self.slots[1, 3]['char_id'] = 18
    self.slots[0, 2]['char_id'] = self.slots[1, 0]['char_id'] = 1
    self.slots[0, 1]['action_id'] = self.slots[1, 3]['action_id'] = 216
    self.holders = np.full((2, 4), -1, np.int8)
    self.holders[0, 0] = 1
    self.holders[1, 1] = 3
    self.actions = np.zeros((2, 4), dtype=[('buttons', [('A', '?')])])
    self.tracker = team_holds.Tracker(2, (0, 1, 1, 0))
    self.step(active=False, reset=True)

  def step(self, active=True, reset=False, terminal=False):
    return self.tracker.step(self.slots, self.holders, self.actions,
        np.full(2, active), np.full(2, reset), np.full(2, terminal))

  def charge(self, frames=2):
    self.slots[0, 2]['action_id'] = self.slots[1, 0]['action_id'] = 63
    self.slots[0, 2]['action_frame'] = self.slots[1, 0]['action_frame'] = 3
    self.actions['buttons']['A'] = True
    self.step()
    for _ in range(frames):
      self.step()

  def release(self):
    self.slots[0, 1]['action_id'] = self.slots[1, 3]['action_id'] = 219
    return self.step()

  def test_count_once_per_hold_across_pummels_and_both_teams(self):
    self.charge()
    self.slots[0, 1]['action_id'] = self.slots[1, 3]['action_id'] = 217
    self.step()
    counts = self.release()
    np.testing.assert_array_equal(counts[:, :, :3], 1)
    np.testing.assert_array_equal(counts[:, :, 4], 1)
    self.assertGreater(counts[0, 0, 3], 2)
    np.testing.assert_array_equal(self.step(), 0)

  def test_hitlag_and_unheld_animation_plateaus_are_not_charging(self):
    self.slots[0, 2]['hitlag'] = 3
    self.slots[1, 0]['hitlag'] = 3
    self.charge(frames=5)
    np.testing.assert_array_equal(self.release()[:, :, 1], 0)

  def test_one_charge_frame_and_released_a_do_not_qualify(self):
    self.charge(frames=1)
    self.actions['buttons']['A'] = False
    self.step()
    self.step()
    np.testing.assert_array_equal(self.release()[:, :, 1], 0)

  def test_reset_closes_old_hold_and_does_not_reuse_charge(self):
    self.charge()
    first = self.step(active=False, reset=True)
    np.testing.assert_array_equal(first[:, :, 1], 1)
    np.testing.assert_array_equal(first[:, :, 4], 0)
    self.actions['buttons']['A'] = False
    second = self.release()
    np.testing.assert_array_equal(second[:, :, 0], 1)
    np.testing.assert_array_equal(second[:, :, 1], 0)

  def test_inactive_simulation_does_not_accumulate_charge(self):
    self.charge(frames=1)
    for _ in range(6):
      self.step(active=False)
    np.testing.assert_array_equal(self.release()[:, :, 1], 0)

  def test_no_fox_opportunity_is_not_counted(self):
    tracker = team_holds.Tracker(2, (0, 1, 1, 0))
    self.slots['char_id'] = 9
    tracker.step(self.slots, self.holders, self.actions,
        np.ones(2, bool), np.ones(2, bool), np.zeros(2, bool))
    self.holders[:] = -1
    np.testing.assert_array_equal(tracker.step(self.slots, self.holders, self.actions,
        np.ones(2, bool), np.zeros(2, bool), np.zeros(2, bool)), 0)

  def test_terminal_hold_is_closed_once(self):
    self.charge()
    result = self.step(terminal=True)
    np.testing.assert_array_equal(result[:, :, 1], 1)
    np.testing.assert_array_equal(self.step(active=False, reset=True), 0)


class MetricsTest(unittest.TestCase):
  def test_scope_deduplication_and_interval_denominators(self):
    metrics = team_holds.Metrics()
    counts = np.array([[4, 1, 2, 240, 2], [2, 1, 2, 140, 0]], np.uint64)
    doubles = SimpleNamespace(name='2v2', scenario=SimpleNamespace(type='2v2'))
    metrics.record(doubles, counts)
    frozen = SimpleNamespace(name='combo_frozen', scenario=SimpleNamespace(type='combo'))
    metrics.record(frozen, counts * 2)
    result = metrics.flush()
    self.assertEqual(result['all']['holds'], 12)
    self.assertEqual(result['2v2']['holds'], 4)
    self.assertEqual(result['combo']['holds'], 8)
    self.assertEqual(result['combo_frozen']['marth']['charge_rate'], .5)
    self.assertEqual(result['all']['charge_rate'], .25)
    self.assertNotIn('charge_rate', metrics.flush()['all'])
    self.assertNotIn('charge_rate', metrics.counters()['all'])
    self.assertEqual(metrics.summary()['all']['holds'], 12)

  def test_combined_combo_rate_pools_attempts(self):
    metrics = PracticeMetrics()
    common = dict(defender=9, start_percent=60, attackers=[18, 1], added_damage=20,
                  ko_direction='top', frames=100, end_reason='ko')
    metrics.record([dict(common, ko=True, defender_policy='learning') for _ in range(3)] +
                   [dict(common, ko=False, defender_policy='imitation', end_reason='air_escape')])
    self.assertEqual(metrics.flush()['all']['ko_rate'], .75)


if __name__ == '__main__':
  unittest.main()
