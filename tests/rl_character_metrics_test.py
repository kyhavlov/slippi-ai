"""Tests for V73's full-game statistics. No rollouts or checkpoints needed."""
import unittest

import jax
import melee
import numpy as np

from slippi_ai.jax.rl import character_metrics as stats
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.scenarios import Scenario


FOX = melee.Character.FOX.value
MARTH = melee.Character.MARTH.value
PEACH = melee.Character.PEACH.value


class CharacterMetricsTest(unittest.TestCase):
  def setUp(self):
    self.layout = Layout([
        Scenario('1v1', name='a', policies=('opponent', 'main')),
        Scenario('2v2', name='b', policies=('main',) * 4),
        Scenario('combo', name='practice'),
        Scenario('2v2', name='c', policies=('main', 'opponent', 'opponent', 'main')),
    ], [1] * 4)
    self.report = stats.CharacterMetrics(self.layout)

  def test_policy_frames_and_resets(self):
    # Same seat changes character after a reset. Only valid actions in
    # partial chunks count. The third seat is a practice drill.
    ids = np.array([[0, 1, 2, 3]] * 2)
    char = np.array([[FOX, FOX, PEACH, MARTH], [MARTH, FOX, FOX, MARTH]], np.uint8)
    slots = np.ones((2, 4, 4), bool)
    slots[0, 1:, 0] = False
    slots[0, :, 3] = False
    slots[1, 2:, 1] = False
    kl = np.array([[1., 3., 9., 0.], [2., 6., 4., 2.]]) * slots.mean(1)
    entropy = 2 * kl
    modes = stats.scenario_modes(self.layout)
    totals = jax.jit(stats.policy_sums)(modes, ids, char, np.ones_like(char), slots, kl, entropy)
    self.report.sums += np.asarray(totals)
    self.report.sums += np.asarray(totals)
    data = self.report.flush()
    self.assertEqual(data['1v1']['fox'], dict(frames=2, exposure=.2, teacher_kl=1., entropy=2.))
    self.assertEqual(data['1v1']['marth']['frames'], 8)
    self.assertEqual(data['2v2']['fox'], dict(frames=12, exposure=.6, teacher_kl=4., entropy=8.))
    self.assertEqual(data['2v2']['marth']['frames'], 8)
    self.assertNotIn('peach', data['2v2'])
    self.assertEqual(self.report.flush(), {})

  def test_no_stock_decisions_do_not_look_like_mario(self):
    modes = stats.scenario_modes(self.layout)
    chars = np.full((1, 2), melee.Character.MARIO.value, np.uint8)
    ids = np.ones_like(chars)
    slots = np.ones((1, 4, 2), bool)
    self.report.sums += np.asarray(stats.policy_sums(
        modes, ids, chars, np.array([[0, 1]]), slots,
        np.array([[.5, .25]]), np.ones_like(chars)))
    data = self.report.flush()['2v2']
    self.assertEqual(data['no_stock']['teacher_kl'], .5)
    self.assertEqual(data['mario']['teacher_kl'], .25)
    self.assertEqual(data['mario']['exposure'], .5)

  def test_wins_by_learner_seat_and_opponent(self):
    def row(name, chars, winner, stocks):
      return dict(scenario=name, assigned_characters=chars, winner_team=winner,
                  team_stocks=stocks)

    self.report.games([
        row('a', [FOX, MARTH], 1, [0, 2]),
        row('b', [FOX, PEACH, MARTH, FOX], 0, [1, 0]),
        dict(scenario='practice'),
        row('c', [FOX, PEACH, PEACH, MARTH], 1, [0, 3]),
    ])
    self.report.games([row('c', [FOX, PEACH, PEACH, MARTH], None, [1, 1])])
    out = self.report.flush()
    self.assertNotIn('fox', out['1v1'])
    self.assertEqual(out['1v1']['marth']['pool'], dict(seats=1, win_rate=1., stock_margin=2.))
    self.assertNotIn('pool', out['2v2']['peach'])
    self.assertEqual(out['2v2']['fox']['self'], dict(seats=2, win_rate=1., stock_margin=1.))
    self.assertEqual(out['2v2']['marth']['self'], dict(seats=1, win_rate=0., stock_margin=-1.))
    self.assertEqual(out['2v2']['fox']['pool'], dict(seats=2, win_rate=.25, stock_margin=-1.5))
    self.assertEqual(self.report.flush(), {})
