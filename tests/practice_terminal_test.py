"""Practice cut/result precedence through reward and return calculation."""
import unittest

import jax.numpy as jnp
from melee_sim import dtypes
import numpy as np

from slippi_ai import reward
from slippi_ai.evaluators import GameOutcome
from slippi_ai.jax.rl.return_calibration import Calibration
from slippi_ai.jax.value_function import combat_returns
from slippi_ai.sim_env.observations import OUTCOME_DTYPE, TEAM_IDS, write_outcomes


class PracticeTerminalTest(unittest.TestCase):
  def test_completed_match_overrides_every_practice_reason_and_reset_clears_it(self):
    # Each tuple is (team stocks, match ended, clock ended, adjudicate, result).
    cases = [
        ('bottom_ko', (0, 1), True, False, True, 1),
        ('side_ko', (0, 1), True, False, True, 1),
        ('completed_top_ko', (0, 1), True, False, True, 1),
        ('pending_top_ko', (1, 1), False, False, True, None),
        ('nonfinal_ko', (2, 1), False, False, True, None),
        ('escape_and_attacker_out', (1, 0), True, False, True, 0),
        ('both_teams_out', (0, 0), True, False, True, .5),
        ('draw_and_clock', (0, 0), True, True, True, .5),
        ('drill_timeout', (1, 1), False, False, True, None),
        ('clock_and_cut', (1, 2), False, True, True, 1),
        ('unadjudicated_clock', (1, 2), False, True, False, None),
        ('natural_result_and_clock', (1, 0), True, True, True, 0),
    ]
    for count in (2, 3, 4):
      for name, stocks, ended, clock, adjudicate, winner in cases:
        with self.subTest(players=count, ending=name):
          frame = np.zeros(1, dtypes.gamestate_dtype())
          frame['slots']['source_player'] = 255
          for p, team in enumerate(TEAM_IDS[count]):
            frame['slots'][0, p]['source_player'] = p
            frame['slots'][0, p]['stocks'] = stocks[team]
          flags = np.zeros(1, dtypes.terminal_dtype())
          flags['done'] = flags['truncated'] = True
          flags['match_ended'] = ended
          flags['max_frame_reached'] = clock
          output = np.zeros(count, OUTCOME_DTYPE)
          write_outcomes(frame, flags, [False], output, count, slice(None), adjudicate)
          np.testing.assert_array_equal(output['terminal'], winner is not None)
          np.testing.assert_array_equal(output['truncated'], winner is None)
          expected = np.full(count, .5) if winner == .5 else np.array(TEAM_IDS[count]) == winner
          if winner is not None:
            np.testing.assert_array_equal(output['result'], expected)
          # Replay the boundary into the real native reward kernel and returns.
          terminal = np.zeros((3, count), bool)
          cut = np.zeros_like(terminal)
          terminal[1] = output['terminal']; cut[1] = output['truncated']
          result = np.zeros((3, count)); result[1] = output['result']
          resetting = np.zeros_like(terminal); resetting[2] = True
          frames = np.zeros((3, count), reward.native_reward.FRAME_DTYPE)
          frames['is_resetting'][2] = True
          rewards = reward.native_reward.compute(frames, stock_scale=0,
              damage_ratio=0, win_reward=5, results=result, terminal=terminal)
          np.testing.assert_array_equal(rewards[1], 0)
          target = 0 if winner is None else 10 * expected - 5
          np.testing.assert_array_equal(rewards[0], target)
          values = jnp.full((3, count), 123.)
          values = values.at[1].set(17.)
          discounts = jnp.ones((2, count)).at[1].set(0.)
          returns = combat_returns(jnp.asarray(rewards), discounts, values,
                                   GameOutcome(result, terminal, cut))
          np.testing.assert_array_equal(returns[0], 17 if winner is None else target)
          np.testing.assert_array_equal(returns[1], 17 if winner is None else 0)
          write_outcomes(frame, flags, [True], output, count, slice(None), adjudicate)
          self.assertFalse(output['terminal'].any() or output['truncated'].any())

  def test_terminal_role_calibration_scores_previous_frame_and_excludes_cuts(self):
    # Include a true match, a practice cut, a reset and an invalid value row.
    monitor = Calibration(['practice'] * 6, ages=(), practice_roles=[0, 1, -1, 1, 1, 1])
    term = np.zeros((2, 6), bool); term[1] = [1, 1, 1, 0, 1, 1]
    cut = np.zeros_like(term); cut[1, 3] = True
    reset = np.zeros_like(term); reset[1, 4] = True
    valid = np.ones((1, 6), bool); valid[0, 5] = False
    monitor.update(np.array([[-4., 3., 99., 99., 99., 99.]]),
        np.array([[-5., 5., 5., 0., 0., 5.]]),
        GameOutcome(np.zeros((2, 6)), term, cut), reset, valid, 1., 0)
    stats = monitor.flush()
    self.assertEqual(set(stats), {'practice_terminal/defender', 'practice_terminal/attacker'})
    for role, prediction, mae in [('defender', -4., 1.), ('attacker', 3., 2.)]:
      row = stats['practice_terminal/' + role]
      self.assertEqual(row['count'], 1)
      self.assertEqual(row['target_mean'] + row['bias'], prediction)
      self.assertEqual(row['mae'], mae)
    self.assertEqual(monitor.flush(), {})


if __name__ == '__main__':
  unittest.main()
