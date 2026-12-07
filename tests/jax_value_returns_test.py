import unittest

import jax.numpy as jnp
import numpy as np

from slippi_ai.corpus_data import discounted_targets
from slippi_ai.evaluators import GameOutcome
from slippi_ai.jax.value_function import combat_returns


class ValueReturnsTest(unittest.TestCase):
  def outcome(self, terminal=(), truncated=()):
    result = np.zeros((5, 1))
    term, cut = np.zeros_like(result, bool), np.zeros_like(result, bool)
    term[list(terminal)] = True
    cut[list(truncated)] = True
    return GameOutcome(result, term, cut)


  def test_interior_cut_bootstraps_final_state_without_next_episode_reward(self):
    targets = combat_returns(jnp.array([[2.], [3.], [999.], [5.]]),
        jnp.array([[.5], [.5], [0.], [.5]]), jnp.array([[10.], [20.], [40.], [1.], [8.]]),
        self.outcome(truncated=(2,)))
    np.testing.assert_allclose(targets[:, 0], [13.5, 23, 40, 9])


  def test_final_cut_bootstraps_but_true_game_end_keeps_only_incoming_reward(self):
    rewards = jnp.ones((4, 1))
    discounts = jnp.full((4, 1), .5)
    values = jnp.full((5, 1), 10.)
    cut = combat_returns(rewards, discounts, values, self.outcome(truncated=(4,)))
    terminal = combat_returns(rewards, discounts, values, self.outcome(terminal=(4,)))
    self.assertEqual(float(cut[-1, 0]), 6)
    self.assertEqual(float(terminal[-1, 0]), 1)

  def test_combo_cut_at_rollout_boundary_matches_unsplit_return(self):
    rewards = jnp.array([[1.], [2.], [999.], [4.]])
    discounts = jnp.array([[.5], [.5], [0.], [.5]])
    values = jnp.array([[10.], [20.], [40.], [9999.], [8.]])
    cut = self.outcome(truncated=(2,))
    for terminal in (False, True):
      with self.subTest(terminal=terminal):
        ended = np.zeros((5, 1), bool)
        ended[2] = terminal
        outcome = cut._replace(episode_terminal=ended)
        complete = combat_returns(rewards, discounts, values, outcome)
        first = combat_returns(rewards[:2], discounts[:2], values[:3],
                               GameOutcome(*(x[:3] for x in outcome)))
        following = combat_returns(rewards[2:], discounts[2:], values[2:],
                                   GameOutcome(*(x[2:] for x in outcome)))
        np.testing.assert_array_equal(first, complete[:2])
        np.testing.assert_array_equal(following, complete[2:])
        self.assertEqual(float(first[-1, 0]), 2 if terminal else 22)
        self.assertEqual(float(following[0, 0]), 0 if terminal else 40)

  def test_recorded_terminal_reward_is_discounted_once_across_window_boundaries(self):
    discount = 0.5 ** (1 / 480)
    rewards = np.zeros(961, np.float32)
    rewards[480] = 1
    wins = discounted_targets(rewards, discount, 1, 961, 5)
    losses = discounted_targets(rewards, discount, -1, 961, 5)
    np.testing.assert_allclose(wins[[0, 480, 960]], [1.75, 3.5, 5])
    np.testing.assert_allclose(losses[[0, 480, 960]], [-.75, -1.5, -5])
    self.assertEqual(rewards[-1], 0)
