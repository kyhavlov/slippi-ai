import unittest

import jax.numpy as jnp
import numpy as np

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
