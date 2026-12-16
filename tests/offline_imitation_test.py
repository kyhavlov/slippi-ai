"""Reward semantics and advantage weighting for imitation."""
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai import offline_returns
from slippi_ai.jax import offline_rl

DAMAGE = 1 / 120
WIN = 50 / 120
WEIGHTS = offline_returns.RewardWeights(DAMAGE, 1.0, WIN)


class OfflineRewardsTest(unittest.TestCase):
  def test_doubles_elimination_and_share_counter(self):
    own = np.array([[0, 5, 5, 5, 5, 80]])
    opp = np.array([[20, 0, 0, 0, 0, 5], [0, 12, 12, 12, 12, 20]])
    # Opponent loses one stock, shares one (total stays at two), then loses two.
    team_stocks = np.array([[1, 0, 1, 0, 0, 0], [2, 2, 1, 1, 0, 0]])
    events = offline_returns.reward_events(
      [own, opp], [np.full((1, 6), 3), team_stocks], terminal_row=4
    )
    np.testing.assert_allclose(WEIGHTS.apply(events), [0, 1 + 7 * DAMAGE, 0, 1, 1 + WIN, 0])

  def test_doubles_stock_share_with_an_absent_recipient_post(self):
    percents = [np.zeros((2, 6), np.float32)] * 2
    teams = [np.array([[3, 3, 3, 2, 1, 1], [1, 0, 0, 1, 1, 1]]), np.ones((2, 6), int)]
    observed = [
      np.array([[True] * 6, [True, True, False, True, True, True]]),
      np.ones((2, 6), bool),
    ]
    events = offline_returns.reward_events(percents, teams, observed)
    np.testing.assert_array_equal(WEIGHTS.apply(events), [0, -1, 0, 0, -1, 0])
    # A slice beginning with the eliminated player absent needs that zero.
    clipped = [s[:, 2:] for s in teams]
    posts = [o[:, 2:] for o in observed]
    self.assertTrue(offline_returns._unseen_share(clipped, posts))

  def test_human_missing_post_rows_do_not_generate_rewards(self):
    own = np.zeros((1, 5), np.float32)
    opp = np.array([[12.0, 0.0, 12.0, 18.0, 18.0]])
    stocks = [np.ones((1, 5), int), np.array([[1, 0, 1, 1, 0]])]
    observed = [own == 0.0, np.array([[True, False, True, True, False]])]
    events = offline_returns.reward_events([own, opp], stocks, observed, terminal_row=4)
    np.testing.assert_allclose(WEIGHTS.apply(events), [0, 0, 0, 6 * DAMAGE, 1 + WIN])


class OfflineJaxTest(unittest.TestCase):
  def test_cap_normalization_and_detachment(self):
    advantage = jnp.array([2500.0, 0.0, -15000.0, 17.0, jnp.nan]) / 120.0
    eligible = jnp.array([True, True, True, False, False])
    inactive, _ = offline_rl.advantage_weights(advantage, eligible, False)
    weights, capped = offline_rl.advantage_weights(advantage, eligible, True)
    np.testing.assert_array_equal(inactive, 1)
    np.testing.assert_allclose(weights, [30 / 11, 3 / 11, 0, 1, 1], atol=1e-7)
    np.testing.assert_array_equal(capped, [True, False, False, False, False])
    derivative = jax.grad(lambda a: offline_rl.advantage_weights(a, eligible, True)[0][0])(
      advantage
    )
    np.testing.assert_array_equal(derivative, 0)
    extreme = jnp.full(32, -1e8)
    np.testing.assert_array_equal(offline_rl.advantage_weights(extreme, extreme < 0, True)[0], 1)
    value_head = offline_rl.ValueHead(4, nnx.Rngs(1))
    hidden = jnp.ones((2, 4))
    np.testing.assert_array_equal(jax.grad(lambda x: value_head(x).sum())(hidden), 0)
