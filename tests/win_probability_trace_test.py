import dataclasses
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from scripts import win_probability_trace as trace
from slippi_ai import controller_lib, data, observations
from slippi_ai.jax import saving, train_policy


class WinProbabilityTraceTest(unittest.TestCase):
  def test_finalized_frames_keep_last_branch_and_reject_gaps(self):
    frames = np.array([-123, -122, -121, -122, -121, -120])
    np.testing.assert_array_equal(trace.finalized_indices(frames), [0, 3, 4, 5])
    # A replay may terminate before reaching a discarded branch's last frame.
    np.testing.assert_array_equal(trace.finalized_indices(np.array([0, 1, 2, 1])), [0, 3])
    with self.assertRaisesRegex(ValueError, 'missing frames'):
      trace.finalized_indices(np.array([0, 2]))

  def test_team_order_delay_and_chunked_forecasts_match_imitation_head(self):
    self.check_trace(False)

  def test_direct_state_uses_same_delayed_observations_as_imitation(self):
    self.check_trace(True)

  def check_trace(self, direct_state):
    config = train_policy.Config(max_names=4)
    config.network['name'] = 'tx_like'
    config.network['tx_like'].update(hidden_size=4, num_layers=1, ffw_multiplier=1)
    config.controller_head['name'] = 'independent'
    config.policy.delay = 2
    config.policy.win_probability = True
    config.policy.win_probability_state = direct_state
    policy = saving.policy_from_config_dict(dataclasses.asdict(config))
    policy.win_head.layers[2].kernel[...] = jnp.full_like(policy.win_head.layers[2].kernel[...], .3)
    if direct_state:
      policy.win_head.state_projection.kernel[...] = jnp.full_like(
          policy.win_head.state_projection.kernel[...], .01)
    game = policy.network.dummy((9,)).state
    for i in range(4):
      player = getattr(game, f'p{i}')._replace(
          controller=controller_lib.neutral_controller((9,)))
      game = game._replace(**{f'p{i}': player})
      player.stocks_left[:] = 4
      player.percent[:] = np.arange(9) * 20 + i
      player.controller.main_stick.x[:] = np.linspace(0, 1, 9)
    teams, names = [0, 1, 0, 1], [0, 1, 2, 3]
    obs = observations.NULL_OBSERVATION_CONFIG
    inputs = trace.make_inputs(game, teams, names, 2, obs)
    for i in range(4):
      player = getattr(game, f'p{i}')
      np.testing.assert_array_equal(inputs.state.p0.percent[:, i], player.percent[:-2])
      np.testing.assert_array_equal(inputs.action.main_stick.x[:, i], player.controller.main_stick.x[2:])
      np.testing.assert_array_equal(inputs.state.p1.percent[:, i], getattr(game, f'p{(i + 2) % 4}').percent[:-2])
    chunked = trace.predict(policy, inputs, chunk_size=3)
    whole = trace.predict(policy, inputs, chunk_size=7)
    self.assertGreater(float(np.ptp(whole)), 1e-4)
    np.testing.assert_allclose(chunked, whole, atol=1e-6)
    undelayed = trace.make_inputs(game, teams, names, 0, obs)
    frames = data.Frames(policy.network.encode(undelayed),
        np.zeros((9, 4), bool), np.zeros((8, 4), np.float32), np.ones((9, 4), np.float32))
    _, metrics, _ = policy.imitation_loss(frames, policy.initial_state(4))
    expected = np.exp(-np.asarray(metrics['win']['loss']))
    np.testing.assert_allclose(chunked[:-1], expected, atol=1e-6)


if __name__ == '__main__':
  unittest.main()
