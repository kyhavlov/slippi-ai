"""The respawn penalty belongs only to the agent who idled after timing out."""
import unittest

import numpy as np

from slippi_ai import msl, reward
from slippi_ai.evaluators import LossWeights, Trajectory
from slippi_ai.jax.rl.learner import update_rewards
from slippi_ai.msl import reward as native, scenarios
from slippi_ai.sim_env.observations import TEAM_IDS, write_reward_frames


def idle_frames(batch=1):
  f = np.zeros((421, batch), native.FRAME_DTYPE)
  f['is_teams'] = 1
  p = f['players']
  p['team'] = [0, 0, 1, 1]
  p['present'] = p['on_ground'] = 1
  p['stocks'] = 2
  p['action'] = 14
  focal = p[:, :, 0]
  focal['action'][:11] = 12
  focal['action'][11:251] = 13   # 240 frames on the halo
  focal['action'][251:269] = 29  # Fall
  focal['action'][269:299] = 42  # Landing
  focal['on_ground'][:269] = 0
  return f


class RespawnIdleTest(unittest.TestCase):
  def test_live_four_frame_windows_and_ppo_boundaries(self):
    # Run Fox off Dream Land and then release the controller. The other three
    # stand still from game start, so only Fox can earn a penalty.
    n = 840
    frames = np.empty((n + 1, 4), native.FRAME_DTYPE)
    with msl.EnvBatch(1, length=n, num_players=4) as env:
      env.configure_matches([msl.MatchConfig(
          seed=44, stage=msl.Stage.DREAM_LAND_N64, is_teams=True, stocks=4,
          players=tuple(msl.PlayerConfig(character=c, team_id=t) for c, t in zip(
              (msl.Character.FOX, msl.Character.FOX, msl.Character.SHEIK, msl.Character.FALCO),
              TEAM_IDS[4])))])
      scenarios.configure(env)
      env.reset_all()
      for port in range(4):
        msl.write_controller(env.action_view, msl.neutral_controller(), port)
      env.action_view['players']['main_stick_x'][128:250, :, 0] = 1
      env.action_view['players']['buttons']['X'][165:167, :, 0] = 1
      for _ in range(n // 4):
        env.step_window(4)
      events = np.zeros((1, 4), native.EVENT_DTYPE)
      for i, frame in enumerate(env.gamestate_view):
        write_reward_frames(frame, events, False, frames[i], 4, slice(0, 1))
    action = frames['players']['action'][:, 0, 0]
    self.assertEqual((action == 13).sum(), 240)
    first_wait = np.flatnonzero(action != 14)[-1] + 1
    self.assertGreater(n - first_wait, 84)
    expected = np.zeros((n, 4), np.float32)
    expected[first_wait + 15 - 1:, 0] = -.05 / 60
    ids = np.ones(frames.shape, np.uint32)
    state = native.RespawnIdle(4)
    paid = []
    for i in range(0, n, 84):
      rows = slice(i, i + 85)
      t = Trajectory(states=(), name=(), actions=(), rewards=(), initial_state=(),
                     delayed_actions=[], reward_data=frames[rows], scenario_id=ids[rows],
                     is_resetting=np.zeros((85, 4), bool))
      base = update_rewards(t, reward.RewardConfig())
      actual = update_rewards(t, reward.RewardConfig(), [{}, dict(respawn_idle_penalty=.1)],
                              respawn_idle=state)
      paid.append(actual.rewards - base.rewards)
    np.testing.assert_allclose(np.concatenate(paid), expected, rtol=1e-6)
    self.assertEqual(state.occurrences, 1)
    self.assertEqual(state.frames, np.count_nonzero(expected))
    self.assertAlmostEqual(state.cost, -expected.sum(), places=6)

  def test_immediate_disarm_and_resets(self):
    f = idle_frames(12)
    p = f['players'][:, :, 0]
    p['action'][11, 0] = 12  # voluntary drop one frame early
    p['action'][255, 1] = 65  # aerial
    p['action'][280, 2] = 80  # hit
    p['action'][313, 3] = 20  # move on final free frame
    p['action'][:, 4] = 14  # no respawn
    f['is_resetting'][252, 5] = 1
    resets = np.zeros(f.shape, bool)
    resets[298, 6] = 1
    f['practice_forced'][240, 7] = 1
    live = np.ones((420, 12), np.float32)
    live[251, 8] = 0
    p['present'][254, 9] = 0
    p['stocks'][254, 10] = 0
    p['action'][316, 11] = 20  # only frames 314, 315 charged
    state = native.RespawnIdle(12)
    _, parts = native.compute(f, respawn_idle_penalty=.1, respawn_idle=state, components=True,
                              live_weights=live, is_resetting=resets)
    expected = np.zeros((420, 12))
    expected[313:315, 11] = -.05 / 60
    np.testing.assert_allclose(parts['respawn_idle'], expected)
    self.assertEqual((state.occurrences, state.frames), (1, 2))
    np.testing.assert_array_equal(state.state, 0)

  def test_rollout_mask_pair_scales_and_metrics(self):
    f = idle_frames(4)
    f['is_teams'][:, 0] = 0
    ids = np.zeros(f.shape, np.uint32)
    ids[:, 3] = 1
    valid = np.ones(f.shape, np.float32)
    valid[313, 2] = 0
    t = Trajectory(states=(), name=(), actions=(), rewards=(), initial_state=(),
                   delayed_actions=[], reward_data=f, scenario_id=ids,
                   is_resetting=np.zeros(f.shape, bool), loss_weights=LossWeights(valid, valid))
    state = native.RespawnIdle(4)
    cfg = reward.RewardConfig(singles_scale=2, doubles_scale=.5)
    override = dict(respawn_idle_penalty=.1, stock_scale=2)
    y = update_rewards(t, cfg, [override, {}], [True, False], respawn_idle=state)
    expected = np.zeros((420, 4))
    expected[313:, :2] = [-.4 / 60, -.05 / 60]
    np.testing.assert_allclose(y.rewards, expected)
    np.testing.assert_allclose(y.combo_rewards, expected)
    self.assertEqual((state.occurrences, state.frames), (2, 214))
    np.testing.assert_array_equal(native.compute(f), 0)
    state.clear_counts()
    a, b, terms = native.compute(f[-2:], respawn_idle=state,
        respawn_idle_penalty=.1, baseline_configs=[dict(stock_scale=.5)], components=True)
    np.testing.assert_allclose(a, 2 * b)
    np.testing.assert_array_equal(a, terms['respawn_idle'])
    self.assertEqual((state.occurrences, state.frames), (0, 3))

  def test_reject_invalid(self):
    for value in [-.1, np.inf, np.nan]:
      with self.assertRaises(ValueError):
        reward.RewardConfig(respawn_idle_penalty=value)
    with self.assertRaises(ValueError):
      native.compute(idle_frames(), respawn_idle_penalty=.1, respawn_idle=native.RespawnIdle(2))


if __name__ == '__main__':
  unittest.main()
