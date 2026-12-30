import dataclasses
import types
import unittest

import numpy as np

from slippi_ai import reward
from slippi_ai.evaluators import GameOutcome, Trajectory
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env import scenario_runtime
from slippi_ai.sim_env.layout import loss_weights
from slippi_ai.sim_env.scenarios import Scenario, parse, serialize


def _frames(steps, batch):
  frames = np.zeros((steps, batch), dtype=reward.native_reward.FRAME_DTYPE)
  frames['is_teams'] = 1
  for p in range(4):
    frames['players'][..., p]['present'] = 1
    frames['players'][..., p]['stocks'] = 1
    frames['players'][..., p]['team'] = p // 2
    frames['players'][..., p]['action'] = 14
  return frames


def _trajectory(frames, resets, scenario_ids=()):
  terminal = np.zeros(frames.shape, bool)
  return Trajectory(states=(), name=(), actions=(), rewards=(), initial_state=(),
      delayed_actions=[], is_resetting=resets, reward_data=frames, scenario_id=scenario_ids,
      outcome=GameOutcome(np.zeros(frames.shape, np.float32), terminal, terminal))


class PracticeRewardsTest(unittest.TestCase):

  def test_old_null_scenario_field(self):
    parsed = parse('[{"type":"2v2","team_save":null}]')
    self.assertEqual(parsed, (Scenario(type='2v2'),))
    self.assertNotIn('team_save', serialize(parsed))
    with self.assertRaises(ValueError):
      Scenario(type='team_save')

  def test_negative_escape_reward_rejected(self):
    with self.assertRaises(ValueError):
      reward.RewardConfig(escape_reward=-1)

  def test_escape_reward_is_signed_by_team_and_skips_resets(self):
    frames = _frames(4, 3)
    frames['practice_escape'][2] = (1, 2, 1)
    resets = np.zeros((4, 3), bool)
    resets[2, 2] = True  # A reset frame never pays the escape.
    config = reward.RewardConfig(damage_ratio=0, escape_reward=3)
    rewards = learner.update_rewards(_trajectory(frames, resets), config).rewards
    np.testing.assert_allclose(rewards, [[0, 0, 0], [3, -3, 0], [0, 0, 0]])
    zero = learner.update_rewards(_trajectory(frames, resets),
                                  dataclasses.replace(config, escape_reward=0)).rewards
    np.testing.assert_allclose(zero, 0)

  def test_escape_reward_override_is_a_practice_component(self):
    frames = _frames(3, 2)
    frames['practice_escape'][1] = 1
    ids = np.zeros((3, 2), np.uint32)
    ids[:, 1] = 1
    specs = [Scenario(type='edgeguard_2v1', reward={'escape_reward': 2}), Scenario(type='2v2')]
    t = learner.update_rewards(
        _trajectory(frames, np.zeros((3, 2), bool), ids), reward.RewardConfig(damage_ratio=0),
        scenario_rewards=[s.reward for s in specs], combo_scenarios=[s.is_practice for s in specs])
    np.testing.assert_allclose(t.rewards[0], [2, 0])
    np.testing.assert_allclose(t.combo_rewards[0], [2, 0])

  def test_scripted_inputs_are_excluded_from_policy_losses(self):
    frames = _frames(6, 2)
    frames['practice_forced'][3, 0] = 1  # Input executed into frame 3, row 0.
    t = types.SimpleNamespace(reward_data=frames, is_resetting=np.zeros((6, 2), bool),
                              states=types.SimpleNamespace(
                                  p0=types.SimpleNamespace(stocks_left=np.ones((6, 2))),
                                  p1=types.SimpleNamespace(stocks_left=np.ones((6, 2))),
                                  is_teams=np.ones((6, 2), bool)))
    weights = loss_weights(t, delay=1)
    np.testing.assert_array_equal(weights.policy[:, 0] > 0, [0, 1, 0, 1, 1, 0])
    np.testing.assert_array_equal(weights.policy[:, 1] > 0, [0, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(weights.value[:-1] > 0, True)

  def test_practice_marks_escapes_for_each_perspective(self):
    escape = scenario_runtime.ESCAPE_REASONS
    status = np.zeros(3, [('end_reason', 'u1'), ('scripted', 'u1')])
    status['scripted'] = (0b0011, 0, 0b1111)
    status['end_reason'] = (escape[0], 1, escape[2])  # Ground escape, KO, ledge escape.
    owner = types.SimpleNamespace(_last_step_info=types.SimpleNamespace(
        terminal=np.array([(1,), (1,), (0,)], [('done', 'u1')])))
    stub = types.SimpleNamespace(owner=owner, spec=Scenario(type='rest_wake'),
                                 practice=types.SimpleNamespace(status=status))
    output = np.zeros(4 * 3, reward.native_reward.FRAME_DTYPE)
    scenario_runtime.Practice.mark_reward_frames(stub, output, slice(0, 3))
    # Sources 0 and 3 are the recoverer's team; only the finished escape is marked.
    np.testing.assert_array_equal(output['practice_escape'].reshape(4, 3),
                                  [[1, 0, 0], [2, 0, 0], [2, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(output['practice_forced'].reshape(4, 3),
                                  [[1, 0, 1], [1, 0, 1], [0, 0, 1], [0, 0, 1]])

if __name__ == '__main__':
  unittest.main()
