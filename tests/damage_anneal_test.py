import dataclasses
import unittest
from unittest import mock

import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai import flag_utils, reward
from slippi_ai.evaluators import Trajectory
from slippi_ai.jax.rl import learner


class DamageAnnealTest(unittest.TestCase):
  def agent(self, scheduled=True):
    config = learner.LearnerConfig(
        optimizer_burnin_epochs=8,
        reward=reward.RewardConfig(damage_ratio=.01, handoff_damage_ratio=0),
        damage_final_ratio=.0025 if scheduled else None,
        damage_anneal_start_update=101 if scheduled else 1,
        damage_anneal_end_update=5100 if scheduled else None)
    policy = nnx.Linear(1, 1, rngs=nnx.Rngs(0))
    policy.controller_head = type('Head', (), {'controller_embedding': None})()
    return learner.Learner(config, policy, nnx.clone(policy),
                           nnx.Linear(1, 1, rngs=nnx.Rngs(1)))

  def test_schedule_uses_policy_updates_and_holds_endpoint(self):
    agent = self.agent()
    for completed, expected in ((-8, .01), (0, .01), (100, .01),
                                (2599, .00625075015003),
                                (5099, .0025), (9000, .0025)):
      with self.subTest(completed=completed):
        agent.policy_optimizer.step[...] = jnp.asarray(completed + 8, jnp.uint32)
        actual = agent.get_reward_config()
        self.assertAlmostEqual(actual.damage_ratio, expected, places=12)
        self.assertEqual(dataclasses.replace(actual, damage_ratio=.01), agent._config.reward)
    self.assertEqual(agent._config.reward.damage_ratio, .01)
    fixed = self.agent(scheduled=False)
    self.assertIs(fixed.get_reward_config(), fixed._config.reward)

  def test_checkpoint_restore_continues_schedule(self):
    original = self.agent()
    original.policy_optimizer.step[...] = jnp.asarray(3008, jnp.uint32)
    restored = self.agent()
    restored._config = flag_utils.dataclass_from_dict(
        learner.LearnerConfig, dataclasses.asdict(original._config))
    restored.restore_from_imitation(original.get_state())
    self.assertEqual(int(restored.policy_optimizer.step), 3008)
    self.assertEqual(restored.get_reward_config(), original.get_reward_config())
    # Enabling the schedule adds no model/optimizer state to old checkpoints.
    restored.restore_from_imitation(self.agent(scheduled=False).get_state())
    self.assertEqual(restored.get_reward_config().damage_ratio, .01)

  def test_ppo_applies_current_scale_to_native_mixed_rewards(self):
    frames = np.zeros((3, 3), dtype=reward.native_reward.FRAME_DTYPE)
    frames['is_teams'][:, 1:] = 1
    for column, ports in enumerate(((0, 2), (0, 1, 2), (0, 1, 2, 3))):
      for port in ports:
        player = frames['players'][:, column, port]
        player['present'] = player['stocks'] = 1
        player['team'] = port // 2
        player['action'] = 14
    frames['players']['percent'][1:, :, 2] = 40
    frames['players']['percent'][1:, :, 0] = 4
    frames['players']['action'][2, :, 2] = 0
    trajectory = Trajectory(states=(), name=(), actions=(),
        rewards=np.full((2, 3), np.nan), is_resetting=np.zeros((3, 3), bool),
        initial_state=(), delayed_actions=[], reward_data=frames)
    agent = self.agent()
    captured = []

    def ppo(trajectories, state, num_epochs, jit):
      captured.append(np.asarray(trajectories[0].rewards))
      return state, {'post_update': {'actor_kl': {'mean': 0.}}, 'ppo_step': {}}

    with mock.patch.object(agent, '_ppo', side_effect=ppo):
      for completed, ratio in ((100, .01), (5099, .0025)):
        agent.policy_optimizer.step[...] = jnp.asarray(completed + 8, jnp.uint32)
        _, metrics = agent.ppo([trajectory], learner.LearnerState((), ()), step=10000)
        self.assertAlmostEqual(metrics['damage_ratio'], ratio)
    np.testing.assert_allclose(captured[0][0], [.36, .38, .18], rtol=1e-6)
    np.testing.assert_allclose(captured[1][0], [.09, .095, .045], rtol=1e-6)
    for rewards in captured:
      np.testing.assert_array_equal(rewards[1], [1., .5, .5])

  def test_invalid_schedules_fail(self):
    for kwargs in (
        {'damage_anneal_start_update': 2},
        {'damage_anneal_end_update': 5000},
        {'damage_final_ratio': .0025},
        {'damage_final_ratio': .0025, 'damage_anneal_end_update': 1},
        {'damage_final_ratio': .0025, 'damage_anneal_start_update': 0,
         'damage_anneal_end_update': 5000},
        {'damage_final_ratio': -.01, 'damage_anneal_end_update': 5000},
        {'damage_final_ratio': float('nan'), 'damage_anneal_end_update': 5000},
        {'damage_final_ratio': .0025, 'damage_anneal_end_update': 5000,
         'reward': reward.RewardConfig(damage_ratio=float('inf'))},
    ):
      with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, 'Damage'):
        learner.LearnerConfig(**kwargs)


if __name__ == '__main__':
  unittest.main()
