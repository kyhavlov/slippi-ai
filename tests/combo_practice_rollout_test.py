import dataclasses
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import melee
import numpy as np

from slippi_ai.sim_env.scenarios import Scenario, Combo
from slippi_ai.sim_env.layout import Layout

from slippi_ai import controller_nerfs, dolphin, sim_env
from slippi_ai.jax import jax_utils, value_function
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env.practice import CHARACTERS, verify_trace
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from slippi_ai.sim_env.matchmaking import Matchmaking
from tests.imitation_jax_test import tiny_config, make_policy


class PracticeRolloutTest(unittest.TestCase):
  def test_fresh_delayed_inputs_and_ppo_likelihoods_across_resets(self):
    self.check_practice_rollout(False)

  def test_randomized_rosters_and_names_preserve_ppo_likelihoods(self):
    self.check_practice_rollout(True)

  def test_shared_learning_policy_with_defender_nerfs_and_all_stages(self):
    self.check_practice_rollout(False, shared=True)

  def check_practice_rollout(self, randomized, shared=False):
    config = tiny_config()
    config.policy.delay = 21
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), name_map={'Master Player': 0, 'Cody': 1},
                 state=dict(policy=jax_utils.get_module_state(policy)))
    state = controller_nerfs.configure_training(state, controller_nerfs.Override(enabled=not shared))
    checker = learner.Learner(learner.LearnerConfig(learning_rate=0),
        make_policy(config), make_policy(config), value_function.FakeValueFunction())
    with tempfile.TemporaryDirectory() as directory:
      num_envs = 6 if shared else 2
      worker = JaxSimRolloutWorker(
          agent_kwargs={key: dict(state=state, name='Master Player', batch_steps=8)
                        for key in ((1,) if shared else (1, 2))},
          agent_indices=({1: np.arange(3 * num_envs)} if shared else
                         {1: np.arange(2, 6), 2: np.arange(2)}),
          dolphin_kwargs=dict(players={p: dolphin.AI() for p in (1, 2, 3)},
                              stage=melee.Stage.RANDOM_STAGE if shared else melee.Stage.FINAL_DESTINATION,
                              infinite_time=False),
          num_envs=num_envs, rollout_length=80, async_envs=True, inner_batch_size=1,
          layout=Layout([Scenario(type='combo', combo=Combo(
              attacker_max_percent=150 if shared else 0,
              high_percent_probability=.2 if shared else 0,
              defender_nerfs=True if shared else None,
              defenders=CHARACTERS if randomized else (7,),
              attackers=CHARACTERS if randomized else ()))], [num_envs]),
          matchmaking=(Matchmaking.build(CHARACTERS, ('ALL:Master Player,Cody',) * 2, ((), ()))
                       if randomized else None),
          scenario_log_dir=directory, max_game_frames=180)
      if shared:
        self.assertEqual(len(worker._agents), 1)
        self.assertEqual(set(worker._env_kwargs['stage']), set(sim_env.DOUBLES_STAGES))
        for configs in worker._env_kwargs['controller_nerfs']:
          self.assertTrue(configs[1].enabled)
          self.assertFalse(configs[2].enabled)
          self.assertFalse(configs[3].enabled)
      resets = 0
      with worker.run():
        for _ in range(5):
          trajectories, _ = worker.rollout(80)
          trajectory = learner.update_rewards(trajectories[1], checker._config.reward)
          resets += int(trajectory.is_resetting[1:].sum())
          np.testing.assert_array_equal(trajectory.policy_seed_mask, trajectory.is_resetting)
          teacher_logits, _ = checker.unroll_teacher(
              trajectory, jax.tree.map(jnp.copy, trajectory.initial_state))
          rows = 3 * num_envs if shared else 4
          self.assertEqual(trajectory.is_resetting.shape, (81, rows))
          _, stats = checker.ppo_loss(checker.policy, jnp.ones((80, rows)), teacher_logits, trajectory)
          self.assertLess(float(np.max(np.abs(stats['actor_kl']))), 1e-6)
          self.assertTrue(np.isfinite(stats['total_loss']).all())
      self.assertGreater(resets, 4)
      traces = sorted(Path(directory).glob('*/traces/attempt_*'))
      self.assertGreaterEqual(len(traces), 2)
      for trace in traces:
        info = verify_trace(trace)
        self.assertEqual(info['action_delay'], 21)
        self.assertIn(info['defender'], CHARACTERS if randomized else (melee.Character.SHEIK.value,))
        self.assertTrue(set(info['attackers']).issubset(CHARACTERS))
        if shared:
          self.assertTrue(info['controller_nerfs']['1']['enabled'])
          self.assertFalse(any(info['controller_nerfs'].get(str(p), {}).get('enabled', False)
                               for p in (2, 3)))


if __name__ == '__main__':
  unittest.main()
