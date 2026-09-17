import dataclasses
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import melee
import numpy as np
from flax import nnx

from slippi_ai import controller_nerfs, dolphin
from slippi_ai.jax import jax_utils, value_function
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env.combo_practice import verify_trace
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from tests.imitation_jax_test import tiny_config, make_policy


class PracticeRolloutTest(unittest.TestCase):
  def test_fresh_delayed_inputs_and_ppo_likelihoods_across_resets(self):
    config = tiny_config()
    config.policy.delay = 21
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), name_map={'Master Player': 0},
                 state=dict(policy=jax_utils.get_module_state(policy)))
    state = controller_nerfs.configure_training(state, controller_nerfs.Override(enabled=True))
    checker = learner.Learner(learner.LearnerConfig(learning_rate=0),
        nnx.clone(policy), nnx.clone(policy), value_function.FakeValueFunction())
    with tempfile.TemporaryDirectory() as directory:
      worker = JaxSimRolloutWorker(
          agent_kwargs={1: dict(state=state, name='Master Player', batch_steps=8),
                        2: dict(state=state, name='Master Player', batch_steps=8)},
          agent_indices={1: np.arange(2, 6), 2: np.arange(2)},
          dolphin_kwargs=dict(players={p: dolphin.AI() for p in (1, 2, 3)},
                              stage=melee.Stage.FINAL_DESTINATION, infinite_time=False),
          num_envs=2, rollout_length=80, async_envs=True, inner_batch_size=1,
          stocks=1, combo_practice=True, combo_defender_characters=(7,),
          combo_practice_log_dir=directory, max_game_frames=180)
      resets = 0
      with worker.run():
        for _ in range(5):
          trajectories, _ = worker.rollout(80)
          trajectory = learner.update_rewards(trajectories[1], checker._config.reward)
          resets += int(trajectory.is_resetting[1:].sum())
          np.testing.assert_array_equal(trajectory.policy_seed_mask, trajectory.is_resetting)
          teacher_logits, _ = checker.unroll_teacher(
              trajectory, jax.tree.map(jnp.copy, trajectory.initial_state))
          _, stats = checker.ppo_loss(checker.policy, jnp.ones((80, 4)), teacher_logits, trajectory)
          self.assertLess(float(np.max(np.abs(stats['actor_kl']))), 1e-6)
          self.assertTrue(np.isfinite(stats['total_loss']).all())
      self.assertGreater(resets, 4)
      traces = sorted((Path(directory) / 'traces').glob('attempt_*'))
      self.assertGreaterEqual(len(traces), 2)
      for trace in traces:
        info = verify_trace(trace)
        self.assertEqual(info['action_delay'], 21)
        self.assertEqual(info['defender'], melee.Character.SHEIK.value)


if __name__ == '__main__':
  unittest.main()
