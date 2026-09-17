import dataclasses
import unittest

import jax
import jax.numpy as jnp
import melee
import numpy as np
from flax import nnx

from slippi_ai import controller_nerfs, dolphin
from slippi_ai.jax import jax_utils, value_function, tf_checkpoint
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from tests.imitation_jax_test import tiny_config, make_policy


class ControllerRolloutTest(unittest.TestCase):
  def test_metadata_activates_executor_without_changing_ppo_action_meaning(self):
    config = tiny_config()
    config.policy.delay = 21
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), name_map={'Master Player': 0},
                 state=dict(policy=jax_utils.get_module_state(policy)))
    state = controller_nerfs.configure_training(state,
        controller_nerfs.Override(enabled=True, shared_delay_probability=1,
                                       independent_delay_probability=1))
    checker = learner.Learner(learner.LearnerConfig(learning_rate=0),
        nnx.clone(policy), nnx.clone(policy), value_function.FakeValueFunction())
    worker = JaxSimRolloutWorker(
        agent_kwargs={1: dict(state=state, name='Master Player', batch_steps=8)},
        agent_indices={1: np.arange(8)},
        dolphin_kwargs=dict(players={p: dolphin.AI() for p in range(1, 5)},
                            stage=melee.Stage.FINAL_DESTINATION, infinite_time=False),
        num_envs=2, rollout_length=64, max_game_frames=126)
    with worker.run():
      self.assertIsNotNone(worker._env._execution)
      for _ in range(2):
        trajectories, _ = worker.rollout(64)
        trajectory = learner.update_rewards(trajectories[1], checker._config.reward)
        teacher_logits, _ = checker.unroll_teacher(
            trajectory, jax.tree.map(jnp.copy, trajectory.initial_state))
        _, stats = checker.ppo_loss(checker.policy, jnp.ones((64, 8)), teacher_logits, trajectory)
        self.assertLess(float(np.max(np.abs(stats['actor_kl']))), 1e-6)
        self.assertTrue(np.isfinite(stats['total_loss']).all())
      self.assertTrue(any(np.any(s['requested'] != s['output'])
                          for s in worker._env._execution.states.values()))

  def test_tensorflow_config_conversion_retains_execution_metadata(self):
    from slippi_ai import train_lib
    config = dataclasses.asdict(train_lib.Config())
    expected = dataclasses.asdict(controller_nerfs.Config(enabled=True,
                                                              placement_units=2))
    config['controller_nerfs'] = expected
    converted = tf_checkpoint.jax_config_from_tf_config(config)
    self.assertEqual(converted['controller_nerfs'], expected)
    self.assertIsNot(converted['controller_nerfs'], expected)


if __name__ == '__main__':
  unittest.main()
