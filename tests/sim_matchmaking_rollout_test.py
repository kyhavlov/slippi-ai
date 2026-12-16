import dataclasses
import unittest

import jax
import jax.numpy as jnp
import melee
import numpy as np
from flax import nnx

from slippi_ai import dolphin
from slippi_ai.jax import jax_utils, value_function
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from tests.frameskip_test import frameskip_config
from tests.imitation_jax_test import tiny_config, make_policy
from tests.sim_matchmaking_test import rules


class MatchmakingRolloutTest(unittest.TestCase):
  def test_static_teammate_names_use_the_viewing_checkpoints_codebook(self):
    config = frameskip_config()
    config.policy.teammate_name_conditioning = True
    policy = make_policy(config)
    saved = dict(config=dataclasses.asdict(config), state=dict(policy=policy.get_state()))
    left = dict(saved, name_map={'Cody': 0, 'Ralph': 1})
    right = dict(saved, name_map={'Ralph': 0, 'Cody': 1})
    worker = JaxSimRolloutWorker(
        agent_kwargs={(1, 2): dict(state=left, name=['Cody', 'Ralph']),
                      (3, 4): dict(state=right, name=['Cody', ''])},
        dolphin_kwargs=dict(players={p: dolphin.AI() for p in range(1, 5)},
                            stage=melee.Stage.BATTLEFIELD, infinite_time=False),
        num_envs=1, rollout_length=24)
    with worker.run():
      trajectories, _ = worker.rollout(24)
    np.testing.assert_array_equal(
        trajectories[1].teammate_name, np.tile([2, 0], (25, 1)))
    np.testing.assert_array_equal(
        trajectories[3].teammate_name, np.tile([0, 1], (25, 1)))

  def test_buffered_resets_preserve_names_overlap_and_ppo_likelihoods(self):
    config = tiny_config()
    config.max_names = 5
    config.policy.delay = 21
    config.policy.teammate_name_conditioning = True
    policy = make_policy(config)
    name_map = dict(zip(('Master Player', 'Cody', 'Dragunov', 'Darkatma', 'Ralph'), range(5)))
    state = dict(config=dataclasses.asdict(config), name_map=name_map,
                 state=dict(policy=jax_utils.get_module_state(policy)))
    checker = learner.Learner(learner.LearnerConfig(learning_rate=0),
        nnx.clone(policy), nnx.clone(policy), value_function.FakeValueFunction())
    # Keep several reset boundaries inside the 400-step test.
    worker = JaxSimRolloutWorker(
        agent_kwargs={1: dict(state=state, name='Master Player', batch_steps=8)},
        agent_indices={1: np.arange(8)},
        dolphin_kwargs=dict(players={p: dolphin.AI() for p in range(1, 5)},
                            stage=melee.Stage.BATTLEFIELD, infinite_time=False),
        num_envs=2, rollout_length=80, matchmaking=rules(), max_game_frames=3)
    previous = None
    changes = wrong_kl = 0
    with worker.run():
      for _ in range(5):
        trajectories, metrics = worker.rollout(80)
        trajectory = learner.update_rewards(trajectories[1], checker._config.reward)
        if previous is not None:
          np.testing.assert_array_equal(previous, trajectory.name[0])
        previous = trajectory.name[-1].copy()
        np.testing.assert_array_equal(
            trajectory.teammate_name, trajectory.name[:, [6, 7, 4, 5, 2, 3, 0, 1]])
        changed = trajectory.name[1:] != trajectory.name[:-1]
        self.assertFalse(np.any(changed & ~trajectory.is_resetting[1:]))
        changes += int(changed.sum())
        teacher_logits, _ = checker.unroll_teacher(
            trajectory, jax.tree.map(jnp.copy, trajectory.initial_state))
        _, stats = checker.ppo_loss(checker.policy, jnp.ones((80, 8)),
                                    teacher_logits, trajectory)
        self.assertLess(float(np.max(np.abs(stats['actor_kl']))), 1e-6)
        self.assertTrue(np.isfinite(stats['total_loss']).all())
        if changed.any():
          mislabeled = trajectory._replace(name=np.broadcast_to(trajectory.name[-1], trajectory.name.shape))
          _, bad = checker.ppo_loss(checker.policy, jnp.ones((80, 8)),
                                    teacher_logits, mislabeled)
          wrong_kl = max(wrong_kl, float(np.max(bad['actor_kl'])))
        self.assertEqual(sum(v['frames'] for v in metrics['matchmaking']['2v2'].values()), 80 * 8)
    self.assertGreater(changes, 8)
    self.assertGreater(wrong_kl, 1e-5)


if __name__ == '__main__':
  unittest.main()
