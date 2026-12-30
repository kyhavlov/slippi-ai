import dataclasses
import unittest

import jax
import jax.numpy as jnp
import melee
import numpy as np
from flax import nnx

from slippi_ai import dolphin
from slippi_ai.controller_lib import neutral_controller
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

  def test_chunk_rollout_matches_actor_and_credits_first_executed_action(self):
    config = frameskip_config()
    config.max_names = 5
    config.policy.teammate_name_conditioning = True
    policy = make_policy(config)
    name_map = dict(zip(('Master Player', 'Cody', 'Dragunov', 'Darkatma', 'Ralph'), range(5)))
    state = dict(config=dataclasses.asdict(config), name_map=name_map,
                 state=dict(policy=policy.get_state()))
    critic = value_function.ValueFunction(
        nnx.Rngs(11), config.network, config.max_names, config.embed)
    checker = learner.Learner(learner.LearnerConfig(
        learning_rate=1e-4, optimizer_burnin_epochs=0, value_burnin_epochs=0, microbatch_size=4,
        ppo=learner.PPOConfig(num_epochs=2, beta=.3, exact_first_update=True)),
        nnx.clone(policy), nnx.clone(policy), critic)
    length, delay, skip, batch = 42, 18, 6, 8
    worker = JaxSimRolloutWorker(
        agent_kwargs={1: dict(state=state, name='Master Player')},
        agent_indices={1: np.arange(batch)},
        dolphin_kwargs=dict(players={p: dolphin.AI() for p in range(1, 5)},
                            stage=melee.Stage.BATTLEFIELD, infinite_time=False),
        num_envs=2, rollout_length=length, matchmaking=rules(),
        max_game_frames=43, collect_policy_chunks=True,
        async_envs=True, inner_batch_size=1)
    previous_resets = np.zeros((skip-1, batch), bool)
    saw_carried_reset = saw_partial_chunk = False
    teacher_state = checker.initial_state(batch).teacher
    with worker.run():
      for _ in range(5):
        trajectories, _ = worker.rollout(length)
        trajectory = learner.update_rewards(trajectories[1], checker._config.reward)
        resets = np.asarray(trajectory.is_resetting)
        combined = np.concatenate([previous_resets, resets])
        expected = np.stack([combined[t:t+skip].any(axis=0)
                             for t in range(0, length, skip)])
        np.testing.assert_array_equal(trajectory.policy_chunks.is_resetting, expected)
        saw_carried_reset |= bool(np.any(expected[0] & ~resets[0]))
        previous_resets = resets[length-skip+1:length].copy()

        # With frozen, identical policies the teacher must independently carry
        # all decisions, including the three still in the delay queue.
        jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=2e-6, rtol=1e-5),
                     teacher_state, trajectory.initial_state)
        teacher_logits, teacher_state = checker.unroll_teacher(trajectory, teacher_state)
        slots, _ = learner.chunk_policy_weights(trajectory, delay, skip)
        valid = np.asarray(slots[:, 0])
        self.assertTrue(np.any(valid))
        saw_partial_chunk |= bool(np.any(valid & ~np.asarray(slots[:, -1])))
        flat_valid = np.asarray(slots).reshape(-1, batch)
        for decision, lane in zip(*np.where(np.any(np.asarray(slots), axis=1))):
          chosen_at = decision * skip
          for slot in np.flatnonzero(np.asarray(slots)[decision, :, lane]):
            self.assertFalse(np.any(resets[chosen_at + 1:chosen_at + delay + slot + 2, lane]))
        for predicted, sampled in zip(jax.tree.leaves(teacher_logits),
                                      jax.tree.leaves(trajectory.actions.logits)):
          np.testing.assert_allclose(
              np.asarray(predicted[:length-delay])[flat_valid],
              np.asarray(sampled[delay+1:])[flat_valid], atol=2e-6, rtol=1e-5)

        advantage = jnp.broadcast_to(jnp.arange(length)[:, None], (length, batch))
        _, stats = checker.ppo_loss(checker.policy, advantage, teacher_logits, trajectory)
        np.testing.assert_allclose(stats['ppo_objective'],
            np.where(valid, advantage[delay::skip] / skip, 0), atol=1e-5, rtol=1e-5)
        self.assertLess(float(np.max(np.abs(stats['actor_kl']))), 1e-6)
        self.assertFalse(np.any(stats['clipped']))

    self.assertTrue(saw_carried_reset)
    self.assertTrue(saw_partial_chunk)
    actions = trajectory.actions
    with_invalid_logits = trajectory._replace(actions=actions._replace(logits=jax.tree.map(
        lambda logits: logits.at[delay + 1:].set(
            jnp.where(flat_valid[..., None], logits[delay + 1:], jnp.nan)),
        actions.logits)))
    actual = checker.ppo_loss(checker.policy, advantage, teacher_logits, trajectory)
    contaminated = checker.ppo_loss(checker.policy, advantage, teacher_logits, with_invalid_logits)
    jax.tree.map(np.testing.assert_array_equal, actual, contaminated)

    x = actions.controller_state.main_stick.x
    logits = actions.logits.main_stick.x
    one_hot = jax.nn.one_hot(x, logits.shape[-1])
    p = jnp.sum(jax.nn.softmax(logits) * one_hot, axis=-1)
    q = p * jnp.exp(-.004)
    logit = lambda p: jnp.log(p) - jnp.log1p(-p)
    changed = logits + one_hot * (logit(q) - logit(p))[..., None]
    actor_logits = actions.logits._replace(
        main_stick=actions.logits.main_stick._replace(x=changed))
    changed_trajectory = trajectory._replace(actions=actions._replace(logits=actor_logits))
    _, stats = checker.ppo_loss(checker.policy, advantage, teacher_logits, changed_trajectory)
    ratio = np.exp(np.minimum(.004 * np.asarray(slots).sum(axis=1), checker._config.ppo.epsilon))
    np.testing.assert_allclose(stats['ppo_objective'],
        np.where(valid, ratio * advantage[delay::skip] / skip, 0), atol=1e-5, rtol=1e-5)
    clipped = .004 * np.asarray(slots).sum(axis=1) > checker._config.ppo.epsilon
    np.testing.assert_array_equal(stats['clipped'], clipped)
    _, negative = checker.ppo_loss(checker.policy, -advantage, teacher_logits, changed_trajectory)
    self.assertFalse(np.any(negative['clipped']))
    metrics = checker.jit_ppo_epoch([advantage], [teacher_logits], [changed_trajectory], train=False)
    self.assertAlmostEqual(float(metrics['chunk_clip_fraction']), clipped.sum() / valid.sum(), places=6)
    self.assertAlmostEqual(float(metrics['consumed_slot_fraction']), float(slots.mean()), places=6)

    # A discrepancy at one slot should contribute to the per-frame mean
    # and remain visible at its full magnitude in the peak.
    row, lane = np.argwhere(flat_valid)[0]
    index = delay + 1 + row
    altered = logits.at[index, lane].add(2 * one_hot[index, lane])
    peak_logits = actions.logits._replace(main_stick=actions.logits.main_stick._replace(x=altered))
    spike = trajectory._replace(actions=actions._replace(logits=peak_logits))
    metrics = checker.jit_ppo_epoch([advantage], [teacher_logits], [spike], train=False)
    peak = checker._compute_kl(
        jax.tree.map(lambda x: x[index, lane], peak_logits),
        jax.tree.map(lambda x: x[index, lane], actions.logits))
    self.assertGreater(float(peak), 1e-4)
    self.assertAlmostEqual(float(metrics['actor_kl']['max']), float(peak), places=5)
    self.assertAlmostEqual(float(metrics['actor_kl']['mean']), float(peak / flat_valid.sum()), places=5)

    # Sampling stores raw logits. Actor, teacher and learner must all be
    # scored at the sampling temperature, including a partial final chunk.
    checker._config.sample_temperature = .75
    _, cold = checker.ppo_loss(checker.policy, advantage, teacher_logits, spike)
    expected_peak = checker._compute_kl(
        jax.tree.map(lambda x: x[index, lane] / .75, peak_logits),
        jax.tree.map(lambda x: x[index, lane] / .75, actions.logits))
    self.assertAlmostEqual(float(cold['peak_actor_kl'].max()), float(expected_peak), places=5)
    self.assertLess(float(jnp.abs(cold['teacher_kl']).max()), 1e-6)
    checker._config.sample_temperature = 1.

    # A deliberately inaccurate denominator makes ordinary PPO clip. The
    # synchronized gradient should still match a perfect replay, including
    # partial chunks and the separate loss against a different teacher.
    teacher = jax.tree.map(jnp.zeros_like, teacher_logits)
    @nnx.jit
    def gradients(model, t):
      def objective(p, tr, synchronized):
        loss, _ = checker.ppo_loss(p, advantage, teacher, tr, on_policy=synchronized)
        return jnp.mean(loss)
      grad = nnx.grad(objective)
      return grad(model, t, True), grad(model, trajectory, False), grad(model, t, False)

    exact, reference, clipped_grad = gradients(checker.policy, changed_trajectory)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=2e-5, rtol=2e-4),
                 exact, reference)
    self.assertTrue(any(np.max(np.abs(x - y)) > 1e-4 for x, y in
                        zip(jax.tree.leaves(exact), jax.tree.leaves(clipped_grad))))

    neutral = policy.controller_head.controller_embedding.from_state(neutral_controller(()))
    resets = trajectory.is_resetting.copy()
    resets[0] = True
    requested = trajectory.actions.controller_state
    requested = requested._replace(
        main_stick=requested.main_stick._replace(x=requested.main_stick.x.at[0].set(0)))
    value_trajectory = trajectory._replace(is_resetting=resets, value_actions=requested)
    value_actions = jax.tree.map(
        lambda action, neutral: jnp.where(resets, neutral, action), requested, neutral)
    critic_state = critic.initial_state(batch, nnx.Rngs(12))
    value_unroll = lambda t: checker._unroll_vf(critic, t, critic_state, .99)
    observed = value_unroll(value_trajectory)
    expected = value_unroll(value_trajectory._replace(policy_chunks=(), value_actions=value_actions))
    jax.tree.map(np.testing.assert_array_equal, observed, expected)
    unmasked = value_unroll(value_trajectory._replace(policy_chunks=()))
    self.assertTrue(np.any(observed[-1] != unmasked[-1]))

    before = checker.policy.get_state()
    with self.assertRaisesRegex(ValueError, 'synchronized'):
      checker.ppo([changed_trajectory], checker.initial_state(batch), step=0)
    _, metrics = checker.ppo([changed_trajectory], checker.initial_state(batch), step=0,
                             synchronized=True)
    first, second = (metrics['ppo_step'][str(i)] for i in range(2))
    self.assertEqual(float(first['chunk_clip_fraction']), 0.)
    self.assertGreater(float(first['replay_clip_fraction']), 0.)
    self.assertGreater(float(first['chunk_log_ratio_rms']), 0.)
    self.assertGreater(float(first['actor_kl']['mean']), 0.)
    self.assertNotIn('replay_clip_fraction', second)
    self.assertNotIn('replay_clip_fraction', metrics['post_update'])
    self.assertGreater(float(second['chunk_clip_fraction']), 0.)
    metrics = checker.jit_ppo_epoch([advantage], [teacher_logits], [with_invalid_logits], train=True)
    self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(metrics)))
    self.assertEqual(int(checker.policy_optimizer.step[...]), 3)
    self.assertTrue(any(np.any(a != b) for a, b in
                        zip(jax.tree.leaves(before), jax.tree.leaves(checker.policy.get_state()))))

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
