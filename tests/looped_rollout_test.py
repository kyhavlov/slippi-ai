"""Looped PPO uses the actor's committed inputs, including a partial last block."""
import dataclasses
import unittest

import jax
import melee
import numpy as np
from flax import nnx

from slippi_ai import dolphin
from slippi_ai.jax.rl import forecasts, learner, opponent_pool
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from tests.looped_timing_test import setup


class LoopedRolloutTest(unittest.TestCase):
  def test_frozen_team_history_and_slot_rotation(self):
    from slippi_ai.sim_env.layout import Layout
    from slippi_ai.sim_env.scenarios import Scenario
    cfg, policy, _ = setup()
    state = dict(config=dataclasses.asdict(cfg), name_map={}, state=dict(policy=policy.get_state()))
    groups = [Scenario(type='2v2', name=name, policies=roles, max_frames=29)
              for name, roles in [('self', ('main',) * 4),
                                  ('pool', ('main', 'opponent', 'opponent', 'main'))]]
    layout = Layout(groups, [2, 4])
    pool = opponent_pool.OpponentPool(1000, 42)
    rows = layout.agent_indices['main']
    worker = JaxSimRolloutWorker(
        agent_kwargs={1: dict(state=state, platform='jax'),
                      2: dict(state=state, platform='jax', opponent_pool=pool)},
        agent_indices={1: rows, 2: opponent_pool.frozen_rows(layout)},
        layout=layout, learner_port=1, learner_policy=policy, collect_features=True,
        dolphin_kwargs=dict(players={p: dolphin.AI() for p in range(1, 5)},
                            stage=melee.Stage.BATTLEFIELD, infinite_time=False),
        num_envs=6, rollout_length=84, collect_policy_chunks=True,
        async_envs=True, inner_batch_size=2)
    with worker.run():
      for i in range(2):
        trajectories, _ = worker.rollout(84)
        t = trajectories[1]
        self.assertIsInstance(worker._view_slices[0], slice)
        ports = np.r_[np.repeat(np.arange(1, 5), 2), np.repeat([1, 4], 4)]
        np.testing.assert_array_equal(t.states.p0.status.port[0], ports)
        jax.tree.map(np.testing.assert_array_equal, t.states, t.policy_chunks.device_states)
        t = learner.update_rewards(t, learner.LearnerConfig().reward)
        logits, _, _, hidden = learner.unroll_action_chunks(
            policy, t, t.initial_state, 84, return_features=True)
        np.testing.assert_allclose(hidden, t.policy_chunks.features, atol=2e-5, rtol=1e-5)
        slots, _ = learner.chunk_policy_weights(t, 19, 4)
        valid = np.asarray(slots).reshape(-1, len(rows))[:65]
        self.assertTrue(valid.any())
        for got, actual in zip(jax.tree.leaves(logits), jax.tree.leaves(t.actions.logits)):
          np.testing.assert_allclose(np.asarray(got[:65])[valid], np.asarray(actual[20:])[valid],
                                     atol=2e-5, rtol=1e-5)
        if not i:
          frames, mask = forecasts.window(t, slots, 19, 4)
          # Decision zero sees physical POST 0, begins acting on POST 19
          # and predicts the first endpoint 18 transitions later.
          np.testing.assert_array_equal(frames.state_action.state.p0.x[[3, 22, 40], :],
                                        t.states.p0.x[[0, 19, 37], :])
          np.testing.assert_array_equal(mask, valid[:64])
          loss, terms = nnx.jit(forecasts.loss)(policy, t, hidden[:17], slots)
          self.assertEqual(set(terms), {'movement', 'latent', 'outcome'})
          self.assertTrue(np.isfinite(loss).all())
          pool.advance(1000, policy.get_state)
          self.assertTrue(pool.retiring)
        else:
          self.assertFalse(pool.retiring)

  def test_bound_replay_across_rematch(self):
    config, policy, _ = setup()
    state = dict(config=dataclasses.asdict(config), state=dict(policy=policy.get_state()))
    batch, length = 8, 84
    kwargs = dict(
        agent_kwargs={1: dict(state=state, platform='jax')},
        agent_indices={1: np.arange(batch)},
        dolphin_kwargs=dict(players={p: dolphin.AI() for p in range(1, 5)},
                            stage=melee.Stage.BATTLEFIELD, infinite_time=False),
        num_envs=2, rollout_length=length, max_game_frames=29,
        collect_policy_chunks=True, inner_batch_size=1)
    worker = JaxSimRolloutWorker(**kwargs, async_envs=True, learner_policy=policy)
    reference = JaxSimRolloutWorker(**kwargs, async_envs=False)

    @nnx.jit
    def replay(policy, t):
      return learner.unroll_action_chunks(policy, t, t.initial_state, length)

    @nnx.jit
    def replay_teacher(policy, t):
      return learner.unroll_action_chunks(policy, t, t.initial_state, 65, advance_all=True)

    with worker.run(), reference.run():
      for i in range(2):
        expected, _ = reference.rollout(length)
        trajectories, _ = worker.rollout(length)
        t = trajectories[1]
        for field in ('states', 'actions', 'delayed_actions', 'initial_state', 'is_resetting',
                      'reward_data', 'outcome', 'loss_weights'):
          jax.tree.map(np.testing.assert_array_equal, getattr(t, field), getattr(expected[1], field))
        jax.tree.map(np.testing.assert_array_equal, t.states, t.policy_chunks.device_states)
        t = learner.update_rewards(t, learner.LearnerConfig().reward)
        self.assertEqual(t.policy_chunks.previous_actions.buttons.shape, (21, batch, 19))
        logits, _, cache = replay(policy, t)
        scored, _, tail = replay_teacher(policy, t)
        jax.tree.map(lambda short, full: np.testing.assert_allclose(
            short, full[:65], atol=2e-5, rtol=1e-5), scored, logits)
        jax.tree.map(np.testing.assert_array_equal, tail, cache)
        slots, _ = learner.chunk_policy_weights(t, 19, 4)
        self.assertEqual(slots.shape, (17, 4, batch))
        if not i:
          self.assertTrue(np.all(slots[-1, 0]))
          self.assertFalse(np.any(slots[-1, 1:]))
        else:
          self.assertTrue(t.is_resetting.any())
        valid = np.asarray(slots).reshape(-1, batch)[:65]
        for got, actual in zip(jax.tree.leaves(logits), jax.tree.leaves(t.actions.logits)):
          np.testing.assert_allclose(np.asarray(got[:65])[valid], np.asarray(actual[20:])[valid],
                                     atol=2e-5, rtol=1e-5)
        jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=2e-5, rtol=1e-5),
                     cache, worker._agents[0].agent.hidden_state)
