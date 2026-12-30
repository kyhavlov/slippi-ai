"""Delayed practice handoffs and ownership across mixed simulator workers."""

import dataclasses
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import melee
import numpy as np

from slippi_ai import dolphin
from slippi_ai.evaluators import GameOutcome, LossWeights, PolicyChunkContext, Trajectory
from slippi_ai.jax.rl import forecasts, learner, opponent_pool, shared_critic
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.matchmaking import Matchmaking
from slippi_ai.sim_env.experimental.ledge_openings import TAGS
from slippi_ai.sim_env.scenarios import Scenario
from tests.looped_timing_test import setup


class LoopedPracticeTest(unittest.TestCase):

  def test_partial_handoff_uses_first_live_return_and_pre_action_features(self):
    reset = np.zeros((85, 5), bool)
    reset[23, 1] = True
    forced = np.zeros((84, 5), bool)
    forced[:2, :2] = True
    forced[:4, 2] = True
    live = np.ones(reset.shape, np.float32)
    live[:21, :2] = 0.
    live[19:23, 2] = 0.
    live[19, 3] = 0.  # An ordinary gap cannot act as a scripted prefix.
    live[20, 4] = 0.
    rewards = np.zeros((84, 5), np.float32)
    rewards[19:22] = np.array([100., 10., 3.])[:, None]
    cut = np.zeros_like(reset)
    cut[22, :2] = True
    values = np.zeros((69, 5), np.float32)
    values[3] = 1.   # Decision zero, V(19).
    values[5] = 99.  # Decision four has already seen the sampled suffix.
    values[6] = 8.   # Artificial cut at POST 22.
    t = Trajectory((), (), (), rewards, reset, (), [],
                   outcome=GameOutcome(np.zeros_like(reset), np.zeros_like(reset), cut),
                   policy_chunks=PolicyChunkContext((), (), scripted=forced),
                   loss_weights=LossWeights(live, live))
    slots, weight = learner.chunk_policy_weights(t, 19, 4)
    np.testing.assert_array_equal(slots[0].T, [
        [0, 0, 1, 1], [0, 0, 1, 0], [0]*4, [0]*4, [0]*4])
    np.testing.assert_array_equal(weight[0], [1, 1, 0, 0, 0])
    loss, _, _, labels = shared_critic.aligned_loss(t, .5, jnp.asarray(values), 16, 4)
    np.testing.assert_allclose(labels[0, :2], [[6., 7.], [6., 7.]])
    np.testing.assert_allclose(loss[5, :2], 36.)
    np.testing.assert_allclose(loss[:5, :2], 0.)

  def test_mixed_practice_chunks(self):
    cfg, policy, _ = setup()
    state = dict(config=dataclasses.asdict(cfg), name_map={}, state=dict(policy=policy.get_state()))
    layout = Layout([
        Scenario(type='1v1', policies=('opponent', 'main'), max_frames=33),
        Scenario(type='2v2', policies=('main',)*4, max_frames=44),
        Scenario(type='combo', policies=('opponent', 'main', 'main')),
        Scenario(type='ledge_save'),
        Scenario(type='edgeguard_2v1', policies=('main',)*3),
    ], [2, 2, 2, 4, 2])
    games = []
    matches = {}
    for group in layout.groups:
      games.extend(dict(players={i+1: dolphin.AI() for i in range(group.num_players)},
                        stage=melee.Stage.BATTLEFIELD, infinite_time=False)
                   for _ in range(group.num_envs))
      matches[group.name] = Matchmaking.build(
          tuple(c.value for c in TAGS), ('',)*group.num_players, (['unconditioned'],)*group.num_players)
    rows = layout.agent_indices['main']
    pool = opponent_pool.OpponentPool(2500, 42)
    worker = JaxSimRolloutWorker(
        agent_kwargs={1: dict(state=state, platform='jax'),
                      2: dict(state=state, platform='jax', opponent_pool=pool)},
        agent_indices={1: rows, 2: opponent_pool.frozen_rows(layout)},
        layout=layout, learner_port=1, learner_policy=policy, collect_features=False,
        dolphin_kwargs=games, num_envs=len(games), rollout_length=84,
        matchmaking=matches, collect_policy_chunks=True,
        async_envs=True, inner_batch_size=2, copy_data=False)

    @nnx.jit
    def replay(p, t):
      return learner.unroll_action_chunks(p, t, t.initial_state, 65, advance_all=True)

    with worker.run():
      self.assertEqual(worker._view_slices[0], slice(0, len(rows)))
      for step in range(2):
        trajectories, _ = worker.rollout(84)
        t = trajectories[1]
        jax.tree.map(np.testing.assert_array_equal, t.states, t.policy_chunks.device_states)
        t = learner.update_rewards(t, learner.LearnerConfig().reward)
        np.testing.assert_array_equal(t.is_resetting, worker._resets[:, rows])
        self.assertTrue(t.is_resetting[1:].any())
        epoch = np.cumsum(t.is_resetting, axis=0)
        start = np.arange(0, 65, 4)
        future = start[:, None] + np.arange(1, 20)
        same_game = epoch[future] == epoch[start, None]
        for prev, action in zip(jax.tree.leaves(t.policy_chunks.previous_actions),
                                jax.tree.leaves(t.value_actions), strict=True):
          actual = np.asarray(prev)[:17].swapaxes(1, 2)
          np.testing.assert_array_equal(actual[same_game], np.asarray(action)[future][same_game])
        slots, _ = learner.chunk_policy_weights(t, 19, 4)
        valid = np.asarray(slots).reshape(-1, len(rows))[:65]
        self.assertFalse(np.any(valid & t.policy_chunks.scripted[:65]))
        self.assertFalse(np.any(valid & (t.loss_weights.policy[19:-1] == 0)))
        if not step:
          self.assertTrue(np.any(slots.any(axis=1) & ~slots[:, 0]))
          self.assertTrue(all(valid[:, layout.scenario_ids[rows] == i].any()
                              for i in range(len(layout.groups))))
        logits, _, cache = replay(policy, t)
        for got, actual in zip(jax.tree.leaves(logits), jax.tree.leaves(t.actions.logits), strict=True):
          np.testing.assert_allclose(np.asarray(got)[valid], np.asarray(actual[20:])[valid],
                                     atol=2e-5, rtol=1e-5)
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-5),
                     cache, worker._agents[0].agent.hidden_state)

  def test_forecasts_exclude_helpers_and_scripted_decisions(self):
    _, policy, frames = setup()
    # Duplicate a real training sample. Removing one copy must remove
    # both its numerator and its share of the target count.
    game = jax.tree.map(lambda x: jnp.repeat(x[:85, :1], 2, axis=1), frames.state_action.state)
    t = Trajectory(game, (), (), jnp.zeros((84, 2)), frames.is_resetting[:85], (), [])
    hidden = jnp.ones((17, 2, policy.network.output_size))
    slots = jnp.ones((17, 4, 2), bool)
    score = nnx.jit(forecasts.loss)
    _, both = score(policy, t, hidden, slots)
    masked = slots.at[:, :, 1].set(False)
    _, single = score(policy, t, hidden, masked)
    for name in ('movement', 'outcome', 'latent'):
      self.assertGreater(float(both[name][0, 0]), 0.)
      np.testing.assert_allclose(single[name].mean(), both[name].mean(), rtol=1e-5)
      self.assertEqual(float(single[name][0, 1]), 0.)
    # The IL outcome head can label a horizon even with no action
    # supervision. A fully scripted decision must have zero gradient.
    def objective(h):
      loss, _ = forecasts.loss(policy, t, h, masked.at[0].set(False))
      return loss.mean()
    grad = jax.jit(jax.grad(objective))(hidden)
    np.testing.assert_array_equal(grad[:, 1], 0.)
    np.testing.assert_array_equal(grad[0], 0.)
    self.assertGreater(float(jnp.linalg.norm(grad[1:, 0])), 0.)

  def test_worker_columns_and_handoff_ring_match_physical_order(self):
    from types import SimpleNamespace
    from slippi_ai import observations, sim_env
    from slippi_ai.sim_env.jax_rollout import RolloutHistory

    layout = Layout([
        Scenario(type='1v1', policies=('opponent', 'main'), max_frames=31),
        Scenario(type='ledge_save'),
        Scenario(type='2v2', policies=('main', 'opponent', 'opponent', 'main'), max_frames=49),
        Scenario(type='combo', policies=('opponent', 'main', 'main')),
    ], [2, 2, 3, 2])
    players = [{i+1: dolphin.AI(melee.Character.FOX) for i in range(g.num_players)}
               for g in layout.groups for _ in range(g.num_envs)]
    filt = SimpleNamespace(config=SimpleNamespace(animation=observations.AnimationConfig()),
                           require_timing=True, require_status=True)

    def make(compact):
      history = RolloutHistory(layout, 84, 4, filt)
      columns = history.columns if compact else np.arange(layout.num_players)
      env = sim_env.MultiprocessSimEnvironment(
          num_envs=len(players), players=players, stage=[melee.Stage.BATTLEFIELD]*len(players),
          layout=layout, trajectory=history.shared, view_columns=columns,
          action_delay=19, queued_delay=19, practice_skip=4,
          handoff_only=compact, inner_batch_size=2, runahead=5,
          sim_window=4 if compact else 1)
      self.addCleanup(env.stop)
      return env, columns

    reference, _ = make(False)
    packed, columns = make(True)
    pads = sim_env.neutral_controllers(layout.num_players)
    seats = np.arange(layout.num_players)
    # Release four committed inputs at once to the packed worker. The
    # reference consumes identical inputs individually across two rollovers.
    def send_block(tick):
      block = jax.tree.map(lambda x: np.broadcast_to(x, (4, len(x))).copy(), pads)
      ticks = tick + np.arange(4)[:, None]
      block.main_stick.x[:] = ((seats + ticks) % 5) / 4
      block.buttons.A[:] = (seats + ticks) % 7 == 0
      packed.push_window(4, [(slice(None), block)])

    np.testing.assert_array_equal(columns[layout.agent_indices['main']],
                                  np.arange(len(layout.agent_indices['main'])))
    for tick in range(170):
      expected, actual = reference.pop(), packed.pop()
      for x, y in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(x, y[columns])
      np.testing.assert_array_equal(reference.reward_data, packed.reward_data)
      np.testing.assert_array_equal(reference.outcome, packed.outcome)
      np.testing.assert_array_equal(reference.replay_inputs.warmup, packed.replay_frame > 0)
      np.testing.assert_array_equal(reference.replay_inputs.forced, packed.replay_frame > 19)
      pads.main_stick.x[:] = ((seats + tick) % 5) / 4
      pads.buttons.A[:] = (seats + tick) % 7 == 0
      for key in ('assignments', 'team_pass_data', 'team_hold_data'):
        np.testing.assert_array_equal(getattr(reference, key), getattr(packed, key))
      reference.push(pads)
      if tick % 4 == 0:
        send_block(tick)
