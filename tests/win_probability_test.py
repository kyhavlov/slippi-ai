import pickle
import dataclasses
import unittest

import jax
import jax.numpy as jnp
import melee_sim
import numpy as np
from flax import nnx
from melee.enums import Character

from slippi_ai import data, flag_utils
from slippi_ai.evaluators import GameOutcome, LossWeights, Trajectory
from slippi_ai.jax import controller_heads, embed, jax_utils, networks, policies, saving, tf_checkpoint, train_lib, value_function
from slippi_ai.jax import win_probability as win
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env.observations import OUTCOME_DTYPE, TEAM_IDS, write_outcomes


def outcome(shape):
  return GameOutcome(np.zeros(shape, np.float32), np.zeros(shape, bool), np.zeros(shape, bool))


def make_learner(enabled, source='critic', delay=0, batches=1):
  embedding = embed.EmbedConfig()
  config = dict(name='mlp', mlp=dict(depth=1, width=4), embed=dict(name='simple', simple={}))
  network = networks.build_embed_network(nnx.Rngs(1), embedding, 1, config)
  policy = policies.Policy(network, controller_heads.Independent(
      nnx.Rngs(2), network.output_size, embedding.make_controller_embedding()),
      delay=delay, win_probability=enabled and source == 'policy')
  vf = value_function.ValueFunction(nnx.Rngs(3), config, 1, embedding,
                                    win_probability=enabled)
  return learner.Learner(
      learner.LearnerConfig(
          win_probability=win.Config(enabled=enabled, source=source, target_batches=batches),
          ppo=learner.PPOConfig(num_batches=batches), microbatch_size=1),
      policy, nnx.clone(policy), vf)


class WinProbabilityTest(unittest.TestCase):
  def test_long_targets_cross_rollout_boundaries_but_not_episode_boundaries(self):
    p = np.linspace(.1, .9, 241, dtype=np.float32)[:, None]
    end = outcome(p.shape)
    end.terminal[180] = True
    end.result[180] = 1
    reset = np.zeros(p.shape, bool)
    reset[181] = True
    probabilities = [p[i:i + 81] for i in (0, 80, 160)]
    outcomes = [jax.tree.map(lambda x: x[i:i + 81], end) for i in (0, 80, 160)]
    resets = [reset[i:i + 81] for i in (0, 80, 160)]
    short = win.batch_targets(probabilities, outcomes, resets, 1)
    long = win.batch_targets(probabilities, outcomes, resets, 3)
    self.assertEqual(sum(np.asarray(x[1]).sum() for x in short), 20)
    self.assertEqual(sum(np.asarray(x[1]).sum() for x in long), 180)
    np.testing.assert_array_equal(long[0][0], 1)
    np.testing.assert_array_equal(long[1][0], 1)
    np.testing.assert_allclose(long[2][0][21:], .9)
    self.assertFalse(np.asarray(long[2][2][20]).any())

  def test_head_gradient_scale_only_scales_feature_gradient(self):
    head = win.make_head(4, nnx.Rngs(2))
    head.layers[2].kernel[...] = jnp.ones_like(head.layers[2].kernel[...]) * .01
    features = jnp.ones((3, 2, 4))
    def loss(h, x, scale):
      return jax.nn.softplus(-win.logits(h, x, scale)).mean()
    feature_grads = [jax.grad(lambda x: loss(head, x, scale))(features)
                     for scale in (0, .01, 1)]
    np.testing.assert_array_equal(feature_grads[0], 0)
    self.assertTrue(np.any(feature_grads[2]))
    np.testing.assert_allclose(feature_grads[1], feature_grads[2] * .01, rtol=1e-5)
    grads = [nnx.grad(lambda h: loss(h, features, scale))(head) for scale in (0, .01, 1)]
    jax.tree.map(np.testing.assert_array_equal, grads[0], grads[1])
    jax.tree.map(np.testing.assert_array_equal, grads[0], grads[2])

  def test_policy_head_graft_preserves_policy_and_optimizer(self):
    old = make_learner(True)
    gradients = jax.tree.map(jnp.ones_like, nnx.state(old.policy, nnx.Param))
    old.policy_optimizer.update(old.policy, gradients)
    original = old.get_state()
    grafted = make_learner(True, source='policy')
    grafted.restore_from_imitation(original)
    restored = grafted.get_state()
    for path, leaf in jax.tree_util.tree_flatten_with_path(original)[0]:
      target = restored
      for key in path:
        target = target[key.key]
      np.testing.assert_array_equal(leaf, target)
    for path, leaf in jax.tree_util.tree_flatten_with_path(restored['policy_optimizer'])[0]:
      if any(getattr(key, 'key', None) == 'win_head' for key in path):
        np.testing.assert_array_equal(leaf, 0)
    inputs = old.policy.network.dummy((3, 1))
    frames = data.Frames(inputs, np.zeros((3, 1), bool), np.zeros((2, 1)))
    a = old.policy.unroll(frames, old.policy.initial_state(1))
    b = grafted.policy.unroll(frames, grafted.policy.initial_state(1))
    jax.tree.map(np.testing.assert_array_equal, a, b)
    resumed = make_learner(True, source='policy')
    resumed.restore_from_imitation(pickle.loads(pickle.dumps(restored)))
    jax.tree.map(np.testing.assert_array_equal, restored, resumed.get_state())

    config = dataclasses.asdict(train_lib.Config())
    config.update(max_names=1, network=dict(name='mlp', mlp=dict(depth=1, width=4),
                                           embed=dict(name='simple', simple={})))
    config['policy']['win_probability'] = True
    config['controller_head'] = dict(name='independent', independent={})
    checkpoint = dict(config=config, state=restored)
    for loader in (saving.load_policy_from_state, tf_checkpoint.load_policy_from_tf_state):
      loaded = loader(checkpoint)
      jax.tree.map(np.testing.assert_array_equal, grafted.policy.get_state(), loaded.get_state())

  def test_policy_head_ppo_uses_state_time_targets_with_action_delay(self):
    agent = make_learner(True, source='policy', delay=2, batches=3)
    policy = agent.policy
    actions = policy.controller_head.dummy_sample_outputs((6, 2))
    delayed = [jax.tree.map(lambda x: x[-1], actions)] * 2
    end = outcome((6, 2))
    end.terminal[-1] = True
    end.result[-1] = 1
    trajectory = Trajectory(
        states=policy.network.dummy((6, 2)).state,
        name=np.zeros((6, 2), np.int32), actions=actions,
        rewards=np.zeros((5, 2), np.float32), is_resetting=np.zeros((6, 2), bool),
        initial_state=policy.initial_state(2), delayed_actions=delayed, outcome=end)
    predictions, = agent.predict_win(trajectory)
    np.testing.assert_array_equal(predictions, .5)
    teacher_logits = jax.tree.map(lambda x: x[:-1], actions.logits)
    labels = jnp.arange(10, dtype=jnp.float32).reshape(5, 2) / 10
    valid = jnp.ones((5, 2), bool)
    agent.policy.win_head.layers[2].bias[...] = jnp.ones((1,))
    _, metrics = agent.ppo_loss(policy, jnp.zeros((5, 2)), teacher_logits,
                                trajectory, (labels, valid, valid))
    expected = jax.nn.softplus(jnp.ones((3, 2))) - labels[:3]
    np.testing.assert_allclose(metrics['win_probability']['loss'], expected, rtol=1e-6)
    policy_weights = np.ones((6, 2), np.float32)
    policy_weights[:2] = 0
    weighted = trajectory._replace(loss_weights=LossWeights(policy_weights, np.ones((6, 2))))
    _, metrics = agent.ppo_loss(policy, jnp.zeros((5, 2)), teacher_logits,
                                weighted, (labels, valid, valid))
    # Auxiliary state supervision remains valid before delayed actions and
    # after individual elimination; only recorded warmup masks the features.
    np.testing.assert_allclose(metrics['win_probability']['loss'], expected, rtol=1e-6)
    # Exercise microbatching, joint optimization and fixed targets across epochs.
    _, metrics = agent._ppo([trajectory] * 3, agent.initial_state(2), 1, jit=True)
    self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(metrics)))
    self.assertEqual(len(metrics['_win_predictions']), 3)

  def test_targets_anchor_outcomes_and_stop_at_resets_and_cutoffs(self):
    p = jnp.array([.1, .2, .3, .9, .8, .7, .6])[:, None]
    end = outcome(p.shape)
    end.terminal[2] = True
    end.result[2] = 1
    end.truncated[5] = True
    resets = np.zeros(p.shape, bool)
    resets[[0, 3, 6]] = True
    labels, known, valid = jax.jit(win.targets)(p, end, resets)
    np.testing.assert_allclose(labels[:, 0], [1, 1, .3, .7, .7, .7])
    np.testing.assert_array_equal(known[:, 0], [1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(valid[:, 0], [1, 1, 0, 1, 1, 0])
    grads = jax.grad(lambda x: win.targets(x, end, resets)[0].sum())(p)
    np.testing.assert_array_equal(grads, 0)

  def test_unfinished_segment_bootstraps_without_discount(self):
    p = jnp.array([[.2, .9], [.4, .7], [.8, .1]])
    labels, known, valid = win.targets(p, outcome(p.shape), np.zeros(p.shape, bool))
    np.testing.assert_allclose(labels, [[.8, .1], [.8, .1]])
    self.assertFalse(np.asarray(known).any())
    self.assertTrue(np.asarray(valid).all())

  def test_team_outcomes_do_not_treat_individual_elimination_as_a_loss(self):
    for count in (2, 3, 4):
      with self.subTest(players=count):
        frame = np.zeros(3, melee_sim.dtypes.gamestate_dtype())
        slots = frame['slots'][:, :count]
        slots['source_player'] = np.arange(count)
        slots['present'] = 1
        slots['stocks'] = 1
        # Team 1 wins lane 0; lane 1 merely reaches an artificial cutoff.
        for source, team in enumerate(TEAM_IDS[count]):
          if team == 0:
            slots['stocks'][0, source] = 0
        slots['stocks'][2, 1] = 0
        terminal = np.zeros(3, melee_sim.terminal_dtype())
        terminal['match_ended'][0] = 1
        terminal['done'][:2] = 1
        terminal['max_frame_reached'][1] = 1
        output = np.zeros(count * 5, OUTCOME_DTYPE)
        write_outcomes(frame, terminal, np.zeros(3, bool), output, count, slice(1, 4))
        rows = output.reshape(count, 5)
        np.testing.assert_array_equal(rows['result'][:, 1], TEAM_IDS[count])
        np.testing.assert_array_equal(rows['terminal'][:, 1], True)
        np.testing.assert_array_equal(rows['truncated'][:, 2], True)
        self.assertFalse(rows['terminal'][:, [0, 2, 3, 4]].any())
        self.assertFalse(rows['truncated'][:, [0, 3, 4]].any())
        write_outcomes(frame, terminal, np.ones(3, bool), output, count, slice(1, 4))
        self.assertFalse(output['terminal'].any())
        self.assertFalse(output['truncated'].any())

  def test_calibration_carries_forecasts_until_a_real_outcome(self):
    monitor = win.Calibration(1)
    pending = outcome((3, 1))
    monitor.update(np.array([[.2], [.4]]), pending,
                   np.array([[True], [False], [False]]), np.ones((2, 1), bool))
    self.assertEqual(monitor.flush()['forecasts'], 0)
    end = outcome((3, 1))
    end.terminal[-1] = True
    end.result[-1] = 1
    monitor.update(np.array([[.6], [.8]]), end, np.zeros((3, 1), bool), np.ones((2, 1), bool))
    result = monitor.flush()
    self.assertEqual(result['completed_perspectives'], 1)
    self.assertEqual(result['forecasts'], 4)
    self.assertAlmostEqual(result['brier'], .3)
    self.assertAlmostEqual(result['log_loss'], -np.log([.2, .4, .6, .8]).mean())
    self.assertAlmostEqual(result['accuracy'], .5)
    self.assertAlmostEqual(result['bins']['2']['observed'], 1)
    self.assertEqual(monitor.flush()['forecasts'], 0)

  def test_calibration_discards_cutoffs_and_recorded_warmup(self):
    monitor = win.Calibration(1)
    end = outcome((4, 1))
    end.truncated[2] = True
    monitor.update(np.array([[.1], [.3], [.9]]), end,
                   np.array([[True], [False], [False], [True]]),
                   np.array([[False], [True], [False]]))
    result = monitor.flush()
    self.assertEqual(result['truncated_perspectives'], 1)
    self.assertEqual(result['forecasts'], 0)
    self.assertFalse(monitor.pending.any())

  def test_opening_calibration_matches_go_forecast_to_later_result(self):
    monitor = win.Calibration(2)
    games = jax.tree.map(np.asarray, make_learner(False).policy.network.dummy((131, 2)).state)
    games = games._replace(
        p0=games.p0._replace(stocks_left=np.full((131, 2), 4),
                            character=np.full((131, 2), Character.FOX.value)),
        p2=games.p2._replace(stocks_left=np.full((131, 2), 4),
                            character=np.full((131, 2), Character.MARTH.value)))
    end = outcome((131, 2))
    end.terminal[-1, 0] = True
    end.result[-1, 0] = 1
    end.truncated[-1, 1] = True
    resets = np.zeros((131, 2), bool)
    resets[0] = True
    probabilities = np.full((130, 2), .6)
    for start, stop in ((0, 80), (80, 130)):
      monitor.update(probabilities[start:stop],
                     jax.tree.map(lambda x: x[start:stop + 1], end),
                     resets[start:stop + 1], np.ones((stop - start, 2), bool),
                     jax.tree.map(lambda x: x[start:stop + 1], games))
      metrics = monitor.flush()
    opening = metrics['opening']['character/1v1/FOX']
    self.assertEqual(opening['count'], 1)
    self.assertAlmostEqual(opening['predicted'], .6)
    self.assertEqual(opening['observed'], 1)
    self.assertAlmostEqual(opening['brier'], .16)
    self.assertNotIn('opening', monitor.flush())

  def test_phase_one_preserves_existing_advantages_and_critic_gradients(self):
    agent = make_learner(True)
    vf = agent.value_function
    frames = data.Frames(vf.network.dummy((4, 1)), np.zeros((4, 1), bool),
                         np.ones((3, 1), np.float32))
    end = outcome((4, 1))
    end.terminal[-1] = True
    end.result[-1] = 1
    state = vf.initial_state(1, nnx.Rngs(0))
    plain, _ = vf.loss(frames, state, .5)
    enabled, _ = vf.loss(frames, state, .5, outcome=end, win_config=win.Config(enabled=True))
    np.testing.assert_array_equal(enabled.advantages, plain.advantages)
    np.testing.assert_array_equal(enabled.returns, plain.returns)
    np.testing.assert_array_equal(enabled.metrics['_win_predictions'], .5)
    losses = lambda model, config: model.loss(frames, state, .5, outcome=end, win_config=config)[0].loss.mean()
    old_grads = nnx.to_pure_dict(nnx.grad(lambda m: losses(m, None))(vf))
    new_grads = nnx.to_pure_dict(nnx.grad(lambda m: losses(m, win.Config(enabled=True)))(vf))
    for key in ('network', 'value_head'):
      jax.tree.map(np.testing.assert_array_equal, old_grads[key], new_grads[key])
    self.assertTrue(any(np.any(x) for x in jax.tree.leaves(new_grads['win_head'])))
    weighted, _ = vf.loss(frames, state, .5, outcome=end,
                           win_config=win.Config(enabled=True, advantage_weight=2))
    np.testing.assert_allclose(weighted.advantages, plain.advantages + 1)

  def test_old_checkpoint_graft_preserves_optimizer_and_new_head_roundtrip(self):
    old = make_learner(False)
    vf = old.value_function
    frames = data.Frames(vf.network.dummy((3, 1)), np.zeros((3, 1), bool),
                         np.ones((2, 1), np.float32))
    state = vf.initial_state(1, nnx.Rngs(0))
    grads = nnx.grad(lambda m: m.loss(frames, state, .5)[0].loss.mean())(vf)
    old.value_optimizer.update(vf, grads)
    original = old.get_state()
    grafted = make_learner(True)
    grafted.restore_from_imitation(original)
    restored = grafted.get_state()
    for path, leaf in jax.tree_util.tree_flatten_with_path(original)[0]:
      target = restored
      for key in path:
        target = target[key.key]
      np.testing.assert_array_equal(leaf, target)
    for path, leaf in jax.tree_util.tree_flatten_with_path(restored['value_optimizer'])[0]:
      if any(getattr(key, 'key', None) == 'win_head' for key in path):
        np.testing.assert_array_equal(leaf, 0)
    resumed = make_learner(True)
    resumed.restore_from_imitation(pickle.loads(pickle.dumps(restored)))
    jax.tree.map(np.testing.assert_array_equal, restored, resumed.get_state())
    config = flag_utils.dataclass_from_dict(train_lib.ValueFunctionConfig, {})
    self.assertFalse(config.win_probability)

  def test_trajectory_batch_preserves_outcome_alignment(self):
    def trajectory(result):
      end = outcome((3, 1))
      end.result[-1] = result
      end.terminal[-1] = True
      return Trajectory(states=(), name=np.zeros((3, 1)), actions=(), rewards=np.zeros((2, 1)),
                        is_resetting=np.zeros((3, 1), bool), initial_state=(),
                        delayed_actions=[], outcome=end)
    batched = Trajectory.batch([trajectory(1), trajectory(0)])
    np.testing.assert_array_equal(batched.outcome.result[-1], [1, 0])
    self.assertEqual(batched.outcome.terminal.shape, (3, 2))


if __name__ == '__main__':
  unittest.main()
