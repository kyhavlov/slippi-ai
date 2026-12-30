import dataclasses
import unittest
from unittest import mock

import fancyflags as ff
from absl import flags

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai import data, flag_utils, observations
from slippi_ai.jax import embed, jax_utils, learner as learner_lib, networks, policy_learner, saving, train_policy, value_function


def tiny_config():
  config = train_policy.Config(max_names=2)
  config.network['name'] = 'tx_like'
  config.network['tx_like'].update(hidden_size=4, num_layers=1, ffw_multiplier=1)
  config.controller_head['name'] = 'independent'
  config.policy.delay = 2
  config.policy.win_probability = True
  config.learner.use_shard_map = False
  return config


def make_policy(config):
  return saving.policy_from_config_dict(dataclasses.asdict(config))


def make_frames(policy):
  shape = (2, 7)
  return data.Frames(
      policy.network.dummy(shape), np.zeros(shape, bool), np.zeros((2, 6), np.float32),
      np.broadcast_to(np.array([[1], [-1]], np.float32), shape))


class ImitationJaxTest(unittest.TestCase):
  def test_packed_prefetch_keeps_batch_values_and_layout(self):
    transfer = train_policy._packed_transfer()
    pending = []
    for i in range(3):
      x = np.arange(14, dtype=np.float32).reshape(2, 7) + i
      buttons = np.where(x % 2, 0xffffffff, 0).astype(np.uint32)
      frames = data.Frames(
          state_action=data.StateAction(state=x[:, ::-1], action=buttons, name=()),
          is_resetting=x == 0, reward=x[:, 1:],
          outcome=np.broadcast_to(np.array([[1], [-1]], np.float32), x.shape),
          value_targets=np.where(x == 1, np.nan, x))
      pending.append((transfer(frames), jax.device_put(frames)))
    for staged, expected in pending:
      self.assertEqual(jax.tree.structure(staged), jax.tree.structure(expected))
      for a, b in zip(jax.tree.leaves(staged), jax.tree.leaves(expected), strict=True):
        self.assertIsInstance(a, jax.Array)
        self.assertEqual(a.dtype, b.dtype)
        np.testing.assert_array_equal(a, b)
    with self.assertRaisesRegex(ValueError, 'structure changed'):
      transfer(frames._replace(action_valid=x > 0))
    with self.assertRaisesRegex(ValueError, 'Expected shape'):
      transfer(frames._replace(reward=x))

  def test_training_dispatch_waits_one_step_and_drains_on_stop(self):
    for overlap in (False, True):
      events = []

      def step(frame, state):
        self.assertEqual(frame, state)
        events.append(('step', frame))
        return {'policy': {'step': frame}}, state + 1

      def wait(stats):
        events.append(('wait', stats['policy']['step']))

      model = mock.Mock()
      model.initial_state.return_value = 0
      model.step.side_effect = step
      manager = train_policy.TrainManager(model, mock.Mock(batch_size=1),
                                         overlap_updates=overlap)
      manager.batch_iterator = iter((None, i / 10., i) for i in range(3))
      with mock.patch.object(jax, 'block_until_ready', side_effect=wait):
        for i in range(2):
          stats, _ = manager.step()
          self.assertEqual(stats['policy']['step'], i)
        if overlap:
          self.assertEqual(events, [('step', 0), ('step', 1), ('wait', 0)])
        else:
          self.assertEqual(events, [('step', 0), ('wait', 0), ('step', 1), ('wait', 1)])
        manager.finish_update()
        self.assertEqual(events[-1], ('wait', 1))
        self.assertEqual(manager.finish_update(), 0.)
        manager.step()
        manager.stop()
        self.assertEqual(events[-2:], [('step', 2), ('wait', 2)])
        self.assertEqual(len(events), 6)
        self.assertEqual(manager.last_epoch, .2)
        self.assertEqual(manager.hidden_state, 3)

  def test_cosine_updates_both_optimizers_and_resumes_at_same_rate(self):
    config = learner_lib.LearnerConfig(
        learning_rate=0.02, use_shard_map=False,
        weight_decay=0.1, cautious_weight_decay=True,
        lr_decay=policy_learner.LRDecayConfig(steps=4, alpha=0.25))

    def make_learner():
      return learner_lib.Learner(
          nnx.Linear(1, 1, rngs=nnx.Rngs(0)),
          nnx.Linear(1, 1, rngs=nnx.Rngs(1)), config, compile=False)

    def update(agent):
      for model, optimizer in (
          (agent.policy, agent.policy_optimizer),
          (agent.value_function, agent.value_optimizer)):
        before = np.asarray(model.kernel[...]).copy()
        step = int(optimizer.step[...])
        expected_rate = .02 * (.25 + .75 * (1 + np.cos(np.pi * min(step, 4) / 4)) / 2)
        grads = jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param))
        optimizer.update(model, grads)
        np.testing.assert_allclose(
            before - model.kernel[...],
            expected_rate * (1 + config.weight_decay * np.maximum(before, 0)),
            rtol=2e-5, atol=1e-7)

    agent = make_learner()
    for _ in range(3):
      update(agent)
    restored = make_learner()
    jax_utils.set_module_state(restored, jax_utils.get_module_state(agent))
    for _ in range(3):
      update(agent)
      update(restored)
    jax.tree.map(np.testing.assert_array_equal,
                 jax_utils.get_module_state(agent), jax_utils.get_module_state(restored))

  def test_cosine_configuration_rejects_invalid_horizons_and_floors(self):
    for steps in (0, -1, float('inf'), float('nan')):
      with self.subTest(steps=steps), self.assertRaises(ValueError):
        policy_learner.LRDecayConfig(steps=steps)
    for alpha in (-.1, 1.1, float('nan')):
      with self.subTest(alpha=alpha), self.assertRaises(ValueError):
        policy_learner.LRDecayConfig(alpha=alpha)

  def test_cli_exposes_new_options_and_preserves_nested_factory_defaults(self):
    values = flags.FlagValues()
    holder = ff.DEFINE_dict('config', values,
                            **flag_utils.get_flags_from_dataclass(train_policy.Config))
    values(['test', '--config.learner.bf16=True', '--config.policy.win_probability=True',
            '--config.policy.win_probability_state=True',
            '--config.learner.weight_decay=0.001', '--config.learner.cautious_weight_decay=True',
            '--config.embed.items.type=MLP', '--config.embed.items.mlp_sizes=128,32',
            '--config.name_whitelist=Master Player,Cody'])
    config = flag_utils.dataclass_from_dict(train_policy.Config, holder.value)
    self.assertTrue(config.learner.bf16)
    self.assertEqual(config.learner.weight_decay, 0.001)
    self.assertTrue(config.learner.cautious_weight_decay)
    self.assertTrue(config.policy.win_probability)
    self.assertTrue(config.policy.win_probability_state)
    self.assertEqual(config.embed.items.type, embed.ItemsType.MLP)
    self.assertEqual(config.embed.items.mlp_sizes, (128, 32))
    self.assertEqual(config.name_whitelist, 'Master Player,Cody')
    self.assertEqual(config.embed.controller.custom_v1,
                     train_policy.Config().embed.controller.custom_v1)

  def test_win_labels_mask_unknowns_and_do_not_change_action_or_trunk_gradients(self):
    policy = make_policy(tiny_config())
    frames = make_frames(policy)
    state = policy.initial_state(2)
    def run(p, weight):
      return policy_learner._policy_loss_fn(p, frames, state, win_loss_weight=weight)
    losses, metrics, _ = run(policy, 1)
    self.assertEqual(metrics['win']['loss'].shape, (2, 4))
    np.testing.assert_allclose(metrics['win']['loss'][0], np.log(2))
    np.testing.assert_array_equal(metrics['win']['loss'][1], 0)
    np.testing.assert_array_equal(metrics['win']['valid'][1], 0)
    grads = [nnx.grad(lambda p: run(p, weight)[0].mean())(policy) for weight in (0, 1)]
    jax.tree.map(np.testing.assert_array_equal, grads[0]['network'], grads[1]['network'])
    self.assertTrue(any(np.any(x) for x in jax.tree.leaves(grads[1]['win_head'])))
    np.testing.assert_array_equal(run(policy, 0)[1]['loss'], metrics['loss'])
    # Targets are aligned to observed states, not the delayed action indices.
    frames = frames._replace(outcome=np.broadcast_to(
        np.array([1, -1, 0, -1, 1, 1, 1], np.float32), (2, 7)))
    _, metrics, _ = run(policy, 1)
    np.testing.assert_array_equal(metrics['win']['valid'][0], [1, 0, 1, 0])

  def test_bf16_jit_and_shard_map_keep_master_parameters_and_optimizer_fp32(self):
    for sharded in (False, True):
      with self.subTest(sharded=sharded):
        config = tiny_config()
        config.learner.bf16 = True
        config.learner.weight_decay = 0.001
        config.learner.cautious_weight_decay = True
        config.learner.use_shard_map = sharded
        policy = make_policy(config)
        frames = make_frames(policy)
        learner = policy_learner.PolicyLearner(
            policy, config.learner, mesh=jax_utils.get_mesh() if sharded else None)
        state = learner.initial_state(2, nnx.Rngs(0))
        metrics, state = learner.step(frames, state)
        self.assertTrue(np.isfinite(metrics['policy']['loss']).all())
        metrics, state = learner.step(frames, state)
        for leaf in jax.tree.leaves(state):
          self.assertEqual(leaf.dtype, jnp.bfloat16)
        for leaf in jax.tree.leaves(nnx.state(learner, nnx.Param)):
          self.assertEqual(leaf.dtype, jnp.float32)
        for leaf in jax.tree.leaves(nnx.state(learner.policy_optimizer)):
          if jnp.issubdtype(leaf.dtype, jnp.floating):
            self.assertEqual(leaf.dtype, jnp.float32)
        restored = policy_learner.PolicyLearner(make_policy(config), config.learner,
            mesh=jax_utils.get_mesh() if sharded else None)
        saved = jax_utils.get_module_state(learner)
        jax_utils.set_module_state(restored, saved)
        jax.tree.map(np.testing.assert_array_equal, saved, jax_utils.get_module_state(restored))

  def test_value_bf16_keeps_master_parameters_and_optimizer_fp32(self):
    for sharded in (False, True):
      with self.subTest(sharded=sharded):
        config = tiny_config()
        policy = make_policy(config)
        vf = value_function.ValueFunction(nnx.Rngs(3), config.network, 2, config.embed)
        learner = learner_lib.Learner(policy, vf, learner_lib.LearnerConfig(
            bf16=True, use_shard_map=sharded, value_bf16=True, batched_lstm_gradients=True),
            mesh=jax_utils.get_mesh() if sharded else None)
        lstms = [layer for _, layer in nnx.iter_graph(vf) if isinstance(layer, networks.LSTM)]
        self.assertTrue(lstms and all(layer.batch_weight_gradients for layer in lstms))
        initial = learner.initial_state(2, nnx.Rngs(0))
        frames = make_frames(policy)
        for _ in range(2):
          metrics, initial = learner.step(frames, initial)
          self.assertTrue(np.isfinite(metrics['value']['loss']).all())
          self.assertEqual(metrics['value']['loss'].dtype, jnp.float32)
          for leaf in jax.tree.leaves(initial[1]):
            self.assertEqual(leaf.dtype, jnp.bfloat16)
        for leaf in jax.tree.leaves(nnx.state(vf, nnx.Param)):
          self.assertEqual(leaf.dtype, jnp.float32)
        for leaf in jax.tree.leaves(nnx.state(learner.value_optimizer)):
          if jnp.issubdtype(leaf.dtype, jnp.floating):
            self.assertEqual(leaf.dtype, jnp.float32)

  def test_batched_lstm_gradient_preserves_outputs_and_resets(self):
    for dtype, tolerance in ((jnp.float32, 2e-6), (jnp.float16, .001), (jnp.bfloat16, .005)):
      with self.subTest(dtype=dtype):
        model = networks.LSTM(nnx.Rngs(4), 8, 16)
        model = jax_utils.cast_params_to_dtype(model, dtype)
        inputs = jax.random.normal(jax.random.key(2), (7, 3, 8)).astype(dtype)
        state = tuple(jnp.full((3, 16), .1, dtype) for _ in range(2))
        reset = jnp.zeros((7, 3), bool).at[0, 0].set(True).at[4, 2].set(True)

        def unroll(m, x, initial):
          outputs, final = m.unroll(x, reset, initial)
          loss = jnp.mean(outputs.astype(jnp.float32)) + sum(
              jnp.mean(s.astype(jnp.float32)) for s in final)
          return loss, (outputs, final)

        run = nnx.jit(nnx.value_and_grad(unroll, argnums=(0, 1, 2), has_aux=True))
        original, original_grad = run(model, inputs, state)
        model.batch_weight_gradients = True
        batched, batched_grad = run(model, inputs, state)
        jax.tree.map(np.testing.assert_array_equal, original, batched)
        for a, b in zip(original_grad, batched_grad):
          a, b = [np.concatenate([np.asarray(x, np.float32).ravel()
                                   for x in jax.tree.leaves(g)]) for g in (a, b)]
          self.assertLessEqual(np.linalg.norm(a - b), tolerance * np.linalg.norm(a))

  def test_critic_delay_alignment_matches_jit_and_shard_map(self):
    config = tiny_config()
    policy = make_policy(config)
    vf = value_function.ValueFunction(nnx.Rngs(3), config.network, 2, config.embed)
    frames = make_frames(policy)
    learner = learner_lib.Learner(policy, vf, learner_lib.LearnerConfig(),
                                   mesh=jax_utils.get_mesh())
    initial = learner.initial_state(2, nnx.Rngs(0))
    sharded, sharded_state = learner.step(frames, initial, train=False, compile=True)
    initial = learner.initial_state(2, nnx.Rngs(0))
    ordinary, ordinary_state = learner.step(frames, initial, train=False, compile=False)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6),
                 sharded['value'], ordinary['value'])
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6),
                 sharded_state[1], ordinary_state[1])
    self.assertEqual(sharded['value']['loss'].shape, (2, 4))

  def test_policy_loss_ignores_padded_targets_in_reporting(self):
    metrics = dict(loss=np.array([[2., 3.], [4., 0.]]),
                   action_valid=np.array([[1, 1], [1, 0]]))
    self.assertEqual(train_policy._mean_loss(metrics, 'action_valid'), 3.)
    collapsed = dict(loss=np.array([.5, 0.]), action_valid=np.array([.25, 0.]))
    self.assertEqual(train_policy._mean_loss(collapsed, 'action_valid'), 2.)
    self.assertEqual(train_policy._mean_loss(dict(loss=metrics['loss']), 'action_valid'), 2.25)

  def test_win_metrics_normalize_only_resolved_frames(self):
    player = data.PlayerMeta(np.array([2, 3]), np.array(['a', 'b']), np.array([0, 1]))
    meta = data.ReplayMeta(player, player, player, player, np.array([2, 2]),
                           np.array(['x', 'y']), np.array([True, False]))
    info = data.ReplayInfo(np.array(['x', 'y']), np.array([0, 2]), np.array([1, 1]),
                           np.array(['a', 'b']), meta)
    chunk = data.ChunkMeta(np.array([3599, 10800]), np.array([3601, 10802]), info)
    metrics = dict(valid=np.array([[1, 0], [1, 1]], np.float32),
                   loss=np.array([[2, 0], [4, 6]], np.float32),
                   brier=np.array([[.1, 0], [.2, .3]], np.float32))
    accumulator = train_policy.WinMetrics()
    accumulator.add(metrics, chunk)
    result = accumulator.report()
    self.assertEqual(result['all']['bce'], 4)
    self.assertEqual(result['all']['coverage'], .75)
    self.assertEqual(result['mode/singles']['bce'], 2)
    self.assertEqual(result['mode/doubles']['bce'], 5)
    self.assertIsNone(result['phase/minutes_1_to_3']['bce'])
    self.assertEqual(result['phase/after_3_minutes']['known_frames'], 2)

  def test_enhanced_rejects_four_player_layout_and_old_policy_config_loads(self):
    config = tiny_config()
    config.network['embed']['name'] = 'enhanced'
    with self.assertRaisesRegex(ValueError, 'two player slots'):
      make_policy(config)
    old = dataclasses.asdict(tiny_config())
    old['version'] = 1
    old.pop('observation')
    make_policy_from_old = saving.policy_from_config_dict(old)
    self.assertEqual(make_policy_from_old.delay, 2)
    self.assertFalse(observations.config_from_checkpoint(old).animation.mask)


if __name__ == '__main__':
  unittest.main()
