import dataclasses
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import melee
import numpy as np
from flax import nnx

from slippi_ai import data, flag_utils, reward
from slippi_ai.evaluators import LossWeights, Trajectory
from slippi_ai.jax import controller_heads, embed, jax_utils, networks, policies, value_function
from slippi_ai.jax.agents import DType
from slippi_ai.jax.rl import learner, run_lib


class JaxRlLearnerTest(unittest.TestCase):
  def test_numbered_policy_saves(self):
    config = run_lib.config_from_dict({'runtime': {
        'save_at_policy_updates': [1000, 2000], 'save_every_policy_updates': 5000}})
    save = config.runtime.should_save_policy
    self.assertEqual([n for n in range(1, 15001) if save(n - 1, n)],
                     [1000, 2000, 5000, 10000, 15000])
    self.assertFalse(save(1000, 1000))  # Skipped step at a milestone.
    self.assertFalse(save(5000, 5001))  # First step after resume.
    self.assertTrue(save(1999, 2001))
    self.assertFalse(run_lib.RuntimeConfig().should_save_policy(0, 1000))
    self.assertTrue(run_lib.RuntimeConfig(save_every_policy_updates=1000)
                    .should_save_policy(999, 1000))

  def test_dynamic_agent_config_restores_expanded_character_domain(self):
    characters = [melee.Character.FOX, melee.Character.SHEIK]
    config = run_lib.AgentConfig(name=['Darkatma'], name_allowlist='ALL:Darkatma')
    with mock.patch.object(run_lib.eval_lib, 'allowed_characters', return_value=characters):
      config.check_allowed_chars({'config': {}})
    restored = flag_utils.dataclass_from_dict(run_lib.AgentConfig, dataclasses.asdict(config))
    self.assertEqual(restored, config)
    with self.assertRaisesRegex(ValueError, 'Number of characters'):
      run_lib.AgentConfig(name=['Darkatma'], char=characters)

  def test_batched_lstm_gradients_only_on_trainable_networks(self):
    embed_config = embed.EmbedConfig()
    network_config = dict(name='lstm', lstm=dict(hidden_size=4),
                          embed=dict(name='simple', simple={}))

    def flags(model):
      return [m.batch_weight_gradients for _, m in nnx.iter_graph(model)
              if isinstance(m, networks.LSTM)]

    for settings in ({}, {'batched_lstm_gradients': True}):
      config = run_lib.config_from_dict({'learner': settings}).learner
      network = networks.build_embed_network(nnx.Rngs(1), embed_config, 1, network_config)
      policy = policies.Policy(network, controller_heads.Independent(
          nnx.Rngs(2), network.output_size, embed_config.make_controller_embedding()))
      critic = value_function.ValueFunction(nnx.Rngs(3), num_names=1,
          embed_config=embed_config, network_config=network_config)
      agent = learner.Learner(config, policy, nnx.clone(policy), critic)
      self.assertEqual(flags(agent.policy), [bool(settings)])
      self.assertEqual(flags(agent.value_function), [bool(settings)])
      self.assertEqual(flags(agent.teacher), [False])

  def test_fp16_value_scaling_preserves_small_batched_gradients(self):
    class Critic(nnx.Module):
      def __init__(self):
        self.value = nnx.Param(jnp.array(0., jnp.float32))

      def loss(self, frames, initial_state, discount, **kwargs):
        del discount, kwargs
        values = jnp.broadcast_to(self.value[...], frames.reward.shape).astype(jnp.float32)
        advantages = frames.reward - values
        losses = jnp.square(advantages)
        return value_function.ValueOutputs(frames.reward, advantages, losses,
                                           {'loss': losses}), initial_state

    def update(dtype, scale=None):
      config = learner.LearnerConfig(value_dtype=dtype, value_loss_scale=scale,
          value_mbs=2048, learning_rate=.001)
      policy = nnx.Linear(1, 1, rngs=nnx.Rngs(0))
      policy.controller_head = type('Head', (), {'controller_embedding': None})()
      critic = Critic()
      agent = learner.Learner(config, policy, nnx.clone(policy), critic)
      trajectory = Trajectory(states=(), name=(),
          actions=controller_heads.SampleOutputs((), ()),
          rewards=np.full((80, 2048), 2.**-12, np.float32),
          is_resetting=np.zeros((81, 2048), bool), initial_state=(), delayed_actions=[])
      agent.train_vf(trajectory, (), jnp.full((2048,), agent.current_discount()))
      return float(critic.value[...])

    reference = update(DType.FP32)
    self.assertGreater(reference, .0009)
    self.assertEqual(update(DType.FP16, 1), 0)
    self.assertAlmostEqual(update(DType.FP16), reference, places=6)
    for dtype in (DType.FP32, DType.BF16):
      self.assertIsNone(learner.LearnerConfig(value_dtype=dtype).value_loss_scale)
    self.assertEqual(learner.LearnerConfig(
        value_dtype=DType.FP16, value_loss_scale=128).value_loss_scale, 128)

  def test_rollout_warmup_accepts_native_rewards_without_changing_learner_state(self):
    config = embed.EmbedConfig()
    network_config = dict(name='lstm', lstm=dict(hidden_size=4),
                          embed=dict(name='simple', simple={}))
    network = networks.build_embed_network(nnx.Rngs(1), config, 1, network_config)
    policy = policies.Policy(network, controller_heads.Independent(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding()))
    teacher = nnx.clone(policy)
    nnx.update(teacher, jax.tree.map(jnp.copy, nnx.state(teacher)))
    vf = value_function.ValueFunction(nnx.Rngs(3), num_names=1,
        embed_config=config, network_config=network_config)
    agent = learner.Learner(learner.LearnerConfig(microbatch_size=1),
                            policy, teacher, vf)
    states = jax.tree.map(np.asarray, network.dummy((5, 2)).state)
    trajectory = Trajectory(states=states, name=np.zeros((5, 2), np.int32),
        actions=policy.controller_head.dummy_sample_outputs((5, 2)),
        rewards=np.full((4, 2), np.nan, np.float32),
        is_resetting=np.zeros((5, 2), bool),
        initial_state=policy.initial_state(2, nnx.Rngs(4)), delayed_actions=[],
        reward_data=reward.reward_frames(states))
    before = agent.get_state()
    hidden = agent.initial_state(2)
    before_hidden = jax.tree.map(lambda x: np.asarray(x).copy(), hidden)
    metrics, after_hidden = agent.unroll(trajectory, hidden)
    self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(metrics)))
    jax.tree.map(np.testing.assert_array_equal, before, agent.get_state())
    self.assertTrue(any(np.any(np.asarray(a) != np.asarray(b))
                        for a, b in zip(jax.tree.leaves(before_hidden), jax.tree.leaves(after_hidden))))

  def test_retired_experiments_cannot_resume_as_baseline_training(self):
    for saved_config, error in (({'gae_lambda': .993608849045455}, 'GAE training'),
                                ({'optimizer': 'muon_adam'}, 'optimizer must be'),
                                ({'lr_decay': {'frames': 1000}}, 'Frame-based LR decay')):
      with self.subTest(saved_config=saved_config), tempfile.TemporaryDirectory() as folder:
        config = run_lib.Config(restore='retired.pkl',
            runtime=run_lib.RuntimeConfig(expt_dir=folder))
        checkpoint = {'rl_config': {'learner': saved_config}}
        with mock.patch.object(run_lib.jax_saving, 'load_state_from_disk', return_value=checkpoint):
          with self.assertRaisesRegex(ValueError, error):
            run_lib.run(config)

  def test_captured_curriculum_cannot_resume_as_ordinary_games(self):
    with tempfile.TemporaryDirectory() as folder:
      config = run_lib.Config(restore='curriculum.pkl',
          runtime=run_lib.RuntimeConfig(expt_dir=folder))
      checkpoint = {'rl_config': {'learner': {}, 'actor': {'sim_curriculum_envs': 768}}}
      with mock.patch.object(run_lib.jax_saving, 'load_state_from_disk', return_value=checkpoint):
        with self.assertRaisesRegex(ValueError, 'Captured-punish curriculum'):
          run_lib.run(config)

  def test_value_learning_rate_is_independent_and_preserves_default(self):
    def make_agent(value_lr):
      policy = nnx.Linear(3, 5, rngs=nnx.Rngs(1))
      policy.controller_head = type('Head', (), {'controller_embedding': None})()
      config = learner.LearnerConfig(learning_rate=.001,
          value_learning_rate=value_lr, optimizer_burnin_epochs=1)
      return learner.Learner(config, policy, nnx.clone(policy),
          nnx.Linear(3, 1, rngs=nnx.Rngs(2)))

    @nnx.jit
    def update(agent):
      for model, optimizer in ((agent.policy, agent.policy_optimizer),
                               (agent.value_function, agent.value_optimizer)):
        optimizer.update(model, jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param)))

    shared, explicit, separate = [make_agent(lr) for lr in (None, .001, .002)]
    policy_start = np.asarray(shared.policy.kernel).copy()
    value_start = np.asarray(shared.value_function.kernel).copy()
    for step in range(3):
      for agent in (shared, explicit, separate):
        update(agent)
      jax.tree.map(np.testing.assert_array_equal, shared.get_state(), explicit.get_state())
      np.testing.assert_array_equal(shared.policy.kernel, separate.policy.kernel)
      np.testing.assert_allclose(value_start - separate.value_function.kernel,
          2 * (value_start - shared.value_function.kernel), atol=2e-7, rtol=0)
      if step == 0:
        np.testing.assert_array_equal(shared.policy.kernel, policy_start)
    self.assertTrue(np.any(np.asarray(shared.policy.kernel) != policy_start))

  def test_actor_warmup_ramps_after_burnin_and_resumes(self):
    def make_agent():
      policy = nnx.Linear(3, 5, rngs=nnx.Rngs(1))
      policy.controller_head = type('Head', (), {'controller_embedding': None})()
      config = learner.LearnerConfig(learning_rate=1e-5, value_learning_rate=2e-5,
          value_burnin_epochs=1000, optimizer_burnin_epochs=2, policy_warmup_updates=128)
      return learner.Learner(config, policy, nnx.clone(policy),
          nnx.Linear(3, 1, rngs=nnx.Rngs(2)))

    @nnx.jit
    def rates(agent, step):
      agent.policy_optimizer.step[...] = jnp.asarray(step, jnp.uint32)
      return agent.current_learning_rate(), agent.current_learning_rate(value=True)

    agent = make_agent()
    values = np.array([rates(agent, i) for i in range(132)])
    expected = 1e-5 * np.clip((np.arange(132) - 1) / 128, 0., 1.)
    np.testing.assert_allclose(values[:, 0], expected, rtol=1e-6)
    np.testing.assert_allclose(values[:, 1], 2e-5)
    rates(agent, 65)
    restored = make_agent()
    restored.restore_from_imitation(agent.get_state())
    np.testing.assert_allclose(restored.current_learning_rate(), 5e-6)
    for value in (-1, 1.5, True):
      with self.assertRaises(ValueError):
        learner.LearnerConfig(policy_warmup_updates=value)

  def test_teacher_kl_schedule_excludes_burnin_and_resumes(self):
    def make_agent(scheduled=True):
      policy = nnx.Linear(3, 5, rngs=nnx.Rngs(1))
      policy.controller_head = type('Head', (), {'controller_embedding': None})()
      config = learner.LearnerConfig(kl_teacher_weight=.008,
          kl_teacher_final_weight=.002 if scheduled else None,
          kl_teacher_anneal_updates=1000 if scheduled else 0,
          value_burnin_epochs=8, optimizer_burnin_epochs=8)
      return learner.Learner(config, policy, nnx.clone(policy),
          nnx.Linear(3, 1, rngs=nnx.Rngs(2)))

    @nnx.jit
    def weight_at(agent, optimizer_step):
      agent.policy_optimizer.step[...] = optimizer_step
      return agent.update_teacher_kl_weight()

    agent = make_agent()
    weights = [float(weight_at(agent, i)) for i in range(1009)]
    np.testing.assert_allclose(weights[:9], .008, atol=1e-9)
    np.testing.assert_allclose(weights[8:1008], np.linspace(.008, .002, 1000), atol=1e-9)
    self.assertAlmostEqual(float(np.mean(weights[8:1008])), .005, places=9)
    self.assertAlmostEqual(weights[1008], .002, places=9)

    weight_at(agent, 508)
    restored = make_agent()
    restored.restore_from_imitation(agent.get_state())
    np.testing.assert_array_equal(agent.kl_teacher_weight, restored.kl_teacher_weight)
    self.assertEqual(float(agent.update_teacher_kl_weight()), float(restored.update_teacher_kl_weight()))
    legacy = make_agent(scheduled=False)
    fresh = make_agent()
    fresh.restore_from_imitation(legacy.get_state())
    self.assertAlmostEqual(float(fresh.update_teacher_kl_weight()), .008, places=9)
    fresh.restore_from_imitation(agent.get_state(), restore_optimizers=False)
    self.assertEqual(int(fresh.policy_optimizer.step[...]), 0)

  def test_compiled_ppo_uses_the_scheduled_weight_for_loss_and_gradients(self):
    config = embed.EmbedConfig()
    network = networks.build_embed_network(nnx.Rngs(1), config, 1,
        dict(name='mlp', mlp=dict(depth=1, width=4), embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.Independent(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding()))
    teacher = nnx.clone(policy)
    nnx.update(teacher, jax.tree.map(jnp.copy, nnx.state(teacher)))
    agent = learner.Learner(learner.LearnerConfig(learning_rate=0,
        optimizer_burnin_epochs=0, kl_teacher_weight=.01,
        kl_teacher_final_weight=.005, kl_teacher_anneal_start_update=14000,
        kl_teacher_anneal_end_update=18000),
        policy, teacher, value_function.FakeValueFunction())
    actions = policy.controller_head.dummy_sample_outputs((5, 1))
    trajectory = Trajectory(states=network.dummy((5, 1)).state,
        name=np.zeros((5, 1), np.int32), actions=actions,
        rewards=np.zeros((4, 1), np.float32), is_resetting=np.zeros((5, 1), bool),
        initial_state=policy.initial_state(1, nnx.Rngs(3)), delayed_actions=[])
    teacher_logits = jax.tree.map(lambda x: jnp.zeros_like(x[:-1]).at[..., 0].set(2), actions.logits)
    inputs = ([jnp.zeros((4, 1))], [teacher_logits], [trajectory])
    norms = []
    for step, weight in ((13999, .01), (17999, .005)):
      agent.policy_optimizer.step[...] = step
      metrics = agent.jit_ppo_epoch(*inputs, train=True)
      self.assertAlmostEqual(float(metrics['kl_teacher_weight']), weight, places=9)
      np.testing.assert_allclose(metrics['total_loss'], weight * metrics['teacher_kl'], rtol=1e-6)
      norms.append(float(metrics['grads']['max_norm']))
      # The diagnostic pass must report the coefficient actually used, not the next one.
      post = agent.jit_ppo_epoch(*inputs, train=False)
      self.assertEqual(float(post['kl_teacher_weight']), float(metrics['kl_teacher_weight']))
    self.assertGreater(norms[0], 0)
    np.testing.assert_allclose(norms[0], 2 * norms[1], rtol=1e-5)

  def test_teacher_kl_update_window_restores_existing_optimizer_state(self):
    def make_agent(scheduled):
      policy = nnx.Linear(3, 5, rngs=nnx.Rngs(1))
      policy.controller_head = type('Head', (), {'controller_embedding': None})()
      config = learner.LearnerConfig(kl_teacher_weight=.01, optimizer_burnin_epochs=8,
          kl_teacher_final_weight=.005 if scheduled else None,
          kl_teacher_anneal_start_update=14000 if scheduled else 1,
          kl_teacher_anneal_end_update=18000 if scheduled else None)
      return learner.Learner(config, policy, nnx.clone(policy),
          nnx.Linear(3, 1, rngs=nnx.Rngs(2)))

    original = make_agent(False)
    for model, optimizer in ((original.policy, original.policy_optimizer),
                             (original.value_function, original.value_optimizer)):
      optimizer.update(model, jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param)))
    original.policy_optimizer.step[...] = jnp.array(16007, jnp.uint32)
    saved = original.get_state()
    restored = make_agent(True)
    restored.restore_from_imitation(saved)
    for key, value in saved.items():
      jax.tree.map(np.testing.assert_array_equal, value, restored.get_state()[key])

    weight_at = nnx.jit(type(restored).update_teacher_kl_weight)
    self.assertAlmostEqual(float(weight_at(restored)), .0075, places=8)
    for completed, expected in ((0, .01), (13998, .01), (13999, .01),
                                (14000, .00999875), (15999, .0075),
                                (17999, .005), (18000, .005), (500000, .005)):
      with self.subTest(completed=completed):
        restored.policy_optimizer.step[...] = jnp.array(completed + 8, jnp.uint32)
        self.assertAlmostEqual(float(weight_at(restored)), expected, places=8)
    resumed = make_agent(True)
    resumed.restore_from_imitation(restored.get_state())
    jax.tree.map(np.testing.assert_array_equal, restored.get_state(), resumed.get_state())
    self.assertEqual(float(weight_at(restored)), float(weight_at(resumed)))

  def test_invalid_teacher_kl_schedules(self):
    for kwargs in ({'kl_teacher_anneal_updates': 1000},
                   {'kl_teacher_final_weight': .002},
                   {'kl_teacher_final_weight': .002, 'kl_teacher_anneal_updates': 1},
                   {'kl_teacher_final_weight': -.002, 'kl_teacher_anneal_updates': 1000},
                   {'kl_teacher_final_weight': float('nan'), 'kl_teacher_anneal_updates': 1000},
                   {'kl_teacher_weight': float('inf'), 'kl_teacher_final_weight': .002,
                    'kl_teacher_anneal_updates': 1000},
                   {'kl_teacher_anneal_start_update': 14000},
                   {'kl_teacher_anneal_end_update': 18000},
                   {'kl_teacher_final_weight': .005, 'kl_teacher_anneal_start_update': 0,
                    'kl_teacher_anneal_end_update': 18000},
                   {'kl_teacher_final_weight': .005, 'kl_teacher_anneal_start_update': 14000,
                    'kl_teacher_anneal_end_update': 14000},
                   {'kl_teacher_final_weight': .005, 'kl_teacher_anneal_updates': 4000,
                    'kl_teacher_anneal_end_update': 18000}):
      with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, 'KL|kl_teacher'):
        learner.LearnerConfig(**kwargs)

  def test_muon_optimizer_resume_preserves_the_next_update(self):
    def make_agent():
      policy = nnx.Linear(3, 5, rngs=nnx.Rngs(1))
      policy.controller_head = type('Head', (), {'controller_embedding': None})()
      config = learner.LearnerConfig(optimizer='muon', learning_rate=.002,
          optimizer_burnin_epochs=1)
      return learner.Learner(config, policy, nnx.clone(policy),
          nnx.Linear(3, 1, rngs=nnx.Rngs(2)))

    @nnx.jit
    def update(agent):
      for model, optimizer in ((agent.policy, agent.policy_optimizer),
                                (agent.value_function, agent.value_optimizer)):
        optimizer.update(model, jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param)))

    agent = make_agent()
    before = np.asarray(agent.policy.kernel).copy()
    update(agent)
    np.testing.assert_array_equal(agent.policy.kernel, before)
    restored = make_agent()
    restored.restore_from_imitation(agent.get_state())
    update(agent)
    update(restored)
    jax.tree.map(np.testing.assert_array_equal, agent.get_state(), restored.get_state())
    self.assertTrue(np.any(np.asarray(agent.policy.kernel) != before))

    fresh = make_agent()
    fresh.restore_from_imitation(agent.get_state(), restore_optimizers=False)
    self.assertEqual(int(fresh.policy_optimizer.step[...]), 0)
    self.assertEqual(int(fresh.value_optimizer.step[...]), 0)
    jax.tree.map(np.testing.assert_array_equal, nnx.state(fresh.policy), nnx.state(agent.policy))
    with self.assertRaisesRegex(ValueError, 'Frame-based LR decay'):
      fresh.restore_from_imitation(dict(agent.get_state(), lr_frames=np.array(500)))

  def test_reset_discards_delayed_and_post_terminal_actions(self):
    rng = np.random.default_rng(17)
    for delay in (0, 1, 2, 21):
      resets = rng.random((delay + 24, 3)) < .2
      expected = np.array([
          ~resets[t + 1:t + delay + 2].any(axis=0)
          for t in range(len(resets) - delay - 1)])
      np.testing.assert_array_equal(
          learner.valid_policy_step_mask(resets, delay), expected)

  def test_chunk_policy_keeps_terminal_prefix_at_every_phase(self):
    length, delay, skip = 42, 18, 6
    resets = np.zeros((length + 1, skip), bool)
    resets[delay + 1 + np.arange(skip), np.arange(skip)] = True
    trajectory = Trajectory(states=(), name=(), actions=(), rewards=(),
        is_resetting=resets, initial_state=(), delayed_actions=[])
    slots, _ = learner.chunk_policy_weights(trajectory, delay, skip)
    np.testing.assert_array_equal(slots[0], np.arange(skip)[:, None] < np.arange(skip))

    weights = np.ones((length + 1, skip), np.float32)
    weights[delay + 2, :] = 0
    trajectory = trajectory._replace(
        is_resetting=np.zeros_like(resets), loss_weights=LossWeights(weights, weights))
    slots, chunk_weights = learner.chunk_policy_weights(trajectory, delay, skip)
    self.assertFalse(np.any(slots[0]))
    self.assertFalse(np.any(chunk_weights[0]))
    self.assertTrue(np.all(slots[1:]))

  def test_recorded_actions_cannot_overflow_masked_ppo_gradients(self):
    config = embed.EmbedConfig()
    network = networks.build_embed_network(nnx.Rngs(1), config, 1,
        dict(name='mlp', mlp=dict(depth=1, width=4), embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.Independent(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding()))
    agent = learner.Learner(learner.LearnerConfig(), policy, nnx.clone(policy),
                            value_function.FakeValueFunction())
    outputs = policy.controller_head.dummy_sample_outputs((5, 1))
    logits = jax.tree.map(lambda x: jnp.zeros_like(x).at[1, :, 1:].set(1000), outputs.logits)
    outputs = outputs._replace(logits=logits,
        controller_state=jax.tree.map(jnp.zeros_like, outputs.controller_state))
    weight = np.ones((5, 1), np.float32)
    weight[0] = 0
    trajectory = Trajectory(states=network.dummy((5, 1)).state,
        name=np.zeros((5, 1), np.int32), actions=outputs,
        rewards=np.zeros((4, 1), np.float32), is_resetting=np.zeros((5, 1), bool),
        initial_state=policy.initial_state(1, nnx.Rngs(3)), delayed_actions=[],
        loss_weights=LossWeights(weight, weight))
    teacher_logits = jax.tree.map(lambda x: jnp.zeros_like(x[:-1]), logits)
    def loss(p, t):
      return agent.ppo_loss(p, -jnp.ones((4, 1)), teacher_logits, t)[0].sum()
    self.assertFalse(np.isfinite(loss(policy, trajectory._replace(loss_weights=()))))
    self.assertTrue(np.isfinite(loss(policy, trajectory)))
    grads = nnx.grad(lambda p: loss(p, trajectory))(policy)
    self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(grads)))
    self.assertTrue(any(np.any(x != 0) for x in jax.tree.leaves(grads)))

  def test_numpy_checkpoint_restores_device_weights(self):
    model = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
    saved = jax_utils.get_module_state(model)
    jax_utils.set_module_state(model, saved)
    self.assertEqual(jax_utils.module_dtype(model), np.dtype('float32'))
    self.assertTrue(all(isinstance(x, jax.Array) for x in jax.tree.leaves(nnx.state(model))))
    jax.tree.map(np.testing.assert_array_equal, saved, jax_utils.get_module_state(model))

  def test_value_returns_stop_at_episode_reset(self):
    vf = value_function.ValueFunction(
        nnx.Rngs(0), num_names=1, embed_config=embed.EmbedConfig(),
        network_config=dict(name='mlp', mlp=dict(depth=1, width=4),
                            embed=dict(name='simple', simple={})))
    vf.value_head.kernel[...] = jnp.zeros_like(vf.value_head.kernel[...])
    vf.value_head.bias[...] = jnp.full_like(vf.value_head.bias[...], 10)
    frames = data.Frames(
        vf.network.dummy((5, 1)),
        np.array([[True], [False], [True], [False], [False]]),
        np.array([[1], [2], [3], [4]], dtype=np.float32))
    output, _ = vf.loss(frames, vf.initial_state(1, nnx.Rngs(1)), .5)
    np.testing.assert_allclose(output.returns[:, 0], [2, 2, 7.5, 9])


if __name__ == '__main__':
  unittest.main()
