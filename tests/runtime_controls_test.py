import json
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from slippi_ai.evaluators import Trajectory
from slippi_ai.jax import controller_heads, embed, jax_utils, networks, policies, value_function
from slippi_ai.jax.rl import learner, runtime_controls
from slippi_ai.jax import optimizers
from slippi_ai.jax.agents import DType
from slippi_ai.jax.experimental import matrix_optimizers


class ControlsTest(unittest.TestCase):
  def test_reload_rejects_invalid_edits_and_preserves_absolute_ramp_on_restore(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'runtime_controls.json'
      controls = runtime_controls.Controls(path)
      controls.poll(10)
      self.assertEqual(controls.values(10), {})

      def write(settings):
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(settings))
        temporary.replace(path)

      write({'kl_teacher_weight': .01, 'reward_halflife': {
          'start_update': 101, 'end_update': 201, 'from': 16, 'to': 32}})
      controls.poll(10)
      self.assertEqual(controls.values(1)['reward_halflife'], 16)
      self.assertEqual(controls.values(151)['reward_halflife'], 24)
      self.assertEqual(controls.values(1000)['reward_halflife'], 32)
      write({'kl_teacher_weight': .005, 'typo': 1})
      controls.poll(151)
      self.assertEqual(controls.values(151)['kl_teacher_weight'], .01)
      saved = json.loads(json.dumps(controls.settings))
      saved['shaping_scale'] = 1  # Retired checkpoint controls are discarded.
      restored = runtime_controls.Controls(Path(directory) / 'missing.json', saved)
      restored.poll(151)
      self.assertEqual(restored.values(151), controls.values(151))
      write({'reward_halflife': 24})  # Hold the current value, cancelling the ramp.
      controls.poll(151)
      self.assertEqual(controls.values(1000), {'kl_teacher_weight': .01, 'reward_halflife': 24})
      write({'reward_halflife': None})
      controls.poll(152)
      self.assertIsNone(controls.values(152)['reward_halflife'])

  def test_bad_values_and_schedules_are_rejected(self):
    for settings in [[], {'unknown': 1}, {'damage_ratio': True}, {'damage_ratio': -1},
        {'damage_ratio': float('nan')}, {'kl_teacher_weight': float('inf')},
        {'damage_ratio': 1e100},
        {'reward_halflife': 0}, {'shaping_scale': 1},
        {'reward_halflife': {'start_update': 1, 'end_update': 2, 'from': 16, 'to': None}},
        {'damage_ratio': {'start_update': 1, 'end_update': 1, 'from': .01, 'to': 0}},
        {'damage_ratio': {'start_update': False, 'end_update': 2, 'from': .01, 'to': 0}},
        {'damage_ratio': {'start_update': 1, 'end_update': 2, 'from': .01}}]:
      with self.subTest(settings=settings), self.assertRaises(ValueError):
        runtime_controls.validate(settings)

  def test_compiled_policy_loss_and_gradients_use_live_values_without_retrace(self):
    config = embed.EmbedConfig()
    network = networks.build_embed_network(nnx.Rngs(1), config, 1,
        dict(name='mlp', mlp=dict(depth=1, width=4), embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.Independent(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding()))
    teacher = nnx.clone(policy)
    nnx.update(teacher, jax.tree.map(jnp.copy, nnx.state(teacher)))
    agent = learner.Learner(learner.LearnerConfig(learning_rate=0,
        optimizer_burnin_epochs=0, kl_teacher_weight=.01),
        policy, teacher, value_function.FakeValueFunction())
    actions = policy.controller_head.dummy_sample_outputs((5, 1))
    trajectory = Trajectory(states=network.dummy((5, 1)).state,
        name=np.zeros((5, 1), np.int32), actions=actions,
        rewards=np.zeros((4, 1), np.float32), is_resetting=np.zeros((5, 1), bool),
        initial_state=policy.initial_state(1, nnx.Rngs(3)), delayed_actions=[])
    logits = jax.tree.map(lambda x: jnp.zeros_like(x[:-1]).at[..., 0].set(2), actions.logits)
    inputs = ([jnp.zeros((4, 1))], [logits], [trajectory])
    traces = []

    @jax_utils.nnx_jit
    def coefficients(agent):
      traces.append(1)
      return agent.current_discount(), agent.current_kl_weight()

    norms = []
    for weight, half in ((.004, 16), (.002, 32), (.004, None)):
      agent.set_live_values({'kl_teacher_weight': weight, 'reward_halflife': half,
                             'damage_ratio': .0025, 'teammate_hit_discount': 10})
      discount, kl = coefficients(agent)
      self.assertAlmostEqual(float(discount), 1 if half is None else .5**(1/(60*half)), places=7)
      self.assertAlmostEqual(float(kl), weight, places=8)
      metrics = agent.jit_ppo_epoch(*inputs, train=True)
      np.testing.assert_allclose(metrics['total_loss'], weight * metrics['teacher_kl'], rtol=1e-6)
      norms.append(float(metrics['grads']['max_norm']))
      self.assertEqual(agent.get_reward_config().teammate_hit_discount, 10)
    self.assertEqual(len(traces), 1)
    np.testing.assert_allclose(norms[0], 2 * norms[1], rtol=1e-5)
    np.testing.assert_allclose(norms[2], norms[0], rtol=1e-5)
    self.assertEqual(int(agent.policy_optimizer.step), 3)
    state = agent.get_state()
    agent.set_live_values({})
    agent.restore_from_imitation(state)
    self.assertAlmostEqual(float(agent.current_discount()), 1)
    self.assertAlmostEqual(float(agent.current_kl_weight()), .004, places=8)
    # Launch restores named controls after learner state, replacing the old
    # positional vector before any compiled computation uses it.
    state['live_values'] = np.insert(np.asarray(state['live_values']), 2, 1.)
    agent.restore_from_imitation(state)
    agent.set_live_values({'kl_teacher_weight': .004, 'reward_halflife': None,
                           'damage_ratio': .0025, 'teammate_hit_discount': 10})
    self.assertAlmostEqual(float(coefficients(agent)[1]), .004, places=8)
    self.assertAlmostEqual(agent.get_reward_config().damage_ratio, .0025, places=8)
    self.assertEqual(agent.get_reward_config().teammate_hit_discount, 10)
    self.assertEqual(len(traces), 1)

  def test_live_discount_reaches_cached_critic_targets(self):
    config = embed.EmbedConfig()
    network_config = dict(name='mlp', mlp=dict(depth=1, width=4),
                          embed=dict(name='simple', simple={}))
    network = networks.build_embed_network(nnx.Rngs(1), config, 1, network_config)
    policy = policies.Policy(network, controller_heads.Independent(
        nnx.Rngs(2), network.output_size, config.make_controller_embedding()))
    vf = value_function.ValueFunction(nnx.Rngs(3), num_names=1,
        embed_config=config, network_config=network_config)
    vf.value_head.kernel[...] = jnp.zeros_like(vf.value_head.kernel[...])
    vf.value_head.bias[...] = jnp.zeros_like(vf.value_head.bias[...])
    agent = learner.Learner(learner.LearnerConfig(microbatch_size=1),
                            policy, nnx.clone(policy), vf)
    trajectory = Trajectory(states=network.dummy((5, 2)).state,
        name=np.zeros((5, 2), np.int32),
        actions=policy.controller_head.dummy_sample_outputs((5, 2)),
        rewards=np.array([[0, 0], [0, 0], [0, 0], [1, 1]], np.float32),
        is_resetting=np.zeros((5, 2), bool),
        initial_state=policy.initial_state(2, nnx.Rngs(4)), delayed_actions=[])
    for half in (1, 2, None, 1):
      agent.set_live_values({'reward_halflife': half})
      discount = agent.current_discount()
      _, _, advantages = agent.unroll_vf(trajectory, agent.initial_state(2).value_function,
                                        jnp.full((2,), discount))
      expected = float(discount) ** np.arange(3, -1, -1)
      np.testing.assert_allclose(advantages, np.repeat(expected[:, None], 2, axis=1), rtol=1e-6)

  def test_v50_schedule_checkpoint_restores_into_fixed_config(self):
    def make(scheduled):
      policy = nnx.Linear(1, 1, rngs=nnx.Rngs(1))
      policy.controller_head = type('Head', (), {'controller_embedding': None})()
      config = learner.LearnerConfig(kl_teacher_weight=.01,
          kl_teacher_final_weight=.001 if scheduled else None,
          kl_teacher_anneal_start_update=10001 if scheduled else 1,
          kl_teacher_anneal_end_update=50000 if scheduled else None)
      return learner.Learner(config, policy, nnx.clone(policy), nnx.Linear(1, 1, rngs=nnx.Rngs(2)))
    old = make(True)
    for model, optimizer in ((old.policy, old.policy_optimizer), (old.value_function, old.value_optimizer)):
      optimizer.update(model, jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param)))
    saved = old.get_state()
    del saved['live_values']  # Actual v50 checkpoints predate live controls.
    restored = make(False)
    restored.restore_from_imitation(saved)
    for key, value in saved.items():
      jax.tree.map(np.testing.assert_array_equal, value, restored.get_state()[key])
    restored.set_live_values({'kl_teacher_weight': .01, 'reward_halflife': 16})
    self.assertEqual(int(restored.policy_optimizer.step), 1)
    self.assertEqual(int(restored.value_optimizer.step), 1)
    self.assertAlmostEqual(float(restored.current_kl_weight()), .01, places=8)


class LiveLearningRateTest(unittest.TestCase):
  def make_agent(self, *, base=.001, optimizer='adam', dtype=DType.FP16):
    policy = nnx.Linear(3, 2, rngs=nnx.Rngs(1))
    policy.controller_head = type('Head', (), {'controller_embedding': None})()
    return learner.Learner(learner.LearnerConfig(learning_rate=base,
        value_learning_rate=.002, optimizer=optimizer, optimizer_burnin_epochs=1,
        policy_dtype=dtype, value_dtype=dtype), policy, nnx.clone(policy),
        nnx.Linear(3, 1, rngs=nnx.Rngs(2)))

  def test_default_updates_and_state_match_original_optimizers(self):
    params = {'matrix': jnp.arange(6, dtype=jnp.float32).reshape(2, 3),
              'bias': jnp.ones(3)}
    for factory in (optax.adam, matrix_optimizers.rl_muon):
      for burnin in (None, 0, 2):
        schedule = .001 if burnin is None else learner.warmup_schedule(burnin, .001)
        unit = 1. if burnin is None else learner.warmup_schedule(burnin, 1.)
        old = factory(schedule)
        new = optimizers.with_learning_rate(factory(unit), .001)
        old_state, new_state = old.init(params), new.init(params)
        for step in range(4):
          grads = jax.tree.map(lambda p: jnp.sin(p + step), params)
          old_updates, old_state = old.update(grads, old_state, params)
          new_updates, new_state = new.update(grads, new_state, params)
          jax.tree.map(np.testing.assert_array_equal, old_state, new_state)
          jax.tree.map(np.testing.assert_array_equal, old_updates, new_updates)

  def test_live_rates_preserve_moments_burnin_and_jit_cache(self):
    for factory, name in ((optax.adam, 'adam'), (matrix_optimizers.rl_muon, 'muon')):
      for dtype in (DType.FP16, DType.FP32):
        agent = self.make_agent(base=0., optimizer=name, dtype=dtype)
        references = [nnx.clone(agent.policy), nnx.clone(agent.value_function)]
        reference_optimizers = [
            nnx.Optimizer(references[0], factory(learner.warmup_schedule(1, 0.)), wrt=nnx.Param),
            nnx.Optimizer(references[1], factory(.002), wrt=nnx.Param)]
        traces = []

        @jax_utils.nnx_jit
        def update(agent, policy_grad, value_grad):
          traces.append(1)
          return (agent._apply_policy_gradients(policy_grad, jnp.array(1.)),
                  agent._apply_value_gradients(value_grad, jnp.array(True)))

        @jax_utils.nnx_jit
        def reference_update(model, optimizer, grad):
          optimizer.update(model, grad)

        for step, (actor_lr, critic_lr) in enumerate(((.001, .002), (.001, .001),
                                                    (.0005, .00025), (0., 0.), (.0002, .0001))):
          agent.set_live_values({'learning_rate': actor_lr, 'value_learning_rate': critic_lr})
          grads = [jax.tree.map(lambda p: jnp.cos(p + step), nnx.state(m, nnx.Param))
                   for m in references]
          metrics = update(agent, *grads)
          reference_optimizers[0].tx = factory(learner.warmup_schedule(1, actor_lr))
          reference_optimizers[1].tx = factory(critic_lr)
          for model, optimizer, grad in zip(references, reference_optimizers, grads):
            reference_update(model, optimizer, grad)
          for actual, expected in zip((agent.policy, agent.value_function), references):
            jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-7, rtol=1e-6),
                         nnx.state(actual, nnx.Param), nnx.state(expected, nnx.Param))
          for actual, expected in zip((agent.policy_optimizer, agent.value_optimizer), reference_optimizers):
            jax.tree.map(np.testing.assert_array_equal, nnx.state(actual), nnx.state(expected))
          self.assertAlmostEqual(float(metrics[0]['learning_rate']), 0. if step == 0 else actor_lr)
          self.assertAlmostEqual(float(metrics[1]['learning_rate']), critic_lr)
        self.assertEqual(len(traces), 1)

        saved = agent.get_state()
        restored = self.make_agent(base=0., optimizer=name, dtype=dtype)
        restored.restore_from_imitation(saved)
        jax.tree.map(np.testing.assert_array_equal, saved, restored.get_state())
        legacy = dict(saved, live_values=saved['live_values'][:-2])
        restored.restore_from_imitation(legacy)
        self.assertEqual(float(restored.current_learning_rate()), 0.)
        self.assertAlmostEqual(float(restored.current_learning_rate(value=True)), .002)
        for key in ('policy_optimizer', 'value_optimizer'):
          jax.tree.map(np.testing.assert_array_equal, saved[key], restored.get_state()[key])
        # An actor-only edit must not silently change the critic's LR.
        restored.set_live_values({'learning_rate': .0003})
        self.assertAlmostEqual(float(restored.current_learning_rate(value=True)), .002)

  def test_lr_ramps_survive_checkpoint_and_can_be_replaced_live(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'runtime_controls.json'
      settings = {'learning_rate': {'start_update': 20001, 'end_update': 26001,
                                   'from': 1e-5, 'to': 2e-6},
                  'value_learning_rate': 1e-5}
      path.write_text(json.dumps(settings))
      controls = runtime_controls.Controls(path)
      controls.poll(20001)
      for update, expected in ((19999, 1e-5), (20001, 1e-5), (23001, 6e-6),
                               (26001, 2e-6), (30000, 2e-6)):
        self.assertAlmostEqual(controls.values(update)['learning_rate'], expected)
      restored = runtime_controls.Controls(Path(directory) / 'missing', controls.settings)
      self.assertEqual(restored.values(23001), controls.values(23001))
      path.write_text(json.dumps({'learning_rate': 3e-6}))
      controls.poll(24001)
      self.assertEqual(controls.values(40000), {'learning_rate': 3e-6, 'value_learning_rate': 1e-5})
      for bad in (-1, None, True, float('nan'), float('inf')):
        with self.assertRaises(ValueError):
          runtime_controls.validate({'learning_rate': bad})
        with self.assertRaises(ValueError):
          runtime_controls.validate({'value_learning_rate': bad})


if __name__ == '__main__':
  unittest.main()
