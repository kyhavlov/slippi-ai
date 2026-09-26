import json
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.evaluators import Trajectory
from slippi_ai.jax import controller_heads, embed, jax_utils, networks, policies, value_function
from slippi_ai.jax.rl import learner, runtime_controls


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
        {'reward_halflife': 0}, {'shaping_scale': None},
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
      return agent.current_discount(), agent.current_kl_weight(), agent.current_shaping_scale()

    norms = []
    for weight, half in ((.004, 16), (.002, 32), (.004, None)):
      agent.set_live_values({'kl_teacher_weight': weight, 'reward_halflife': half,
                             'damage_ratio': .0025, 'teammate_hit_discount': 10})
      discount, kl, scale = coefficients(agent)
      self.assertAlmostEqual(float(discount), 1 if half is None else .5**(1/(60*half)), places=7)
      self.assertAlmostEqual(float(kl), weight, places=8)
      self.assertEqual(float(scale), 1)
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


if __name__ == '__main__':
  unittest.main()
