import pickle
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

from slippi_ai.jax import controller_heads, embed, jax_utils, networks, policies, value_function
from slippi_ai.jax.agents import DType
from slippi_ai.jax.rl import learner, run_lib
from slippi_ai.jax.rl import runtime_controls
from slippi_ai.evaluators import Trajectory


class DynamicPolicyScaleTest(unittest.TestCase):
  def agent(self, learner_class=learner.Learner, microbatch_size=0):
    embedding = embed.EmbedConfig()
    network = networks.build_embed_network(nnx.Rngs(1), embedding, 1,
        dict(name='mlp', mlp=dict(depth=1, width=4), embed=dict(name='simple', simple={})))
    policy = policies.Policy(network, controller_heads.Independent(
        nnx.Rngs(2), network.output_size, embedding.make_controller_embedding()))
    teacher = nnx.clone(policy)
    nnx.update(teacher, jax.tree.map(jnp.copy, nnx.state(teacher)))
    return learner_class(learner.LearnerConfig(
        policy_dtype=DType.FP16, optimizer_burnin_epochs=0, microbatch_size=microbatch_size),
        policy, teacher, value_function.FakeValueFunction())

  @staticmethod
  @jax_utils.nnx_jit
  def update(agent, grads):
    norms = jax.tree.map(jnp.linalg.norm, grads)
    return agent._apply_policy_gradients(grads, jax.tree.reduce(jnp.maximum, norms))

  @staticmethod
  @jax_utils.nnx_jit
  def plain_update(agent, grads):
    agent.policy_optimizer.update(agent.policy, grads)

  def test_nonfinite_gradient_preserves_adam_and_policy_then_recovers(self):
    for value in (np.nan, np.inf, -np.inf):
      with self.subTest(value=value):
        agent = self.agent()
        grads = jax.tree.map(jnp.ones_like, nnx.state(agent.policy, nnx.Param))
        self.update(agent, grads)  # Nonzero Adam moments must also be preserved.
        before = agent.get_state()
        leaves, structure = jax.tree.flatten(grads)
        leaves[-1] = leaves[-1].reshape(-1).at[0].set(value).reshape(leaves[-1].shape)
        bad = structure.unflatten(leaves)
        metrics = self.update(agent, bad)
        after = agent.get_state()
        for group in ('policy', 'policy_optimizer'):
          jax.tree.map(np.testing.assert_array_equal, before[group], after[group])
        self.assertEqual(float(metrics['skipped']), 1)
        self.assertEqual(float(agent.policy_loss_scale[...]), 512)
        self.assertEqual(int(agent.policy_scale_finite_steps[...]), 0)
        self.assertEqual(int(agent.policy_rejections[...]), 1)
        self.update(agent, grads)
        self.assertEqual(int(agent.policy_optimizer.step[...]), 2)
        self.assertEqual(float(agent.policy_loss_scale[...]), 512)
        self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(agent.get_state())))

  def test_healthy_update_matches_adam_exactly_and_uses_flax_growth_rule(self):
    agent = self.agent()
    plain = self.agent()
    grads = jax.tree.map(jnp.ones_like, nnx.state(agent.policy, nnx.Param))
    self.update(agent, grads)
    self.plain_update(plain, grads)
    for group in ('policy', 'policy_optimizer'):
      jax.tree.map(np.testing.assert_array_equal, agent.get_state()[group], plain.get_state()[group])
    agent.policy_scale_finite_steps[...] = jnp.array(2000, jnp.int32)
    self.update(agent, grads)
    self.assertEqual(float(agent.policy_loss_scale[...]), 2048)
    self.assertEqual(int(agent.policy_scale_finite_steps[...]), 0)

  def test_scaler_checkpoint_roundtrip_and_legacy_restore(self):
    agent = self.agent()
    grads = jax.tree.map(lambda x: jnp.full_like(x, np.nan), nnx.state(agent.policy, nnx.Param))
    self.update(agent, grads)
    saved = pickle.loads(pickle.dumps(agent.get_state()))
    restored = self.agent()
    restored.restore_from_imitation(saved)
    jax.tree.map(np.testing.assert_array_equal, saved, restored.get_state())
    for key in ('policy_loss_scale', 'policy_scale_finite_steps', 'policy_rejections'):
      del saved[key]
    legacy = self.agent()
    legacy.restore_from_imitation(saved)
    self.assertEqual(float(legacy.policy_loss_scale[...]), 1024)
    self.assertEqual(int(legacy.policy_rejections[...]), 0)

  def test_microbatched_fp16_overflow_backs_off_and_next_batch_updates(self):
    class OverflowLearner(learner.Learner):
      def ppo_loss(self, policy, advantages, teacher_logits, trajectory, win_targets=(),
                   *, on_policy=False):
        kernel = next(x for x in jax.tree.leaves(nnx.state(policy, nnx.Param)) if x.ndim == 2)
        features = jnp.ones((128, kernel.shape[0]), kernel.dtype)
        anchor = (features @ kernel).astype(jnp.float32).sum() / 128
        # Finite forward value, but derivative 64 * 1024 overflows FP16.
        values = jnp.zeros_like(advantages) + 64 * (anchor - jax.lax.stop_gradient(anchor))
        return values, dict(actor_kl=jnp.zeros_like(values), total_loss=values)

    agent = self.agent(OverflowLearner, microbatch_size=1)
    trajectory = Trajectory(states=jnp.zeros((5, 2)), name=jnp.zeros((5, 2), jnp.int32),
        actions=jnp.zeros((5, 2)), rewards=jnp.zeros((4, 2)),
        is_resetting=jnp.zeros((5, 2), bool), initial_state=(), delayed_actions=[])
    before = agent.get_state()
    first = agent.jit_ppo_epoch([jnp.ones((4, 2))], [jnp.zeros((4, 2))], [trajectory])
    self.assertEqual(float(first['grads']['skipped']), 1)
    self.assertTrue(np.isfinite(first['total_loss']).all())
    for group in ('policy', 'policy_optimizer'):
      jax.tree.map(np.testing.assert_array_equal, before[group], agent.get_state()[group])
    second = agent.jit_ppo_epoch([jnp.ones((4, 2))], [jnp.zeros((4, 2))], [trajectory])
    self.assertEqual(float(second['grads']['skipped']), 0)
    self.assertEqual(float(second['grads']['loss_scale']), 512)
    self.assertEqual(int(agent.policy_optimizer.step[...]), 1)


class NonfinitePpoTest(unittest.TestCase):
  def agent(self, kl):
    metrics = dict(post_update=dict(actor_kl=dict(mean=kl)),
                   ppo_step={'0': {'grads': {'max_norm': np.float32(np.inf)}}})
    final_state = learner.LearnerState(teacher=np.array([1.]), value_function=np.array([2.]))
    agent = SimpleNamespace(
        _config=learner.LearnerConfig(),
        _scenario_rewards=(),
        _ppo=mock.Mock(return_value=(final_state, metrics)),
        get_state=mock.Mock(return_value={'policy': np.array([np.nan])}),
        live_values=np.full(len(runtime_controls.NAMES), -1.),
    )
    agent.get_reward_config = lambda: learner.Learner.get_reward_config(agent)
    agent.current_discount = lambda: .99
    return agent

  def test_healthy_update_does_not_copy_diagnostics(self):
    agent = self.agent(0.)
    with mock.patch.object(learner.jax, 'device_get', side_effect=AssertionError('unexpected copy')):
      result = learner.Learner.ppo(agent, [], learner.LearnerState((), ()), step=10)
    agent.get_state.assert_not_called()
    self.assertEqual(result[1]['post_update']['actor_kl']['mean'], 0.)

  def test_failure_dump_preserves_nonfinite_state_and_metadata(self):
    for kl in (np.nan, np.inf):
      with self.subTest(kl=kl):
        agent = self.agent(kl)
        with self.assertRaises(learner.NonfiniteActorKL) as raised:
          learner.Learner.ppo(agent, [], learner.LearnerState((), ()), step=10)
        payload = dict(raised.exception.diagnostics,
                       rl_config={'learner': {'kl_teacher_weight': .001}}, name_map={'test': 0})
        agent.get_state.assert_called_once()
        self.assertFalse(payload['pre_update_state_available'])
        self.assertEqual(payload['capture_stage'], 'post_update')
        with tempfile.TemporaryDirectory() as folder:
          run_lib._dump_nonfinite_update(folder, payload)
          files = list(Path(folder).iterdir())
          self.assertEqual([p.name for p in files], ['ppo_failure_step_000000010.pkl'])
          with files[0].open('rb') as stream:
            saved = pickle.load(stream)
          self.assertTrue(np.isnan(saved['learner_state']['policy']).all())
          self.assertFalse(np.isfinite(saved['metrics']['post_update']['actor_kl']['mean']))
          np.testing.assert_array_equal(saved['final_recurrent_state'].teacher, [1.])
          self.assertEqual(saved['rl_config']['learner']['kl_teacher_weight'], .001)
          self.assertEqual(saved['name_map'], {'test': 0})

  def test_rejected_update_captures_inputs_and_leaves_json_metrics_finite(self):
    agent = self.agent(0.)
    agent.get_state.return_value = {'policy': np.array([1.])}
    _, metrics = agent._ppo.return_value
    metrics['_ppo_inputs'] = {'advantages': np.array([3.]), 'teacher_logits': np.array([4.])}
    metrics['ppo_step']['0']['grads'].update(
        skipped=1., loss_scale=1024., next_loss_scale=512., rejected_updates=1)
    _, result = learner.Learner.ppo(agent, [], learner.LearnerState((), ()), step=10)
    diagnostic = result.pop('_rejected_update')
    self.assertFalse(diagnostic['pre_update_state_available'])
    self.assertTrue(diagnostic['pre_update_policy_state_available'])
    self.assertEqual(diagnostic['loss_scale'], 1024)
    self.assertEqual(diagnostic['capture_stage'], 'rejected_policy_update')
    self.assertTrue(np.isinf(diagnostic['failed_epoch_metrics']['grads']['max_norm']))
    np.testing.assert_array_equal(diagnostic['ppo_inputs']['advantages'], [3.])
    self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(result)))

  def test_dump_io_error_is_logged_without_replacing_guard_error(self):
    with mock.patch.object(run_lib.pickle, 'dump', side_effect=OSError('disk full')):
      with mock.patch.object(run_lib.logging, 'exception') as logged:
        with tempfile.TemporaryDirectory() as folder:
          run_lib._dump_nonfinite_update(folder, {'step': 10})
          self.assertFalse((Path(folder) / 'ppo_failure_step_000000010.pkl').exists())
        logged.assert_called_once()


if __name__ == '__main__':
  unittest.main()
