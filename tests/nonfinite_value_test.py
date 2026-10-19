import json
import pickle
from pathlib import Path
import tempfile
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.evaluators import Trajectory
from slippi_ai.jax import embed, jax_utils, value_function
from slippi_ai.jax.agents import DType
from slippi_ai.jax.rl import learner, run_lib
from tests import nonfinite_ppo_test


class DynamicValueScaleTest(unittest.TestCase):
  def agent(self, cls=learner.Learner, microbatch_size=0):
    source = nonfinite_ppo_test.DynamicPolicyScaleTest().agent()
    value = value_function.ValueFunction(nnx.Rngs(4),
        dict(name='mlp', mlp=dict(depth=1, width=4), embed=dict(name='simple', simple={})),
        1, embed.EmbedConfig())
    return cls(learner.LearnerConfig(value_dtype=DType.FP16,
        optimizer_burnin_epochs=0, microbatch_size=microbatch_size),
        source.policy, source.teacher, value)

  @staticmethod
  @jax_utils.nnx_jit
  def update(agent, grads, forward_finite=True):
    return agent._apply_value_gradients(grads, jnp.asarray(forward_finite))

  @staticmethod
  @jax_utils.nnx_jit
  def plain_update(agent, grads):
    agent.value_optimizer.update(agent.value_function, grads)

  def test_bad_gradients_preserve_weights_and_adam_then_recover(self):
    for value in (np.nan, np.inf, -np.inf, 1e30):
      with self.subTest(value=value):
        agent = self.agent()
        grads = jax.tree.map(jnp.ones_like, nnx.state(agent.value_function, nnx.Param))
        self.update(agent, grads)
        before = agent.get_state()
        bad = jax.tree.map(lambda x: jnp.full_like(x, value), grads)
        result = self.update(agent, bad)
        for key in ('value_function', 'value_optimizer', 'policy', 'policy_optimizer', 'teacher'):
          jax.tree.map(np.testing.assert_array_equal, before[key], agent.get_state()[key])
        self.assertEqual(float(result['skipped']), 1)
        self.assertEqual(float(agent.value_loss_scale[...]), 512)
        self.assertEqual(int(agent.value_rejections[...]), 1)
        self.update(agent, grads)
        self.assertEqual(int(agent.value_optimizer.step[...]), 2)
        self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(agent.get_state())))

  def test_nonfinite_forward_rejects_even_finite_gradients(self):
    agent = self.agent()
    before = agent.get_state()
    grads = jax.tree.map(jnp.ones_like, nnx.state(agent.value_function, nnx.Param))
    result = self.update(agent, grads, False)
    self.assertEqual(float(result['forward_finite']), 0)
    self.assertEqual(float(result['skipped']), 1)
    for key in ('value_function', 'value_optimizer'):
      jax.tree.map(np.testing.assert_array_equal, before[key], agent.get_state()[key])

  def test_healthy_update_matches_adam_and_scaler_restores(self):
    agent, plain = self.agent(), self.agent()
    grads = jax.tree.map(jnp.ones_like, nnx.state(agent.value_function, nnx.Param))
    self.update(agent, grads)
    self.plain_update(plain, grads)
    for key in ('value_function', 'value_optimizer'):
      jax.tree.map(np.testing.assert_array_equal, agent.get_state()[key], plain.get_state()[key])
    agent.value_scale_finite_steps[...] = jnp.array(2000, jnp.int32)
    self.update(agent, grads)
    self.assertEqual(float(agent.value_loss_scale[...]), 2048)
    saved = pickle.loads(pickle.dumps(agent.get_state()))
    restored = self.agent()
    restored.restore_from_imitation(saved)
    jax.tree.map(np.testing.assert_array_equal, saved, restored.get_state())
    for key in ('value_loss_scale', 'value_scale_finite_steps', 'value_rejections'):
      del saved[key]
    legacy = self.agent()
    legacy.restore_from_imitation(saved)
    self.assertEqual(float(legacy.value_loss_scale[...]), 1024)
    self.assertEqual(int(legacy.value_rejections[...]), 0)

  def test_real_microbatch_overflow_rejects_and_lower_scale_updates(self):
    class OverflowLearner(learner.Learner):
      def _unroll_vf(self, module, trajectory, initial_state, discount):
        kernel = next(x for x in jax.tree.leaves(nnx.state(module, nnx.Param)) if x.ndim == 2)
        anchor = (jnp.ones((128, kernel.shape[0]), kernel.dtype) @ kernel).astype(jnp.float32).sum() / 128
        loss = jnp.zeros_like(trajectory.rewards) + 64 * (anchor - jax.lax.stop_gradient(anchor))
        return loss, dict(loss=loss), initial_state, jnp.zeros_like(loss)
    agent = self.agent(OverflowLearner, microbatch_size=1)
    t = Trajectory(states=jnp.zeros((5, 2)), name=jnp.zeros((5, 2), jnp.int32),
        actions=jnp.zeros((5, 2)), rewards=jnp.zeros((4, 2)),
        is_resetting=jnp.zeros((5, 2), bool), initial_state=(), delayed_actions=[])
    before = agent.get_state()
    first, _, _ = agent.train_vf(t, np.zeros((2, 4), np.float32), np.ones(2, np.float32))
    self.assertEqual(float(first['grads']['skipped']), 1)
    self.assertEqual(float(first['grads']['forward_finite']), 1)
    for key in ('value_function', 'value_optimizer'):
      jax.tree.map(np.testing.assert_array_equal, before[key], agent.get_state()[key])
    second, _, _ = agent.train_vf(t, np.zeros((2, 4), np.float32), np.ones(2, np.float32))
    self.assertEqual(float(second['grads']['skipped']), 0)
    self.assertEqual(int(agent.value_optimizer.step[...]), 1)

  def test_forward_failure_raises_with_unsanitized_diagnostics(self):
    agent = nonfinite_ppo_test.NonfinitePpoTest().agent(0.)
    agent._ppo.return_value[1]['value'] = dict(loss=np.nan, grads=dict(forward_finite=0.))
    with self.assertRaises(learner.NonfiniteValue) as raised:
      learner.Learner.ppo(agent, [], learner.LearnerState((), ()), step=12)
    self.assertTrue(np.isnan(raised.exception.diagnostics['metrics']['value']['loss']))


class MetricFailureTest(unittest.TestCase):
  def test_nested_nonfinite_fields_are_named_and_preserved(self):
    record = dict(step=15, learner=dict(value=dict(loss=float('nan'))), actor=dict(rate=float('inf')))
    with self.assertRaises(run_lib.NonfiniteMetrics) as raised:
      run_lib._json_metrics(record)
    error = raised.exception
    self.assertEqual(set(error.fields), {"['learner']['value']['loss']", "['actor']['rate']"})
    with tempfile.TemporaryDirectory() as folder:
      run_lib._dump_nonfinite_update(folder, dict(step=15, record=error.record,
          fields=error.fields), kind='metrics')
      with (Path(folder) / 'metrics_failure_step_000000015.pkl').open('rb') as f:saved = pickle.load(f)
      self.assertTrue(np.isnan(saved['record']['learner']['value']['loss']))
    self.assertEqual(json.loads(run_lib._json_metrics({'value': 1.})), {'value': 1.})


if __name__ == '__main__':
  unittest.main()
