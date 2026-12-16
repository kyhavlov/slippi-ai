import dataclasses
import pickle
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai import data, flag_utils, offline_returns, types
from slippi_ai.jax import jax_utils, learner, offline_rl, sinksgd, train_lib
from slippi_ai.jax.experimental import matrix_optimizers
from tests.frameskip_test import frameskip_config, make_policy


class SinkSGDTest(unittest.TestCase):
  def test_adv_optm_reference_update(self):
    # adv-optm 2.5.13 CPU, with a shared initial state and rounding bits.
    # Larger decay makes both sides of the cautious mask observable in FP32.
    config = dataclasses.replace(sinksgd.Config(), weight_decay=0.06)
    param = jnp.array([[0.15, -0.8, 1.65], [-0.9, 0.55, 0.028]], jnp.float32)
    grad = jnp.array([[0.31, -0.028, 0.27], [0.17, 0.22, -0.2]], jnp.float32)
    state = sinksgd._MatrixState(
      jnp.array([[0.37, -0.41, 0.17], [-0.65, 0.24, 0.71]], jnp.bfloat16),
      jnp.array([0.6, 0.0, 0.8], jnp.float32),
      jnp.array([0.8, 0.6], jnp.float32),
    )
    rounding = jnp.array([[61345, 3057, 14794], [46274, 34882, 41825]], jnp.uint16)

    @jax.jit
    def step(param, grad, state, rounding):
      delta, result = sinksgd._update_matrix(
        param, grad, state, config=config, rate=config.learning_rate, rounding_bits=rounding
      )
      return param + delta, result

    updated, result = step(param, grad, state, rounding)
    np.testing.assert_array_equal(
      updated,
      np.array(
        [
          [0.1498216837644577, -0.8000656962394714, 1.6499621868133545],
          [-0.8999865651130676, 0.5498842000961304, 0.02824505604803562],
        ],
        np.float32,
      ),
    )
    np.testing.assert_array_equal(
      result.momentum.astype(jnp.float32),
      [[0.380859375, -0.396484375, 0.16796875], [-0.640625, 0.25, 0.69140625]],
    )
    np.testing.assert_allclose(result.u, [0.380143464, -0.248972267, 0.890788317], atol=1e-6)
    np.testing.assert_allclose(result.v, [0.510940790, -0.859615922], atol=1e-6)

  def test_18_6_awr_learner_restores_stochastic_optimizer_state(self):
    base = frameskip_config()
    base.policy.offline_rl = offline_rl.Config(awr=True)
    config = train_lib.Config(
      policy=base.policy,
      network=base.network,
      controller_head=base.controller_head,
      embed=base.embed,
      max_names=base.max_names,
    )
    config.value_function.separate_network_config = False
    config.learner.use_shard_map = False
    config.learner.bf16 = True
    config.learner.value_bf16 = True
    config.learner.batched_lstm_gradients = True
    config.learner.policy_optimizer = 'sinksgd'

    def build(cfg):
      return learner.Learner(
        make_policy(cfg), train_lib.value_function_from_config(cfg, nnx.Rngs(8)), cfg.learner
      )

    trainer = build(config)
    labels = dict(
      nnx.to_flat_state(matrix_optimizers.hidden_kernel_labels(trainer.policy, 'sinksgd'))
    )
    params = dict(nnx.to_flat_state(nnx.state(trainer.policy, nnx.Param)))
    optimized = [path for path, label in labels.items() if label == 'sinksgd']
    self.assertTrue(any('ii' in path for path in optimized))
    self.assertTrue(any('hi' in path for path in optimized))
    self.assertTrue(all(params[path][...].ndim == 2 for path in optimized))
    self.assertEqual(labels[('awr_head', 'up', 'kernel')], 'adamw')

    shape = (2, 36)
    raw = types._zeros_for_type(types.Game, shape)
    inputs = trainer.policy.encode_state_action(
      data.StateAction(raw, raw.p0.controller, np.zeros(shape, np.int32))
    )
    frames = data.Frames(
      inputs,
      np.broadcast_to(np.arange(36) == 0, shape),
      np.zeros((2, 35), np.float32),
      action_valid=np.broadcast_to(np.arange(36) >= 24, shape),
      offline_returns=offline_returns.Labels(
        np.array([[125.0, 5.0], [10.0, 15.0]], np.float32),
        np.zeros((2, 2), np.float32),
        np.ones((2, 2), bool),
      ),
    )
    state = trainer.initial_state(2, nnx.Rngs(9))
    trainer.policy_optimizer.step[...] = jnp.array(
      offline_rl.AWR_WARMUP - 1, trainer.policy_optimizer.step.dtype
    )
    warm, state = trainer.step(frames, state)
    self.assertFalse(np.asarray(warm['policy']['awr']['active']).any())

    saved = pickle.loads(
      pickle.dumps(
        dict(config=dataclasses.asdict(config), state=jax_utils.get_module_state(trainer))
      )
    )
    restored = build(flag_utils.dataclass_from_dict(train_lib.Config, saved['config']))
    jax_utils.set_module_state(restored, saved['state'])
    state_copy = jax.tree.map(lambda x: x.copy(), state)

    expected, _ = trainer.step(frames, state)
    actual, _ = restored.step(frames, state_copy)
    self.assertTrue(np.asarray(actual['policy']['awr']['active']).all())
    self.assertTrue(np.isfinite(actual['policy']['loss']).all())
    jax.tree.map(np.testing.assert_array_equal, expected, actual)
    jax.tree.map(
      np.testing.assert_array_equal,
      jax_utils.get_module_state(trainer),
      jax_utils.get_module_state(restored),
    )
    policy_buffer_dtypes = [x.dtype for x in jax.tree.leaves(nnx.state(restored.policy_optimizer))]
    self.assertEqual(policy_buffer_dtypes.count(jnp.dtype(jnp.bfloat16)), len(optimized))


if __name__ == '__main__':
  unittest.main()
