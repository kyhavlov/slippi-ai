"""Independent, opt-in optimizer and decoder source checks for the looped actor."""
import dataclasses
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from slippi_ai.jax import jax_utils, optimizers, policy_learner, saving
from slippi_ai.jax.experimental import demo_source, normuon
from tests.looped_test import policy as setup


class SplitTest(unittest.TestCase):
  def test_matrix_contract(self):
    for shape in ((13, 41), (41, 13), (32, 32)):
      x = jnp.array(np.random.default_rng(5).normal(size=shape), jnp.float32)
      zero = jnp.zeros_like(x)
      v = jnp.zeros((1, shape[1]))
      u, _, _ = normuon.matrix_update(zero, zero, v, zero, .01, 0.)
      np.testing.assert_array_equal(u, zero)
      update, m, var = normuon.matrix_update(x, zero, v, x, .01, .0001)
      self.assertEqual(var.shape, (1, shape[1]))
      np.testing.assert_allclose(m, x*.05, atol=1e-7)
      d = normuon.orthogonalize(m)
      self.assertEqual(d.dtype, jnp.float32)
      np.testing.assert_allclose(var, np.square(d).mean(0, keepdims=True)*.05, rtol=2e-6)
      self.assertAlmostEqual(float(jnp.sqrt(jnp.mean((update+x*1e-6)**2))), .006, places=7)

  def test_partition_and_restoration(self):
    cfg, p, _ = setup()
    cfg.learner.policy_optimizer = 'normuon'
    tx = policy_learner.make_policy_optimizer(p, cfg.learner, .0002)
    opt = nnx.Optimizer(p, tx, wrt=nnx.Param)
    @nnx.jit
    def step(p, opt):
      opt.update(p, jax.tree.map(jnp.ones_like, nnx.state(p, nnx.Param)))
    step(p, opt)
    saved = jax_utils.get_module_state(opt)
    weights = p.get_state()
    mom = saved['opt_state'][0]['nu']['network']['refine']
    self.assertEqual(mom['shared']['up']['kernel'].shape, (1, 192))
    self.assertEqual(mom['shared']['down']['kernel'].shape, (1, 64))
    self.assertEqual(mom['gate']['kernel'].shape, (64, 64))
    step(p, opt)
    expected = p.get_state()
    jax_utils.set_module_state(p, weights)
    jax_utils.set_module_state(opt, saved)
    step(p, opt)
    jax.tree.map(np.testing.assert_array_equal, p.get_state(), expected)

  def test_other_leaves_use_ordinary_adamw(self):
    params = {'dense': {'kernel':jnp.ones((5, 9))}, 'bias':jnp.arange(5., dtype=jnp.float32),
              'gate': {'kernel':jnp.ones((3, 7))}}
    adam = optimizers.adamw(.0002, b1=.99, b2=.999, weight_decay=.0001)
    tx = normuon.split(adam, .0002, .0001)
    state, ref = tx.init(params), adam.init(params)
    for s in range(3):
      g = jax.tree.map(lambda x: x * (s-1), params)
      u, state = tx.update(g, state, params)
      v, ref = adam.update(g, ref, params)
      np.testing.assert_array_equal(u['bias'], v['bias'])
      np.testing.assert_array_equal(u['gate']['kernel'], v['gate']['kernel'])
      params = optax.apply_updates(params, u)


class DecoderSourceTest(unittest.TestCase):
  def test_decoder_only(self):
    cfg, p0, f = setup()
    cfg.policy.decoder_source = True
    p = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    state = p.get_state()
    state.pop('decoder_source')
    jax.tree.map(np.testing.assert_array_equal, state, p0.get_state())
    self.assertFalse(demo_source.generated('human'))
    self.assertTrue(demo_source.generated('generated'))
    with self.assertRaises(ValueError):
      demo_source.generated('unknown')
    @nnx.jit
    def compare(p, f, flags):
      return p._imitation_block_loss(f._replace(generated_demo=flags), p.initial_state(2), True, None)
    flags = np.zeros((1, 2), bool)
    p.decoder_source.offset[...] = jnp.linspace(-1., 1., 64)
    a, ma, ha = compare(p, f, flags)
    b, mb, hb = compare(p, f, ~flags)
    jax.tree.map(np.testing.assert_array_equal, ha, hb)
    for key in ('movement', 'outcome', 'latent', 'belief', 'awr'):
      jax.tree.map(np.testing.assert_array_equal, ma[key], mb[key])
    self.assertGreater(np.max(np.abs(a-b)), 1e-5)
    sa = f.state_action
    game = jax.tree.map(lambda x: x[:6], sa.state)
    inputs = sa._replace(state=(game, np.ones((6, 2), bool)),
                         action=jax.tree.map(lambda x: x[6:24], sa.action),
                         name=sa.name[0])
    @nnx.jit
    def sample(p, source):
      return p.sample(nnx.Rngs(5), inputs, p.initial_state(2), demo_source=source)
    human, h = sample(p, flags[0])
    generated, g = sample(p, ~flags[0])
    jax.tree.map(np.testing.assert_array_equal, h, g)
    self.assertGreater(np.max(np.abs(human[0].logits.buttons-generated[0].logits.buttons)), 1e-6)
