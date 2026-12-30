"""Use the same Adam counter before, inside and after a NorMuon decay."""
import dataclasses
import math
import pickle
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.jax import jax_utils, policy_learner as pl, train_policy


class NorMuonScheduleTest(unittest.TestCase):

  def test_split_rate_and_state(self):
    start = 409999
    cfg = pl.LearnerConfig(policy_optimizer='normuon', learning_rate=.0002,
                           adam_beta1=.99, adam_beta2=.999, weight_decay=.0001)
    decay = pl.LRDecayConfig(steps=20000, start_step=start, alpha=.1)
    scheduled = dataclasses.replace(cfg, lr_decay=decay)
    policy = SimpleNamespace(network=SimpleNamespace(looped=True))
    def optimizer(c):
      rate = pl.learning_rate_schedule(c.lr_decay, c.learning_rate)
      return pl.make_policy_optimizer(policy, c, rate), rate

    old, _ = optimizer(cfg)
    tx, schedule = optimizer(scheduled)
    params = dict(dense=dict(kernel=jnp.arange(15., dtype=jnp.float32).reshape(3, 5)),
                  bias=jnp.ones(3), gate=dict(kernel=jnp.ones((5, 3))))
    grads = jax.tree.map(lambda x: x + .125, params)
    _, state = old.update(grads, old.init(params), params)
    self.assertEqual(jax.tree.structure(state), jax.tree.structure(tx.init(params)))
    update = jax.jit(tx.update)
    for offset in (-1, 0, 1, 5000, 10000, 19999, 20000, 20001, 50000):
      count = start + offset
      state = (state[0]._replace(count=jnp.asarray(count, jnp.int32)), *state[1:])
      before = pickle.loads(pickle.dumps(state))
      delta, after = update(grads, before, params)
      rate = .0002 * (.1 + .9 * (.5 + .5*math.cos(math.pi*min(1.,max(0.,offset/20000)))))
      rates = train_policy.normuon_rates(schedule, after[0].count)
      np.testing.assert_allclose(rates, [rate, 3*rate], rtol=5e-7, atol=1e-11)
      self.assertEqual(int(after[0].count), count+1)
      fixed, _ = optimizer(dataclasses.replace(cfg, learning_rate=rate))
      ref, ref_state = jax.jit(fixed.update)(grads,state,params)
      jax.tree.map(lambda a,b: np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-10),delta,ref)
      jax.tree.map(np.testing.assert_array_equal,after,ref_state)
      kernel = delta['dense']['kernel'] + rate * cfg.weight_decay * params['dense']['kernel']
      self.assertAlmostEqual(float(jnp.sqrt(jnp.mean(kernel**2))), .2*3*rate, delta=1e-10)
      print('completed',count,'applied LR',rates)
      state=after

  def test_cautious_decay_uses_optimizer_directions(self):
    policy = SimpleNamespace(network=SimpleNamespace(looped=True))
    cfg = pl.LearnerConfig(
        policy_optimizer='normuon', learning_rate=2e-4, weight_decay=.01,
        adam_beta1=.99, adam_beta2=.999,
        lr_decay=pl.LRDecayConfig(start_step=410000, steps=20000, alpha=.1))

    def make(**options):
      c = dataclasses.replace(cfg, **options)
      return pl.make_policy_optimizer(
          policy, c, pl.learning_rate_schedule(c.lr_decay, c.learning_rate))

    # A no-decay update isolates the actual optimizer direction, independently
    # of the mask implementation. Exercise both signs and exact zeros.
    ref = make(weight_decay=0.)
    ordinary = make()
    cautious = make(cautious_weight_decay=True)
    params = dict(
        dense=dict(kernel=jnp.linspace(-3., 3., 91).reshape(7, 13)),
        gate=dict(kernel=jnp.array([[2., -2., 2., -2., 3.]])),
        bias=jnp.ones(5), scale=-jnp.ones(4))
    random = np.random.default_rng(5)
    grads = dict(
        dense=dict(kernel=jnp.asarray(random.normal(size=(7, 13)), jnp.float32)),
        gate=dict(kernel=jnp.array([[1., 1., -1., -1., 0.]])),
        bias=jnp.zeros(5), scale=jnp.ones(4))
    state = ref.init(params)
    update = jax.jit(cautious.update)
    for count, lr in ((0, 2e-4), (410000, 2e-4), (420000, 1.1e-4), (430000, 2e-5)):
      saved = (state[0]._replace(count=jnp.asarray(count, jnp.int32)), *state[1:])
      if count == 410000:
        grads = jax.tree.map(lambda x: -x * .01, grads)
      clean, moments = jax.jit(ref.update)(grads, saved, params)
      regular, other = jax.jit(ordinary.update)(grads, saved, params)
      actual, state = update(grads, pickle.loads(pickle.dumps(saved)), params)
      for tree in (other, state):
        jax.tree.map(np.testing.assert_array_equal, tree, moments)
      for key, mult in (('dense', 3.), ('gate', 1.)):
        w = np.asarray(params[key]['kernel'], dtype=np.float64)
        u = -np.asarray(clean[key]['kernel'], dtype=np.float64) / (lr * mult)
        mask = w * u >= 0
        self.assertTrue(mask.any() and (~mask).any())
        if key == 'dense' and count == 0:
          self.assertTrue(np.any(u * np.asarray(grads[key]['kernel']) < 0))
          self.assertTrue(np.any(u * np.asarray(moments[0].mu[key]['kernel']) < 0))
        if key == 'gate':
          self.assertEqual(u[0, -1], 0.)
          self.assertTrue(mask[0, -1])
          if count == 410000:
            self.assertTrue(np.any(u * np.asarray(grads[key]['kernel']) < 0))
        for got, decay in ((actual, mask), (regular, 1.)):
          expected = -lr * mult * (u + cfg.weight_decay / mult * w * decay)
          np.testing.assert_allclose(
              got[key]['kernel'], expected, rtol=5e-7, atol=1e-10)
          self.assertTrue(np.isfinite(got[key]['kernel']).all())
      for key in ('bias', 'scale'):
        np.testing.assert_array_equal(actual[key], clean[key])
        np.testing.assert_array_equal(regular[key], clean[key])

    # Zero direction still decays a nonzero weight on both partitions.
    zeros = jax.tree.map(jnp.zeros_like, grads)
    delta, _ = update(zeros, cautious.init(params), params)
    for key in ('dense', 'gate'):
      np.testing.assert_allclose(delta[key]['kernel'], -2e-6 * params[key]['kernel'],
                                 rtol=5e-7, atol=1e-12)

  def test_restore_old_and_mid_decay(self):
    class Model(nnx.Module):
      def __init__(self):
        self.dense = nnx.Linear(3, 4, rngs=nnx.Rngs(1))
        self.network = SimpleNamespace(looped=True)
    def create(decay):
      model=Model()
      cfg=pl.LearnerConfig(policy_optimizer='normuon', lr_decay=decay)
      rate=pl.learning_rate_schedule(decay, cfg.learning_rate)
      tx=pl.make_policy_optimizer(model,cfg,rate)
      return model, nnx.Optimizer(model,tx,wrt=nnx.Param)
    def step(model,opt):
      opt.update(model, jax.tree.map(jnp.ones_like,nnx.state(model,nnx.Param)))
    def resume(model,opt,decay):
      weights, saved = pickle.loads(pickle.dumps(
          (jax_utils.get_module_state(model),jax_utils.get_module_state(opt))))
      m, o = create(decay)
      jax_utils.set_module_state(m,weights)
      jax_utils.set_module_state(o,saved)
      jax.tree.map(np.testing.assert_array_equal,saved,jax_utils.get_module_state(o))
      return m,o
    m,o=create(pl.LRDecayConfig())
    for _ in range(3): step(m,o)
    decay=pl.LRDecayConfig(steps=4, start_step=3)
    m,o=resume(m,o,decay)
    for _ in range(2): step(m,o)
    m2,o2=resume(m,o,decay)
    for _ in range(5):
      step(m,o)
      step(m2,o2)
      for x,y in [(m,m2),(o,o2)]:
        jax.tree.map(np.testing.assert_array_equal,jax_utils.get_module_state(x),jax_utils.get_module_state(y))
    self.assertEqual(int(o2.opt_state[0].count[...]),10)

  def test_invalid(self):
    with self.assertRaises(ValueError): pl.LRDecayConfig(start_step=-1, steps=1)
    with self.assertRaises(ValueError): pl.LRDecayConfig(start_step=2)
    with self.assertRaises(ValueError): pl.LearnerConfig(policy_optimizer='normuon',muon_learning_rate=.01)
