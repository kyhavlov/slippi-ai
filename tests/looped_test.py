"""Causal alignment, state and checkpoint contracts of the optional looped IL policy."""
import dataclasses
import pickle
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai import eval_lib
from slippi_ai.jax import jax_utils, policy_learner, saving, tf_checkpoint
from slippi_ai.jax.experimental import looped
from tests.combined_prediction_test import recipe, sample


def policy():
  cfg = recipe(.25, .30)
  cfg.network = dict(name='looped', embed=dict(name='simple'),
                     looped=dict(context=14, width=64, inner=96))
  cfg.max_names = 0
  cfg.embed.controller.type = 'custom_v1'
  p = saving.policy_from_config_dict(dataclasses.asdict(cfg))
  f = sample(p)
  f.state_action.state.p0.x[:] = np.arange(108)[:, None]
  f.state_action.action.buttons[:] = np.arange(108)[:, None] % 16
  return cfg, p, f


def close(a, b, tol=2e-5):
  jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=tol, rtol=tol), a, b)


class LoopedTest(unittest.TestCase):
  def test_observation_controls_and_belief_times(self):
    _, p, f = policy()
    g = f.state_action.state
    obs, xy, _, mask = looped.belief_labels(f, 14)
    self.assertEqual(int(obs[0]), 5)
    close(xy[0, 0, :, 0, 0] * 60., np.array([11., 17., 23.]))
    close(xy[0, 0, :, 0, 2] * 3., np.ones(3))
    self.assertFalse(mask[:, 1, :, 1].any())
    self.assertTrue(mask[0, 0].all())
    g.p2.stocks_left[13:, 0] -= 1
    f.outcome_window[0, 1] = 19
    cutoff = looped.belief_labels(f, 14)[-1]
    np.testing.assert_array_equal(cutoff[0, 0, :, 2], [True, False, False])
    np.testing.assert_array_equal(cutoff[0, 1, :, 0], [True, True, False])
    h = jnp.ones((2, 3, 64))
    cmd = jnp.ones((2, 3, 3, 32))
    y = p.network.belief(h, cmd, True)
    for j in (1, 2):
      change = p.network.belief(h, cmd.at[:, :, j].set(9.), True)
      close(y[:, :, :j], change[:, :, :j])
      self.assertGreater(np.max(np.abs(change[:, :, j] - y[:, :, j])), .0001)
    close(y[:, :, -1:], p.network.belief(h, cmd, False))

  def test_causal_rolling_cache(self):
    memory = looped.Memory(64, 4, nnx.Rngs(5))
    x = jax.random.normal(jax.random.key(6), (2, 12, 64))
    valid = jnp.ones((2, 12), bool).at[0, 0:2].set(False)
    reset = jnp.zeros_like(valid).at[1, 6].set(True)
    expected, final = memory(x, valid, reset)
    h = memory.empty(2, jnp.float32)
    for t in range(12):
      sl = slice(t, t+1)
      actual, h = memory(x[:, sl], valid[:, sl], reset[:, sl], h)
      close(expected[:, sl], actual)
    close(final, h)
    changed, _ = memory(x.at[:, :6].add(3.), valid, reset)
    close(expected[1, 6:], changed[1, 6:])
    close(expected[0, 9:], changed[0, 9:])
    masked, _ = memory(x.at[0, :2].set(17.), valid, reset)
    close(expected[0, 2:], masked[0, 2:])

  def test_live_committed_history(self):
    _, p, f = policy()
    sa = f.state_action
    def block(start):
      return jax.tree.map(lambda x: x[start:start+6], sa.action)
    history = looped.History(jax.tree.map(np.zeros_like, block(0)))
    for start in (6, 12, 18, 24):
      resets = np.array([False, start == 24])
      for offset in range(6):
        history.append(jax.tree.map(lambda x: x[offset], sa.state), resets & (offset == 2))
      (_, seen), cmd = history.take(p.network, block(start), resets)
      if start == 18:
        close(cmd, jax.tree.map(lambda x: x[6:24], sa.action), 0.)
      if start == 24:
        close(cmd.buttons[:, 0], sa.action.buttons[12:30, 0], 0.)
        close(cmd.buttons[:12, 1], np.zeros(12), 0.)
        close(cmd.buttons[12:, 1], sa.action.buttons[24:30, 1], 0.)
        np.testing.assert_array_equal(seen[:, 1], [False, False, True, True, True, True])

  def test_command_embeddings_preserve_compute_dtype(self):
    _, p, f = policy()
    for dtype in (jnp.bfloat16, jnp.float16):
      model = jax_utils.cast_params_to_dtype(p, dtype)
      output, state, stats = nnx.eval_shape(
          lambda network, frames: network.training_outputs(frames, 84, None), model.network, f)
      self.assertEqual(output.dtype, dtype)
      self.assertEqual(state.kv.dtype, dtype)
      self.assertEqual(stats['objective'].dtype, jnp.float32)

  def test_half_precision_large_residuals(self):
    # Both the context projection and the gated product exceed 65504.
    refine = looped.Refine(4, 4, nnx.Rngs(3))
    refine.context.kernel[...] = jnp.full((4, 4), 256.)
    refine.shared.up.kernel[...] = jnp.full((4, 8), 128.)
    refine.shared.down.kernel[...] = jnp.eye(4)
    x = jnp.full((2, 4), 128.)
    half = jax_utils.cast_params_to_dtype(refine, jnp.float16)
    y = nnx.jit(lambda m, x: m(x))(half, x.astype(jnp.float16))
    self.assertEqual(y.dtype, jnp.float16)
    self.assertTrue(np.isfinite(y).all())
    np.testing.assert_allclose(y.astype(jnp.float32), refine(x), rtol=.01, atol=.01)

  def test_eight_trained_refinements(self):
    shallow=looped.Refine(64,96,nnx.Rngs(4))
    deep=looped.Refine(64,96,nnx.Rngs(4),passes=8)
    size=lambda module:sum(v.size for v in jax.tree.leaves(nnx.state(module,nnx.Param)))
    self.assertEqual(size(deep)-size(shallow),4*64)
    x=jax.random.normal(jax.random.key(9),(6,64))
    grads=nnx.grad(lambda m:m(x)[:,1].mean())(deep)
    self.assertTrue(np.all(np.linalg.norm(grads['offsets'][...],axis=-1)>0))
    copy=looped.Refine(64,96,nnx.Rngs(6),passes=8)
    jax_utils.set_module_state(copy,jax_utils.get_module_state(deep))
    close(deep(x),copy(x),0.)
    with self.assertRaises(ValueError):
      looped.Refine(64,96,nnx.Rngs(1),passes=5)

  def test_attention_prefix(self):
    _, p, f = policy()
    a = f.state_action
    g = a.state
    seen = np.ones((42, 2), bool)
    seen[:, 0] = False
    seen[:8, 1] = False
    prior = jax.tree.map(lambda x: x[:42].copy(), g)
    @nnx.jit
    def parallel(network, frames):
      return network.training_outputs(frames, 84, None)
    base = parallel(p.network, f)
    p.network.prefix_frames = 42
    augmented = f._replace(attention_history=(prior, seen))
    y, tail, _ = parallel(p.network, augmented)
    close(y[:, 0], base[0][:, 0])
    close(y[-1], base[0][-1])
    self.assertGreater(float(jnp.linalg.norm(y[0, 1] - base[0][0, 1])), 1e-4)
    @nnx.jit
    def step(network, inputs, reset, cache):
      return network.step_with_reset(inputs, reset, cache)
    carry = p.initial_state(2)
    for i in range(-7, 14):
      k = i * 6 if i >= 0 else (i+7) * 6
      game = jax.tree.map(lambda x: x[k:k+6], g if i >= 0 else prior)
      act = jax.tree.map(lambda x: x[k+6:k+24], a.action)
      valid = np.ones((6, 2), bool) if i >= 0 else seen[k:k+6]
      inputs = a._replace(state=(game, valid), action=act, name=a.name[0])
      result, carry = step(p.network, inputs, np.full(2, i==-7), carry)
      if i>=0:
        close(y[i], result)
    close(tail, carry)
    prior.p0.x[~seen] = -900.
    close(y, parallel(p.network, augmented)[0])
    prior.p0.x[seen] = -900.
    self.assertGreater(float(jnp.linalg.norm(y[0, 1] - parallel(p.network, augmented)[0][0, 1])), 1e-4)
    close(y[-1], parallel(p.network, augmented)[0][-1])

  def test_parallel_and_live(self):
    _, p, f = policy()
    a = f.state_action
    g = a.state
    p.network.interactions.output.kernel[...] += .005
    @nnx.jit
    def parallel(network, frames):
      return network.training_outputs(frames, 84, None)
    @nnx.jit
    def step(network, inputs, reset, cache):
      return network.step_with_reset(inputs, reset, cache)
    out, final, loss = parallel(p.network, f)
    swapped = g._replace(p2=g.p3, p3=g.p2)
    close((out, final, loss), parallel(p.network, f._replace(state_action=a._replace(state=swapped))))
    carry = p.initial_state(2)
    for i in range(14):
      game = jax.tree.map(lambda x: x[i*6:i*6+6], g)
      act = jax.tree.map(lambda x: x[i*6+6:i*6+24], a.action)
      inputs = a._replace(state=(game, np.ones((6, 2), bool)), action=act, name=a.name[i])
      result, carry = step(p.network, inputs, np.full(2, i==0), carry)
      close(result, out[i])
    close(final, carry)
    g.p0.x[6:] = -100.
    a.action.buttons[24:] = 1
    close(out[0], parallel(p.network, f)[0][0])
    g.p0.x[0] = 100.
    self.assertGreater(float(jnp.linalg.norm(out[0] - parallel(p.network, f)[0][0])), .001)

  def test_ema_restore_and_actor(self):
    cfg, p, f = policy()
    ll = policy_learner.PolicyLearner(p, cfg.learner)
    old = p.get_state()
    close(old, jax_utils.get_module_state(ll.actor_ema), 0.)
    bm = jax.tree.map(jax_utils.swap_axes, f)
    h = ll.initial_state(2, nnx.Rngs(7))
    metrics, h = ll.step(bm, h, train=True)
    self.assertTrue(np.isfinite(metrics['policy']['belief']['loss']).all())
    raw = jax_utils.get_module_state(ll)
    for key in ('memory', 'belief', 'refine', 'fighters', 'commands'):
      leaves = jax.tree.leaves(raw['policy_optimizer']['opt_state'][0]['mu']['network'][key])
      self.assertTrue(all(np.isfinite(x).all() for x in leaves))
      self.assertTrue(any(np.any(x) for x in leaves))
    expected = jax.tree.map(lambda x, y: x + looped.EMA_RATE * (y-x), old, raw['policy'])
    close(expected, raw['actor_ema'], 1e-7)
    saved = pickle.dumps(dict(config=dataclasses.asdict(cfg), state=raw))
    ll.step(bm, h, train=False)
    close(raw, jax_utils.get_module_state(ll), 0.)
    snap = pickle.loads(saved)
    metrics, _ = ll.step(bm, h, train=True)
    final = jax_utils.get_module_state(ll)
    jax_utils.set_module_state(ll, snap['state'])
    again, _ = ll.step(bm, h, train=True)
    close(metrics, again, 0.)
    close(final, jax_utils.get_module_state(ll), 0.)
    ema = looped.ema_checkpoint(snap)
    loaded = tf_checkpoint.load_policy_from_tf_state(ema)
    close(loaded.get_state(), raw['actor_ema'], 0.)
    actor = eval_lib.JaxDelayedAgent(ema, 2, policy=loaded, batch_steps=0)
    actor.warmup()
    g = f.state_action.state
    seen = []
    for i in range(25):
      reset = np.array([i==0, i==0 or i==9])
      game = jax.tree.map(lambda x: x[i], g)
      actor.push_filtered(game, reset)
      seen.append(actor.pop().controller_state)
      if i == 12:
        np.testing.assert_array_equal(actor._agent._window.seen[:, 1], [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(actor.hidden_state.valid.sum(1), [3, 1])
    for act in seen[:18]:
      close(act, actor.dummy_sample_outputs.controller_state, 0.)


if __name__ == '__main__':
  unittest.main()
