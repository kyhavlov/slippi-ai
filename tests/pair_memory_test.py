import dataclasses
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.jax import saving, tf_checkpoint
from slippi_ai.jax.experimental import interactions
from tests.combined_prediction_test import recipe, sample


def policy():
  cfg = recipe(0., 0.)
  cfg.policy.temporal_interactions = True
  return saving.policy_from_config_dict(dataclasses.asdict(cfg)), cfg


def decisions(p):
  frames = sample(p)
  # Match the history block and observations used by the 18/6 learner.
  a = frames.state_action
  prev = [jax.tree.map(lambda x: x[18+k:102+k:6], a.action) for k in range(6)]
  return jax.tree.map(lambda x: x[5:84:6], a._replace(action=()))._replace(action=prev)


def at(data, t):
  return jax.tree.map(lambda x: x[t], data)


def close(x, y):
  jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=2e-6), x, y)


class PairMemoryTest(unittest.TestCase):

  def test_state_identity_stock_boundaries_and_lanes(self):
    p, _ = policy()
    g = at(decisions(p).state, 0)
    memory = p.network.pair_memory
    zeros = memory.initial_state(2, jnp.float32)
    msg = jax.random.normal(jax.random.key(4), zeros.hidden.shape)
    # Include all twelve edges in lane 0. Lane 1 is a singles POV.
    for i, u in enumerate(g[:4]):
      u.is_dead[:] = False
      u.stocks_left[:] = [3, 0 if i in (1, 3) else 3]
      u.status.port[:] = [i+1, 0 if i in (1, 3) else i+1]
    def tick(carry, game=g):
      return memory(msg, game, carry, None, False)[1]
    first = tick(zeros)
    second = tick(first)
    active = np.linalg.norm(first.hidden, axis=-1) > 0
    np.testing.assert_array_equal(active.sum((1, 2)), [12, 2])
    self.assertGreater(np.max(np.abs(second.hidden - first.hidden)), 1e-4)
    fresh = first._replace(hidden=first.hidden.at[0].set(90.))
    close(tick(fresh).hidden[1], second.hidden[1])
    # A new stock is observed even if the entire death animation was missed.
    g.p2.stocks_left[0] -= 1
    affected = (np.arange(4)[:, None] == 2) | (np.array(interactions.NEIGHBORS) == 2)
    changed = tick(first)
    close(changed.hidden[0][affected], first.hidden[0][affected])
    close(changed.hidden[0][~affected], second.hidden[0][~affected])
    g.p2.is_dead[0] = True
    dead = tick(changed)
    np.testing.assert_array_equal(dead.hidden[0][affected], 0.)
    g.p2.is_dead[0] = False
    close(tick(dead).hidden[0][affected], first.hidden[0][affected])
    g.p3.status.port[0] = 0
    self.assertEqual(int((np.linalg.norm(tick(first).hidden[0], axis=-1) > 0).sum()), 6)

  def test_identity_gradient_and_learner(self):
    p, cfg = policy()
    baseline = saving.policy_from_config_dict(dataclasses.asdict(recipe(0., 0.)))
    state = p.get_state()
    state['network'].pop('pair_memory')
    jax.tree.map(np.testing.assert_array_equal, state, baseline.get_state())
    f = sample(p)
    def loss(model):
      return model.imitation_loss(f, model.initial_state(2), awr_active=False)[1]['loss']
    np.testing.assert_array_equal(loss(p), loss(baseline))
    # The old outer readout and new memory readout both start at zero.
    # Move only the outer readout to check the new zero residual in isolation.
    net = p.network
    net.interactions.output.kernel[...] += .01
    baseline.network.interactions.output.kernel[...] += .01
    np.testing.assert_array_equal(loss(p), loss(baseline))
    grad = nnx.grad(lambda model: loss(model).mean())(p)['network']['pair_memory']
    self.assertGreater(float(jnp.linalg.norm(grad['output']['kernel'][...])), 0.)
    net.pair_memory.output.kernel[...] -= .5 * grad['output']['kernel'][...]
    grad = nnx.grad(lambda model: loss(model).mean())(p)['network']['pair_memory']
    for key in ('recurrent', 'inputs', 'output'):
      norm = float(jnp.linalg.norm(grad[key]['kernel'][...]))
      self.assertTrue(np.isfinite(norm) and norm > 0., key)
    loaded = tf_checkpoint.load_policy_from_tf_state(
        dict(config=dataclasses.asdict(cfg), state=dict(policy=p.get_state())))
    np.testing.assert_array_equal(loss(loaded), loss(p))

  def test_causal_step_unroll_and_reset_intervention(self):
    p, _ = policy()
    net = p.network
    memory = net.pair_memory
    net.interactions.output.kernel[...] += .03
    memory.output.kernel[...] += .05
    x = decisions(p)
    reset = jnp.zeros((14, 2), bool).at[6, 1].set(True)
    h = p.initial_state(2)
    out, final = net.unroll(x, reset, h)
    scanned, hist = net.scan(x, reset, h)
    close((out, final), (scanned, at(hist, -1)))
    carry = h
    for i in range(14):
      y, carry = net.step_with_reset(at(x, i), reset[i], carry)
      close((out[i], at(hist, i)), (y, carry))
    # Swap only the two opponents, including halfway through a live sequence.
    g = x.state
    swap = lambda a, b: jnp.concatenate([a[:5], b[5:]], axis=0)
    changed = x._replace(state=g._replace(
        p2=jax.tree.map(swap, g.p2, g.p3), p3=jax.tree.map(swap, g.p3, g.p2)))
    exchanged, after = net.unroll(changed, reset, h)
    close((out, final[0]), (exchanged, after[0]))
    memory.reset_incoming = True
    fresh, states = net.scan(x, reset, h)
    close(out[0], fresh[0])
    close(at(hist, 0), at(states, 0))
    close(at(hist, 6)[1].hidden[1], at(states, 6)[1].hidden[1])
    self.assertGreater(float(jnp.linalg.norm(fresh[1:] - out[1:])), 1e-5)
    self.assertGreater(float(jnp.linalg.norm(states[1].hidden)), 0.)
    # Resetting only pair history must leave all main recurrence intact.
    one = at(hist, 3)
    a = net.step(at(x, 4), one)
    memory.reset_incoming = False
    b = net.step(at(x, 4), (one[0], h[1]))
    close(a, b)


if __name__ == '__main__':
  unittest.main()
