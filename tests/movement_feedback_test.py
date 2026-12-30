"""Tests for the movement-only strategy profile and its path to the decoder."""
import dataclasses
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai import data, eval_lib, offline_returns
from slippi_ai.jax import saving
from slippi_ai.jax.experimental import movement
from tests.movement_test import fixture
from tests.offline_imitation_test import config_for


def setup():
  config = config_for(awr=True)
  config.max_names = 0
  config.policy.movement_loss_weight = .1
  config.policy.movement_feedback = True
  cfg = dataclasses.asdict(config)
  policy = saving.policy_from_config_dict(cfg)
  game = fixture()
  game.p3.stocks_left[:] = 2
  game.p3.x[:] = 5.
  game.p3.y[:] = 20.
  game.is_teams[:] = True
  game.p1.stocks_left[:] = 2
  sa = policy.encode_state_action(data.StateAction(
      game, game.p0.controller, np.zeros((108, 2), np.int32)))
  frames = data.Frames(
      sa, np.broadcast_to(np.arange(108)[:, None] == 0, (108, 2)),
      np.zeros((107, 2), np.float32), action_valid=np.ones((108, 2), bool),
      offline_returns=offline_returns.Labels(np.ones((14, 2), np.float32), (), ()),
      movement_profile=np.array([[0, 1]], np.int32))
  return cfg, policy, jax.tree.map(jnp.asarray, frames)


def enable_nonzero(policy):
  policy.movement_head.specialist_bias[...] = jnp.linspace(-1., 1., 128)
  w = policy.guidance.out.kernel
  w[...] = jax.random.normal(jax.random.key(9), w.shape) * .2


class FeedbackTest(unittest.TestCase):

  def test_stop_gradient_and_symmetry(self):
    _, p, f = setup()
    game = jax.tree.map(lambda a: a[5], f.state_action.state)
    h = jnp.ones((2, p.network.output_size))
    code = f.movement_profile[0]
    initial, _ = p.guided_output(h, game, code)
    np.testing.assert_array_equal(initial, h)
    enable_nonzero(p)
    refined, forecast = p.guided_output(h, game, code)
    swapped, opposite = p.guided_output(h, game._replace(p2=game.p3, p3=game.p2), code)
    np.testing.assert_array_equal(refined, swapped)
    np.testing.assert_array_equal(forecast[:, [0, 2, 1]], opposite)
    self.assertGreater(float(jnp.max(jnp.abs(refined[0]-refined[1]))), 1e-5)
    self.assertGreater(float(jnp.max(jnp.abs(forecast[0]-forecast[1]))), 1e-5)
    def steer(x, z):
      return p.guidance(x, game, movement.observed_features(game), z)
    np.testing.assert_array_equal(steer(h, forecast.at[1].set(forecast[0]))[1], refined[0])
    direct, stopped = jax.grad(lambda x,z: steer(x,z).sum(), (0, 1))(h, forecast)
    np.testing.assert_array_equal(direct, 1.)
    np.testing.assert_array_equal(stopped, 0.)
    def size(g):
      return sum(float(jnp.linalg.norm(x)) for x in jax.tree.leaves(g))
    self.assertGreater(size(nnx.grad(lambda m: m.guided_output(h, game, code)[0].sum())(p)['guidance']), 0.)
    grads = nnx.grad(lambda m: m.guided_output(h, game, code)[1].sum())(p)
    self.assertGreater(size(grads['movement_head']['specialist_bias']), 0.)
    # A change to an absent opponent must not change its contribution.
    dead = game.p3._replace(stocks_left=jnp.zeros_like(game.p3.stocks_left))
    a = p.guided_output(h, game._replace(p3=dead), code)[0]
    b = p.guided_output(h, game._replace(p3=dead._replace(x=dead.x + 50)), code)[0]
    np.testing.assert_array_equal(a, b)

  def test_no_label_input_and_six_frame_parity(self):
    _, p, f = setup()
    enable_nonzero(p)
    def unroll(frames):
      return p.imitation_loss(frames, p.initial_state(2), awr_active=False)[1]
    actual = unroll(f)
    sa = f.state_action
    g = sa.state
    changed = g._replace(p0=g.p0._replace(x=g.p0.x.at[23:].add(100)),
                         p1=g.p1._replace(stocks_left=g.p1.stocks_left.at[23:].set(0)))
    altered = unroll(f._replace(state_action=sa._replace(state=changed)))
    np.testing.assert_array_equal(actual['loss'][:6], altered['loss'][:6])
    self.assertNotEqual(float(actual['movement']['targets'][0, 0]),
                        float(altered['movement']['targets'][0, 0]))
    # Walk the full history, including the final decision with no labels.
    prev = p.initial_state(2)
    losses = []
    for t in range(5, 84, 6):
      game = jax.tree.map(lambda a: a[t], g)
      action = jax.tree.map(lambda a: a[t+13:t+19], sa.action)
      step = data.StateAction(game, action, sa.name[t])
      block = [jax.tree.map(lambda a: a[i], action) for i in range(6)]
      reset = f.is_resetting[t-5]
      h, _ = p.network.step_with_reset(step._replace(action=block), reset, prev)
      h, _ = p.guided_output(h, game, f.movement_profile[0])
      samples, new_state = p.sample(nnx.Rngs(t), step, prev, reset,
                                     movement_profile=f.movement_profile[0])
      prev = new_state
      scores = p.controller_head.distance_outputs(h, block, [s.controller_state for s in samples])
      for s, target in zip(samples, scores, strict=True):
        for x, y in zip(jax.tree.leaves(s.logits), jax.tree.leaves(target.logits), strict=True):
          np.testing.assert_allclose(x, y, atol=2e-5)
      target = [jax.tree.map(lambda a: a[i], sa.action) for i in range(t+19, t+25)]
      losses.extend(sum(jax.tree.leaves(y.distance))
                    for y in p.controller_head.distance_outputs(h, block, target))
    np.testing.assert_allclose(jnp.stack(losses), actual['loss'], atol=2e-5)
    flipped = unroll(f._replace(movement_profile=1-f.movement_profile))
    np.testing.assert_array_equal(actual['awr']['value_loss'], flipped['awr']['value_loss'])
    self.assertGreater(float(jnp.abs(actual['loss'] - flipped['loss']).max()), 1e-5)

  def test_profile_is_required_and_batched_after_restore(self):
    cfg, policy, frames = setup()
    enable_nonzero(policy)
    checkpoint = dict(config=cfg, state=dict(policy=policy.get_state()), name_map={})
    def build(choice):
      return eval_lib.build_delayed_agent(
          state=checkpoint, console_delay=0, name=['', ''], movement_profile=choice,
          batch_size=2, platform='jax')
    for invalid in [None, 'wrong', ['Generalist'], ['Generalist', None]]:
      with self.assertRaisesRegex(ValueError, 'movement_profile'):
        build(invalid)
    actor = build(list(movement.PROFILES))
    self.assertEqual(actor.movement_profiles, movement.PROFILES)
    game = jax.tree.map(lambda x: np.asarray(x[5]), frames.state_action.state)
    for i in range(19):
      result = actor.step(game, np.full(2, i == 0))
    self.assertTrue(any(np.abs(x[1]-x[0]).max() > 1e-5 for x in jax.tree.leaves(result.logits)))


if __name__ == '__main__':
  unittest.main()
