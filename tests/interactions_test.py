import dataclasses
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai import types
from slippi_ai.jax import jax_utils, saving, tf_checkpoint
from slippi_ai.jax.experimental import interactions
from tests.offline_imitation_test import config_for


def game_fixture():
  game = types._zeros_for_type(types.Game, (2, 3))
  for i, p in enumerate(game[:4]):
    p.x[:] = 10 * i
    p.y[:] = np.arange(3) + i
    p.speed_air_x_self[:] = -i
    p.stocks_left[:] = 4
    p.character[:] = 7 if i == 1 else 1
    p.facing[:] = i < 2
  game.p1.stocks_left[0] = 0
  game.p3.stocks_left[0] = 0
  game.is_teams[1] = True
  return game


class InteractionsTest(unittest.TestCase):
  def test_relative_features_and_missing_slots(self):
    game = game_fixture()
    geo, valid = interactions.relations(game)
    self.assertEqual(geo.shape, (2, 3, 4, 3, 9))
    np.testing.assert_array_equal(valid.sum(axis=(-2, -1)), [[2]*3, [12]*3])
    np.testing.assert_allclose(geo[1, 0, 0, 1], [1, .1, 1, .1, -1, 0, 1, 1, 0])
    np.testing.assert_array_equal(geo[1, :, 0, 0, -1], 1.)

  def test_equivariance_gradient_and_empty_player_mask(self):
    class Fields:
      size = 16
    class Game:
      embedding = [(f'p{i}', Fields()) for i in range(4)]
    enc = interactions.Encoder(Game(), 8, nnx.Rngs(11))
    x = jax.random.normal(jax.random.key(1), (2, 3, 69))
    g = game_fixture()
    np.testing.assert_array_equal(enc(x, g), x)
    # Gradients reach the readout immediately and the two message layers after it moves.
    grads = nnx.grad(lambda net: jnp.square(net(x, g)).sum())(enc)
    self.assertGreater(float(jnp.linalg.norm(grads['output']['kernel'][...])), 0)
    enc.output.kernel[...] = -.01 * grads['output']['kernel'][...]
    grads = nnx.grad(lambda net: jnp.square(net(x, g)).sum())(enc)
    for layer in grads['layers'].values():
      self.assertGreater(float(jnp.linalg.norm(layer['gate']['kernel'][...])), 0)
    out = enc(x, g)
    self.assertGreater(float(jnp.linalg.norm(out-x)), 0)
    np.testing.assert_array_equal(out[..., 64:], x[..., 64:])
    def swap(t):
      return jnp.concatenate([t[..., :32], t[..., 48:64], t[..., 32:48], t[..., 64:]], -1)
    np.testing.assert_allclose(enc(swap(x), g._replace(p2=g.p3,p3=g.p2)), swap(out), atol=2e-6)
    new = x.at[0, :, 16:32].set(200.)
    g.p1.x[0] = 500.
    np.testing.assert_allclose(out[0, :, :16], enc(new, g)[0, :, :16], atol=1e-6)

  def test_baseline_identity_and_checkpoint_reload(self):
    config = config_for(awr=True)
    config.embed.player.with_speeds = True
    config.policy.opponent_pooling.enabled = True
    config.policy.opponent_pooling.mode = 'process_set'
    config.policy.opponent_pooling.k = 16
    baseline = saving.policy_from_config_dict(dataclasses.asdict(config))
    config.policy.interaction_width = 8
    cfg = dataclasses.asdict(config)
    policy = saving.policy_from_config_dict(cfg)
    def embed(p):
      sample = p.network.dummy((2, 3))
      sample = sample._replace(state=p.encode_game(game_fixture()))
      return p.network._embed(sample)
    np.testing.assert_array_equal(embed(baseline), embed(policy))
    policy.network.interactions.output.kernel[...] += 0.2
    self.assertGreater(float(jnp.linalg.norm(embed(policy)-embed(baseline))), 0)
    state = dict(config=cfg, state={'policy':jax_utils.get_module_state(policy)})
    restored = tf_checkpoint.load_policy_from_tf_state(state)
    np.testing.assert_array_equal(embed(restored), embed(policy))


if __name__ == '__main__':
  unittest.main()
