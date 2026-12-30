import dataclasses
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai import data, types, offline_returns
from slippi_ai.jax import jax_utils, policy_learner, saving
from slippi_ai.jax.experimental import movement
from tests.offline_imitation_test import config_for


def fixture():
  game = types._zeros_for_type(types.Game, (108, 2))
  game.p0.stocks_left[:] = 3
  game.p1.stocks_left[:, 0] = 3
  game.p2.stocks_left[:] = 3
  game.p1.x[:] = 80
  game.p2.x[:] = -80
  game.is_teams[:, 0] = True
  return game


class MovementTest(unittest.TestCase):
  def test_first_input_and_fixed_anchor(self):
    game = fixture()
    valid = jnp.ones((84, 2), bool)
    game.p0.x[24:, 0] = 10.
    game.p0.x[42:, 0] = 18.
    game.p0.x[60:, 0] = 50.
    game.p1.x[24:, 0] = -60.
    game.p2.x[24:, 1] = 0.
    feats, target, mask = movement.examples(game, valid, 18, 6)
    self.assertEqual(mask.shape, (14, 2, 3, 3))
    np.testing.assert_array_equal(mask[:, 0, 0].sum(axis=0), [12, 9, 6])
    np.testing.assert_array_equal(mask[:, 1, 0], False)
    np.testing.assert_array_equal(mask[:, :, 2], False)
    np.testing.assert_array_equal(target[0, 0], [[4, 5, 6], [2, 1, 0], [2, 1, 0]])
    np.testing.assert_array_equal(target[0, 1, 1], [3, 3, 3])
    np.testing.assert_allclose(feats[0, 0, 0], [4., 0., 1.])
    game.p0.x[23, 0] = 10.
    features2, changed, _ = movement.examples(game, valid, 18, 6)
    np.testing.assert_array_equal(features2[0], feats[0])
    np.testing.assert_array_equal(changed[0, 0, 0], [3, 4, 6])

  def test_stock_changes_and_padding(self):
    game = fixture()
    valid = jnp.ones((84, 2), bool).at[18, 1].set(False)
    game.p0.stocks_left[41:, 0] = 2
    _, _, mask = movement.examples(game, valid, 18, 6)
    np.testing.assert_array_equal(mask[0, 0], False)
    np.testing.assert_array_equal(mask[0, 1, 1], [True, False, False])
    np.testing.assert_array_equal(mask[1, 1, 1], False)
    np.testing.assert_array_equal(mask[4, 1, 1], True)

  def test_player_weights_only_redistribute_auxiliary_loss(self):
    cfg = config_for(awr=True)
    base = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    cfg.policy.movement_loss_weight = 0.1
    policy = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    raw = fixture()
    sa = policy.encode_state_action(data.StateAction(raw, raw.p0.controller, np.zeros((108,2),np.int32)))
    frames = data.Frames(sa, np.broadcast_to(np.arange(108)[:,None]==0, (108,2)),
        np.zeros((107,2),np.float32), action_valid=np.ones((108,2),bool),
        offline_returns=offline_returns.Labels(
            np.ones((14,2),np.float32), (), ()))
    def run(model, weight):
      f = frames._replace(movement_weight=weight)
      return policy_learner._policy_loss_fn(
          model, jax.tree.map(jax_utils.swap_axes, f), model.initial_state(2), True)
    zero, stats, _ = run(base, ())
    uni, metrics, _ = run(policy, ())
    weighted, selected, _ = run(policy, np.array([[5.,1.]],np.float32))
    for x in [metrics, selected]:
      for stat in x['movement'].values():
        self.assertEqual(stat.shape, (2, 1))
      np.testing.assert_allclose(x['loss'], stats['loss'])
      np.testing.assert_array_equal(x['awr']['value_loss'], stats['awr']['value_loss'])
    np.testing.assert_allclose(uni-zero, metrics['movement']['objective'][:,0],rtol=1e-4)
    np.testing.assert_allclose(weighted-zero, selected['movement']['objective'][:,0],rtol=1e-4)
    self.assertAlmostEqual(float(selected['movement']['upweighted_mass'][0,0]),10/11,places=5)
    self.assertGreater(float(weighted[0]), float(uni[0]))
    self.assertLess(float(weighted[1]), float(uni[1]))
    hidden = jnp.zeros((14, 2, policy.network.output_size))
    def objective(h):
      value,_=movement.objective(policy.movement_head,h,frames,jnp.ones((84,2),bool),18,6,None)
      return value.mean()
    self.assertGreater(float(jnp.linalg.norm(jax.grad(objective)(hidden))),0.)


if __name__ == '__main__':
  unittest.main()
