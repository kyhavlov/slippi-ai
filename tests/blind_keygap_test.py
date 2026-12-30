import dataclasses
import unittest

import jax.numpy as jnp
import numpy as np

from slippi_ai import data, types, offline_returns
from slippi_ai.jax import embed, saving
from slippi_ai.jax.experimental import keygap, team_features
from tests.offline_imitation_test import config_for


class TeamKeygapTest(unittest.TestCase):
  def test_only_observed_teammates_affect_eligibility(self):
    game = types._zeros_for_type(types.Game, (2, 108))
    game.is_teams[0] = True
    game.p1.stocks_left[:] = 1
    game.p1.stocks_left[0, 11] = 0
    use = np.asarray(keygap.has_teammate(game, 6, 84))
    np.testing.assert_array_equal(use[1], False)
    np.testing.assert_array_equal(np.flatnonzero(~use[0]), np.arange(6, 12))

  def test_ordinary_actions_unchanged_and_teammate_mass_preserved(self):
    valid = jnp.ones((12, 2), bool).at[8:, 0].set(False)
    use = jnp.zeros_like(valid).at[:, 0].set(True)
    gap = jnp.arange(24.).reshape(12, 2)
    base = jnp.array([[.5, 1.9], [1.2, .4]])
    per_frame = jnp.where(valid, jnp.repeat(base, 6, axis=0), 0.)
    m = dict(action_valid=valid, awr={'weight':base})
    out = keygap.weight_actions(per_frame, m, gap, 6, use)
    np.testing.assert_array_equal(out[:, 1], per_frame[:, 1])
    np.testing.assert_allclose(out[:, 0].sum(), per_frame[:, 0].sum(), rtol=1e-6)
    np.testing.assert_allclose(out[7, 0]/base[1, 0], 5*out[0, 0]/base[0, 0], rtol=1e-6)
    unchanged = keygap.weight_actions(per_frame, m, gap, 6, jnp.zeros_like(use))
    np.testing.assert_array_equal(unchanged, per_frame)

  def test_whole_history_hidden_including_teammate_items(self):
    cfg = config_for(awr=True)
    cfg.max_names = 0
    cfg.embed.player.with_status = cfg.embed.player.with_timing = True
    cfg.embed.controller.type = 'custom_v1'
    cfg.embed.items.type = embed.ItemsType.MLP.value
    cfg.embed.items.with_motion = True
    cfg.policy.hide_teammate = True
    blind = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    cfg.policy.hide_teammate = False
    full = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    shape = (2, 108)
    raw = types._zeros_for_type(types.Game, shape)
    raw.is_teams[:] = True
    raw.p1.stocks_left[:] = 3
    raw.p1.status.port[:] = 2
    raw.p1.timing.available[:] = True
    raw.p1.x[0] = np.arange(108)
    raw.p1.character[0] = 7
    raw.p1.action[0] = 22
    item = raw.items[0]
    item.exists[0] = True
    item.type[0] = 99
    item.motion.owner[0] = 2
    item.motion.spawn_id[0] = 42
    masked = team_features.hide_teammate(raw)
    self.assertFalse(np.any(masked.items[0].exists))
    raw.items[1].motion.owner[:] = 3
    raw.items[1].exists[:] = True
    self.assertTrue(np.all(team_features.hide_teammate(raw).items[1].exists))
    sa = blind.encode_state_action(data.StateAction(raw, raw.p0.controller, np.zeros(shape, np.int32)))
    frames = data.Frames(sa, np.broadcast_to(np.arange(108)==0, shape),
                         np.zeros((2, 107), np.float32), action_valid=np.ones(shape, bool),
                        offline_returns=offline_returns.Labels(np.zeros((2, 14), np.float32), (), ()))
    # Compare the two lanes over all recurrent steps, including the first.
    fb = keygap.reference_loss(blind, frames)
    ff = keygap.reference_loss(full, frames)
    np.testing.assert_array_equal(fb[0],fb[1])
    self.assertGreater(float(jnp.abs(ff[0]-ff[1]).max()),1e-6)
    gap, use = keygap.teammate_score(full, blind, frames)
    np.testing.assert_allclose(gap, fb - ff, atol=1e-4)
    np.testing.assert_array_equal(use, True)


if __name__ == '__main__':
  unittest.main()
