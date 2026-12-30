"""Puff opening placement is generation-only. Hit and KO need real controller inputs."""

import unittest

import numpy as np

from slippi_ai.msl import EnvBatch, MatchConfig, PlayerConfig, puff_setup
from melee_sim._native import NativeError


def match(stage=31, puff=15):
    return MatchConfig(stage=stage, is_teams=True, friendly_fire=True, stocks=4,
                       players=(PlayerConfig(1, 0, start_percent=140),
                                PlayerConfig(18, 1), PlayerConfig(puff, 1), PlayerConfig(7, 0)))


class PuffSetupTest(unittest.TestCase):
    def test_platform_rest_and_reset(self):
        surfaces = [(32, 0, -25), (3, 1, 42), (31, 2, -8), (28, 2, 8), (8, 1, 36)]
        with EnvBatch(len(surfaces), length=48, num_players=4, action_format='raw') as env:
            env.configure_matches([match(s) for s, _, _ in surfaces])
            first = None
            for _ in range(2):
                env.reset_all()
                puff_setup.start(env, [
                    ([x, 1, x, -45], [level, 0, level, 0], [1, 1, 1, 1], 25, 0, 0)
                    for _, level, x in surfaces
                ])
                env.action_view.fill(0)
                pads = env.action_view[8]['players'][:, 2]
                pads['buttons'] = 1 << 9
                pads['main_y'] = -80
                for _ in range(48):
                    env.step()
                p = env.gamestate_view['slots']
                order = np.argsort(p[-1]['source_player'])
                roles = np.take_along_axis(p, order[None, :, :], axis=2)
                self.assertTrue((roles[:9, :, 0]['hitstun'] > 0).all())
                self.assertFalse(roles[:9, :, 0]['on_ground'].any())
                self.assertTrue((np.diff(roles[:9, :, 0]['pos_y'], axis=0) < 0).all())
                self.assertTrue((roles[9, :, 0]['percent'] > 140).all())
                self.assertTrue((roles[9, :, 2]['hitlag'] > 0).all())
                self.assertTrue((roles[-1, :, 0]['action_id'] <= 10).all())
                self.assertTrue(roles[-1, :, 2]['on_ground'].all())
                height = roles[-1, :, 2]['pos_y']
                np.testing.assert_array_equal(np.digitize(height, (8, 40)), [0, 1, 2, 2, 1])
                if first is None:
                    first = roles.copy()
                else:
                    for field in ('pos_x', 'pos_y', 'action_id', 'percent'):
                        np.testing.assert_array_equal(roles[field], first[field])

    def test_falling_opponent_on_both_sides(self):
        with EnvBatch(2, length=48, num_players=4, action_format='raw') as env:
            env.configure_matches([match(), match()])
            env.reset_all()
            puff_setup.start(env, [
                ([35*side, 0, 35*side, -45*side], [1, 0, 1, 0], [1, 1, 1, side],
                 25, 48, 49) for side in (1, -1)
            ])
            env.action_view.fill(0)
            env.action_view['players'][:, :, 3]['main_x'] = [48, -48]
            for _ in range(48):
                env.step()
            f = env.gamestate_view['slots']
            other = np.take_along_axis(f, np.argsort(f[-1]['source_player'])[None], axis=2)[:, :, 3]
            self.assertTrue((np.abs(other[-1]['pos_x']) > 68.4).all())
            self.assertTrue((np.abs(other[-1]['pos_x']) < np.abs(other[0]['pos_x'])).all())
            self.assertTrue((other[-1]['pos_y'] < other[0]['pos_y']).all())
            self.assertTrue((other[-1]['jumps_left'] == 1).all())

    def test_invalid_openings(self):
        with EnvBatch(1, length=2, num_players=4, action_format='raw') as env:
            for config, level in ((match(32), 2), (match(puff=1), 0), (match(), -1)):
                env.configure_matches([config])
                env.reset_all()
                with self.assertRaises(NativeError):
                    puff_setup.start(env, [([0, 15, 0, -50], [level, 0, level, 0], [1]*4, 25, 0, 0)])
