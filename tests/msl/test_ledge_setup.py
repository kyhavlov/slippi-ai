import unittest

import numpy as np

from slippi_ai.msl import Character, EnvBatch, MatchConfig, PlayerConfig, Stage, ledge_setup


class LedgeSetupTest(unittest.TestCase):
    def test_occupied_ledge_from_native_catch(self):
        specs = [(stage, side, guard)
                 for stage in (Stage.FINAL_DESTINATION, Stage.BATTLEFIELD,
                               Stage.POKEMON_STADIUM, Stage.YOSHIS_STORY,
                               Stage.DREAM_LAND_N64)
                 for side in (-1, 1)
                 for guard in (Character.FOX, Character.SHEIK, Character.FALCON, Character.MARTH)]
        with EnvBatch(len(specs), length=12, num_players=3, action_format='raw') as env:
            env.configure_matches([
                MatchConfig(stage=stage, seed=165, is_teams=True, friendly_fire=True,
                            stocks=1, players=(PlayerConfig(guard, 0),
                                              PlayerConfig(Character.PEACH, 1),
                                              PlayerConfig(Character.MARTH, 1)))
                for stage, _, guard in specs])
            env.reset_all()
            ledge_setup.start(env, [(0, 94, -29.2, 63, side, 2) for _, side, _ in specs])
            env.action_view.fill(0)
            for _ in range(12):
                env.step()
            guard, ally = env.current_frame['slots'][:, :2].T
            np.testing.assert_array_equal(guard['action_id'], 253)
            np.testing.assert_array_equal(guard['invulnerable'], 1)
            np.testing.assert_array_equal(guard['stocks'], 2)
            np.testing.assert_array_equal(ally['action_id'], 29)
            np.testing.assert_array_equal(ally['jumps_left'], 1)
            np.testing.assert_array_equal(ally['stored']['spent'] & 8, 8)
            np.testing.assert_array_less(ally['pos_y'], -40)
            # Randall should be past the left recovery path during the return.
            randall = env.current_frame['stage']['randall']
            self.assertTrue(np.all(randall['x'][randall['exists'] != 0] > -49))

    def test_offstage_fall_spent_resources_and_stocks(self):
        specs = [(stage, side, who, mask)
                 for stage in (Stage.FINAL_DESTINATION, Stage.BATTLEFIELD,
                               Stage.POKEMON_STADIUM, Stage.YOSHIS_STORY,
                               Stage.DREAM_LAND_N64)
                 for side in (-1, 1)
                 for who, mask in ((Character.MARTH, 2), (Character.PEACH, 8),
                                   (Character.SHEIK, 0))]
        with EnvBatch(len(specs), length=8, num_players=3, action_format='raw') as env:
            env.configure_matches([
                MatchConfig(stage=stage, seed=165, is_teams=True, friendly_fire=True,
                            stocks=1, players=(PlayerConfig(Character.FOX, 0),
                                              PlayerConfig(who, 1), PlayerConfig(Character.FALCON, 1)))
                for stage, _, who, _ in specs])
            env.reset_all()
            rows = [(1., 32., 50., 60., side, 1 + i % 2)
                    for i, (_, side, _, _) in enumerate(specs)]
            ledge_setup.start(env, rows)
            p = env.current_frame['slots'][:, :3]
            side = np.array([row[1] for row in specs])
            np.testing.assert_array_equal(p['stocks'][:, 0], [row[-1] for row in rows])
            np.testing.assert_array_equal(p['stocks'][:, 1:], 1)
            np.testing.assert_array_equal(p['on_ground'][:, 1], 0)
            np.testing.assert_array_equal(p['jumps_left'][:, 1], 1)
            np.testing.assert_array_equal(p['facing'][:, 1], side < 0)
            np.testing.assert_array_less(p['speed_y_self'][:, 1], 0)
            np.testing.assert_array_less(p['speed_air_x_self'][:, 1] * side, 0)
            np.testing.assert_array_less(30., (p['pos_x'][:, 1] - p['pos_x'][:, 0]) * side)
            np.testing.assert_array_equal(p['stored']['spent'][:, 1] & 10, [row[3] for row in specs])
            env.action_view.fill(0)
            env.step()
            with self.assertRaises(ValueError):
                ledge_setup.start(env, rows)
            env.reset_all()
            with self.assertRaises(ValueError):
                ledge_setup.start(env, rows[:-1])
