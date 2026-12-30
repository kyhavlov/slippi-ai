import itertools
import unittest

import numpy as np

from slippi_ai.msl import EnvBatch, MatchConfig, PlayerConfig, Character, Stage
from slippi_ai.msl.combo_practice import start
from slippi_ai.msl.punish import windows


class ComboPracticeTest(unittest.TestCase):
    def test_all_stages_with_high_percents_hold_throw_and_restore(self):
        cases = [(stage, 42 + seed * 100000) for stage in Stage for seed in range(32)]
        with EnvBatch(len(cases), length=96, num_players=3) as env:
            env.configure_matches([
                MatchConfig(stage=stage, players=(
                    PlayerConfig(Character.SHEIK, team_id=0, start_percent=150),
                    PlayerConfig(Character.FOX, team_id=1, start_percent=101),
                    PlayerConfig(Character.SHEIK, team_id=1, start_percent=149)),
                    is_teams=True, friendly_fire=True, stocks=1)
                for stage, _ in cases])
            env.reset_all()
            start(env, [seed for _, seed in cases])
            np.testing.assert_array_equal(env.current_frame['slots'][:, :3]['percent'],
                                          np.tile([150, 101, 149], (len(cases), 1)))
            self.assertTrue(np.all(env.current_frame['slots'][:, 1:3]['on_ground']))
            grabbers = windows(env)[:, 0]['last_attacker'].copy()
            self.assertEqual(set(grabbers), {1, 2})
            saved = [env.save(i) for i in range(len(cases))]
            for _ in range(21):
                env.step()
            self.assertTrue(np.all(windows(env)[:, 0]['active']))
            expected = env.current_frame.copy()
            for i, state in enumerate(saved):
                env.restore(i, state)
            for _ in range(21):
                env.step()
            np.testing.assert_array_equal(env.current_frame, expected)
            for _ in range(40):
                env.current_action_frame['players']['main_stick_y'][np.arange(len(cases)), grabbers] = 1
                env.step()
            self.assertTrue(np.all(env.current_frame['slots'][:, 0]['percent'] > 150))

    def test_all_rosters_hold_throw_and_restore(self):
        characters = (1, 22, 7, 18, 2, 9, 15, 14)
        cases = [(roster, seed) for roster in itertools.product(characters, repeat=3)
                 for seed in (42, 100000)]
        for offset in range(0, len(cases), 128):
            chunk = cases[offset:offset + 128]
            with self.subTest(offset=offset), EnvBatch(len(chunk), length=96, num_players=3) as env:
                env.configure_matches([
                    MatchConfig(players=tuple(PlayerConfig(c, team_id=int(port > 0),
                                                           start_percent=50 if port == 0 else 0)
                                              for port, c in enumerate(roster)),
                                is_teams=True, friendly_fire=True, stocks=1)
                    for roster, _ in chunk])
                env.reset_all()
                start(env, [seed for _, seed in chunk])
                grabbers = windows(env)[:, 0]['last_attacker'].copy()
                self.assertEqual(set(grabbers), {1, 2})
                saved = env.save(0)
                for _ in range(21):
                    env.step()
                self.assertTrue(np.all(windows(env)[:, 0]['active']))
                expected = env.current_frame[0].copy()
                env.restore(0, saved)
                mask = np.zeros(len(chunk), np.uint8)
                mask[0] = 1
                for _ in range(21):
                    env.step(mask)
                np.testing.assert_array_equal(env.current_frame[0], expected)
                for _ in range(40):
                    env.current_action_frame['players']['main_stick_y'][np.arange(len(chunk)), grabbers] = 1
                    env.step()
                failed = np.flatnonzero(env.current_frame['slots'][:, 0]['percent'] <= 50)
                self.assertEqual(failed.tolist(), [], [chunk[i] for i in failed])

    def test_native_grabs_delay_and_restore(self):
        characters = (1, 22, 7, 18, 2, 9, 15, 14)
        with EnvBatch(16, length=64, num_players=3) as env:
            env.configure_matches([
                MatchConfig(players=(PlayerConfig(c, team_id=0, start_percent=50),
                                     PlayerConfig(Character.FOX, team_id=1),
                                     PlayerConfig(Character.SHEIK, team_id=1)),
                            is_teams=True, friendly_fire=True, stocks=1)
                for c in characters for _ in range(2)])
            env.reset_all()
            # Fixed seeds cover both source-selected grabbers.
            start(env, np.tile([42, 100000], 8))
            initial = env.current_frame.copy()
            tracker = windows(env)[:, 0]
            self.assertEqual(set(tracker['last_attacker']), {1, 2})
            self.assertTrue(np.all(tracker['active']))
            slots = initial['slots'][:, :3]
            np.testing.assert_array_equal(slots['percent'], np.tile([50, 0, 0], (16, 1)))
            self.assertTrue(np.all(slots['on_ground'][:, 1:]))
            self.assertFalse(np.any(slots['invulnerable']))
            saved = env.save(0)
            for _ in range(21):
                env.step()
            expected = env.current_frame[0].copy()
            self.assertTrue(np.all(windows(env)[:, 0]['active']))
            env.restore(0, saved)
            for _ in range(21):
                env.step()
            np.testing.assert_array_equal(env.current_frame[0], expected)

    def test_both_grabbers_can_throw_after_input_delay(self):
        with EnvBatch(16, length=80, num_players=3) as env:
            env.configure_matches([
                MatchConfig(players=(PlayerConfig(c, team_id=0, start_percent=50),
                                     PlayerConfig(1, team_id=1), PlayerConfig(7, team_id=1)),
                            is_teams=True, friendly_fire=True, stocks=1)
                for c in (1, 22, 7, 18, 2, 9, 15, 14) for _ in range(2)])
            env.reset_all()
            start(env, np.tile([42, 100000], 8))
            grabbers = windows(env)[:, 0]['last_attacker']
            for _ in range(21):
                env.step()
            for _ in range(40):
                env.current_action_frame['players']['main_stick_y'][np.arange(16), grabbers] = 1
                env.step()
            self.assertTrue(np.all(windows(env)[:, 0]['damage'] > 0))
            self.assertTrue(np.all(env.current_frame['slots'][:, 0]['percent'] > 50))

    def test_partial_reset_preserves_other_lane(self):
        with EnvBatch(2, num_players=3) as env:
            env.configure_match(players=(PlayerConfig(1, team_id=0), PlayerConfig(1, team_id=1),
                                         PlayerConfig(7, team_id=1)), is_teams=True)
            env.reset_all()
            original = env.save(1)
            start(env, [42, 43], mask=[1, 0])
            self.assertEqual(env.save(1), original)


if __name__ == '__main__':
    unittest.main()
