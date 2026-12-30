"""Reward contract tests; run against the built native library with unittest."""
import ctypes
import unittest

import numpy as np

from slippi_ai.msl import reward


def frames(length=2, batch=(), singles=False):
    f = np.zeros((length, *batch), reward.FRAME_DTYPE)
    f['edge_x'] = 88.47355
    f['is_teams'] = not singles
    p = f['players']
    p['present'] = 1
    p['stocks'] = 4
    p['action'] = 14
    p['on_ground'] = 1
    p['team'] = [0, 0, 1, 1]
    p['x'] = [-20, -10, 10, 20]
    if singles:
        p['stocks'][..., 1] = p['stocks'][..., 3] = 0
    return f


class NeedleTest(unittest.TestCase):
    def test_invalid_needle_weights(self):
        for value in (-1, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, 'compute rewards'):
                reward.compute(frames(), needle_support_bonus=value)

    def test_only_live_teammates_share_a_qualifying_volley(self):
        f = frames(3, (4,))
        for i in range(4):
            f['players']['needle_support'][1:, i, i] = 1
        np.testing.assert_array_equal(reward.compute(f), 0)
        live = np.ones((2, 4), np.float32)
        live[0] = 0
        r, terms = reward.compute(f, needle_support_bonus=.02, live_weights=live, components=True)
        np.testing.assert_allclose(r, [[0, 0, 0, 0], [.01, .01, 0, 0]])
        np.testing.assert_array_equal(r, terms['needle_support'])
        f['is_resetting'][2] = 1
        np.testing.assert_array_equal(reward.compute(f, needle_support_bonus=.02, live_weights=live), 0)


class SmashTest(unittest.TestCase):
    options = dict(peach_downsmash_penalty=.025, marth_fsmash_penalty=.015)

    def test_once_per_move_on_all_ports_with_real_rebound_only(self):
        for char, move, term, cost in [(9, 64, 'peach_downsmash', .0125),
                                       (18, 60, 'marth_fsmash', .0075)]:
            for slot in range(4):
                f = frames(10)
                p = f['players'][:, slot]
                p['character'] = char
                p['action'] = [14, move, move, move, 237, 238, 14, move, 80, 14]
                counts = reward.SmashCounters()
                r, parts = reward.compute(f, **self.options, smash_stats=counts, components=True)
                expected = np.array([-1, 0, 0, 1, 0, 0, -1, 0, 0]) * cost * (1 if slot < 2 else -1)
                np.testing.assert_allclose(r, expected)
                np.testing.assert_array_equal(parts[term], r)
                stat = counts[int(char == 18)]
                self.assertEqual((stat.entries, stat.refunds), (2, 1) if slot == 0 else (0, 0))
                self.assertAlmostEqual(stat.cost, cost if slot == 0 else 0)
                # Split during the attack. No duplicate entry or lost refund.
                np.testing.assert_array_equal(np.r_[reward.compute(f[:4], **self.options),
                    reward.compute(f[3:], **self.options)], r)

    def test_modes_scaling_and_paired_reward(self):
        f = frames(2, (4,))
        p = f['players'][:, :, 0]
        p['character'] = [9, 18, 18, 1]
        p['action'][1] = [64, 60, 64, 60]
        f['players']['stocks'][:, :, 1] = 0
        np.testing.assert_array_equal(reward.compute(f), 0)
        c = reward.SmashCounters()
        r, b = reward.compute(f, **self.options, baseline_configs=[dict(stock_scale=0)],
                              doubles_scale=2, smash_stats=c)
        np.testing.assert_allclose(r, [[-.025, -.015, 0, 0]])
        np.testing.assert_array_equal(b, 0)
        self.assertEqual([x.entries for x in c], [1, 1])
        np.testing.assert_array_equal(reward.compute(f, **self.options, live_weights=np.zeros((1, 4))), 0)
        f['is_resetting'][1] = 1
        np.testing.assert_array_equal(reward.compute(f, **self.options), 0)
        f['is_resetting'][1] = 0
        f['is_teams'] = 0
        np.testing.assert_array_equal(reward.compute(f, **self.options), 0)


class CoordinationTest(unittest.TestCase):
    def test_per_second_and_post_action_frame(self):
        f = frames(61)
        # The close team surrounds one opponent. The other is too far
        # from every player to score. The initial frame earns nothing.
        f['players']['x'][1:] = [-10, 10, 0, 210]
        np.testing.assert_array_equal(reward.compute(f), 0)
        r, parts = reward.compute(f, components=True, coordination_per_second=.1)
        np.testing.assert_allclose(r, .1 / 60)
        np.testing.assert_array_equal(r, parts['coordination'])
        self.assertAlmostEqual(float(r.sum()), .1)
        self.assertAlmostEqual(float(r[:6].sum()), .01)
        np.testing.assert_array_equal(reward.compute(f, coordination_per_second=.1,
            doubles_scale=.5, team_size_normalization=False), r * .5)

    def test_radius_needs_one_shared_target(self):
        f = frames(2, (3,))
        # Both teams have 110 spacing in lane zero, so neither has an edge.
        # Lane one has spacing 20 vs 200 and common radii 110 vs 290.
        # Lane two uses vertical distance, spacing 110 vs 300, radii 110 vs 190.
        p = f['players']
        p['x'][1] = [[0, 110, 10, 120], [-10, 10, 100, 300], [0, 0, 0, 0]]
        p['y'][1, 2] = [0, 110, 0, 300]
        r = reward.compute(f, coordination_per_second=60)
        np.testing.assert_allclose(r, [[0, .875, .5 - .25 * 10 / 180]])
        for perm in ([1, 0, 3, 2], [0, 2, 3, 1], [3, 1, 0, 2]):
            other = f.copy()
            other['players'] = p[..., perm]
            np.testing.assert_array_equal(reward.compute(other, coordination_per_second=60), r)
        p['team'] = 1 - p['team']
        np.testing.assert_array_equal(reward.compute(f, coordination_per_second=60), -r)

    def test_coordination_requires_four_active_players(self):
        f = frames(2, (11,))
        p = f['players']
        p['x'] = [0, 20, 30, 0]
        p['action'][1, :4, 3] = [0, 11, 12, 13]
        p['x'][1, :4, 3] = [999, -999, 100, 0]
        p['action'][1, 4:, 3] = 12
        p['stocks'][1, 4, 3] = 0
        p['present'][1, 5, 3] = 0
        p['action'][1, 6, 2] = 13
        p['action'][1, 7, 1] = 10
        p['team'][1, 8] = [0, 1, 1, 1]
        f['is_teams'][:, 9] = 0
        f['is_resetting'][1, 10] = 1
        r, c = reward.compute(f, components=True, coordination_per_second=60)
        np.testing.assert_array_equal(c['coordination'], 0)
        self.assertEqual(c['death'][0, 0], .5)
        self.assertEqual(r[0, 0], .5)

    def test_no_coordination_until_every_player_leaves_rebirth(self):
        f = frames(16, (4,))
        p = f['players']
        p['x'] = [0, 20, 30, 180]
        for seat in range(4):
            p['action'][1:, seat, seat] = np.arange(15)
        _, parts = reward.compute(f, components=True, coordination_per_second=60)
        np.testing.assert_array_equal(parts['coordination'][:14], 0)
        self.assertTrue((parts['coordination'][14] > 0).all())

    def test_scenarios_warmup_and_paired_objectives(self):
        f = frames(5, (2,))
        f['players']['x'] = [-10, 10, 0, 210]
        ids = np.zeros(f.shape, np.uint32)
        ids[2:, 1] = 1
        live = np.ones((4, 2), np.float32)
        live[:1] = 0
        for grace in [0, 30]:
            r, base = reward.compute(f, configs=[{}, dict(coordination_per_second=.1)],
                scenario_ids=ids, baseline_configs=[dict(coordination_per_second=.1), {}],
                live_weights=live, stalling_grace_frames=grace,
                stall_streaks=np.zeros((2, 4), np.uint32) if grace else None)
            np.testing.assert_allclose(r, live * ids[1:] * (.1 / 60))
            np.testing.assert_allclose(base, live * (1 - ids[1:]) * (.1 / 60))
        for value in [-1, float('inf'), float('nan')]:
            with self.assertRaises(reward._native.NativeError):
                reward.compute(f, coordination_per_second=value)


class RewardTest(unittest.TestCase):
    def test_paired_objectives_preserve_escape_rewards(self):
        f = frames(3, (2,))
        f['practice_escape'][1:] = [[1, 2], [2, 1]]
        settings = [dict(escape_reward=.25)]
        baseline = [dict(escape_reward=.75, stock_scale=0)]
        rewards, ordinary = reward.compute(f, configs=settings, baseline_configs=baseline)
        np.testing.assert_array_equal(rewards, reward.compute(f, configs=settings))
        np.testing.assert_array_equal(ordinary, reward.compute(f, configs=baseline))

    def test_paired_objectives_match_independent_rewards(self):
        rng = np.random.default_rng(57)
        f = frames(17, (12,))
        f['players']['percent'] = rng.uniform(0, 180, f['players'].shape)
        f['players']['action'] = rng.choice([0, 14, 70, 252], f['players'].shape)
        f['players']['y'] = rng.uniform(-90, 100, f['players'].shape)
        f['is_resetting'] = rng.random(f.shape) < .1
        ids = rng.integers(0, 3, f.shape, dtype=np.uint32)
        options = dict(scenario_ids=ids, results=rng.choice([0., .5, 1.], f.shape),
                       terminal=rng.random(f.shape) < .2,
                       is_resetting=rng.random(f.shape) < .05)
        configs = [dict(stock_scale=2, win_reward=5), {}, dict(damage_ratio=.03)]
        baseline = [dict(stock_scale=0, win_reward=5),
                    dict(stock_scale=.25, win_reward=2), dict(damage_ratio=.01)]
        actual, ordinary, terms = reward.compute(
            f, configs=configs, baseline_configs=baseline, components=True, **options)
        expected, expected_terms = reward.compute(f, configs=configs, components=True, **options)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(ordinary, reward.compute(f, configs=baseline, **options))
        for name in expected_terms:
            np.testing.assert_array_equal(terms[name], expected_terms[name])

    def test_paired_objectives_validate_baseline(self):
        f = frames()
        for baseline in [dict(stock_scale=-1), dict(win_reward=float('nan')),
                         dict(win_reward=5)]:
            with self.subTest(baseline=baseline), self.assertRaises(RuntimeError):
                reward.compute(f, baseline_configs=[baseline])
        with self.assertRaises(ValueError):
            reward.compute(f, configs=[{}, {}], baseline_configs=[{}])
        with self.assertRaises(RuntimeError):
            reward.compute(f, baseline_configs=[dict(win_reward=5)],
                           results=np.full(f.shape, .75), terminal=np.ones(f.shape, bool))

    def test_teammate_hit_discount_keeps_damage_and_rewards_only_helper(self):
        for damage, expected in ((1, .045), (10, 0), (12, -.01), (25, -.075)):
            with self.subTest(damage=damage):
                f = frames()
                f['players']['percent'][1, 1] = damage
                f['players']['teammate_help_hits'][1, 0] = 1
                self.assertAlmostEqual(float(reward.compute(f)[0]), -.005 * damage)
                r, c = reward.compute(f, teammate_hit_discount=10, components=True)
                self.assertAlmostEqual(float(r[0]), expected)
                self.assertAlmostEqual(float(c['damage'][0]), -.005 * damage)
                self.assertAlmostEqual(float(c['teammate_hit'][0]), .05)
                np.testing.assert_allclose(sum(c.values()), r, atol=1e-8)
                recipient = f.copy()
                recipient['players'] = f['players'][:, [1, 0, 2, 3]]
                self.assertAlmostEqual(float(reward.compute(
                    recipient, teammate_hit_discount=10)[0]), -.005 * damage)
                enemy = f.copy()
                enemy['players'] = f['players'][:, [2, 3, 0, 1]]
                enemy['players']['team'] = [0, 0, 1, 1]
                self.assertAlmostEqual(float(reward.compute(
                    enemy, teammate_hit_discount=10)[0]), .005 * damage)

    def test_teammate_discount_tracks_damage_coefficient(self):
        f = frames()
        f['players']['percent'][1, 1] = 12
        f['players']['teammate_help_hits'][1, 0] = 1
        self.assertAlmostEqual(float(reward.compute(
            f, damage_ratio=.0025, teammate_hit_discount=10)[0]), -.0025)

    def test_rest_offstage_overlap_gets_one_credit_and_keeps_other_damage(self):
        f = frames()
        f['players']['percent'][1, 1] = 9  # 2 wake-up + 7 unrelated damage.
        f['players']['rest_wake_damage'][1, 1] = 2
        f['players']['offstage_teammate_damage'][1, 1] = 2
        f['players']['rest_wakes'][1, 0] = 1
        f['players']['offstage_teammate_hits'][1, 0] = 1
        f['players']['teammate_help_hits'][1, 0] = 1
        self.assertAlmostEqual(float(reward.compute(f, teammate_hit_discount=10)[0]), .005)

    def test_help_events_do_not_repeat_across_frames_chunks_or_resets(self):
        f = frames(4)
        f['players']['percent'][:, 1] = [0, 4, 4, 6]
        f['players']['teammate_help_hits'][:, 0] = [0, 2, 0, 1]
        options = dict(teammate_hit_discount=10)
        together = reward.compute(f, **options)
        np.testing.assert_allclose(together, [.08, 0, .04])
        np.testing.assert_array_equal(together, np.concatenate([
            reward.compute(f[:2], **options), reward.compute(f[1:], **options)]))
        f['is_resetting'][1] = 1
        self.assertEqual(float(reward.compute(f, **options)[0]), 0)

    def test_help_credit_keeps_ko_costs(self):
        f = frames()
        f['players']['action'][1, 1] = 0
        f['players']['teammate_help_hits'][1, 0] = 1
        r, c = reward.compute(f, teammate_hit_discount=10, components=True)
        self.assertAlmostEqual(float(c['death'][0]), -.5)
        self.assertAlmostEqual(float(r[0]), -.45)

    def test_help_credit_needs_exact_events_not_post_hit_position(self):
        f = frames()
        f['players']['percent'][1, 1] = 7
        f['players']['x'][1, 1] = 150
        f['players']['on_ground'][1, 1] = 0
        self.assertAlmostEqual(float(reward.compute(f, teammate_hit_discount=10)[0]), -.035)

    def test_help_credit_mode_scaling_and_absent_helper(self):
        f = frames()
        f['players']['teammate_help_hits'][1, 0] = 1
        self.assertAlmostEqual(float(reward.compute(
            f, teammate_hit_discount=10, doubles_scale=2)[0]), .1)
        f['is_teams'] = 0
        self.assertEqual(float(reward.compute(f, teammate_hit_discount=10)[0]), 0)
        f['is_teams'] = 1
        f['players']['stocks'][:, 0] = 0
        self.assertEqual(float(reward.compute(f, teammate_hit_discount=10)[0]), 0)
        for value in (-1, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, 'compute rewards'):
                reward.compute(f, teammate_hit_discount=value)

    def test_no_changes(self):
        np.testing.assert_array_equal(reward.compute(frames()), [0])

    def test_damage_and_handoff(self):
        f = frames()
        f['players']['percent'][1, 2] = 12
        f['players']['handoff_damage'][1, 2] = 12
        r, c = reward.compute(f, components=True)
        self.assertAlmostEqual(float(r[0]), .12)
        self.assertAlmostEqual(float(c['damage'][0]), .06)
        self.assertAlmostEqual(float(c['handoff'][0]), .06)
        np.testing.assert_allclose(sum(c.values()), r)

    def test_singles_damage(self):
        f = frames(singles=True)
        f['players']['percent'][1, 2] = 12
        self.assertAlmostEqual(float(reward.compute(f)[0]), .12)

    def test_disabling_handoff_preserves_other_rewards_and_events(self):
        f = frames()
        f['players']['percent'][1, 2] = 12
        f['players']['percent'][1, 0] = 5
        f['players']['handoff_damage'][1, 2] = 12
        f['players']['action'][1, 3] = 0
        before = f.copy()
        normal, components = reward.compute(f, components=True)
        disabled, changed = reward.compute(f, handoff_damage_ratio=0, components=True)
        np.testing.assert_allclose(disabled, normal - components['handoff'])
        np.testing.assert_array_equal(changed['handoff'], 0)
        self.assertGreater(float(changed['death'][0]), 0)
        for name in components:
            if name != 'handoff':
                np.testing.assert_array_equal(components[name], changed[name])
        np.testing.assert_array_equal(f, before)

    def test_stock_price_is_independent_of_percent_stocks_and_survivors(self):
        for singles in (False, True):
            for stocks in (1, 2, 4):
                for teammate in (0, 1, 4):
                    for percent in (0, 100, 200):
                        with self.subTest(singles=singles, stocks=stocks,
                                          teammate=teammate, percent=percent):
                            f = frames(singles=singles)
                            f['players']['stocks'][:, 0] = [stocks, stocks - 1]
                            f['players']['stocks'][:, 1] = 0 if singles else teammate
                            f['players']['percent'][:, 0] = percent
                            f['players']['action'][1, 0] = 0
                            self.assertAlmostEqual(float(reward.compute(f)[0]), -1 if singles else -.5)

    def test_eight_doubles_stocks_always_pay_four(self):
        for route in ([2, 3] * 4, [2] * 4 + [3] * 4):
            stocks = [4, 4, 4, 4]
            total = 0
            for target in route:
                f = frames()
                f['players']['stocks'][:] = stocks
                f['players']['percent'][:, target] = 200
                stocks[target] -= 1
                f['players']['stocks'][1] = stocks
                f['players']['action'][1, target] = 0
                total += float(reward.compute(f)[0])
            self.assertEqual(total, 4)

    def test_equal_stock_trade_cancels_at_different_percent_and_stock_counts(self):
        f = frames(singles=True)
        f['players']['stocks'][:, 0] = [3, 2]
        f['players']['stocks'][:, 2] = [1, 0]
        f['players']['percent'][:, 0] = 200
        f['players']['action'][1, [0, 2]] = 0
        self.assertEqual(float(reward.compute(f)[0]), 0)

    def test_simultaneous_final_kos(self):
        f = frames()
        f['players']['stocks'][:, :2] = [[1, 1], [0, 0]]
        f['players']['percent'][:, :2] = 200
        f['players']['action'][1, :2] = 0
        self.assertAlmostEqual(float(reward.compute(f)[0]), -1)

    def test_approach_is_singles_only_including_team_endgames(self):
        for teammate_stocks, opponent_stocks in ((4, 4), (0, 4), (0, 0)):
            f = frames()
            f['players']['stocks'][:, 1] = teammate_stocks
            f['players']['stocks'][:, 3] = opponent_stocks
            f['players']['x'][:, 0] = [-100, -90]
            _, c = reward.compute(f, approaching_factor=.001, components=True)
            self.assertEqual(float(c['approach'][0]), 0)
        f['is_teams'] = 0
        _, c = reward.compute(f, approaching_factor=.001, components=True)
        self.assertAlmostEqual(float(c['approach'][0]), .01)

    def test_independent_batch_lanes(self):
        f = frames(batch=(2,))
        f['players']['stocks'][:, 0, 1] = 0
        f['players']['percent'][1, :, 0] = 10
        np.testing.assert_allclose(reward.compute(f), [[-.1, -.05]])
        for lane in range(2):
            np.testing.assert_allclose(reward.compute(f[:, lane]), reward.compute(f)[:, lane])

    def test_reset_keeps_terminal_reward(self):
        f = frames(3, singles=True)
        f['players']['stocks'][1, 0] = 0
        f['players']['action'][1, 0] = 0
        f['is_resetting'][2] = 1
        f['players']['percent'][2, 0] = 100
        np.testing.assert_allclose(reward.compute(f), [-1, 0])

    def test_eliminated_player_is_inert(self):
        f = frames(singles=True)
        f['players']['percent'][1, 1] = 100
        f['players']['handoff_damage'][1, 1] = 100
        f['players']['x'][:, 1] = [200, -200]
        f['players']['y'][:, 1] = -150
        f['players']['character'][:, 1] = 19
        f['players']['action'][:, 1] = [14, 0]
        r = reward.compute(f, stalling_penalty=.1, zelda_penalty=.01,
                           approaching_factor=.001)
        np.testing.assert_allclose(r, [0])

    def test_death_teleport_is_not_approach(self):
        f = frames(singles=True)
        f['players']['action'][1, 0] = 0
        f['players']['x'][1, 0] = 500
        _, c = reward.compute(f, approaching_factor=.001, stalling_penalty=.1,
                              components=True)
        self.assertEqual(float(c['approach'][0]), 0)
        self.assertEqual(float(c['stalling'][0]), 0)
        self.assertEqual(float(c['death'][0]), -1)

    def test_respawn_teleport_is_not_approach(self):
        f = frames(singles=True)
        f['players']['action'][:, 0] = [0, 14]
        f['players']['x'][:, 0] = [-250, 0]
        _, c = reward.compute(f, approaching_factor=.001, components=True)
        self.assertEqual(float(c['approach'][0]), 0)

    def test_dying_opponent_does_not_attract(self):
        f = frames(singles=True)
        f['players']['action'][:, 2] = 0
        f['players']['x'][:, 0] = [-100, 0]
        _, c = reward.compute(f, approaching_factor=.001, components=True)
        self.assertEqual(float(c['approach'][0]), 0)

    def test_eliminated_opponent_cannot_exempt_ledge(self):
        f = frames(singles=True)
        f['players']['x'][:, 0] = -88
        f['players']['action'][1, 0] = 252
        f['players']['x'][:, 3] = -150
        f['players']['invulnerable'][:, 3] = 1
        self.assertAlmostEqual(float(reward.compute(f, ledge_grab_penalty=.02)[0]), -.02)

    def test_living_invulnerable_opponent_exempts_ledge(self):
        f = frames(singles=True)
        f['players']['x'][:, 0] = -88
        f['players']['action'][1, 0] = 252
        f['players']['invulnerable'][:, 2] = 1
        self.assertEqual(float(reward.compute(f, ledge_grab_penalty=.02)[0]), 0)

    def test_revival_platform_is_not_stalling(self):
        f = frames(5)
        p = f['players'][:, 0]
        p['action'] = [0, 12, 12, 13, 29]  # Death, Rebirth, RebirthWait, Fall
        p['y'] = 150
        r = reward.compute(f, stalling_penalty=.1, stalling_threshold=50)
        np.testing.assert_allclose(r, [0, 0, 0, -.1/120])

    def test_revival_resets_stalling_grace_across_rollouts(self):
        f = frames(75, (2,))
        p = f['players'][:, :, 0]
        p['action'] = 29
        p['y'] = 150
        p['action'][:44, 0] = 12
        p['action'][40:44, 0] = 13
        # The other lane stays outside the stage for the entire test.
        streaks = np.full((2, 4), 30, np.uint32)
        opts = dict(stalling_penalty=.1, stalling_threshold=50,
                    stalling_grace_frames=30, stall_streaks=streaks)
        first = reward.compute(f[:32], **opts)
        np.testing.assert_array_equal(streaks[:, 0], [0, 30])
        second = reward.compute(f[31:], **opts)
        r = np.concatenate([first, second])
        np.testing.assert_array_equal(r[:-1, 0], 0)
        np.testing.assert_allclose(r[-1, 0], -.1/120)
        np.testing.assert_allclose(r[:, 1], -.1/120)

    def test_stage_geometry_changes_with_frame(self):
        f = frames(3, singles=True)
        f['edge_x'] = [88, 88, 58]
        f['players']['x'][:, 0] = 100
        np.testing.assert_allclose(reward.compute(f, stalling_penalty=.1,
                                                  stalling_threshold=30), [0, -.1/60])

    def test_zelda_requires_grounded_living_player(self):
        f = frames(3, singles=True)
        f['players']['character'][:, 0] = 19
        f['players']['on_ground'][1, 0] = 0
        np.testing.assert_allclose(reward.compute(f, zelda_penalty=.01), [0, -.01])

    def test_mode_scale(self):
        f = frames(3)
        f['players']['percent'][:, 2] = [0, 10, 20]
        f['is_teams'] = [1, 0, 1]
        np.testing.assert_allclose(reward.compute(f, singles_scale=2, doubles_scale=3), [.1, .15])

    def test_team_swap_negates_all_components(self):
        f = frames(9, (3,))
        rng = np.random.default_rng(22)
        f['players']['percent'] = rng.uniform(0, 200, f['players'].shape)
        f['players']['x'] = rng.uniform(-150, 150, f['players'].shape)
        f['players']['y'] = rng.uniform(-80, 130, f['players'].shape)
        f['players']['handoff_damage'] = rng.uniform(0, 10, f['players'].shape)
        f['players']['character'] = rng.choice([7, 19], f['players'].shape)
        options = dict(stalling_penalty=.1, approaching_factor=.001, zelda_penalty=.01)
        original, terms = reward.compute(f, components=True, **options)
        swapped = f.copy()
        swapped['players']['team'] = 1 - swapped['players']['team']
        other, other_terms = reward.compute(swapped, components=True, **options)
        np.testing.assert_allclose(original, -other)
        for name in terms:
            np.testing.assert_allclose(terms[name], -other_terms[name])
        permuted = f.copy()
        permuted['players'] = f['players'][..., [3, 2, 1, 0]]
        np.testing.assert_allclose(reward.compute(permuted, **options), original, atol=3e-7)

    def test_nonfinite_reward_fails(self):
        f = frames()
        f['players']['handoff_damage'][1, 0] = np.nan
        with self.assertRaisesRegex(RuntimeError, 'compute rewards'):
            reward.compute(f)


class ScenarioRewardTest(unittest.TestCase):
    def test_mixed_objectives_and_reset_mask_are_computed_in_one_batch(self):
        f = frames(4, (2,), singles=True)
        f['players']['percent'][1:, :, 2] = 20
        f['players']['action'][2:, :, 2] = 0
        ids = np.broadcast_to(np.array([0, 1], np.uint32), f.shape)
        terminal = np.zeros(f.shape, bool)
        terminal[2:] = True
        resets = np.zeros(f.shape, bool)
        resets[3] = True
        actual = reward.compute(f, configs=[dict(win_reward=5),
            dict(damage_ratio=.05, stock_scale=.25, win_reward=2)],
            scenario_ids=ids, results=np.ones(f.shape, np.float32),
            terminal=terminal, is_resetting=resets)
        np.testing.assert_allclose(actual, [[.2, 1], [6, 2.25], [0, 0]])

    def test_bad_objectives_or_metadata_fail_before_they_can_be_used(self):
        f = frames()
        for kwargs in (dict(stock_scale=-1), dict(win_reward=float('nan')),
                       dict(win_reward=5), dict(scenario_ids=np.ones(f.shape, np.uint32))):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(RuntimeError, 'compute rewards'):
                reward.compute(f, **kwargs)
        with self.assertRaisesRegex(ValueError, 'same shape'):
            reward.compute(f, scenario_ids=np.zeros((2, 1), np.uint32))
        with self.assertRaisesRegex(ValueError, 'Unknown reward fields'):
            reward.compute(f, configs=[dict(typo=1)])


class _HandoffState(ctypes.Structure):
    _fields_ = [('attacker', ctypes.c_int8 * 4)]


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.lib = reward._library()
        self.lib.msl_handoff_reset.argtypes = [ctypes.POINTER(_HandoffState)]
        self.lib.msl_handoff_reset.restype = None
        self.lib.msl_handoff_control.argtypes = [ctypes.POINTER(_HandoffState),
                                               ctypes.c_uint, ctypes.c_int, ctypes.c_int]
        self.lib.msl_handoff_control.restype = None
        self.lib.msl_handoff_hit.argtypes = [ctypes.POINTER(_HandoffState), ctypes.c_uint,
                                           ctypes.c_uint, ctypes.POINTER(ctypes.c_uint8),
                                           ctypes.c_int, ctypes.c_int, ctypes.c_float]
        self.lib.msl_handoff_hit.restype = ctypes.c_float
        self.state = _HandoffState()
        self.teams = (ctypes.c_uint8 * 4)(0, 0, 1, 1)
        self.lib.msl_handoff_reset(ctypes.byref(self.state))

    def hit(self, attacker, victim=2, controlled=True, holder=-1, damage=10):
        return self.lib.msl_handoff_hit(ctypes.byref(self.state), victim, attacker,
                                       self.teams, controlled, holder, damage)

    def test_alternating_hits_only(self):
        self.assertEqual([self.hit(a) for a in [0, 0, 1, 1, 0]], [0, 0, 10, 0, 10])

    def test_fresh_hits_are_not_handoffs(self):
        self.assertEqual(self.hit(0, controlled=False), 0)
        self.assertEqual(self.hit(1, controlled=False), 0)

    def test_escape_breaks_chain(self):
        self.hit(0)
        self.lib.msl_handoff_control(ctypes.byref(self.state), 2, 0, -1)
        self.assertEqual(self.hit(1), 0)

    def test_grab_setup(self):
        self.assertEqual(self.hit(1, holder=0), 10)
        self.assertEqual(self.hit(0, holder=0), 10)

    def test_same_player_pummels_stay_normal(self):
        self.assertEqual(self.hit(0, holder=0), 0)
        self.assertEqual(self.hit(0, holder=0), 0)

    def test_grab_does_not_consume_damaging_handoff(self):
        self.hit(0, controlled=False)
        self.lib.msl_handoff_control(ctypes.byref(self.state), 2, 1, 1)
        self.assertEqual(self.hit(1, holder=1), 10)
        self.assertEqual(self.hit(1, holder=1), 0)

    def test_friendly_fire_is_not_a_team_combo(self):
        self.hit(0)
        self.assertEqual(self.hit(3), 0)
        self.assertEqual(self.hit(1), 0)

    def test_each_victim_has_independent_chain(self):
        self.hit(0, victim=2)
        self.assertEqual(self.hit(1, victim=3), 0)
        self.assertEqual(self.hit(1, victim=2), 10)

    def test_reset_clears_owner(self):
        self.hit(0)
        self.hit(1)
        self.lib.msl_handoff_reset(ctypes.byref(self.state))
        self.assertEqual(list(self.state.attacker), [-1] * 4)
        self.assertEqual(self.hit(0), 0)

    def test_snapshot_preserves_chain(self):
        self.hit(0)
        restored = _HandoffState.from_buffer_copy(self.state)
        self.hit(1)
        self.state = restored
        self.assertEqual(self.hit(1), 10)


if __name__ == '__main__':
    unittest.main()
