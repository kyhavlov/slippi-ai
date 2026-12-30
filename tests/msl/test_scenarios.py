import unittest

import numpy as np

from slippi_ai.msl import EnvBatch, MatchConfig, PlayerConfig, Stage, scenarios


CHARACTERS = (1, 22, 7, 18, 2, 9, 15, 14)


class ScenarioTest(unittest.TestCase):
    def test_openings_have_real_lead_in_and_no_free_conversions(self):
        for kind in (scenarios.TECH_CHASE, scenarios.REST_PUNISH, scenarios.REST_WAKE):
            wake = kind == scenarios.REST_WAKE
            teams = (0, 1, 1, 0) if wake else (0, 1)
            with self.subTest(kind=kind), EnvBatch(32, length=260, num_players=len(teams)) as env:
                env.configure_matches([MatchConfig(
                    players=tuple(PlayerConfig(1, team_id=t) for t in teams),
                    is_teams=wake, friendly_fire=wake, stage=stage,
                ) for stage in (Stage.BATTLEFIELD, Stage.YOSHIS_STORY) * 16])
                scenarios.configure(env, kind=kind, input_delay=18, seed=121, attackers=CHARACTERS)
                scenarios.prepare(env)
                env.reset_all()
                first = env.current_frame['slots']
                if kind == scenarios.TECH_CHASE:
                    self.assertEqual(set(first[:, 0]['char_id']), {1, 22})
                    self.assertTrue((first[:, 1]['char_id'] == 7).all())
                    self.assertTrue((first[:, 0]['hitstun'] > 0).all())
                    self.assertTrue((first[:, 1]['action_id'] == 222).all())
                else:
                    self.assertTrue((first[:, 0]['char_id'] == 15).all())
                    self.assertTrue(np.isin(first[:, 0]['action_id'], [369, 371]).all())
                saved = env.save(0)
                live = np.ones(env.batch_size, np.uint8)
                for t in range(260):
                    env.step(live)
                    status = scenarios.status(env)
                    if t < 18:
                        self.assertTrue((status['scripted'] == (1 << len(teams)) - 1).all())
                        self.assertFalse(status['end_reason'].any())
                    live[:] = status['end_reason'] == 0
                    if not live.any():
                        break
                self.assertFalse(live.any())
                self.assertFalse(status['followup'].any())
                self.assertFalse((status['end_reason'] == scenarios.END_REASONS.index('conversion')).any())
                if kind == scenarios.TECH_CHASE:
                    self.assertEqual({scenarios.START_NAMES[x] for x in status['start']},
                                     {'tech_in_place', 'tech_forward', 'tech_back', 'missed_tech'})
                env.restore(0, saved)
                env.observe()
                np.testing.assert_array_equal(env.current_frame['slots'][0], first[0])

    def test_openings_credit_only_live_followups(self):
        for kind in (scenarios.TECH_CHASE, scenarios.REST_PUNISH, scenarios.REST_WAKE):
            wake = kind == scenarios.REST_WAKE
            teams = (0, 1, 1, 0) if wake else (0, 1)
            with self.subTest(kind=kind), EnvBatch(
                    24, length=360, num_players=len(teams), action_format='raw') as env:
                env.configure_match(players=tuple(PlayerConfig(1, team_id=t) for t in teams),
                                    is_teams=wake, friendly_fire=wake, stage=Stage.BATTLEFIELD)
                scenarios.configure(env, kind=kind, input_delay=18, seed=654712, attackers=(1,))
                env.reset_all()
                live = np.ones(env.batch_size, np.uint8)
                contact = np.zeros(env.batch_size, int)
                for t in range(360):
                    # Pursue with ordinary player inputs. Leave half the lanes idle.
                    slots = env.current_frame['slots']
                    dx = slots[:, 0]['pos_x'] - slots[:, 1]['pos_x']
                    pad = env.current_action_frame['players'][:, 3 if wake else 1]
                    if t >= 18:
                        acting = (np.arange(env.batch_size) % 2 == 0) & (contact == 0)
                        approach = acting & (np.abs(dx) > 8)
                        pad['main_x'][approach] = np.sign(dx[approach]) * 80
                        close = acting & ~approach
                        if kind == scenarios.TECH_CHASE and t >= 33 and t % 4 == 0:
                            pad['buttons'][close] = 0x10
                        if wake and t % 4 == 0:
                            pad['buttons'][close] = 0x100
                        if kind == scenarios.REST_PUNISH and t % 8 == 0:
                            pad['c_y'][close] = 80
                    env.step(live)
                    status = scenarios.status(env)
                    contact[(contact == 0) & (status['followup'] != 0)] = t + 1
                    live[:] = status['end_reason'] == 0
                    if not live.any():
                        break
                goal = 'ko' if kind == scenarios.REST_PUNISH else 'conversion'
                won = status['end_reason'] == scenarios.END_REASONS.index(goal)
                self.assertTrue(won.any())
                self.assertFalse(won[1::2].any())
                self.assertTrue((contact[won] > 18).all())
                if wake:
                    self.assertTrue((status['elapsed'][won] >= contact[won] + 90).all())

    def configure(self, env, kind=scenarios.COMBO, start=scenarios.MIXED, seed=73):
        env.configure_match(players=tuple(PlayerConfig(c, team_id=int(i > 0))
            for i, c in enumerate((1, 1, 7)[:env.num_players])),
            is_teams=env.num_players == 3, stocks=1 if kind == scenarios.COMBO else 4)
        scenarios.configure(env, kind=kind, start=start, seed=seed, input_delay=21,
                            defenders=CHARACTERS, attackers=CHARACTERS)

    def test_retired_scenario_id_is_rejected(self):
        with EnvBatch(1, num_players=4) as env:
            with self.assertRaises(RuntimeError):
                scenarios.configure(env, kind=4)
        self.assertEqual(scenarios.ARMADA_SHINE, 5)

    def test_practice_clock_is_finite_and_restores_with_unlimited_match_rules(self):
        for limit in (-1, 28800):
            with self.subTest(limit=limit), EnvBatch(4, length=4, num_players=4) as env:
                env.configure_match(stage=Stage.BATTLEFIELD, max_frame=limit,
                    is_teams=True, friendly_fire=True, stocks=4,
                    players=tuple(PlayerConfig(c, team_id=t) for c, t in
                                  ((2, 0), (1, 1), (2, 1), (18, 0))))
                scenarios.configure(env, kind=scenarios.REST_WAKE, seed=73, input_delay=21,
                                    attackers=CHARACTERS)
                env.reset_all()
                clock = env.current_frame['match_time'].copy()
                self.assertTrue(((clock >= 1/8) & (clock <= 1/2)).all())
                self.assertGreater(len(np.unique(clock)), 1)
                saved = env.save(0)
                env.step()
                np.testing.assert_allclose(env.current_frame['match_time'], clock + 1/28800,
                                           rtol=0, atol=1e-7)
                env.restore(0, saved)
                env.observe()
                self.assertEqual(env.current_frame['match_time'][0], clock[0])

    def test_combo_grab_levels_and_fallback(self):
        rows = np.arange(64)
        for stage, levels in (
            (Stage.BATTLEFIELD, (True, True)), (Stage.YOSHIS_STORY, (True, True)),
            (Stage.DREAM_LAND_N64, (True, True)), (Stage.POKEMON_STADIUM, (True, False)),
            (Stage.FINAL_DESTINATION, (False, False)),
        ):
            with self.subTest(stage=stage), EnvBatch(len(rows), length=2, num_players=3) as env:
                env.configure_match(stage=stage, is_teams=True, stocks=1, players=(
                    PlayerConfig(1, team_id=0), PlayerConfig(1, team_id=1), PlayerConfig(7, team_id=1)))
                scenarios.configure(env, kind=scenarios.COMBO, seed=777, input_delay=18,
                                    attackers=CHARACTERS, defenders=CHARACTERS,
                                    platform_grabs=True, allow_edgeguard=True)
                scenarios.prepare(env)
                env.reset_all()
                slots = env.current_frame['slots'][:, :3]
                slots = slots[rows[:, None], np.argsort(slots['source_player'])]
                grabber = scenarios.status(env)['grabber']
                held, holder = slots[:, 0], slots[rows, grabber]
                y = holder['pos_y']
                self.assertTrue(holder['on_ground'].all())
                self.assertTrue((np.abs(held['pos_y'] - y) < 14).all())
                self.assertTrue((slots[rows, 3 - grabber]['pos_y'] < 5).all())
                self.assertTrue((y < 5).any())
                self.assertEqual((((y > 15) & (y < 40)).any(), (y >= 40).any()), levels)

    def test_balanced_combo_roles_platforms_and_per_lane_seeds(self):
        def sample(seeds):
            with EnvBatch(len(seeds), length=2, num_players=3) as env:
                env.configure_match(
                    players=(PlayerConfig(1, team_id=0), PlayerConfig(1, team_id=1),
                             PlayerConfig(7, team_id=1)),
                    stage=Stage.BATTLEFIELD, is_teams=True, stocks=1)
                scenarios.configure(env, kind=scenarios.COMBO, seed=seeds, input_delay=18,
                                    attackers=CHARACTERS, defenders=CHARACTERS,
                                    balanced_combo_starts=True)
                env.reset_all()
                status = scenarios.status(env)
                np.testing.assert_array_equal(status["grabber"], 1 + (status["random_seed"] & 1))
                return env.current_frame["slots"][:, :3].copy()

        seeds = np.arange(501, 549, dtype=np.uint32)
        slots = sample(seeds)
        np.testing.assert_array_equal(sample(seeds[::-1]), slots[::-1])
        self.assertTrue((slots[:, 0]["pos_y"] > 20).any())
        self.assertTrue((slots[:, 0]["percent"] == 0).any())
        self.assertTrue((slots[:, 0]["percent"] > 100).any())

    def test_saved_and_copied_rng_reproduces_future_resets(self):
        with EnvBatch(3, num_players=3) as env, EnvBatch(1, num_players=3) as other:
            self.configure(env)
            self.configure(other)
            env.reset_all()
            saved = env.save(1)
            other.copy_matches_from(env, [0], [1])
            for _ in range(4):
                env.reset_matches([1])
                other.reset_all()
                np.testing.assert_array_equal(env.current_frame[1], other.current_frame[0])
            expected = env.current_frame[1].copy()
            env.restore(1, saved)
            for _ in range(4):
                env.reset_matches([1])
            np.testing.assert_array_equal(env.current_frame[1], expected)

    def test_allow_edgeguard_preserves_grab_starts_and_saved_resets(self):
        with EnvBatch(2, num_players=3) as normal, EnvBatch(2, num_players=3) as extended:
            for env, enabled in ((normal, False), (extended, True)):
                self.configure(env)
                scenarios.configure(env, kind=scenarios.COMBO, seed=73, input_delay=21,
                                    defenders=CHARACTERS, attackers=CHARACTERS,
                                    allow_edgeguard=enabled)
                env.reset_all()
            np.testing.assert_array_equal(normal.current_frame, extended.current_frame)
            np.testing.assert_array_equal(scenarios.status(extended)['kind'], scenarios.COMBO)
            saved = extended.save(0)
            for _ in range(3):
                extended.reset_matches([0])
            expected = extended.current_frame[0].copy()
            extended.restore(0, saved)
            for _ in range(3):
                extended.reset_matches([0])
            np.testing.assert_array_equal(extended.current_frame[0], expected)

    def test_prepare_preserves_ending_until_native_deferred_reset(self):
        with EnvBatch(3, length=512, num_players=3) as env:
            self.configure(env)
            env.reset_all()
            previous = np.zeros(3, bool)
            endings = 0
            for _ in range(400):
                scenarios.prepare(env, np.flatnonzero(previous))
                fresh, terminal = env.step_and_reset()
                np.testing.assert_array_equal(fresh, previous)
                previous = terminal['done'].astype(bool)
                endings += previous.sum()
                np.testing.assert_array_equal(terminal['truncated'], previous)
                self.assertFalse(terminal['match_ended'].any())
            self.assertGreater(endings, 3)

    def test_all_edgeguard_rosters_stages_and_cold_delay(self):
        empty = total = onstage = 0
        drift_directions = set()
        singles_stocks = set()
        percent_jump_modes = set()
        randall_x = []
        for count in (2, 3):
            stages = [stage for stage in Stage if count == 2 or stage != Stage.FOUNTAIN_OF_DREAMS]
            # Every defender/primary-attacker pair on every legal stage; helper
            # cycles through the full roster independently of the stage.
            cases = [(stage, defender, attacker, CHARACTERS[(i+j+int(stage)) % 8])
                     for stage in stages for i, defender in enumerate(CHARACTERS)
                     for j, attacker in enumerate(CHARACTERS)]
            for family in (scenarios.LAUNCH, scenarios.FALL, scenarios.THROW):
                for offset in range(0, len(cases), 64):
                    chunk = cases[offset:offset+64]
                    with self.subTest(count=count, family=family, offset=offset), EnvBatch(
                            len(chunk), length=64, num_players=count) as env:
                        env.configure_matches([MatchConfig(stage=stage, players=tuple(
                            PlayerConfig(c, team_id=int(i > 0)) for i, c in enumerate((d, a, h)[:count])),
                            is_teams=count == 3, friendly_fire=count == 3, stocks=4)
                            for stage, d, a, h in chunk])
                        scenarios.configure(env, kind=scenarios.EDGEGUARD, start=family,
                                            seed=offset+203, input_delay=21)
                        env.reset_all()
                        slots = env.current_frame['slots'][:, :count]
                        if count == 3:
                            np.testing.assert_array_equal(slots['stocks'], 1)
                        else:
                            self.assertTrue(((slots['stocks'] >= 1) & (slots['stocks'] <= 4)).all())
                            singles_stocks.update(map(tuple, slots['stocks'].tolist()))
                        self.assertTrue(np.isfinite(slots['pos_x']).all())
                        self.assertTrue(np.isfinite(slots['pos_y']).all())
                        self.assertFalse(slots['invulnerable'].any())
                        if family != scenarios.THROW:
                            percents = slots[:, 0]['percent']
                            no_jump = slots[:, 0]['jumps_left'] == 0
                            self.assertTrue(((percents >= 0) & (percents <= 100)).all())
                            percent_jump_modes.update((family, bool(empty), bool(low))
                                                      for empty, low in zip(no_jump, percents < 20))
                            protected = np.isin(slots[:, 0]['char_id'], [14, 15])
                            self.assertFalse(no_jump[protected].any())
                            empty += int(no_jump.sum())
                            total += int((~protected).sum())
                            self.assertFalse(slots[:, 0]['on_ground'].any())
                            self.assertTrue((slots[:, 0]['hitstun'] > 0).all() if family == scenarios.LAUNCH
                                            else (slots[:, 0]['hitstun'] == 0).all())
                        stage = env.current_frame['stage']['randall']
                        randall_x.extend(stage['x'][stage['exists'] != 0].tolist())
                        self.assertTrue((stage['phase_offset'] < 1200).all())
                        self.assertFalse(stage['phase_offset'][stage['exists'] == 0].any())
                        state = scenarios.status(env)
                        if family == scenarios.LAUNCH:
                            # All selected legal stages extend at least 50 units
                            # either side of center. These are certainly onstage.
                            onstage += int((np.abs(slots[:, 0]['pos_x']) < 50).sum())
                        saved = env.save(0)
                        for _ in range(21):
                            env.step()
                        self.assertFalse(scenarios.status(env)['end_reason'].any())
                        if family == scenarios.LAUNCH:
                            self.assertTrue((env.current_frame['slots'][:, 0]['hitstun'] >= 4).all())
                        if family == scenarios.FALL:
                            state = scenarios.status(env)
                            players = env.current_frame['slots']
                            primary_x = players['pos_x'][np.arange(len(chunk)), state['grabber']]
                            distance = state['side'] * (players[:, 0]['pos_x'] - primary_x)
                            self.assertTrue((distance >= 40).all())
                            drift = state['startup_stick_x']
                            drift_directions.update(np.sign(drift * state['side']).tolist())
                            velocity = players[:, 0]['speed_air_x_self']
                            self.assertTrue((velocity[drift != 0] * drift[drift != 0] > 0).all())
                            np.testing.assert_allclose(velocity[drift == 0], 0, atol=1e-6)
                        expected = env.current_frame[0].copy()
                        env.restore(0, saved)
                        mask = np.zeros(len(chunk), np.uint8)
                        mask[0] = 1
                        for _ in range(21):
                            env.step(mask)
                        np.testing.assert_array_equal(env.current_frame[0], expected)
        self.assertGreater(onstage, 0)
        self.assertEqual(len(percent_jump_modes), 8)
        self.assertLess(min(randall_x), -30)
        self.assertGreater(max(randall_x), 30)
        self.assertEqual(drift_directions, {-1, 0, 1})
        self.assertEqual(singles_stocks, {(a, b) for a in range(1, 5) for b in range(1, 5)})
        self.assertTrue(.20 < empty / total < .30, (empty, total))

    def test_edgeguard_stock_sampling_repeats_after_restore_and_reset(self):
        for count in (2, 3):
            with self.subTest(count=count), EnvBatch(8, num_players=count) as env:
                self.configure(env, kind=scenarios.EDGEGUARD)
                env.reset_all()
                saved = env.save(0)
                env.reset_matches([0])
                expected = env.current_frame[0].copy()
                env.restore(0, saved)
                env.reset_matches([0])
                np.testing.assert_array_equal(env.current_frame[0], expected)
                stocks = env.current_frame['slots'][:, :count]['stocks']
                if count == 3:
                    np.testing.assert_array_equal(stocks, 1)
                else:
                    self.assertTrue(((stocks >= 1) & (stocks <= 4)).all())


if __name__ == '__main__':
    unittest.main()
