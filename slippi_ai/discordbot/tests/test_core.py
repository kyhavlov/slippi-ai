from __future__ import annotations

from collections import deque
import threading
import unittest
from unittest import mock
from types import SimpleNamespace
from pathlib import Path

import melee
import numpy as np

from slippi_ai.discordbot.coordinator import normalize_connect_code
from slippi_ai.discordbot.domain import (
    BotSpec,
    DelayPlan,
    ModelDescriptor,
    PlaystyleIntent,
)
from slippi_ai.discordbot.model_catalog import (
    ModelCatalogError,
    _MetadataLoader,
    descriptor_from_metadata,
    normalize_playstyle_intent,
    resolve_bot_specs,
    supported_playstyles,
)
from slippi_ai.discordbot.resources import CapacityError, ResourceManager
from slippi_ai.discordbot.session.frame_pipeline import (
    FinalizedDelayBuffer,
    FrameActionCache,
)
from slippi_ai.discordbot.session.state_machine import (
    DolphinFrame,
    MatchCoordinator,
)
from slippi_ai.discordbot.inference.protocol import InferenceResult, InitialAction
from slippi_ai.discordbot.inference.shared_memory import ActionToken, SharedExchange
from slippi_ai.discordbot.session.dolphin_worker import (
    DolphinWorker,
    build_player_order,
    validate_action_identity,
)
from slippi_ai import controller_lib
from slippi_ai.discordbot.domain import MatchPhase


class FakeGameState:
    def __init__(self, frame: int, finalized_frame: int | None):
        self.frame = frame
        self.finalized_frame = finalized_frame
        self.custom = {}


class DelayPlanTest(unittest.TestCase):
    def test_delay_equation(self):
        plan = DelayPlan.build(21, 15)
        self.assertEqual(plan.observation_delay_frames, 5)
        self.assertEqual(plan.inference_pipeline_frames, 1)
        self.assertEqual(plan.runahead_target_frames, 15)
        plan.validate()

    def test_online_delay_cannot_exceed_policy_delay(self):
        with self.assertRaises(ValueError):
            DelayPlan.build(6, 15)

    def test_one_frame_pipeline_requires_delay_budget(self):
        with self.assertRaisesRegex(ValueError, 'cannot fit'):
            DelayPlan.build(15, 15)
        self.assertEqual(DelayPlan.build(16, 15).observation_delay_frames, 0)


class ConnectCodeTest(unittest.TestCase):
    def test_normalizes_whitespace_case_and_hash(self):
        self.assertEqual(normalize_connect_code('  abcd#123  '), 'ABCD123')
        self.assertEqual(normalize_connect_code('abcd123'), 'ABCD123')

    def test_rejects_disallowed_or_malformed_codes(self):
        for value in ('EC123', 'wc999', 'a b', '', 'name#abc'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_connect_code(value)


class CapacityTest(unittest.TestCase):
    def test_reservation_is_atomic_and_release_is_idempotent(self):
        resources = ResourceManager(1)
        lease = resources.reserve('one', 3)
        with self.assertRaises(CapacityError):
            resources.reserve('two', 1)
        lease.release()
        lease.release()
        resources.reserve('two', 1)

    def test_bot_accounts_and_ports_are_exclusive(self):
        next_port = iter(range(55000, 55100))
        resources = ResourceManager(
            3,
            ('bot1.json', 'bot2.json', 'bot3.json'),
            port_allocator=lambda count: [next(next_port) for _ in range(count)],
        )
        first = resources.reserve('one', 1)
        second = resources.reserve('two', 2)

        self.assertEqual(first.account_paths, ('bot3.json',))
        self.assertEqual(second.account_paths, ('bot1.json', 'bot2.json'))
        self.assertEqual(
            len(set(first.slippi_ports + second.slippi_ports)), 3)
        with self.assertRaises(CapacityError):
            resources.reserve('three', 1)
        self.assertEqual(resources.snapshot().available_bots, 0)

        first.release()
        replacement = resources.reserve('three', 1)
        self.assertEqual(replacement.account_paths, ('bot3.json',))


class FinalizedDelayBufferTest(unittest.TestCase):
    def test_initial_frame_waits_for_full_delay(self):
        buffer = FinalizedDelayBuffer(2)
        self.assertEqual(buffer.push(FakeGameState(0, 0)), [])
        self.assertEqual(buffer.push(FakeGameState(1, 1)), [])
        ready = buffer.push(FakeGameState(2, 2))
        self.assertEqual([state.frame for state in ready], [0])

    def test_corrected_duplicate_replaces_unpublished_frame(self):
        buffer = FinalizedDelayBuffer(1)
        old = FakeGameState(4, 3)
        corrected = FakeGameState(4, 4)
        corrected.marker = 'corrected'
        buffer.push(old)
        buffer.push(corrected)
        ready = buffer.push(FakeGameState(5, 5))
        self.assertIs(ready[0], corrected)

    def test_stalled_finalization_cannot_grow_history_indefinitely(self):
        buffer = FinalizedDelayBuffer(0, max_frames=3)
        for frame in range(3):
            self.assertEqual(buffer.push(FakeGameState(frame, -1)), [])
        with self.assertRaisesRegex(RuntimeError, 'history exceeded 3 frames'):
            buffer.push(FakeGameState(3, -1))

    def test_published_duplicates_do_not_accumulate(self):
        buffer = FinalizedDelayBuffer(0, max_frames=3)
        for frame in range(10):
            self.assertEqual(
                [state.frame for state in buffer.push(FakeGameState(frame, frame))],
                [frame])
            self.assertEqual(buffer.push(FakeGameState(frame, frame)), [])
        self.assertFalse(buffer._frames)

    def test_missing_finalized_frame_is_never_skipped(self):
        buffer = FinalizedDelayBuffer(1)
        buffer.push(FakeGameState(0, 0))
        with self.assertRaisesRegex(RuntimeError, 'frame 1 is missing'):
            buffer.push(FakeGameState(2, 2))


class MatchCoordinatorTest(unittest.TestCase):
    @staticmethod
    def frame(slot, *, menu=False, reset=False, frame=0):
        return DolphinFrame(slot, menu, frame, reset)

    def test_menu_workers_advance_independently_and_reset_together(self):
        coordinator = MatchCoordinator((1, 2, 3))
        transition = coordinator.accept({
            1: self.frame(1, reset=True, frame=-123),
            2: self.frame(2, menu=True, frame=0),
        })
        self.assertEqual(coordinator.phase, MatchPhase.RESET_BARRIER)
        self.assertEqual(transition.advance_slots, (2,))
        self.assertEqual(coordinator.reset_waiting_slots, (1,))

        transition = coordinator.accept({
            2: self.frame(2, reset=True, frame=-123),
            3: self.frame(3, reset=True, frame=-123),
        })
        self.assertEqual(coordinator.phase, MatchPhase.GAMEPLAY)
        self.assertEqual(coordinator.game_epoch, 1)
        self.assertEqual(set(transition.gameplay_frames), {1, 2, 3})

    def test_postgame_keeps_menu_workers_advancing(self):
        coordinator = MatchCoordinator((1, 2))
        coordinator.accept({
            1: self.frame(1, reset=True, frame=-123),
            2: self.frame(2, reset=True, frame=-123),
        })
        transition = coordinator.accept({
            1: self.frame(1, menu=True),
            2: self.frame(2, frame=100),
        })
        self.assertEqual(coordinator.phase, MatchPhase.POSTGAME_DRAIN)
        self.assertEqual(transition.advance_slots, (1, 2))

    def test_partial_gameplay_is_held_until_the_batch_is_complete(self):
        coordinator = MatchCoordinator((1, 2))
        coordinator.accept({slot: self.frame(slot, reset=True, frame=-123)
                            for slot in (1, 2)})
        first = self.frame(1, frame=100)
        transition = coordinator.accept({1: first})
        self.assertIsNone(transition.gameplay_frames)
        self.assertEqual(transition.advance_slots, ())
        second = self.frame(2, frame=100)
        transition = coordinator.accept({2: second})
        self.assertEqual(transition.gameplay_frames, {1: first, 2: second})

    def test_early_menu_drains_old_frames_and_holds_the_next_reset(self):
        coordinator = MatchCoordinator((1, 2, 3))
        coordinator.accept({slot: self.frame(slot, reset=True, frame=-123)
                            for slot in (1, 2, 3)})
        coordinator.accept({2: self.frame(2, frame=100)})
        transition = coordinator.accept({1: self.frame(1, menu=True)})
        self.assertEqual(set(transition.advance_slots), {1, 2})
        self.assertEqual(coordinator.phase, MatchPhase.POSTGAME_DRAIN)
        self.assertIsNone(transition.gameplay_frames)
        reset = self.frame(1, reset=True, frame=-123)
        transition = coordinator.accept({1: reset})
        self.assertEqual(transition.advance_slots, ())
        self.assertEqual(coordinator.phase, MatchPhase.RESET_BARRIER)
        transition = coordinator.accept({2: self.frame(2, menu=True),
                                         3: self.frame(3, frame=100)})
        self.assertEqual(transition.advance_slots, (2, 3))
        transition = coordinator.accept({2: self.frame(2, reset=True, frame=-123),
                                         3: self.frame(3, menu=True)})
        self.assertEqual(transition.advance_slots, (3,))
        transition = coordinator.accept({3: self.frame(3, reset=True, frame=-123)})
        self.assertEqual(coordinator.game_epoch, 2)
        self.assertEqual(set(transition.gameplay_frames), {1, 2, 3})
        self.assertIs(transition.gameplay_frames[1], reset)


class PlaystyleResolutionTest(unittest.TestCase):
    def setUp(self):
        self.model = ModelDescriptor(
            model_id='model',
            display_name='model',
            path='/tmp/model',
            checkpoint_step=1,
            policy_delay_frames=21,
            supported_characters=('FOX', 'SHEIK'),
            playstyles=('Cody', 'Darkatma'),
            default_playstyle='Cody',
        )

    def test_stale_default_resolves_without_preserving_ugly_request(self):
        intent = normalize_playstyle_intent('Default (Darkatma)')
        specs = resolve_bot_specs(
            self.model,
            (BotSpec(1, 'FOX', 0, intent, ''),),
            {'model': {'FOX': ('Cody',)}},
        )
        self.assertEqual(specs[0].resolved_playstyle, 'Cody')

    def test_explicit_unsupported_playstyle_is_rejected(self):
        spec = BotSpec(
            1, 'FOX', 0, PlaystyleIntent.explicit('Unsupported'), '')
        with self.assertRaises(ModelCatalogError):
            resolve_bot_specs(self.model, (spec,), {})

    def test_invalid_team_or_bot_slot_is_rejected(self):
        invalid_team = BotSpec(
            1, 'FOX', 9, PlaystyleIntent.default(), '')
        invalid_slot = BotSpec(
            2, 'FOX', 0, PlaystyleIntent.default(), '')
        for spec in (invalid_team, invalid_slot):
            with self.subTest(spec=spec), self.assertRaises(ModelCatalogError):
                resolve_bot_specs(self.model, (spec,), {})

    def test_rl_names_take_precedence_and_are_deduplicated(self):
        metadata = {
            'rl_config': {'agent': {'name': ['Cody', 'cody', 'Darkatma']}},
            'name_map': {'Legacy': 0},
        }
        self.assertEqual(
            supported_playstyles(_MetadataLoader._extract_metadata(metadata)),
            ('Cody', 'Darkatma'))

    def test_metadata_detects_backend_from_parameters(self):
        for parameters, expected in (((), 'tf'), ({'network': {}}, 'jax')):
            metadata = _MetadataLoader._extract_metadata(
                {'state': {'policy': parameters}})
            self.assertEqual(metadata['backend'], expected)

    def test_normalized_metadata_preserves_checkpoint_formats(self):
        for extra, names in (
            ({'name_map': {'Alias': 1, 'Legacy': 0, 'SameCode': 1}},
             ('Legacy', 'Alias')),
            ({'agent_config': {'name': 'Cody'}}, ('Cody',)),
            ({'rl_config': {'agent': {'name': ['Cody', 'Darkatma']}},
              'agent_config': {'name': 'Ignored'}}, ('Cody', 'Darkatma')),
        ):
            with self.subTest(extra=extra):
                raw = {'config': {'policy': {'delay': 21},
                                  'dataset': {'allowed_characters': 'fox'}}, **extra}
                descriptor = descriptor_from_metadata(
                    'model', Path('/tmp/model'),
                    _MetadataLoader._extract_metadata(raw), 1, 2, 3)
                self.assertEqual(descriptor.playstyles, names)
                self.assertEqual(descriptor.supported_characters, ('FOX',))
                self.assertEqual(descriptor.policy_delay_frames, 21)


class PlayerOrderTest(unittest.TestCase):
    def test_missing_teammate_slot_is_preserved_for_three_players(self):
        self.assertEqual(
            build_player_order(2, [1, 2, 4], None),
            (2, 3, 1, 4),
        )


class RollbackActionTest(unittest.TestCase):
    def test_first_action_is_reused_for_same_frame(self):
        cache = FrameActionCache()
        first = controller_lib.neutral_controller([])
        second = first._replace(
            main_stick=first.main_stick._replace(x=1.0))

        self.assertIs(cache.action_for_frame(1, 2, 100, first), first)
        repeated = cache.action_for_frame(1, 2, 100, second)
        self.assertEqual(repeated.main_stick.x, first.main_stick.x)


class LiveObservationTest(unittest.TestCase):
    def test_projectiles_and_randall_reach_shared_observations(self):
        game = melee.GameState()
        game.frame = 100
        game.stage = melee.Stage.YOSHIS_STORY
        game.players = {port: melee.PlayerState() for port in (1, 2, 3, 4)}
        for player in game.players.values():
            player.controller_state.l_shoulder = np.float32(0)
        projectile = melee.Projectile()
        projectile.type = melee.ProjectileType.FOX_LASER
        projectile.position.x, projectile.position.y = 12.5, 8.0
        game.projectiles = [projectile]
        exchange = SharedExchange.create(1)
        try:
            worker = DolphinWorker.__new__(DolphinWorker)
            worker.bot_slot, worker.batch_row = 0, 0
            worker._stop_requested = threading.Event()
            worker._processor = mock.Mock()
            worker._pending_states = deque([game])
            worker._refresh_player_order = mock.Mock()
            worker._player_order = (1, 2, 3, 4)
            worker._exchange = exchange
            frame = worker.next_frame(None, None, None, 0, 1, 1, 5)
            self.assertEqual(frame.frame, game.frame)
            observed = exchange.observation_slots[0].value
            self.assertTrue(observed.items.item_0.exists[0])
            self.assertEqual(observed.items.item_0.type[0], projectile.type.value)
            self.assertEqual(observed.items.item_0.x[0], 12.5)
            self.assertEqual(observed.items.item_0.y[0], 8.0)
            y, left, right = melee.randall_position(game.frame)
            self.assertAlmostEqual(observed.randall.x[0], (left + right) / 2, places=5)
            self.assertAlmostEqual(observed.randall.y[0], y, places=5)
        finally:
            exchange.close(unlink=True)


class _Controller:
    def __init__(self):
        self.calls = []

    def release_all(self):
        self.calls.append(('release_all', None))

    def press_button(self, button):
        self.calls.append(('press_button', button))


class _Player:
    def __init__(self, stock):
        self.stock = stock


class _GameState:
    def __init__(self, teammate_stock):
        self.players = {2: _Player(teammate_stock)}


class StockStealTest(unittest.TestCase):
    def test_game_over_uses_physical_teams_instead_of_observation_pairs(self):
        worker = DolphinWorker.__new__(DolphinWorker)
        # The only surviving opponent may occupy the second observation slot
        # in a 1v3 lobby. That does not make them a teammate.
        game = SimpleNamespace(frame=100, players={
            1: SimpleNamespace(team_id=0, stock=1),
            2: SimpleNamespace(team_id=1, stock=1),
            3: SimpleNamespace(team_id=1, stock=0),
            4: SimpleNamespace(team_id=1, stock=0),
        })
        self.assertFalse(worker._is_game_over(game))
        game.players[2].stock = 0
        self.assertTrue(worker._is_game_over(game))

    def test_start_is_pressed_for_one_frame_then_neutralized(self):
        worker = DolphinWorker.__new__(DolphinWorker)
        worker.bot_slot = 1
        worker._controller = _Controller()
        worker._teammate_port = 2
        worker._dead_frames = 119
        worker._pressed_start = False
        gamestate = _GameState(teammate_stock=2)

        worker._maybe_stock_steal(True, gamestate)
        self.assertEqual(worker._dead_frames, 120)
        self.assertTrue(worker._pressed_start)
        self.assertEqual(worker._controller.calls, [
            ('release_all', None),
            ('press_button', melee.Button.BUTTON_START),
        ])

        worker._maybe_stock_steal(False, gamestate)
        self.assertFalse(worker._pressed_start)
        self.assertEqual(worker._dead_frames, 0)
        self.assertEqual(worker._controller.calls[-1], ('release_all', None))


class ActionIdentityTest(unittest.TestCase):
    def test_one_frame_pipeline_maps_every_frame_to_its_successor(self):
        validate_action_identity(
            InferenceResult(ActionToken(0, 1, 4, -123), 1.0), 4, -122)
        validate_action_identity(
            InferenceResult(ActionToken(0, 2, 4, -1), 1.0), 4, 0)
        validate_action_identity(
            InferenceResult(ActionToken(0, 3, 4, 100), 1.0), 4, 101)

        with self.assertRaises(RuntimeError):
            validate_action_identity(
                InferenceResult(ActionToken(0, 4, 4, -123), 1.0), 4, 0)

    def test_cross_epoch_or_wrong_target_is_rejected(self):
        result = InferenceResult(ActionToken(0, 1, 4, 100), 1.0)
        with self.assertRaises(RuntimeError):
            validate_action_identity(result, 5, 101)
        with self.assertRaises(RuntimeError):
            validate_action_identity(result, 4, 100)

    def test_initial_action_targets_exact_held_frame(self):
        initial = InitialAction(controller_lib.neutral_controller([1]), 2, -123)
        validate_action_identity(initial, 2, -123)
        with self.assertRaises(RuntimeError):
            validate_action_identity(initial, 2, 0)


if __name__ == '__main__':
    unittest.main()
