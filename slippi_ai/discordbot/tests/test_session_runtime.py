from __future__ import annotations

from pathlib import Path
import logging
import subprocess
import threading
import time
import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np
import psutil
import ray

from slippi_ai import controller_lib, utils
from slippi_ai.discordbot.config import DolphinSettings
from slippi_ai.discordbot.domain import (
    BotSpec,
    DelayPlan,
    ErrorCode,
    ModelDescriptor,
    PlaystyleIntent,
)
from slippi_ai.discordbot.inference.protocol import (
    InferenceRequest,
    InferenceResult,
    PolicyRegistration,
    RegisterPolicySession,
)
from slippi_ai.discordbot.inference.shared_memory import (
    ActionToken,
    SharedExchange,
)
from slippi_ai.discordbot.session.dolphin_worker import (
    WorkerReady,
    validate_action_identity,
)
from slippi_ai.discordbot.session.runtime import SessionRuntime
from slippi_ai.discordbot.session.state_machine import DolphinFrame


@ray.remote(num_cpus=0)
class _FakeModelHost:
    def __init__(self, fail_infer=False):
        self.sessions = {}
        self.fail_infer = fail_infer

    def register(self, request: RegisterPolicySession):
        exchange = SharedExchange.attach(request.exchange)
        self.sessions[request.policy_session_id] = exchange
        return PolicyRegistration(
            request.policy_session_id,
            DelayPlan.build(21, 15),
            controller_lib.neutral_controller([request.exchange.batch_size]),
        )

    def infer(self, request: InferenceRequest):
        if self.fail_infer:
            raise RuntimeError('intentional inference failure')
        exchange = self.sessions[request.policy_session_id]
        observation = exchange.observation_slots[request.observation.slot]
        observation.validate(
            request.observation.generation,
            request.observation.game_epoch,
            request.observation.frame,
        )
        action = exchange.action_slots[request.action_slot]
        action.write(controller_lib.neutral_controller(
            [exchange.spec.batch_size]))
        action.mark(
            request.action_generation,
            request.observation.game_epoch,
            request.observation.frame,
        )
        return InferenceResult(
            ActionToken(
                request.action_slot,
                request.action_generation,
                request.observation.game_epoch,
                request.observation.frame,
            ),
            0.1,
        )

    def unregister(self, policy_session_id):
        exchange = self.sessions.pop(policy_session_id, None)
        if exchange is not None:
            exchange.close()

    def stats(self):
        return {'registered_sessions': len(self.sessions)}


@ray.remote(num_cpus=0, max_concurrency=2)
class _FakeDolphinWorker:
    def __init__(
        self,
        settings,
        bot_spec,
        connect_code,
        session_id,
        exchange_spec,
        batch_row,
        save_replays,
        observation_delay_frames,
    ):
        del settings, connect_code, session_id, save_replays
        del observation_delay_frames
        self.bot_slot = bot_spec.bot_slot
        self.batch_row = batch_row
        self.exchange = SharedExchange.attach(exchange_spec)
        self.index = 0
        self.stopped = False
        self.disconnected = False
        self.menu_only = False
        self._postgame_peer = None
        self.rematch = threading.Event()
        countdown = tuple(
            DolphinFrame(
                self.bot_slot,
                False,
                frame,
                frame == -123,
                (1, 2, 3, 4),
            )
            for frame in range(-123, 0)
        )
        self.first_game = (
            DolphinFrame(self.bot_slot, True, 0, False),
            *countdown,
            DolphinFrame(
                self.bot_slot, False, 0, False, (1, 2, 3, 4)),
            DolphinFrame(
                self.bot_slot, False, 1, False, (1, 2, 3, 4)),
            DolphinFrame(
                self.bot_slot, False, 2, False, (1, 2, 3, 4)),
        )
        self.second_game = (
            DolphinFrame(self.bot_slot, True, 3, False),
            *countdown,
            DolphinFrame(
                self.bot_slot, False, 0, False, (1, 2, 3, 4)),
            DolphinFrame(
                self.bot_slot, False, 1, False, (1, 2, 3, 4)),
        )

    def ready(self):
        return WorkerReady(
            self.bot_slot, '/tmp/fake', '/tmp/fake.log',
            55000 + self.bot_slot, '/tmp/fake.json', f'BOT{self.bot_slot}')

    def next_frame(
        self,
        action,
        action_game_epoch,
        action_frame,
        observation_slot,
        observation_generation,
        game_epoch,
        observation_delay_frames,
    ):
        del observation_generation, game_epoch, observation_delay_frames
        if action is not None:
            validate_action_identity(
                action,
                int(action_game_epoch),
                int(action_frame),
            )
        if self.stopped:
            return DolphinFrame(
                self.bot_slot, True, -10000, False, disconnected=True)
        if self._postgame_peer is not None and self.index > len(self.first_game):
            self._postgame_peer.begin_rematch.remote()
            self._postgame_peer = None
        if self.index >= len(self.first_game):
            while not self.rematch.wait(0.01):
                if self.stopped or self.disconnected:
                    return DolphinFrame(
                        self.bot_slot, True, -10000, False,
                        disconnected=True)
            if self.menu_only:
                self.index += 1
                return DolphinFrame(self.bot_slot, True, self.index, False)
        sequence = self.first_game + self.second_game
        frame = sequence[min(self.index, len(sequence) - 1)]
        self.index += 1
        if not frame.menu:
            source = utils.map_nt(
                lambda value: np.array(value[self.batch_row], copy=True),
                self.exchange.observation_slots[observation_slot].value,
            )
            self.exchange.observation_slots[observation_slot].write_row(
                self.batch_row, source)
        return frame

    def begin_rematch(self, stay_in_menu=False):
        self.menu_only = stay_in_menu
        self.rematch.set()

    def release_peer_after_menu(self, peer):
        self._postgame_peer = peer

    def disconnect(self):
        self.disconnected = True

    def stop(self):
        self.stopped = True
        self.exchange.close()


class RuntimeCleanupTest(unittest.TestCase):
    def test_failed_model_switch_keeps_current_model_and_clears_pending_state(self):
        runtime = SessionRuntime.__new__(SessionRuntime)
        runtime.session_id = 'switch-failure'
        runtime._lifecycle_lock = threading.RLock()
        runtime._state_lock = threading.RLock()
        runtime._stop_requested = threading.Event()
        runtime._logger = logging.getLogger('test.switch')
        current = runtime._current_policy = object()
        runtime._pending_policy = None
        runtime._pending_policy_request = SimpleNamespace(
            descriptor=SimpleNamespace(model_id='replacement'), host=None, bot_specs=())
        runtime._register_policy = mock.Mock(side_effect=RuntimeError('registration failed'))
        with self.assertLogs('test.switch', level='ERROR'):
            runtime._prepare_pending_policy()
        self.assertIs(runtime._current_policy, current)
        self.assertIsNone(runtime._pending_policy)
        self.assertIsNone(runtime._pending_policy_request)
        self.assertFalse(runtime._pending_model_preparing)
        self.assertEqual(runtime._last_error.code, ErrorCode.INFERENCE_FAILED)

    def test_orphan_dolphin_group_is_killed_when_worker_cannot_stop(self):
        process = subprocess.Popen(['sleep', '60'], start_new_session=True)
        runtime = SessionRuntime.__new__(SessionRuntime)
        runtime._worker_stop_lock = threading.Lock()
        runtime._stop_requested = threading.Event()
        runtime._logger = logging.getLogger('test.cleanup')
        runtime._workers = {1: mock.Mock()}
        runtime._dolphin_processes = {1: psutil.Process(process.pid)}
        try:
            with mock.patch('ray.get', side_effect=RuntimeError('worker died')), \
                    mock.patch('ray.kill'), self.assertLogs('test.cleanup', level='ERROR'):
                runtime._stop_workers()
            self.assertEqual(process.wait(timeout=2), -9)
            self.assertFalse(runtime._workers)
            self.assertFalse(runtime._dolphin_processes)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


class SessionRuntimeIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ray.init(num_cpus=2, log_to_driver=False)

    @classmethod
    def tearDownClass(cls):
        ray.shutdown()

    def test_session_reaches_gameplay_and_tears_down(self):
        host = _FakeModelHost.remote()
        specs = (
            BotSpec(
                1, 'FOX', 0, PlaystyleIntent.default(), 'Cody',
                '/tmp/a', 55001),
            BotSpec(
                2, 'SHEIK', 1, PlaystyleIntent.default(), 'Darkatma',
                '/tmp/b', 55002),
        )
        model = ModelDescriptor(
            'model', 'model', '/tmp/model', 1, 21,
            ('FOX', 'SHEIK'), ('Cody', 'Darkatma'), 'Cody')
        runtime = SessionRuntime(
            session_id='runtime-test',
            connect_code='TEST123',
            dolphin_settings=DolphinSettings(
                path=Path('/tmp/dolphin'),
                iso=Path('/tmp/iso'),
                account_paths=(Path('/tmp/a'), Path('/tmp/b')),
                replay_dir=Path('/tmp/replays'),
            ),
            bot_specs=specs,
            model=model,
            model_host=host,
            worker_actor_class=_FakeDolphinWorker,
        )
        try:
            runtime.start()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                status = runtime.status()
                if status['has_entered_game'] and status['gameplay_frame'] >= 1:
                    break
                time.sleep(0.01)
            else:
                self.fail(f'Session did not reach gameplay: {runtime.status()}')
            self.assertEqual(status['game_epoch'], 1)
            self.assertEqual(status['current_model_id'], 'model')
            self.assertEqual(status['delay_plan'], DelayPlan.build(21, 15))
        finally:
            runtime.stop('test_complete')
            ray.kill(host)
        self.assertFalse(runtime.status()['is_alive'])

    def test_model_switch_commits_at_next_game_reset(self):
        first_host = _FakeModelHost.remote()
        second_host = _FakeModelHost.remote()
        specs = (
            BotSpec(
                1, 'FOX', 0, PlaystyleIntent.default(), 'Cody',
                '/tmp/a', 55003),
            BotSpec(
                2, 'SHEIK', 1, PlaystyleIntent.default(), 'Darkatma',
                '/tmp/b', 55004),
        )
        first_model = ModelDescriptor(
            'first', 'first', '/tmp/first', 1, 21,
            ('FOX', 'SHEIK'), ('Cody', 'Darkatma'), 'Cody')
        second_model = ModelDescriptor(
            'second', 'second', '/tmp/second', 2, 21,
            ('FOX', 'SHEIK'), ('Cody', 'Darkatma'), 'Cody')
        runtime = SessionRuntime(
            session_id='switch-test',
            connect_code='TEST124',
            dolphin_settings=DolphinSettings(
                path=Path('/tmp/dolphin'),
                iso=Path('/tmp/iso'),
                account_paths=(Path('/tmp/a'), Path('/tmp/b')),
                replay_dir=Path('/tmp/replays'),
            ),
            bot_specs=specs,
            model=first_model,
            model_host=first_host,
            worker_actor_class=_FakeDolphinWorker,
        )
        try:
            runtime.start()
            self._wait_until(
                lambda: runtime.status()['gameplay_frame'] == 2,
                'first game did not reach its hold frame',
            )
            prepared = runtime.prepare_model_switch(
                second_model, second_host, specs)
            self.assertEqual(prepared['current_model_id'], 'first')
            self.assertEqual(prepared['pending_model_id'], 'second')

            ray.get([
                worker.begin_rematch.remote()
                for worker in runtime._workers.values()
            ])
            self._wait_until(
                lambda: (
                    runtime.status()['game_epoch'] == 2
                    and runtime.status()['current_model_id'] == 'second'
                ),
                'model switch did not commit at the second reset',
            )
            self._wait_until(
                lambda: ray.get(first_host.stats.remote())[
                    'registered_sessions'] == 0,
                'old policy session was not retired',
            )
            self.assertEqual(
                ray.get(second_host.stats.remote())['registered_sessions'], 1)
        finally:
            runtime.stop('test_complete')
            ray.kill(first_host)
            ray.kill(second_host)
        self.assertFalse(runtime.status()['is_alive'])

    def test_inference_failure_has_a_stable_terminal_code(self):
        host = _FakeModelHost.remote(fail_infer=True)
        specs = (BotSpec(
            1, 'FOX', 0, PlaystyleIntent.default(), 'Cody',
            '/tmp/a', 55005),)
        model = ModelDescriptor(
            'model', 'model', '/tmp/model', 1, 21,
            ('FOX',), ('Cody',), 'Cody')
        runtime = SessionRuntime(
            session_id='inference-failure-test',
            connect_code='TEST125',
            dolphin_settings=DolphinSettings(
                path=Path('/tmp/dolphin'),
                iso=Path('/tmp/iso'),
                account_paths=(Path('/tmp/a'),),
                replay_dir=Path('/tmp/replays'),
            ),
            bot_specs=specs,
            model=model,
            model_host=host,
            worker_actor_class=_FakeDolphinWorker,
        )
        try:
            runtime.start()
            self._wait_until(
                lambda: not runtime.status()['is_alive'],
                'runtime did not terminate after inference failure',
            )
            error = runtime.status()['terminal_error']
            self.assertIsNotNone(error)
            self.assertEqual(error.code, ErrorCode.INFERENCE_FAILED)
        finally:
            runtime.stop('test_complete')
            ray.kill(host)

    def test_disconnect_with_a_blocked_peer_restarts_the_lobby(self):
        self._assert_recovers('disconnect')

    def test_early_menu_worker_advances_while_peer_finishes_game(self):
        host = _FakeModelHost.remote()
        specs = tuple(
            BotSpec(slot, 'FOX', slot - 1, PlaystyleIntent.default(), 'Cody',
                    f'/tmp/bot{slot}', 55020 + slot)
            for slot in (1, 2))
        model = ModelDescriptor(
            'model', 'model', '/tmp/model', 1, 21, ('FOX',), ('Cody',), 'Cody')
        runtime = SessionRuntime(
            'early-menu-test', 'TEST127',
            DolphinSettings(Path('/tmp/dolphin'), Path('/tmp/iso'),
                            (Path('/tmp/bot1'), Path('/tmp/bot2')), Path('/tmp/replays')),
            specs, model, host, worker_actor_class=_FakeDolphinWorker)
        try:
            runtime.start()
            self._wait_until(lambda: runtime.status()['gameplay_frame'] == 2,
                             'first game did not reach hold frame')
            workers = dict(runtime._workers)
            # The peer cannot finish until the early menu bot consumes its next
            # frame, just as a short Slippstream menu event precedes input flush.
            ray.get(workers[1].release_peer_after_menu.remote(workers[2]))
            ray.get(workers[1].begin_rematch.remote())
            self._wait_until(lambda: runtime.status()['game_epoch'] == 2,
                             'early menu event blocked the next game')
            self.assertIsNone(runtime.status()['last_error'])
            self.assertEqual(runtime._workers, workers)
        finally:
            runtime.stop('test_complete')
            ray.kill(host)

    def test_abandoned_reset_barrier_restarts_even_with_live_menu_frames(self):
        self._assert_recovers('reset_barrier')

    def _assert_recovers(self, failure):
        host = _FakeModelHost.remote()
        specs = tuple(
            BotSpec(slot, 'FOX', slot - 1, PlaystyleIntent.default(), 'Cody',
                    f'/tmp/bot{slot}', 55010 + slot)
            for slot in (1, 2))
        model = ModelDescriptor(
            'model', 'model', '/tmp/model', 1, 21,
            ('FOX',), ('Cody',), 'Cody')
        runtime = SessionRuntime(
            'recovery-test', 'TEST126',
            DolphinSettings(Path('/tmp/dolphin'), Path('/tmp/iso'),
                            (Path('/tmp/bot1'), Path('/tmp/bot2')), Path('/tmp/replays')),
            specs, model, host, worker_actor_class=_FakeDolphinWorker,
            stall_timeout_s=1,
        )
        try:
            runtime.start()
            self._wait_until(lambda: runtime.status()['gameplay_frame'] == 2,
                             'first game did not reach hold frame')
            old_workers = dict(runtime._workers)
            if failure == 'disconnect':
                ray.get(old_workers[1].disconnect.remote())
            else:
                ray.get([
                    old_workers[1].begin_rematch.remote(),
                    old_workers[2].begin_rematch.remote(stay_in_menu=True),
                ])
            self._wait_until(lambda: runtime.status()['game_epoch'] == 2,
                             'session did not recover without another play command')
            status = runtime.status()
            self.assertTrue(status['is_alive'])
            self.assertIsNone(status['terminal_error'])
            self.assertEqual(status['current_model_id'], 'model')
            self.assertEqual(status['bot_specs'], specs)
            self.assertEqual(ray.get(host.stats.remote())['registered_sessions'], 1)
            for worker in old_workers.values():
                with self.assertRaises(ray.exceptions.RayActorError):
                    ray.get(worker.ready.remote(), timeout=2)
        finally:
            runtime.stop('test_complete')
            self.assertEqual(ray.get(host.stats.remote())['registered_sessions'], 0)
            ray.kill(host)

    def _wait_until(self, predicate, failure_message):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        self.fail(f'{failure_message}: {predicate()}')


if __name__ == '__main__':
    unittest.main()
