from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest import mock

from aiohttp import ClientSession, ClientTimeout

from slippi_ai.discordbot.config import (
    DiscordConfig,
    DolphinSettings,
    ModelSettings,
    RuntimeConfig,
    ServiceConfig,
)
from slippi_ai.discordbot.coordinator import CommandError, ServiceCoordinator
from slippi_ai.discordbot.domain import (
    BotSpec,
    ErrorCode,
    ModelDescriptor,
    PlaystyleIntent,
    SessionError,
    SessionPhase,
    UserRef,
)
from slippi_ai.discordbot.telemetry import Telemetry
from slippi_ai.discordbot.operations import OperationsServer


class _Catalog:
    def __init__(self, model):
        self.models = {model.model_id: model}
        self.version = 1
        self.errors = {}

    def get(self, model_id):
        return self.models[model_id]


class _Inference:
    @staticmethod
    def is_model_loaded(descriptor):
        del descriptor
        return True


class _Coordinator(ServiceCoordinator):
    async def _launch_record(self, record, descriptor):
        del descriptor
        while not record.stopping:
            await asyncio.sleep(0)


class CoordinatorLaunchTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        model = ModelDescriptor(
            model_id='model',
            display_name='model',
            path=str(root / 'model'),
            checkpoint_step=1,
            policy_delay_frames=21,
            supported_characters=('FOX',),
            playstyles=('Cody',),
            default_playstyle='Cody',
        )
        config = ServiceConfig(
            source_path=root / 'config.toml',
            root_dir=root,
            discord=DiscordConfig(),
            dolphin=DolphinSettings(
                path=root / 'dolphin',
                iso=root / 'melee.iso',
                account_paths=(root / 'bot.json',),
                replay_dir=root / 'replays',
            ),
            models=ModelSettings(
                directory=root,
                default_model_id='model',
            ),
            runtime=RuntimeConfig(
                max_sessions=1,
                runtime_dir=root / 'runtime',
                log_dir=root / 'logs',
                incident_dir=root / 'incidents',
            ),
        )
        self.telemetry = Telemetry(
            config.runtime.runtime_dir,
            config.runtime.log_dir,
            config.runtime.incident_dir,
            'test',
        )
        self.coordinator = _Coordinator(
            config, _Catalog(model), _Inference(), self.telemetry)

    async def asyncTearDown(self):
        for record in list(self.coordinator._sessions_by_id.values()):
            await self.coordinator.stop_session_id(record.snapshot.session_id)
        tasks = [
            record.launch_task
            for record in self.coordinator._sessions_by_id.values()
            if record.launch_task is not None
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.coordinator.close()
        self.temporary.cleanup()

    @staticmethod
    def spec():
        return BotSpec(1, 'FOX', 0, PlaystyleIntent.default(), '')

    async def test_http_bind_failure_cleans_up_operations_socket(self):
        with socket.socket() as occupied:
            occupied.bind(('127.0.0.1', 0))
            occupied.listen()
            server = OperationsServer(
                self.coordinator, Path(self.temporary.name) / 'ops.sock', {},
                activity_port=occupied.getsockname()[1])
            with self.assertRaises(OSError):
                await server.start()
            self.assertIsNone(server._server)
            self.assertFalse(server.socket_path.exists())
            self.assertFalse(server._http_runner.addresses)

    async def test_http_activity_covers_reservation_through_cleanup(self):
        server = OperationsServer(
            self.coordinator, Path(self.temporary.name) / 'ops.sock', {},
            activity_port=0)
        await server.start()
        port = server._http_runner.addresses[0][1]
        url = f'http://127.0.0.1:{port}/activity'
        try:
            async with ClientSession(timeout=ClientTimeout(total=2)) as client:
                async def count():
                    async with client.get(url) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.headers['Cache-Control'], 'no-store')
                        return (await response.json())['active_sessions']

                self.assertEqual(await count(), 0)
                for fail in (False, True):
                    launched = await self.coordinator.launch(
                        300 + int(fail), UserRef(30, 'Player'), 'test#123', (self.spec(),))
                    self.assertEqual(launched.phase, SessionPhase.LAUNCHING)
                    self.assertEqual(await count(), 1)
                    started = asyncio.Event()
                    release = asyncio.Event()

                    async def stop_runtime(record, reason):
                        started.set()
                        await release.wait()

                    record = self.coordinator._sessions_by_id[launched.session_id]
                    with mock.patch.object(self.coordinator, '_stop_runtime', stop_runtime):
                        if fail:
                            error = SessionError(ErrorCode.LAUNCH_FAILED, 'Failed', 'test')
                            stop = asyncio.create_task(
                                self.coordinator._fail_record(record, error, 'test'))
                        else:
                            stop = asyncio.create_task(self.coordinator.stop_user(30))
                        try:
                            await asyncio.wait_for(started.wait(), 2)
                            self.assertEqual(await count(), 1)
                        finally:
                            release.set()
                            await stop
                    self.assertEqual(await count(), 0)
                async with client.post(url) as response:
                    self.assertEqual(response.status, 405)
                async with client.get(f'http://127.0.0.1:{port}/stop') as response:
                    self.assertEqual(response.status, 404)
        finally:
            await server.close()
        self.assertFalse(server.socket_path.exists())
        self.assertFalse(server._http_runner.addresses)

    async def test_launch_is_visible_idempotent_and_cancellable_before_start(self):
        user = UserRef(10, 'Readable Name')
        first = await self.coordinator.launch(
            100, user, 'name#123', (self.spec(),))
        self.assertEqual(first.phase, SessionPhase.LAUNCHING)
        self.assertEqual(self.coordinator.user_session(10).session_id, first.session_id)
        self.assertEqual(
            self.coordinator.snapshot().capacity.reserved_sessions, 1)

        duplicate = await self.coordinator.launch(
            100, user, 'different999', (self.spec(),))
        self.assertEqual(duplicate.session_id, first.session_id)

        with self.assertRaises(CommandError):
            await self.coordinator.launch(
                101, user, 'different999', (self.spec(),))

        stopped = await self.coordinator.stop_user(10)
        self.assertEqual(stopped.phase, SessionPhase.STOPPED)
        self.assertIsNone(self.coordinator.user_session(10))
        self.assertEqual(
            self.coordinator.snapshot().capacity.reserved_sessions, 0)

        retried = await self.coordinator.launch(
            100, user, 'name#123', (self.spec(),))
        self.assertEqual(retried.session_id, first.session_id)

    async def test_automatic_failure_stays_failed_and_releases_capacity(self):
        user = UserRef(11, 'Readable Name')
        launched = await self.coordinator.launch(
            101, user, 'name#124', (self.spec(),))
        record = self.coordinator._sessions_by_id[launched.session_id]
        error = SessionError(
            ErrorCode.STALL_TIMEOUT,
            'Gameplay stopped advancing.',
            'test timeout',
            retryable=True,
        )

        failed = await self.coordinator._fail_record(
            record, error, 'test_timeout')

        self.assertEqual(failed.phase, SessionPhase.FAILED)
        self.assertEqual(failed.terminal_error, error)
        self.assertIsNone(self.coordinator.user_session(user.discord_id))
        self.assertEqual(
            self.coordinator.snapshot().capacity.reserved_sessions, 0)

    async def test_launch_waits_for_cancelled_commands_gpu_warmup(self):
        resident = self.coordinator.catalog.get('model')
        cold = dataclasses.replace(resident, model_id='cold')
        self.coordinator.catalog.models['cold'] = cold
        started = threading.Event()
        release = threading.Event()
        loaded = {'model'}
        host = object()

        def warm(descriptor, timeout_s):
            started.set()
            if not release.wait(timeout_s):
                raise TimeoutError('test warmup was not released')
            loaded.add(descriptor.model_id)
            return host

        self.coordinator.inference = mock.Mock(
            is_model_loaded=lambda model: model.model_id in loaded,
            loaded_host=lambda model: host,
            ensure_model=mock.Mock(side_effect=warm),
        )
        selection = asyncio.create_task(
            self.coordinator.select_model(UserRef(20, 'First'), 'cold'))
        launch_host = None
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            launch = await self.coordinator.launch(
                202, UserRef(21, 'Second'), 'test#123', (self.spec(),))
            record = self.coordinator._sessions_by_id[launch.session_id]
            launch_host = asyncio.create_task(
                self.coordinator._model_host(resident, record))
            await asyncio.sleep(0)
            self.assertFalse(launch_host.done())
            selection.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await selection
            self.assertFalse(launch_host.done())
            release.set()
            self.assertIs(await asyncio.wait_for(launch_host, 2), host)
            self.coordinator.inference.ensure_model.assert_called_once()
        finally:
            release.set()
            await asyncio.gather(selection, *([launch_host] if launch_host else []),
                                 return_exceptions=True)


if __name__ == '__main__':
    unittest.main()
