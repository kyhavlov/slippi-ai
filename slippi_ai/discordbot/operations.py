"""Local operations socket and read-only HTTP activity endpoint."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Optional

from aiohttp import web

from slippi_ai.discordbot.domain import DelayPlan, ErrorCode, to_jsonable


def _model_summary(descriptor) -> dict[str, Any]:
    return {
        'model_id': descriptor.model_id,
        'display_name': descriptor.display_name,
        'path': descriptor.path,
        'checkpoint_step': descriptor.checkpoint_step,
        'backend': descriptor.metadata.get('backend'),
        'policy_delay_frames': descriptor.policy_delay_frames,
        'supported_characters': descriptor.supported_characters,
        'playstyles': descriptor.playstyles,
        'default_playstyle': descriptor.default_playstyle,
    }


class OperationsServer:
    def __init__(
        self, coordinator, socket_path: Path, preflight_report: dict,
        *, activity_host: str = '127.0.0.1', activity_port: int = 8765,
    ):
        self.coordinator = coordinator
        self.socket_path = socket_path
        self.preflight_report = preflight_report
        self._server: Optional[asyncio.AbstractServer] = None
        self._activity_host = activity_host
        self._activity_port = activity_port
        app = web.Application()
        app.router.add_get('/activity', self._activity)
        self._http_runner = web.AppRunner(app, access_log=None)

    async def start(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        self.socket_path.unlink(missing_ok=True)
        self._server = await asyncio.start_unix_server(
            self._handle_client, path=str(self.socket_path))
        self.socket_path.chmod(0o600)
        try:
            await self._http_runner.setup()
            await web.TCPSite(
                self._http_runner, self._activity_host, self._activity_port).start()
        except BaseException:
            await self.close()
            raise
        logging.info('Discordbot operations socket: %s', self.socket_path)
        logging.info('Discordbot activity HTTP: %s', self._http_runner.addresses)

    async def close(self) -> None:
        await self._http_runner.cleanup()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self.socket_path.unlink(missing_ok=True)

    async def _activity(self, request: web.Request) -> web.Response:
        return web.json_response(
            {'active_sessions': self.coordinator.active_session_count},
            headers={'Cache-Control': 'no-store'},
        )

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw = await asyncio.wait_for(reader.readline(), timeout=5)
            if len(raw) > 64 * 1024:
                raise ValueError('Operations request is too large.')
            request = json.loads(raw)
            response = await self._dispatch(request)
            payload = {'ok': True, 'result': to_jsonable(response)}
        except Exception as exc:
            logging.exception('Discordbot operations request failed')
            payload = {
                'ok': False,
                'error': {'type': type(exc).__name__, 'message': str(exc)},
            }
        writer.write((json.dumps(payload, sort_keys=True) + '\n').encode())
        try:
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def _dispatch(self, request: dict[str, Any]) -> Any:
        if request.get('version', 1) != 1:
            raise ValueError('Unsupported operations protocol version.')
        command = request.get('command')
        arguments = request.get('arguments', {})
        if command in ('health', 'status'):
            return self.coordinator.snapshot()
        if command == 'models':
            return {
                'catalog_version': self.coordinator.catalog.version,
                'default_model_id': self.coordinator.snapshot().default_model_id,
                'models': {
                    model_id: _model_summary(descriptor)
                    for model_id, descriptor in self.coordinator.models.items()
                },
                'errors': self.coordinator.catalog.errors,
            }
        if command == 'session':
            return self.coordinator.session(str(arguments['session_id']))
        if command == 'explain':
            return {
                'explanation': self.coordinator.explain(
                    str(arguments['session_id']))
            }
        if command == 'events':
            return self.coordinator.telemetry.events(
                str(arguments['session_id']),
                int(arguments.get('limit', 200)),
            )
        if command == 'capture':
            snapshot = self.coordinator.session(str(arguments['session_id']))
            if snapshot is None:
                raise ValueError('Unknown session ID.')
            return {
                'path': str(await asyncio.to_thread(
                    self.coordinator.telemetry.capture,
                    snapshot,
                    self.coordinator.snapshot(),
                ))
            }
        if command == 'stop':
            return await self.coordinator.stop_session_id(
                str(arguments['session_id']), ErrorCode.STOPPED_BY_ADMIN)
        if command == 'reload-models':
            return await self.coordinator.reload_models(
                arguments.get('default_model_id'))
        if command == 'preflight':
            return self.preflight_report
        if command == 'plan':
            descriptor = self.coordinator.catalog.get(str(arguments['model_id']))
            bot_count = int(arguments['bot_count'])
            if not 1 <= bot_count <= 3:
                raise ValueError('bot_count must be between 1 and 3.')
            return {
                'model': _model_summary(descriptor),
                'bot_count': bot_count,
                'delay_plan': DelayPlan.build(
                    descriptor.policy_delay_frames,
                    self.coordinator.config.dolphin.online_delay_frames,
                ),
                'capacity': self.coordinator.resources.snapshot(),
            }
        raise ValueError(f'Unknown operations command: {command!r}.')
