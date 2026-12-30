"""Single-writer Discordbot application coordinator."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import dataclasses
import hashlib
import logging
import os
from pathlib import Path
import re
import subprocess
import time
import uuid
from typing import Any, Optional

import ray

from slippi_ai.discordbot.config import ServiceConfig
from slippi_ai.discordbot.domain import (
    BotSpec,
    DelayPlan,
    ErrorCode,
    LaunchRequest,
    MatchPhase,
    ServiceSnapshot,
    SessionError,
    SessionPhase,
    SessionSnapshot,
    UserRef,
    WorkerSnapshot,
    utc_now_text,
)
from slippi_ai.discordbot.inference.router import InferenceRouter
from slippi_ai.discordbot.model_catalog import (
    ModelCatalog,
    ModelCatalogError,
    resolve_bot_specs,
)
from slippi_ai.discordbot.ray_runtime import maintain_ray_logs
from slippi_ai.discordbot.resources import (
    CapacityError,
    CapacityLease,
    ResourceManager,
)
from slippi_ai.discordbot.session.runtime import RemoteSessionRuntime
from slippi_ai.discordbot.telemetry import Telemetry


class CommandError(RuntimeError):
    def __init__(self, error: SessionError):
        super().__init__(error.user_message)
        self.error = error


@dataclasses.dataclass
class _SessionRecord:
    request: LaunchRequest
    snapshot: SessionSnapshot
    capacity: CapacityLease
    actor: Any = None
    launch_task: Optional[asyncio.Task] = None
    monitor_task: Optional[asyncio.Task] = None
    stopping: bool = False
    cleaned: bool = False
    created_monotonic_s: float = dataclasses.field(default_factory=time.monotonic)
    cleanup_complete: asyncio.Event = dataclasses.field(
        default_factory=asyncio.Event)


def normalize_connect_code(value: str) -> str:
    code = value.strip().upper()
    suffix = '%3' if code.endswith('%3') else ''
    if suffix:
        code = code[:-2]
    if not code:
        raise ValueError('Connect code cannot be empty.')
    if code.startswith(('EC', 'WC')):
        raise ValueError(
            'Connect codes beginning with EC or WC are not allowed.')
    if '#' in code:
        if code.count('#') != 1:
            raise ValueError('Connect code may contain at most one #.')
        name, discriminator = code.split('#')
        if not re.fullmatch(r'[A-Z0-9]{1,12}', name):
            raise ValueError('Connect-code name must contain letters and numbers.')
        if not re.fullmatch(r'[0-9]{1,6}', discriminator):
            raise ValueError('Connect-code discriminator must contain digits.')
        code = name + discriminator
    elif not re.fullmatch(r'[A-Z0-9]{2,18}', code):
        raise ValueError('Connect code must contain only letters and numbers.')
    return code + suffix


def _source_identity(root: Path) -> tuple[Optional[str], Optional[bool]]:
    revision = subprocess.run(
        ['git', 'rev-parse', 'HEAD'],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if revision.returncode != 0:
        return None, None
    status = subprocess.run(
        ['git', 'status', '--porcelain', '--untracked-files=no'],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return revision.stdout.strip(), bool(status.stdout.strip())


def _package_hash() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix not in ('.py', '.toml', '.sh', '.md'):
            continue
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


class ServiceCoordinator:
    def __init__(
        self,
        config: ServiceConfig,
        catalog: ModelCatalog,
        inference: InferenceRouter,
        telemetry: Telemetry,
    ):
        self.config = config
        self.catalog = catalog
        self.inference = inference
        self.telemetry = telemetry
        self.resources = ResourceManager(
            config.runtime.max_sessions,
            config.dolphin.account_paths,
        )
        self._sessions_by_user: dict[int, _SessionRecord] = {}
        self._sessions_by_id: dict[str, _SessionRecord] = {}
        self._recent: OrderedDict[str, SessionSnapshot] = OrderedDict()
        self._interaction_sessions: OrderedDict[int, str] = OrderedDict()
        self._preferences: dict[int, str] = {}
        self._default_model_id = config.models.default_model_id
        self._started_s = time.monotonic()
        self._started_at_utc = utc_now_text()
        self._config_hash = config.stable_hash()
        self._source_revision, self._source_dirty = _source_identity(
            config.root_dir)
        self._package_hash = _package_hash()
        self._maintenance_task: Optional[asyncio.Task] = None
        self._model_load_task: Optional[asyncio.Task] = None
        self._closed = False

    def start(self) -> None:
        if self._maintenance_task is None:
            self._maintenance_task = asyncio.create_task(
                self._maintenance_loop(), name='discordbot-maintenance')
        self._publish_snapshot()

    @property
    def models(self):
        return self.catalog.models

    @property
    def active_session_count(self) -> int:
        return len(self._sessions_by_id)

    def selected_model(self, user_id: int) -> str:
        model_id = self._preferences.get(
            int(user_id), self._default_model_id)
        if model_id not in self.catalog.models:
            model_id = self._default_model_id
        return model_id

    async def select_model(
        self,
        user: UserRef,
        model_id: str,
    ) -> dict[str, Any]:
        descriptor = self.catalog.get(model_id)
        self._preferences[user.discord_id] = descriptor.model_id
        record = self._sessions_by_user.get(user.discord_id)
        if record is None or record.snapshot.phase.terminal:
            if (
                not self.inference.is_model_loaded(descriptor)
                and not self._sessions_by_id
            ):
                try:
                    await self._model_host(descriptor)
                except Exception as exc:
                    error = SessionError(
                        ErrorCode.INFERENCE_FAILED,
                        f'Selected {model_id}, but the model failed to load on '
                        'the GPU.',
                        str(exc),
                        retryable=True,
                    )
                    self.telemetry.emit(
                        'model_load_failed', user_id=user.discord_id,
                        model_id=model_id, detail=str(exc))
                    self._publish_snapshot()
                    raise CommandError(error) from exc
            self.telemetry.emit(
                'model_selected', user_id=user.discord_id,
                model_id=descriptor.model_id, active_session=False)
            self._publish_snapshot()
            return {'selected_model_id': descriptor.model_id, 'pending': False}

        if not self.inference.is_model_loaded(descriptor):
            error = SessionError(
                ErrorCode.INFERENCE_FAILED,
                f'Selected {model_id} for future sessions, but that model has '
                'not been loaded yet. Stop the active session and launch it once '
                'before switching to it during a session.',
                f'Cold model switch rejected for active session: {model_id}.',
                retryable=True,
            )
            record.snapshot = dataclasses.replace(record.snapshot, last_error=error)
            self.telemetry.emit(
                'model_switch_failed', record.snapshot.session_id,
                model_id=model_id, detail=error.detail)
            self._publish_snapshot()
            raise CommandError(error)

        try:
            specs = resolve_bot_specs(
                descriptor,
                record.snapshot.bot_specs,
                self.config.models.character_defaults,
            )
            host = self.inference.loaded_host(descriptor)
            status = await asyncio.wait_for(
                asyncio.to_thread(
                    ray.get,
                    record.actor.prepare_model_switch.remote(
                        descriptor, host, specs),
                ),
                timeout=self.config.runtime.launch_timeout_s,
            )
        except Exception as exc:
            error = SessionError(
                ErrorCode.INFERENCE_FAILED,
                f'Selected {model_id} for future sessions, but could not prepare '
                f'the active-session switch.',
                str(exc),
                retryable=True,
            )
            record.snapshot = dataclasses.replace(record.snapshot, last_error=error)
            self.telemetry.emit(
                'model_switch_failed', record.snapshot.session_id,
                model_id=model_id, detail=str(exc))
            self._publish_snapshot()
            raise CommandError(error) from exc

        previous = record.snapshot
        record.snapshot = self._snapshot_from_runtime(record, status)
        self._emit_runtime_changes(previous, record.snapshot)
        self.telemetry.emit(
            'model_switch_queued', record.snapshot.session_id,
            current_model_id=record.snapshot.model_id,
            pending_model_id=model_id)
        self._publish_snapshot()
        return {
            'selected_model_id': descriptor.model_id,
            'pending': bool(record.snapshot.pending_model_id),
            'current_model_id': record.snapshot.model_id,
        }

    async def launch(
        self,
        interaction_id: int,
        user: UserRef,
        connect_code: str,
        bot_specs: tuple[BotSpec, ...],
    ) -> SessionSnapshot:
        existing_id = self._interaction_sessions.get(int(interaction_id))
        if existing_id is not None:
            existing = self.session(existing_id)
            if existing is not None:
                return existing
        if user.discord_id in self._sessions_by_user:
            raise CommandError(SessionError(
                ErrorCode.DUPLICATE_SESSION,
                f'{user.username}, you already have an active session.',
                f'User {user.discord_id} already owns a session.',
            ))

        try:
            normalized_code = normalize_connect_code(connect_code)
            descriptor = self.catalog.get(self.selected_model(user.discord_id))
            if (
                not self.inference.is_model_loaded(descriptor)
                and self._sessions_by_id
            ):
                raise ValueError(
                    f'Model {descriptor.model_id} has not been loaded yet. Its '
                    'first launch must wait until the current sessions end so '
                    'GPU compilation cannot interrupt gameplay.')
            resolved_specs = resolve_bot_specs(
                descriptor, bot_specs, self.config.models.character_defaults)
            delay_plan = DelayPlan.build(
                descriptor.policy_delay_frames,
                self.config.dolphin.online_delay_frames,
                pipeline_frames=1,
            )
        except (ValueError, ModelCatalogError) as exc:
            raise CommandError(SessionError(
                ErrorCode.VALIDATION, str(exc), str(exc))) from exc

        session_id = uuid.uuid4().hex
        try:
            capacity = self.resources.reserve(session_id, len(resolved_specs))
        except CapacityError:
            await self.gc()
            existing_id = self._interaction_sessions.get(int(interaction_id))
            if existing_id is not None:
                existing = self.session(existing_id)
                if existing is not None:
                    return existing
            if user.discord_id in self._sessions_by_user:
                raise CommandError(SessionError(
                    ErrorCode.DUPLICATE_SESSION,
                    f'{user.username}, you already have an active session.',
                    f'User {user.discord_id} already owns a session.',
                ))
            try:
                capacity = self.resources.reserve(
                    session_id, len(resolved_specs))
            except CapacityError as exc:
                raise CommandError(SessionError(
                    ErrorCode.CAPACITY,
                    'Sorry, there is not enough bot capacity right now.',
                    str(exc),
                    retryable=True,
                )) from exc

        resolved_specs = tuple(
            dataclasses.replace(
                spec,
                account_path=capacity.account_paths[index],
                slippi_port=capacity.slippi_ports[index],
            )
            for index, spec in enumerate(resolved_specs)
        )

        request = LaunchRequest(
            interaction_id=int(interaction_id),
            user=user,
            connect_code=normalized_code,
            model_id=descriptor.model_id,
            bot_specs=resolved_specs,
        )
        runtime_log_path = (
            self.config.runtime.log_dir
            / 'sessions'
            / f'{session_id}.log'
        )
        snapshot = SessionSnapshot(
            session_id=session_id,
            interaction_id=int(interaction_id),
            owner=user,
            connect_code=normalized_code,
            phase=SessionPhase.LAUNCHING,
            match_phase=MatchPhase.MENU,
            created_at_utc=utc_now_text(),
            age_seconds=0.0,
            model_id=descriptor.model_id,
            pending_model_id=None,
            bot_specs=resolved_specs,
            delay_plan=delay_plan,
            runtime_log_path=str(runtime_log_path),
        )
        record = _SessionRecord(request, snapshot, capacity)
        self._sessions_by_user[user.discord_id] = record
        self._sessions_by_id[session_id] = record
        self._interaction_sessions[int(interaction_id)] = session_id
        self._trim_interactions()
        self.telemetry.emit(
            'session_reserved', session_id,
            interaction_id=interaction_id,
            user_id=user.discord_id,
            username=user.username,
            model_id=descriptor.model_id,
            connect_code=normalized_code,
            bot_count=len(resolved_specs),
            capacity_lease_id=capacity.lease_id,
            bot_accounts=[Path(path).name for path in capacity.account_paths],
            slippi_ports=list(capacity.slippi_ports),
        )
        record.launch_task = asyncio.create_task(
            self._launch_record(record, descriptor),
            name=f'discordbot-launch-{session_id}',
        )
        self._publish_snapshot()
        return snapshot

    async def _model_host(self, descriptor, launching_record=None):
        # A cancelled command must not release the launch barrier while its
        # background thread is still compiling on the shared GPU.
        while self._model_load_task is not None:
            task = self._model_load_task
            try:
                await asyncio.shield(task)
            finally:
                if task.done() and self._model_load_task is task:
                    self._model_load_task = None
        if self._closed:
            raise RuntimeError('Discordbot is shutting down.')
        if self.inference.is_model_loaded(descriptor):
            return self.inference.loaded_host(descriptor)
        if any(record is not launching_record and not record.cleaned
               for record in self._sessions_by_id.values()):
            raise RuntimeError(
                f'Model {descriptor.model_id} is not loaded and cannot '
                'be compiled while another session is active.')
        task = asyncio.create_task(asyncio.to_thread(
            self.inference.ensure_model, descriptor,
            self.config.runtime.launch_timeout_s))
        self._model_load_task = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and self._model_load_task is task:
                self._model_load_task = None

    async def _launch_record(self, record: _SessionRecord, descriptor) -> None:
        session_id = record.snapshot.session_id
        if record.stopping or record.cleaned:
            return
        deadline = time.monotonic() + self.config.runtime.launch_timeout_s
        try:
            host = await asyncio.wait_for(
                self._model_host(descriptor, record),
                timeout=max(0, deadline - time.monotonic()))
            if record.stopping or record.cleaned:
                return
            actor = RemoteSessionRuntime.remote(
                session_id=session_id,
                connect_code=record.request.connect_code,
                dolphin_settings=self.config.dolphin,
                bot_specs=record.request.bot_specs,
                model=descriptor,
                model_host=host,
                runtime_log_path=record.snapshot.runtime_log_path,
                stall_timeout_s=self.config.runtime.stall_timeout_s,
                worker_start_timeout_s=self.config.runtime.launch_timeout_s,
                ray_log_dir=self.config.runtime.ray_temp_dir / 'session_latest' / 'logs',
            )
            record.actor = actor
            status = await asyncio.wait_for(
                asyncio.to_thread(ray.get, actor.start.remote()),
                timeout=max(0, deadline - time.monotonic()),
            )
            if record.stopping:
                await self._stop_runtime(record, 'cancelled_during_launch')
                return
            previous = record.snapshot
            record.snapshot = self._snapshot_from_runtime(
                record, status, phase=SessionPhase.QUEUEING)
            self._emit_runtime_changes(previous, record.snapshot)
            self.telemetry.emit('session_launched', session_id)
            record.monitor_task = asyncio.create_task(
                self._monitor_record(record),
                name=f'discordbot-monitor-{session_id}',
            )
            self._publish_snapshot()
        except asyncio.TimeoutError as exc:
            if record.stopping:
                return
            await self._fail_launch(
                record,
                SessionError(
                    ErrorCode.LAUNCH_TIMEOUT,
                    'The bot session timed out while launching.',
                    f'Launch exceeded {self.config.runtime.launch_timeout_s}s.',
                    retryable=True,
                ),
                exc,
            )
        except Exception as exc:
            if record.stopping:
                return
            await self._fail_launch(
                record,
                SessionError(
                    ErrorCode.LAUNCH_FAILED,
                    'The bot session failed to launch.',
                    str(exc),
                    retryable=True,
                ),
                exc,
            )

    async def _fail_launch(
        self,
        record: _SessionRecord,
        error: SessionError,
        cause: BaseException,
    ) -> None:
        logging.error(
            'discordbot.launch_failed session=%s', record.snapshot.session_id,
            exc_info=(type(cause), cause, cause.__traceback__))
        await self._fail_record(
            record, error, 'launch_failed', 'session_launch_failed')

    async def _fail_record(
        self,
        record: _SessionRecord,
        error: SessionError,
        reason: str,
        event_type: str = 'session_failed',
    ) -> SessionSnapshot:
        if record.cleaned:
            return record.snapshot
        if record.stopping:
            return record.snapshot
        record.stopping = True
        record.snapshot = dataclasses.replace(
            record.snapshot,
            phase=SessionPhase.FAILED,
            terminal_error=error,
            last_error=error,
        )
        self.telemetry.emit(
            event_type, record.snapshot.session_id,
            error_code=error.code.value, detail=error.detail)
        self._publish_snapshot()
        try:
            await asyncio.to_thread(
                self.telemetry.capture,
                record.snapshot,
                self.snapshot(),
            )
        except Exception:
            logging.exception('Failed to capture session incident before teardown')
        await self._stop_runtime(record, reason)
        self._finalize(record)
        return record.snapshot

    async def _monitor_record(self, record: _SessionRecord) -> None:
        while not record.stopping and not self._closed:
            await asyncio.sleep(self.config.runtime.status_poll_s)
            if record.actor is None:
                continue
            try:
                status = await asyncio.wait_for(
                    asyncio.to_thread(ray.get, record.actor.status.remote()),
                    timeout=self.config.runtime.rpc_timeout_s,
                )
            except Exception as exc:
                error = SessionError(
                    ErrorCode.WORKER_DIED,
                    'The bot session stopped responding.',
                    str(exc),
                )
                await self._fail_record(record, error, 'status_rpc_failed')
                return

            phase = (
                SessionPhase.PLAYING
                if status.get('match_phase') == MatchPhase.GAMEPLAY.value
                else SessionPhase.QUEUEING
            )
            previous = record.snapshot
            record.snapshot = self._snapshot_from_runtime(
                record, status, phase=phase)
            self._emit_runtime_changes(previous, record.snapshot)
            if not status.get('is_alive'):
                error = status.get('terminal_error') or SessionError(
                    ErrorCode.WORKER_DIED,
                    'The bot session ended unexpectedly.',
                    'Runtime thread is no longer alive.',
                )
                await self._fail_record(record, error, 'runtime_ended')
                return
            if await self._expire_menu(record) is not None:
                return
            self._publish_snapshot()

    async def stop_user(
        self,
        user_id: int,
        code: ErrorCode = ErrorCode.STOPPED_BY_USER,
    ) -> Optional[SessionSnapshot]:
        record = self._sessions_by_user.get(int(user_id))
        if record is None:
            return None
        return await self.stop_session_id(record.snapshot.session_id, code)

    async def stop_session_id(
        self,
        session_id: str,
        code: ErrorCode = ErrorCode.STOPPED_BY_ADMIN,
    ) -> Optional[SessionSnapshot]:
        record = self._sessions_by_id.get(session_id)
        if record is None:
            return self._recent.get(session_id)
        if record.stopping:
            try:
                await asyncio.wait_for(
                    record.cleanup_complete.wait(),
                    timeout=self.config.runtime.shutdown_timeout_s,
                )
            except asyncio.TimeoutError:
                logging.error(
                    'Timed out waiting for concurrent session cleanup: %s',
                    session_id)
            return record.snapshot
        record.stopping = True
        record.snapshot = dataclasses.replace(
            record.snapshot, phase=SessionPhase.STOPPING)
        self.telemetry.emit(
            'session_stopping', session_id, reason=code.value)
        self._publish_snapshot()
        await self._stop_runtime(record, code.value)
        terminal = SessionError(code, self._stop_message(code), code.value)
        record.snapshot = dataclasses.replace(
            record.snapshot,
            phase=SessionPhase.STOPPED,
            terminal_error=record.snapshot.terminal_error or terminal,
        )
        self._finalize(record)
        return record.snapshot

    async def _stop_runtime(self, record: _SessionRecord, reason: str) -> None:
        actor = record.actor
        if actor is None:
            return
        try:
            await asyncio.wait_for(
                asyncio.to_thread(
                    ray.get,
                    actor.stop.remote(reason),
                ),
                timeout=self.config.runtime.shutdown_timeout_s,
            )
        except Exception:
            logging.exception(
                'Failed to stop session runtime cleanly: %s',
                record.snapshot.session_id)
        finally:
            ray.kill(actor, no_restart=True)
            if record.actor is actor:
                record.actor = None

    def _finalize(self, record: _SessionRecord) -> None:
        if record.cleaned:
            return
        record.cleaned = True
        record.snapshot = dataclasses.replace(
            record.snapshot,
            pending_model_id=None,
            pending_model_preparing=False,
            reset_waiting_slots=(),
            workers=tuple(
                dataclasses.replace(
                    worker,
                    alive=False,
                    wait_reason=None,
                    wait_seconds=0.0,
                )
                for worker in record.snapshot.workers
            ),
        )
        record.capacity.release()
        session_id = record.snapshot.session_id
        self._sessions_by_id.pop(session_id, None)
        current = self._sessions_by_user.get(record.request.user.discord_id)
        if current is record:
            self._sessions_by_user.pop(record.request.user.discord_id, None)
        self._recent[session_id] = record.snapshot
        while len(self._recent) > self.config.runtime.recent_session_limit:
            self._recent.popitem(last=False)
        self.telemetry.emit(
            'session_finalized', session_id,
            phase=record.snapshot.phase.value,
            terminal_error=(
                record.snapshot.terminal_error.code.value
                if record.snapshot.terminal_error else None
            ),
        )
        record.cleanup_complete.set()
        self._publish_snapshot()

    def _snapshot_from_runtime(
        self,
        record: _SessionRecord,
        status: dict[str, Any],
        phase: Optional[SessionPhase] = None,
    ) -> SessionSnapshot:
        delay_plan = status.get('delay_plan') or record.snapshot.delay_plan
        specs = tuple(status.get('bot_specs') or record.snapshot.bot_specs)
        return dataclasses.replace(
            record.snapshot,
            phase=phase or record.snapshot.phase,
            match_phase=MatchPhase(status.get(
                'match_phase', record.snapshot.match_phase.value)),
            age_seconds=time.monotonic() - record.created_monotonic_s,
            model_id=status.get('current_model_id') or record.snapshot.model_id,
            pending_model_id=status.get('pending_model_id'),
            pending_model_preparing=bool(
                status.get('pending_model_preparing', False)),
            bot_specs=specs,
            delay_plan=delay_plan,
            game_epoch=int(status.get('game_epoch', 0)),
            gameplay_frame=status.get('gameplay_frame'),
            menu_frames=int(status.get('menu_frames', 0)),
            menu_seconds=float(status.get('menu_seconds', 0)),
            seconds_since_activity=float(status.get('seconds_since_activity', 0)),
            seconds_since_frame_advance=float(
                status.get('seconds_since_frame_advance', 0)),
            reset_waiting_slots=tuple(status.get('reset_waiting_slots', ())),
            workers=tuple(
                WorkerSnapshot(**worker) for worker in status.get('workers', ())
            ),
            last_error=status.get('last_error'),
            terminal_error=status.get('terminal_error'),
            runtime_log_path=(
                status.get('runtime_log_path')
                or record.snapshot.runtime_log_path
            ),
        )

    def _emit_runtime_changes(
        self,
        previous: SessionSnapshot,
        current: SessionSnapshot,
    ) -> None:
        if (
            previous.phase != current.phase
            or previous.match_phase != current.match_phase
        ):
            self.telemetry.emit(
                'session_state_changed', current.session_id,
                previous_phase=previous.phase.value,
                phase=current.phase.value,
                previous_match_phase=previous.match_phase.value,
                match_phase=current.match_phase.value,
                game_epoch=current.game_epoch,
                gameplay_frame=current.gameplay_frame,
            )
        if previous.game_epoch != current.game_epoch:
            self.telemetry.emit(
                'game_epoch_started', current.session_id,
                previous_game_epoch=previous.game_epoch,
                game_epoch=current.game_epoch,
                model_id=current.model_id,
            )
        if previous.model_id != current.model_id:
            self.telemetry.emit(
                'model_switch_committed', current.session_id,
                previous_model_id=previous.model_id,
                model_id=current.model_id,
                game_epoch=current.game_epoch,
            )
        if previous.last_error != current.last_error and current.last_error is not None:
            self.telemetry.emit(
                'session_error_observed', current.session_id,
                error_code=current.last_error.code.value,
                detail=current.last_error.detail,
            )

    async def reload_models(
        self,
        default_model_id: Optional[str] = None,
    ) -> dict[str, Any]:
        previous = set(self.catalog.models)
        candidate = await asyncio.to_thread(self.catalog.scan)
        if default_model_id is not None and default_model_id not in candidate.models:
            raise CommandError(SessionError(
                ErrorCode.VALIDATION,
                f'Default model {default_model_id!r} is unavailable.',
                f'Available models: {sorted(candidate.models)}.',
            ))
        requested_default = default_model_id or self._default_model_id
        if requested_default not in candidate.models:
            requested_default = self.config.models.default_model_id
        if requested_default not in candidate.models:
            raise CommandError(SessionError(
                ErrorCode.VALIDATION,
                f'Default model {requested_default!r} is unavailable.',
                f'Available models: {sorted(candidate.models)}.',
            ))
        self.catalog.commit(candidate)
        self._default_model_id = requested_default
        removed = previous - set(self.catalog.models)
        fallback_users = []
        for user_id, model_id in list(self._preferences.items()):
            if model_id in removed:
                self._preferences[user_id] = self._default_model_id
                fallback_users.append(user_id)
        self.telemetry.emit(
            'catalog_reloaded', catalog_version=self.catalog.version,
            models=sorted(self.catalog.models), removed=sorted(removed),
            fallback_user_ids=fallback_users)
        self._publish_snapshot()
        return {
            'catalog_version': self.catalog.version,
            'models': sorted(self.catalog.models),
            'removed': sorted(removed),
            'fallback_user_ids': fallback_users,
            'default_model_id': self._default_model_id,
        }

    async def gc(self) -> list[SessionSnapshot]:
        stopped = []
        for record in list(self._sessions_by_id.values()):
            result = await self._expire_menu(record)
            if result is not None:
                stopped.append(result)
        return stopped

    def session(self, session_id: str) -> Optional[SessionSnapshot]:
        record = self._sessions_by_id.get(session_id)
        if record is not None:
            return self._with_age(record.snapshot)
        return self._recent.get(session_id)

    def user_session(self, user_id: int) -> Optional[SessionSnapshot]:
        record = self._sessions_by_user.get(int(user_id))
        return self._with_age(record.snapshot) if record is not None else None

    def snapshot(self) -> ServiceSnapshot:
        return ServiceSnapshot(
            started_at_utc=self._started_at_utc,
            uptime_seconds=time.monotonic() - self._started_s,
            catalog_version=self.catalog.version,
            default_model_id=self._default_model_id,
            capacity=self.resources.snapshot(),
            sessions=tuple(
                self._with_age(record.snapshot)
                for record in self._sessions_by_id.values()
            ),
            recent_sessions=tuple(self._recent.values()),
            process_id=os.getpid(),
            config_hash=self._config_hash,
            source_revision=self._source_revision,
            source_dirty=self._source_dirty,
            package_hash=self._package_hash,
        )

    def explain(self, session_id: str) -> str:
        snapshot = self.session(session_id)
        if snapshot is None:
            return f'No session exists with ID {session_id}.'
        if snapshot.phase.terminal:
            reason = (
                snapshot.terminal_error.detail
                if snapshot.terminal_error else 'no terminal reason recorded'
            )
            return f'Session is {snapshot.phase.value}: {reason}'
        if snapshot.reset_waiting_slots:
            all_slots = {spec.bot_slot for spec in snapshot.bot_specs}
            missing = sorted(all_slots - set(snapshot.reset_waiting_slots))
            return (
                f'Session is waiting at the next-game reset barrier; '
                f'held slots={list(snapshot.reset_waiting_slots)}, '
                f'waiting for slots={missing}.')
        longest = max(snapshot.workers, key=lambda worker: worker.wait_seconds, default=None)
        if longest and longest.wait_reason:
            return (
                f'Session is in {snapshot.match_phase.value}; bot slot '
                f'{longest.bot_slot} has waited {longest.wait_seconds:.1f}s '
                f'for {longest.wait_reason}.')
        return (
            f'Session is {snapshot.phase.value}/{snapshot.match_phase.value} '
            f'at epoch={snapshot.game_epoch} frame={snapshot.gameplay_frame}.')

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._maintenance_task is not None:
            self._maintenance_task.cancel()
            await asyncio.gather(
                self._maintenance_task, return_exceptions=True)
            self._maintenance_task = None
        await asyncio.gather(*[
            self.stop_session_id(session_id, ErrorCode.SHUTDOWN)
            for session_id in list(self._sessions_by_id)
        ], return_exceptions=True)
        if self._model_load_task is not None:
            await asyncio.gather(self._model_load_task, return_exceptions=True)
            self._model_load_task = None
        self._publish_snapshot()
        self.telemetry.close()

    async def _maintenance_loop(self) -> None:
        next_log_maintenance = 0.0
        while not self._closed:
            try:
                await asyncio.sleep(self.config.runtime.maintenance_interval_s)
                await self.gc()
                if time.monotonic() >= next_log_maintenance:
                    await asyncio.to_thread(
                        maintain_ray_logs, self.config.runtime.ray_temp_dir)
                    next_log_maintenance = time.monotonic() + 60
                self._publish_snapshot()
            except asyncio.CancelledError:
                return
            except Exception:
                logging.exception('Discordbot maintenance iteration failed')

    def _publish_snapshot(self) -> None:
        self.telemetry.write_snapshot(self.snapshot())

    def _with_age(self, snapshot: SessionSnapshot) -> SessionSnapshot:
        # The record's wall timestamp is for display; monotonic activity comes
        # from the runtime and is the source for timeout decisions.
        return dataclasses.replace(
            snapshot,
            age_seconds=(
                time.monotonic() - record.created_monotonic_s
                if (record := self._sessions_by_id.get(snapshot.session_id))
                else snapshot.age_seconds
            ),
        )

    def _trim_interactions(self) -> None:
        limit = max(128, self.config.runtime.recent_session_limit * 8)
        while len(self._interaction_sessions) > limit:
            self._interaction_sessions.popitem(last=False)

    async def _expire_menu(self, record: _SessionRecord) -> Optional[SessionSnapshot]:
        snapshot = record.snapshot
        if record.stopping or snapshot.menu_seconds <= self.config.runtime.menu_timeout_s:
            return None
        # A completed game followed by live menus is normal inactivity. Keep
        # startup failures, stalled workers and incomplete transitions actionable.
        if (snapshot.game_epoch > 0 and snapshot.match_phase == MatchPhase.MENU
                and snapshot.last_error is None and snapshot.workers
                and all(w.alive and w.menu and w.raw_frame is not None
                        and w.wait_seconds < self.config.runtime.stall_timeout_s
                        for w in snapshot.workers)):
            return await self.stop_session_id(snapshot.session_id, ErrorCode.MENU_TIMEOUT)
        error = SessionError(
            ErrorCode.MENU_TIMEOUT,
            'The session timed out while waiting in menus.',
            f'menu_seconds={snapshot.menu_seconds:.1f}, menu_frames={snapshot.menu_frames}',
            retryable=True,
        )
        return await self._fail_record(record, error, error.code.value)

    @staticmethod
    def _stop_message(code: ErrorCode) -> str:
        if code == ErrorCode.MENU_TIMEOUT:
            return 'No rematch started before the session expired.'
        if code == ErrorCode.STALL_TIMEOUT:
            return 'The session stopped because gameplay stopped advancing.'
        if code == ErrorCode.SHUTDOWN:
            return 'The session stopped because the service is shutting down.'
        return 'The bot session was stopped.'
