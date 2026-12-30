"""Per-session supervisor running outside the Discord process."""

from __future__ import annotations

import dataclasses
import logging
import os
from pathlib import Path
import re
import signal
import threading
import time
import uuid
from typing import Any, Optional

import numpy as np
import psutil
import ray

from slippi_ai.discordbot.config import DolphinSettings
from slippi_ai.discordbot.domain import (
    BotSpec,
    DelayPlan,
    ErrorCode,
    MatchPhase,
    ModelDescriptor,
    SessionError,
)
from slippi_ai.discordbot.inference.protocol import (
    InferenceRequest,
    InitialAction,
    PolicyRegistration,
    RegisterPolicySession,
)
from slippi_ai.discordbot.inference.shared_memory import (
    ObservationToken,
    SharedExchange,
)
from slippi_ai.discordbot.session.dolphin_worker import (
    PHYSICAL_PORTS,
    RemoteDolphinWorker,
    first_game_mismatch,
    reorder_game_players,
)
from slippi_ai.discordbot.session.state_machine import (
    DolphinFrame,
    MatchCoordinator,
)


@dataclasses.dataclass
class _PolicyLease:
    descriptor: ModelDescriptor
    host: Any
    policy_session_id: str
    registration: PolicyRegistration
    bot_specs: tuple[BotSpec, ...]


@dataclasses.dataclass(frozen=True)
class _PendingPolicyRequest:
    descriptor: ModelDescriptor
    host: Any
    bot_specs: tuple[BotSpec, ...]


class _WorkerFailure(RuntimeError):
    pass


class _SplitRematch(_WorkerFailure):
    """Only part of a connected group started another game or a new search."""


class _InferenceFailure(RuntimeError):
    pass


class _InvariantFailure(RuntimeError):
    pass


class SessionRuntime:
    """Owns one session's workers, match state, policy lease, and teardown."""

    _TIMING_REPORT_FRAMES = 300
    _REMATCH_GRACE_S = 8.0

    def __init__(
        self,
        session_id: str,
        connect_code: str,
        dolphin_settings: DolphinSettings,
        bot_specs: tuple[BotSpec, ...],
        model: ModelDescriptor,
        model_host: Any,
        runtime_log_path: str | None = None,
        worker_actor_class: Any = None,
        stall_timeout_s: float = 120,
        worker_start_timeout_s: float = 180,
        ray_log_dir: Optional[Path] = None,
    ):
        self.session_id = session_id
        self.connect_code = connect_code
        self.dolphin_settings = dolphin_settings
        self.bot_specs = tuple(bot_specs)
        self._initial_model = model
        self._initial_host = model_host
        self._worker_actor_class = worker_actor_class or RemoteDolphinWorker
        self._stall_timeout_s = stall_timeout_s
        self._worker_start_timeout_s = worker_start_timeout_s
        self._ray_log_dir = ray_log_dir
        self._runtime_log_path = runtime_log_path
        self._logger = logging.getLogger(f'discordbot.session.{session_id}')
        if runtime_log_path:
            path = Path(runtime_log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(path)
            handler.setFormatter(logging.Formatter(
                '%(asctime)s %(levelname)s %(name)s: %(message)s'))
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)

        self._state_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._worker_stop_lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._workers: dict[int, Any] = {}
        self._worker_ready: dict[int, Any] = {}
        self._dolphin_processes: dict[int, psutil.Process] = {}
        self._log_offsets: dict[int, int] = {}
        self._log_lock = threading.Lock()
        self._exchange: Optional[SharedExchange] = None
        self._current_policy: Optional[_PolicyLease] = None
        self._pending_policy: Optional[_PolicyLease] = None
        self._pending_policy_request: Optional[_PendingPolicyRequest] = None
        self._pending_model_preparing = False
        self._retired_policy_refs: list[Any] = []
        self._cleaned = False

        self._match_phase = MatchPhase.MENU
        self._game_epoch = 0
        self._gameplay_frame: Optional[int] = None
        self._menu_frames = 0
        self._reset_waiting_slots: tuple[int, ...] = ()
        self._has_entered_game = False
        self._last_error: Optional[SessionError] = None
        self._terminal_error: Optional[SessionError] = None
        self._last_activity_s = time.monotonic()
        self._last_frame_advance_s = self._last_activity_s
        self._menu_started_s: Optional[float] = self._last_activity_s
        self._last_progress_key: Optional[tuple[int, int]] = None
        self._worker_frames: dict[int, DolphinFrame] = {}
        self._pending_waits: dict[int, float] = {}
        self._timings: list[tuple[float, float, float, float]] = []

    def start(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            with self._state_lock:
                if self._thread is not None:
                    raise RuntimeError('Session runtime is already started.')
            try:
                self._raise_if_stopping()
                self._exchange = SharedExchange.create(
                    len(self.bot_specs), depth=2)
                self._raise_if_stopping()
                self._current_policy = self._register_policy(
                    self._initial_model, self._initial_host, self.bot_specs)
                self._raise_if_stopping()
                self._start_workers(self._current_policy.registration.delay_plan)
                self._raise_if_stopping()
                self._thread = threading.Thread(
                    target=self._run,
                    name=f'discordbot-session-{self.session_id}',
                    daemon=True,
                )
                self._thread.start()
                return self.status()
            except BaseException:
                self._cleanup()
                raise

    def _log_netplay_events(self) -> None:
        # The AppImage inherits the Ray worker's stderr. Keep only connection
        # markers, even if the worker is later replaced. Never drive play from logs.
        with self._log_lock:
            for slot, ready in self._worker_ready.copy().items():
                pid = ready.dolphin_pid
                if not pid:
                    continue
                try:
                    with Path(ready.dolphin_log_path).open('rb') as stream:
                        size = os.fstat(stream.fileno()).st_size
                        offset = self._log_offsets.get(pid, 0)
                        if size < offset:
                            offset = 0
                        stream.seek(max(offset, size - 65536))
                        data = stream.read(65536)
                        end = data.rfind(b'\n') + 1
                        self._log_offsets[pid] = stream.tell() - len(data) + end
                except OSError:
                    continue
                for line in data[:end].splitlines():
                    match = re.search(
                        rb'\[Netplay\] Lost player [0-9]+, last input frame: -?[0-9]+'
                        rb'|\[Matchmaking\] (?:Search started|Connection success)|Connection cleanup started', line)
                    if match:
                        self._logger.info(
                            'discordbot.netplay slot=%s pid=%s dolphin_time=%s %s',
                            slot, pid, line[:9].decode(errors='replace'), match[0].decode())

    def status(self) -> dict[str, Any]:
        self._log_netplay_events()
        now = time.monotonic()
        with self._state_lock:
            workers = []
            for spec in self.bot_specs:
                frame = self._worker_frames.get(spec.bot_slot)
                wait_started = self._pending_waits.get(spec.bot_slot)
                ready = self._worker_ready.get(spec.bot_slot)
                workers.append({
                    'bot_slot': spec.bot_slot,
                    'alive': spec.bot_slot in self._workers,
                    'menu': frame.menu if frame is not None else True,
                    'raw_frame': frame.raw_frame if frame is not None else None,
                    'published_frame': frame.frame if frame is not None else None,
                    'player_order': frame.player_order if frame is not None else (),
                    'wait_reason': (
                        'dolphin_frame_or_runahead'
                        if wait_started is not None else None
                    ),
                    'wait_seconds': (
                        now - wait_started if wait_started is not None else 0.0
                    ),
                    'slippi_port': (
                        ready.slippi_port if ready is not None else spec.slippi_port
                    ),
                    'dolphin_pid': (
                        ready.dolphin_pid if ready is not None else None
                    ),
                    'temp_dir': (
                        ready.temp_dir if ready is not None else None
                    ),
                    'dolphin_log_path': (
                        ready.dolphin_log_path if ready is not None else None
                    ),
                })
            current = self._current_policy
            pending = self._pending_policy
            pending_request = self._pending_policy_request
            return {
                'is_alive': bool(self._thread and self._thread.is_alive()),
                'match_phase': self._match_phase.value,
                'game_epoch': self._game_epoch,
                'gameplay_frame': self._gameplay_frame,
                'menu_frames': self._menu_frames,
                'menu_seconds': (
                    now - self._menu_started_s
                    if self._menu_started_s is not None else 0.0
                ),
                'has_entered_game': self._has_entered_game,
                'seconds_since_activity': now - self._last_activity_s,
                'seconds_since_frame_advance': now - self._last_frame_advance_s,
                'reset_waiting_slots': self._reset_waiting_slots,
                'current_model_id': (
                    current.descriptor.model_id if current is not None else None
                ),
                'pending_model_id': (
                    pending.descriptor.model_id
                    if pending is not None
                    else (
                        pending_request.descriptor.model_id
                        if pending_request is not None
                        else None
                    )
                ),
                'pending_model_preparing': self._pending_model_preparing,
                'delay_plan': (
                    current.registration.delay_plan if current is not None else None
                ),
                'bot_specs': (
                    current.bot_specs if current is not None else self.bot_specs
                ),
                'workers': tuple(workers),
                'last_error': self._last_error,
                'terminal_error': self._terminal_error,
                'runtime_log_path': self._runtime_log_path,
            }

    def prepare_model_switch(
        self,
        descriptor: ModelDescriptor,
        model_host: Any,
        bot_specs: tuple[BotSpec, ...],
    ) -> dict[str, Any]:
        retired_pending = None
        with self._lifecycle_lock:
            if self._stop_requested.is_set():
                raise RuntimeError('Cannot switch a stopping session.')
            with self._state_lock:
                current = self._current_policy
                if (
                    current is not None
                    and current.descriptor == descriptor
                ):
                    retired_pending = self._pending_policy
                    self._pending_policy = None
                    self._pending_policy_request = None
                else:
                    retired_pending = self._pending_policy
                    self._pending_policy = None
                    self._pending_policy_request = _PendingPolicyRequest(
                        descriptor,
                        model_host,
                        tuple(bot_specs),
                    )
        if retired_pending is not None:
            self._unregister_policy(retired_pending)
        self._logger.info(
            'discordbot.model_switch_queued session=%s current=%s pending=%s',
            self.session_id,
            self._current_policy.descriptor.model_id,
            self.status()['pending_model_id'],
        )
        return self.status()

    def stop(self, reason: str = 'stop_requested') -> None:
        self._stop_requested.set()
        with self._lifecycle_lock:
            self._stop_workers(clear=False)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=10)
        self._cleanup()
        self._logger.info(
            'discordbot.session_stopped session=%s reason=%s',
            self.session_id, reason)

    def _raise_if_stopping(self) -> None:
        if self._stop_requested.is_set():
            raise RuntimeError('Session launch was cancelled.')

    def _register_policy(
        self,
        descriptor: ModelDescriptor,
        host: Any,
        bot_specs: tuple[BotSpec, ...],
    ) -> _PolicyLease:
        if self._exchange is None:
            raise RuntimeError('Shared exchange is not initialized.')
        policy_session_id = (
            f'{self.session_id}:{descriptor.model_id}:{uuid.uuid4().hex}')
        request = RegisterPolicySession(
            policy_session_id=policy_session_id,
            model=descriptor,
            playstyles=tuple(spec.resolved_playstyle for spec in bot_specs),
            exchange=self._exchange.spec,
        )
        registration = ray.get(host.register.remote(request))
        if registration.policy_session_id != policy_session_id:
            host.unregister.remote(registration.policy_session_id)
            raise RuntimeError(
                'Model host returned a mismatched policy-session ID: '
                f'{registration.policy_session_id!r}.')
        registration.delay_plan.validate()
        expected_delay = DelayPlan.build(
            descriptor.policy_delay_frames,
            self.dolphin_settings.online_delay_frames,
            pipeline_frames=1,
        )
        if registration.delay_plan != expected_delay:
            host.unregister.remote(policy_session_id)
            raise RuntimeError(
                f'Model host returned delay plan {registration.delay_plan}; '
                f'expected {expected_delay}.')
        return _PolicyLease(
            descriptor=descriptor,
            host=host,
            policy_session_id=policy_session_id,
            registration=registration,
            bot_specs=tuple(bot_specs),
        )

    def _unregister_policy(self, policy: _PolicyLease) -> None:
        try:
            ray.get(policy.host.unregister.remote(policy.policy_session_id))
        except Exception:
            self._logger.exception(
                'Failed to unregister policy session %s',
                policy.policy_session_id)

    def _start_workers(self, delay_plan: DelayPlan) -> None:
        assert self._exchange is not None
        workers = self._workers
        for row, spec in enumerate(self.bot_specs):
            if spec.account_path is None or spec.slippi_port is None:
                raise ValueError(
                    f'Bot slot {spec.bot_slot} has no reserved account or port.')
            workers[spec.bot_slot] = self._worker_actor_class.remote(
                settings=self.dolphin_settings,
                bot_spec=spec,
                connect_code=self.connect_code,
                session_id=self.session_id,
                exchange_spec=self._exchange.spec,
                batch_row=row,
                save_replays=row == 0,
                ray_log_dir=self._ray_log_dir,
                observation_delay_frames=delay_plan.observation_delay_frames,
            )
        try:
            pending = [
                workers[spec.bot_slot].ready.remote()
                for spec in self.bot_specs
            ]
            deadline = time.monotonic() + self._worker_start_timeout_s
            while pending:
                self._raise_if_stopping()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Timed out starting bot Dolphins.')
                ready, pending = ray.wait(pending, num_returns=1, timeout=min(0.5, remaining))
                for reference in ready:
                    value = ray.get(reference)
                    self._worker_ready[value.bot_slot] = value
                    if value.dolphin_pid is not None:
                        try:
                            self._dolphin_processes[value.bot_slot] = psutil.Process(
                                value.dolphin_pid)
                        except psutil.NoSuchProcess:
                            pass
                    self._logger.info(
                        'discordbot.dolphin_ready session=%s bot_slot=%s '
                        'slippi_port=%s temp_dir=%s log=%s account=%s',
                        self.session_id, value.bot_slot, value.slippi_port,
                        value.temp_dir, value.dolphin_log_path, value.account_path)
        except BaseException:
            self._stop_workers()
            raise

    def _run(self) -> None:
        try:
            while not self._stop_requested.is_set():
                try:
                    if not self._workers:
                        with self._lifecycle_lock:
                            self._raise_if_stopping()
                            try:
                                self._start_workers(
                                    self._current_policy.registration.delay_plan)
                            except Exception as exc:
                                raise _WorkerFailure('Could not restart bot Dolphins.') from exc
                    self._run_games()
                    return
                except (ConnectionError, _WorkerFailure, _InvariantFailure) as exc:
                    if self._stop_requested.is_set():
                        return
                    if isinstance(exc, _SplitRematch):
                        self._logger.warning('discordbot.rematch_requeue %s', exc)
                        error = None
                    else:
                        self._logger.exception(
                            'discordbot.dolphin_recovery session=%s', self.session_id)
                        error = SessionError(
                            ErrorCode.DOLPHIN_DISCONNECTED,
                            'A Dolphin error required reconnecting the lobby.',
                            str(exc.__cause__ or exc),
                            retryable=True,
                        )
                    with self._state_lock:
                        self._last_error = error
                        self._match_phase = MatchPhase.MENU
                        self._gameplay_frame = None
                        self._reset_waiting_slots = ()
                        self._menu_frames = 0
                        self._worker_frames.clear()
                        self._pending_waits.clear()
                        self._last_activity_s = time.monotonic()
                        if self._menu_started_s is None:
                            self._menu_started_s = self._last_activity_s
                    # Keep account leases and GPU state; replace the entire lobby
                    # so no peer can retain an old game's barrier or controller.
                    self._stop_workers()
                    self._worker_ready.clear()
                    if self._stop_requested.wait(1):
                        return
        except Exception as exc:
            if not self._stop_requested.is_set():
                self._set_terminal_error(
                    ErrorCode.INFERENCE_FAILED if isinstance(exc, _InferenceFailure)
                    else ErrorCode.UNKNOWN,
                    'The model stopped responding during gameplay.'
                    if isinstance(exc, _InferenceFailure)
                    else 'The bot session stopped after an internal error.',
                    str(exc.__cause__ or exc),
                )
                self._logger.exception('discordbot.session_failed session=%s', self.session_id)
        finally:
            self._cleanup()

    def _run_games(self) -> None:
        slots = tuple(spec.bot_slot for spec in self.bot_specs)
        coordinator = MatchCoordinator(slots)
        coordinator.game_epoch = self._game_epoch
        observation_slot = 0
        observation_generation = 1
        action_slot = 0
        action_generation = 1
        policy = self._current_policy
        assert policy is not None
        pending_result = None
        pending_refs = {
            slot: self._workers[slot].next_frame.remote(
                None,
                None,
                None,
                observation_slot,
                observation_generation,
                coordinator.game_epoch,
                policy.registration.delay_plan.observation_delay_frames,
            )
            for slot in slots
        }
        pending_since = {slot: time.monotonic() for slot in slots}
        last_warning_s = 0.0
        last_cycle_s: Optional[float] = None
        phase_started_s = time.monotonic()
        # A fresh launch or a replacement group can take longer to connect.
        # Only shorten a split transition out of a game this group played.
        postgame = False
        reentering: set[int] = set()
        split_since: Optional[float] = None

        try:
            while not self._stop_requested.is_set():
                cycle_started = time.perf_counter()
                with self._state_lock:
                    self._pending_waits = dict(pending_since)
                ready_refs = self._wait_for_ready(
                    list(pending_refs.values()), coordinator.wait_for_all)
                now = time.monotonic()
                if split_since is not None and now - split_since >= self._REMATCH_GRACE_S:
                    held = coordinator.reset_waiting_slots
                    raise _SplitRematch(
                        f'epoch={coordinator.game_epoch} split_s={now - split_since:.2f} '
                        f'held={held} reentered_code={sorted(reentering)} '
                        f'waiting_for={sorted(set(slots) - (set(held) or reentering))}')
                if any(now - started > self._stall_timeout_s
                       for started in pending_since.values()):
                    raise _WorkerFailure('Timed out waiting for a Dolphin frame.')
                if (
                    coordinator.phase in (MatchPhase.POSTGAME_DRAIN, MatchPhase.RESET_BARRIER)
                    and now - phase_started_s > self._stall_timeout_s
                ):
                    raise _WorkerFailure('Dolphins did not complete the game boundary.')
                if (
                    coordinator.phase == MatchPhase.GAMEPLAY
                    and now - self._last_frame_advance_s > self._stall_timeout_s
                ):
                    raise _WorkerFailure('Finalized gameplay stopped advancing.')
                overdue = {
                    slot: round(now - started, 1)
                    for slot, started in pending_since.items()
                    if now - started >= 30
                }
                if overdue and now - last_warning_s >= 30:
                    self._logger.warning(
                        'discordbot.worker_wait session=%s match_phase=%s '
                        'pending_seconds=%s held_slots=%s reset_waiting=%s menu_frames=%s',
                        self.session_id, coordinator.phase.value, overdue,
                        sorted(set(slots) - set(pending_refs)),
                        coordinator.reset_waiting_slots,
                        coordinator.menu_frames,
                    )
                    last_warning_s = now
                if not ready_refs:
                    continue

                slots_by_ref = {ref: slot for slot, ref in pending_refs.items()}
                try:
                    ready_values = ray.get(ready_refs)
                except Exception as exc:
                    raise _WorkerFailure(
                        'A Dolphin worker failed while advancing.') from exc
                try:
                    completed_inference = (
                        ray.get(pending_result, timeout=10)
                        if pending_result is not None else None
                    )
                except Exception as exc:
                    pending_result = None
                    raise _InferenceFailure(
                        'The model host failed an inference request.') from exc
                frames = {
                    slots_by_ref[ref]: value
                    for ref, value in zip(ready_refs, ready_values)
                }
                for slot in frames:
                    pending_refs.pop(slot)
                    pending_since.pop(slot)
                disconnected = [slot for slot, frame in frames.items() if frame.disconnected]
                if disconnected:
                    raise ConnectionError(f'Dolphin workers disconnected: {disconnected}')

                with self._state_lock:
                    self._last_activity_s = time.monotonic()
                    self._worker_frames.update(frames)
                previous_phase = coordinator.phase
                transition = coordinator.accept(frames)
                if previous_phase != coordinator.phase:
                    phase_started_s = time.monotonic()
                    if previous_phase == MatchPhase.GAMEPLAY:
                        postgame = True
                    elif coordinator.phase == MatchPhase.GAMEPLAY:
                        postgame = False
                        split_since = None
                        reentering.clear()
                if postgame:
                    for slot, frame in frames.items():
                        if frame.entering_code and slot not in reentering:
                            reentering.add(slot)
                            self._logger.info('discordbot.code_reentry slot=%s', slot)
                        if frame.needs_reset:
                            reentering.discard(slot)
                            self._logger.info(
                                'discordbot.rematch_ready slot=%s held=%s waiting_for=%s',
                                slot, coordinator.reset_waiting_slots,
                                sorted(set(slots) - set(coordinator.reset_waiting_slots)))
                    split = (coordinator.phase == MatchPhase.RESET_BARRIER
                             or 0 < len(reentering) < len(slots))
                    if not split:
                        split_since = None
                    elif split_since is None:
                        split_since = time.monotonic()
                with self._state_lock:
                    self._match_phase = coordinator.phase
                    self._menu_frames = coordinator.menu_frames
                    self._reset_waiting_slots = coordinator.reset_waiting_slots
                    if (
                        previous_phase == MatchPhase.GAMEPLAY
                        and coordinator.phase != MatchPhase.GAMEPLAY
                    ):
                        self._menu_started_s = time.monotonic()

                if coordinator.phase != MatchPhase.GAMEPLAY:
                    self._prepare_pending_policy()

                if transition.entered_menu_slots:
                    if pending_result is not None:
                        pending_result = None
                    self._logger.info(
                        'discordbot.postgame_drain_start session=%s menu_slots=%s',
                        self.session_id, transition.entered_menu_slots)
                if (
                    previous_phase == MatchPhase.POSTGAME_DRAIN
                    and coordinator.phase == MatchPhase.MENU
                ):
                    self._logger.info(
                        'discordbot.postgame_drain_complete session=%s',
                        self.session_id)

                current_policy = self._current_policy
                assert current_policy is not None
                for slot in transition.advance_slots:
                    pending_refs[slot] = self._workers[slot].next_frame.remote(
                        None,
                        None,
                        None,
                        observation_slot,
                        observation_generation,
                        coordinator.game_epoch,
                        current_policy.registration.delay_plan.observation_delay_frames,
                    )
                    pending_since[slot] = time.monotonic()

                gameplay_frames = transition.gameplay_frames
                if gameplay_frames is None:
                    continue

                frame_numbers = tuple(
                    gameplay_frames[slot].frame for slot in slots)
                if len(set(frame_numbers)) != 1:
                    raise _InvariantFailure(
                        f'Misaligned finalized gameplay frames: {frame_numbers}.')
                frame = frame_numbers[0]
                if frame == -123:
                    if pending_result is not None:
                        pending_result = None
                    self._timings.clear()
                    last_cycle_s = None
                    self._prepare_pending_policy()
                    self._commit_pending_policy()
                    current_policy = self._current_policy
                    assert current_policy is not None

                with self._state_lock:
                    self._match_phase = coordinator.phase
                    self._game_epoch = coordinator.game_epoch
                    self._gameplay_frame = frame
                    if (frame == -123 and self._last_error is not None
                            and self._last_error.code == ErrorCode.DOLPHIN_DISCONNECTED):
                        self._last_error = None
                    self._has_entered_game = True
                    self._menu_frames = 0
                    self._reset_waiting_slots = ()
                    self._menu_started_s = None
                    progress_key = (coordinator.game_epoch, frame)
                    if progress_key != self._last_progress_key:
                        self._last_progress_key = progress_key
                        self._last_frame_advance_s = self._last_activity_s

                assert self._exchange is not None
                self._exchange.observation_slots[observation_slot].mark(
                    observation_generation,
                    coordinator.game_epoch,
                    frame,
                )
                self._log_view_mismatch(
                    gameplay_frames, observation_slot, frame)

                if frame == -123 or pending_result is None:
                    delivery: Any = InitialAction(
                        controller=current_policy.registration.initial_action,
                        game_epoch=coordinator.game_epoch,
                        frame=frame,
                        controller_nerfs=current_policy.registration.controller_nerfs,
                    )
                else:
                    delivery = completed_inference

                next_observation_slot = (
                    observation_slot + 1
                ) % len(self._exchange.observation_slots)
                next_observation_generation = observation_generation + 1
                for slot in slots:
                    if slot in pending_refs:
                        raise RuntimeError(
                            f'Bot slot {slot} already has an outstanding request.')
                    pending_refs[slot] = self._workers[slot].next_frame.remote(
                        delivery,
                        coordinator.game_epoch,
                        frame,
                        next_observation_slot,
                        next_observation_generation,
                        coordinator.game_epoch,
                        current_policy.registration.delay_plan.observation_delay_frames,
                    )
                    pending_since[slot] = time.monotonic()
                released = time.perf_counter()

                needs_reset = np.array(
                    [gameplay_frames[slot].needs_reset for slot in slots],
                    dtype=np.bool_,
                )
                request = InferenceRequest(
                    policy_session_id=current_policy.policy_session_id,
                    observation=ObservationToken(
                        slot=observation_slot,
                        generation=observation_generation,
                        game_epoch=coordinator.game_epoch,
                        frame=frame,
                    ),
                    action_slot=action_slot,
                    action_generation=action_generation,
                    needs_reset=needs_reset,
                )
                pending_result = current_policy.host.infer.remote(request)
                submitted = time.perf_counter()

                if last_cycle_s is not None:
                    self._timings.append((
                        released - cycle_started,
                        submitted - released,
                        released - last_cycle_s,
                        (
                            completed_inference.inference_ms / 1000
                            if completed_inference is not None else 0.0
                        ),
                    ))
                    if len(self._timings) >= self._TIMING_REPORT_FRAMES:
                        self._report_timing(frame)
                last_cycle_s = released
                observation_slot = next_observation_slot
                observation_generation = next_observation_generation
                action_slot = (action_slot + 1) % len(self._exchange.action_slots)
                action_generation += 1

        finally:
            if pending_result is not None:
                try:
                    ray.get(pending_result, timeout=10)
                except Exception as exc:
                    raise _InferenceFailure(
                        'Outstanding inference did not finish before Dolphin recovery.') from exc

    @staticmethod
    def _wait_for_ready(refs: list[Any], wait_for_all: bool) -> list[Any]:
        ready, _ = ray.wait(
            refs, num_returns=len(refs) if wait_for_all else 1, timeout=0.5)
        if wait_for_all:
            # Inspect partial results after the wait expires: an early menu
            # event must be consumed even if another Dolphin has not returned.
            return ready
        if ready:
            ready, _ = ray.wait(refs, num_returns=len(refs), timeout=0)
        return ready

    def _commit_pending_policy(self) -> None:
        with self._state_lock:
            pending = self._pending_policy
            if pending is None:
                return
            previous = self._current_policy
            self._current_policy = pending
            self._pending_policy = None
            self.bot_specs = pending.bot_specs
        if previous is not None:
            self._retired_policy_refs.append(
                previous.host.unregister.remote(previous.policy_session_id))
        self._logger.info(
            'discordbot.model_switch_committed session=%s model=%s epoch=%s',
            self.session_id, pending.descriptor.model_id, self._game_epoch + 1)

    def _prepare_pending_policy(self) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                request = self._pending_policy_request
                if request is None or self._stop_requested.is_set():
                    return
                self._pending_model_preparing = True
            self._logger.info(
                'discordbot.model_switch_prepare_start session=%s model=%s',
                self.session_id, request.descriptor.model_id)
            try:
                prepared = self._register_policy(
                    request.descriptor, request.host, request.bot_specs)
                if self._stop_requested.is_set():
                    self._unregister_policy(prepared)
                    return
                with self._state_lock:
                    self._pending_policy = prepared
                self._logger.info(
                    'discordbot.model_switch_prepare_complete session=%s model=%s',
                    self.session_id, request.descriptor.model_id)
            except Exception as exc:
                self._logger.exception(
                    'discordbot.model_switch_prepare_failed session=%s model=%s',
                    self.session_id, request.descriptor.model_id)
                with self._state_lock:
                    self._last_error = SessionError(
                        ErrorCode.INFERENCE_FAILED,
                        'The requested model could not be prepared; the current model '
                        'will remain active.',
                        str(exc),
                        retryable=True,
                    )
            finally:
                with self._state_lock:
                    self._pending_policy_request = None
                    self._pending_model_preparing = False

    def _log_view_mismatch(
        self,
        frames: dict[int, DolphinFrame],
        observation_slot: int,
        frame: int,
    ) -> None:
        if frame != -123 and frame % self._TIMING_REPORT_FRAMES != 0:
            return
        assert self._exchange is not None
        ordered_slots = tuple(spec.bot_slot for spec in self.bot_specs)
        physical_views = []
        for row, bot_slot in enumerate(ordered_slots):
            view = self._exchange.observation_slots[observation_slot].read_row(row)
            physical_views.append(reorder_game_players(
                view,
                frames[bot_slot].player_order,
                PHYSICAL_PORTS,
            ))
        for bot_slot, view in zip(ordered_slots[1:], physical_views[1:]):
            mismatch = first_game_mismatch(physical_views[0], view)
            if mismatch is not None:
                field, canonical, other = mismatch
                self._logger.warning(
                    'discordbot.observation_mismatch session=%s frame=%s '
                    'canonical_slot=%s other_slot=%s field=%s canonical=%r other=%r',
                    self.session_id, frame, ordered_slots[0], bot_slot,
                    field, canonical, other)

    def _report_timing(self, frame: int) -> None:
        samples = np.asarray(self._timings, dtype=np.float64) * 1000
        self._timings.clear()

        def summary(column: int) -> tuple[float, float, float]:
            values = samples[:, column]
            return (
                float(np.mean(values)),
                float(np.percentile(values, 95)),
                float(np.max(values)),
            )

        self._logger.info(
            'discordbot.frame_timing session=%s frame=%s samples=%s '
            'collect_release_mean_p95_max_ms=%s '
            'submit_mean_p95_max_ms=%s cycle_mean_p95_max_ms=%s '
            'inference_mean_p95_max_ms=%s',
            self.session_id, frame, len(samples),
            summary(0), summary(1), summary(2), summary(3))

    def _set_terminal_error(
        self,
        code: ErrorCode,
        user_message: str,
        detail: str,
    ) -> None:
        error = SessionError(code, user_message, detail)
        with self._state_lock:
            self._last_error = error
            if self._terminal_error is None:
                self._terminal_error = error

    def _stop_workers(self, clear: bool = True) -> None:
        with self._worker_stop_lock:
            self._log_netplay_events()
            workers = list(self._workers.values())
            if workers:
                try:
                    refs = [worker.stop.remote() for worker in workers]
                    ray.get(refs, timeout=10)
                except Exception:
                    if not self._stop_requested.is_set():
                        self._logger.exception(
                            'Failed to stop Dolphin workers cleanly')
                finally:
                    for worker in workers:
                        ray.kill(worker, no_restart=True)
            # libmelee starts each Dolphin in its own process group. A dead
            # Ray worker cannot stop it; retain process identities for escalation.
            for process in self._dolphin_processes.values():
                try:
                    if process.is_running() and os.getpgid(process.pid) == process.pid:
                        os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self._dolphin_processes.clear()
            if clear:
                self._workers.clear()

    def _cleanup(self) -> None:
        with self._lifecycle_lock:
            if self._cleaned:
                return
            self._cleaned = True
            self._stop_requested.set()
            self._stop_workers()
            pending = self._pending_policy
            current = self._current_policy
            self._pending_policy = None
            self._pending_policy_request = None
            self._pending_model_preparing = False
            self._current_policy = None
            if pending is not None:
                self._unregister_policy(pending)
            if current is not None:
                self._unregister_policy(current)
            for reference in self._retired_policy_refs:
                try:
                    ray.get(reference)
                except Exception:
                    self._logger.exception('Retired policy cleanup failed')
            self._retired_policy_refs.clear()
            if self._exchange is not None:
                self._exchange.close(unlink=True)
                self._exchange = None
            with self._state_lock:
                self._pending_waits.clear()
            for handler in self._logger.handlers:
                handler.flush()


RemoteSessionRuntime = ray.remote(
    num_cpus=0.25,
    num_gpus=0,
    max_concurrency=4,
)(SessionRuntime)
