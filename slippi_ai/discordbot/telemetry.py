"""Structured event journal, cached snapshots, and incident capture."""

from __future__ import annotations

from collections import deque
import dataclasses
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Iterable, Optional
import uuid

from slippi_ai.discordbot.domain import (
    ServiceSnapshot,
    SessionEvent,
    SessionSnapshot,
    to_jsonable,
    utc_now_text,
)


@dataclasses.dataclass
class _CaptureJob:
    path: Path
    manifest: dict[str, Any]
    complete: threading.Event = dataclasses.field(
        default_factory=threading.Event)
    error: Optional[BaseException] = None


def _capture_log(source: Path, target: Path, limit: int) -> dict[str, Any]:
    info = {'source': str(source), 'captured': False}
    try:
        with source.open('rb') as source_file:
            source_file.seek(0, 2)
            size = source_file.tell()
            source_file.seek(max(0, size - limit))
            tail = source_file.read()
        target.write_bytes(tail)
        info.update({
            'captured': True,
            'path': target.name,
            'source_bytes': size,
            'captured_bytes': len(tail),
        })
    except Exception as exc:
        info['error'] = str(exc)
    return info


class Telemetry:
    def __init__(
        self,
        runtime_dir: Path,
        log_dir: Path,
        incident_dir: Path,
        config_hash: str,
        ring_size: int = 4096,
    ):
        self.runtime_dir = runtime_dir
        self.log_dir = log_dir
        self.incident_dir = incident_dir
        self.config_hash = config_hash
        for directory in (runtime_dir, log_dir, incident_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.journal_path = log_dir / 'events.jsonl'
        self.snapshot_path = runtime_dir / 'status.json'
        self._lock = threading.RLock()
        self._sequence = 0
        self._events: deque[SessionEvent] = deque(maxlen=ring_size)
        self._write_condition = threading.Condition()
        self._pending_events: deque[str] = deque()
        self._pending_snapshot: Optional[str] = None
        self._pending_captures: deque[_CaptureJob] = deque()
        self._closing = False
        self._closed = False
        self._writer = threading.Thread(
            target=self._write_loop,
            name='discordbot-telemetry-writer',
            daemon=True,
        )
        self._writer.start()

    def emit(
        self,
        event_type: str,
        session_id: Optional[str] = None,
        **fields: Any,
    ) -> SessionEvent:
        with self._lock:
            self._sequence += 1
            event = SessionEvent(
                sequence=self._sequence,
                event_type=event_type,
                wall_time_utc=utc_now_text(),
                monotonic_s=time.monotonic(),
                session_id=session_id,
                fields=fields,
            )
            self._events.append(event)
            payload = json.dumps(to_jsonable(event), sort_keys=True)
        with self._write_condition:
            self._require_open()
            self._pending_events.append(payload)
            self._write_condition.notify()
        logging.info('discordbot.event %s', payload)
        return event

    def write_snapshot(self, snapshot: ServiceSnapshot) -> None:
        payload = json.dumps(
            to_jsonable(snapshot), sort_keys=True, indent=2) + '\n'
        with self._write_condition:
            self._require_open()
            self._pending_snapshot = payload
            self._write_condition.notify()

    def events(
        self,
        session_id: Optional[str] = None,
        limit: int = 200,
    ) -> list[SessionEvent]:
        with self._lock:
            values: Iterable[SessionEvent] = tuple(self._events)
        if session_id is not None:
            values = [event for event in values if event.session_id == session_id]
        return list(values)[-max(1, int(limit)):]

    def capture(
        self,
        snapshot: SessionSnapshot,
        service_snapshot: ServiceSnapshot,
        wait: bool = True,
        timeout_s: float = 10.0,
    ) -> Path:
        directory = self.incident_dir / (
            f'{snapshot.session_id}-{int(time.time())}-{uuid.uuid4().hex[:8]}')
        manifest = {
            'captured_at_utc': utc_now_text(),
            'config_hash': self.config_hash,
            'session': to_jsonable(snapshot),
            'service': to_jsonable(service_snapshot),
            'events': to_jsonable(self.events(snapshot.session_id, limit=1000)),
        }
        self.emit(
            'incident_captured', snapshot.session_id, path=str(directory))
        job = _CaptureJob(
            directory,
            manifest,
        )
        with self._write_condition:
            self._require_open()
            self._pending_captures.append(job)
            self._write_condition.notify()
        if wait:
            if not job.complete.wait(timeout=max(0.1, float(timeout_s))):
                raise TimeoutError(
                    f'Timed out writing incident capture {directory}.')
            if job.error is not None:
                raise RuntimeError(
                    f'Failed to write incident capture {directory}.') from job.error
        return directory

    def close(self) -> None:
        with self._write_condition:
            if self._closed:
                return
            self._closing = True
            self._write_condition.notify()
        self._writer.join(timeout=15)
        if self._writer.is_alive():
            raise RuntimeError('Telemetry writer did not stop within 15 seconds.')
        with self._write_condition:
            self._closed = True

    def _require_open(self) -> None:
        if self._closing or self._closed:
            raise RuntimeError('Telemetry is already closing.')

    def _write_loop(self) -> None:
        while True:
            with self._write_condition:
                while (
                    not self._pending_events
                    and self._pending_snapshot is None
                    and not self._pending_captures
                    and not self._closing
                ):
                    self._write_condition.wait()
                if (
                    self._closing
                    and not self._pending_events
                    and self._pending_snapshot is None
                    and not self._pending_captures
                ):
                    return
                events = tuple(self._pending_events)
                self._pending_events.clear()
                snapshot = self._pending_snapshot
                self._pending_snapshot = None
                captures = tuple(self._pending_captures)
                self._pending_captures.clear()

            if events:
                try:
                    with self.journal_path.open('a', encoding='utf-8') as journal:
                        journal.write('\n'.join(events) + '\n')
                except Exception:
                    logging.exception('Failed to write Discordbot event journal')
            if snapshot is not None:
                try:
                    temporary = self.snapshot_path.with_suffix('.json.tmp')
                    temporary.write_text(snapshot, encoding='utf-8')
                    temporary.replace(self.snapshot_path)
                except Exception:
                    logging.exception('Failed to write Discordbot status snapshot')
            for job in captures:
                try:
                    job.path.mkdir(parents=True, exist_ok=False)
                    dolphin_logs = []
                    runtime_log = job.manifest['session'].get('runtime_log_path')
                    if runtime_log:
                        job.manifest['runtime_log'] = _capture_log(
                            Path(runtime_log), job.path / 'session-runtime.log',
                            512 * 1024)
                    for worker in job.manifest['session'].get('workers', []):
                        source_value = worker.get('dolphin_log_path')
                        if not source_value:
                            continue
                        target = job.path / (
                            f'dolphin-bot-{worker["bot_slot"]}.log')
                        log_info = _capture_log(Path(source_value), target, 256 * 1024)
                        log_info['bot_slot'] = worker['bot_slot']
                        dolphin_logs.append(log_info)
                    job.manifest['dolphin_logs'] = dolphin_logs
                    (job.path / 'incident.json').write_text(
                        json.dumps(
                            job.manifest, sort_keys=True, indent=2) + '\n',
                        encoding='utf-8')
                except BaseException as exc:
                    job.error = exc
                    logging.exception(
                        'Failed to write Discordbot incident capture: %s',
                        job.path)
                finally:
                    job.complete.set()
