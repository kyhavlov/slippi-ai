"""Small, quiet Ray runtime owned by Discordbot."""

import os
from pathlib import Path
import shutil

import ray


_OWNER_FILE = '.discordbot-owner'
_MAX_LOG_BYTES = 8 * 1024 * 1024


def prune_ray_sessions(directory: Path) -> None:
    """Retain the two newest stopped sessions; leave live/foreign sessions alone."""
    stopped = []
    for session in sorted(directory.glob('session_*'), reverse=True):
        marker = session / _OWNER_FILE
        if session.is_symlink() or not session.is_dir() or not marker.is_file():
            continue
        try:
            pid = int(marker.read_text())
            if pid <= 0:
                continue
            os.kill(pid, 0)
        except ProcessLookupError:
            stopped.append(session)
        except (OSError, ValueError):
            continue
    for session in stopped[2:]:
        shutil.rmtree(session)


def maintain_ray_logs(directory: Path) -> None:
    """Bound raw worker streams, which Ray 2.x does not rotate itself."""
    for session in directory.glob('session_*'):
        marker = session / _OWNER_FILE
        if session.is_symlink() or not marker.is_file():
            continue
        if marker.read_text() != str(os.getpid()):
            continue
        for path in (session / 'logs').glob('worker-*'):
            if path.suffix not in ('.out', '.err') or path.is_symlink():
                continue
            with path.open('r+b') as stream:
                size = stream.seek(0, 2)
                if size <= _MAX_LOG_BYTES:
                    continue
                stream.seek(size - _MAX_LOG_BYTES)
                tail = stream.read(_MAX_LOG_BYTES)
                previous = path.with_name(path.name + '.1')
                if previous.exists():
                    previous.replace(path.with_name(path.name + '.2'))
                previous.write_bytes(tail)
                # Ray opens worker streams with O_APPEND, so writers resume at
                # the new EOF. As with logrotate copytruncate, concurrent lines
                # can be lost during this diagnostic-only rollover.
                stream.truncate(0)


def start_ray(directory: Path):
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    prune_ray_sessions(directory)
    os.environ.setdefault('RAY_BACKEND_LOG_LEVEL', 'warning')
    os.environ.setdefault('RAY_ROTATION_MAX_BYTES', str(_MAX_LOG_BYTES))
    os.environ.setdefault('RAY_ROTATION_BACKUP_COUNT', '2')
    context = ray.init(
        address='local',
        num_cpus=8,
        include_dashboard=False,
        # Keep worker output in bounded files. Ray's live log forwarder does
        # not reset its read offsets after copytruncate in Ray 2.42.
        log_to_driver=False,
        _temp_dir=str(directory),
        _system_config={
            'prestart_worker_first_driver': False,
            'event_stats': False,
            'event_stats_print_interval_ms': -1,
            'task_events_report_interval_ms': 0,
        },
    )
    try:
        session = Path(context.address_info['session_dir'])
        (session / _OWNER_FILE).write_text(str(os.getpid()))
    except Exception:
        ray.shutdown()
        raise
    return context
