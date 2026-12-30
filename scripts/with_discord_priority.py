"""Pause a local workload while the Discordbot reports active sessions.

The workload and its multiprocessing workers share a dedicated process group.
SIGSTOP pauses that group without discarding model, optimizer, or simulator state.
The monitor remains outside the group so it can resume it when the bot is idle.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request


def active_sessions(url: str, timeout: float) -> int:
  with urllib.request.urlopen(url, timeout=timeout) as response:
    payload = response.read(4097)
  if len(payload) > 4096:
    raise ValueError('Activity response exceeds 4096 bytes')
  value = json.loads(payload)['active_sessions']
  if type(value) is not int or value < 0:
    raise ValueError('active_sessions must be a nonnegative integer')
  return value


def signal_group(process: subprocess.Popen, sig: signal.Signals) -> None:
  try:
    os.killpg(process.pid, sig)
  except ProcessLookupError:
    pass


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--status-url', default='http://127.0.0.1:8765/activity')
  parser.add_argument('--poll-interval', type=float, default=0.1)
  parser.add_argument('--request-timeout', type=float, default=0.5)
  parser.add_argument('--shutdown-timeout', type=float, default=10)
  parser.add_argument('--log-jsonl', help='Optional pause/resume timing log')
  parser.add_argument('command', nargs=argparse.REMAINDER)
  args = parser.parse_args(argv)
  command = args.command
  if command[:1] == ['--']:
    command = command[1:]
  if not command:
    parser.error('A workload command is required after --')
  if min(args.poll_interval, args.request_timeout, args.shutdown_timeout) <= 0:
    parser.error('Polling, request, and shutdown intervals must be positive')

  stop = threading.Event()
  received_signal = 0

  def interrupted(sig, frame):
    nonlocal received_signal
    received_signal = sig
    stop.set()

  for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, interrupted)

  started = time.monotonic()
  log = open(args.log_jsonl, 'a', buffering=1) if args.log_jsonl else None

  def event(name, **fields):
    record = dict(event=name, time=time.time(), elapsed=time.monotonic() - started,
                  **fields)
    line = json.dumps(record)
    print(f'discord_priority {line}', file=sys.stderr, flush=True)
    if log is not None:
      log.write(line + '\n')

  process = None
  paused_at = None
  paused_seconds = 0.0
  running_since = None
  state = None
  try:
    while not stop.is_set():
      if process is not None and process.poll() is not None:
        break
      try:
        count = active_sessions(args.status_url, args.request_timeout)
        blocked = count > 0
        reason = f'{count} active sessions' if blocked else 'idle'
      except (OSError, ValueError, KeyError, TypeError) as exc:
        blocked = False
        reason = f'activity unavailable: {exc}'

      if blocked:
        if process is not None and paused_at is None:
          signal_group(process, signal.SIGSTOP)
          paused_at = time.monotonic()
        if state != 'paused':
          event('paused' if process is not None else 'waiting', reason=reason)
        state = 'paused'
      else:
        if process is None:
          process = subprocess.Popen(command, start_new_session=True)
          running_since = time.monotonic()
          event('started', pid=process.pid, reason=reason)
        elif paused_at is not None:
          duration = time.monotonic() - paused_at
          paused_seconds += duration
          paused_at = None
          signal_group(process, signal.SIGCONT)
          event('resumed', paused_seconds=duration, reason=reason)
        state = 'running'
      stop.wait(args.poll_interval)
  finally:
    if process is not None:
      signal_group(process, signal.SIGTERM)
      signal_group(process, signal.SIGCONT)
      try:
        process.wait(timeout=args.shutdown_timeout)
      except subprocess.TimeoutExpired:
        signal_group(process, signal.SIGKILL)
        process.wait()
      if paused_at is not None:
        paused_seconds += time.monotonic() - paused_at
      wall_seconds = time.monotonic() - running_since
      event('finished', returncode=process.returncode,
            wall_seconds=wall_seconds, paused_seconds=paused_seconds,
            active_seconds=wall_seconds - paused_seconds)
    if log is not None:
      log.close()
  if received_signal:
    return 128 + received_signal
  return process.returncode if process.returncode >= 0 else 128 - process.returncode


if __name__ == '__main__':
  sys.exit(main())
