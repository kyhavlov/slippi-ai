"""Cross-thread controls for one launcher-owned Dolphin session."""
import logging
import os
import queue
import signal
import threading


class LocalSession:
  def __init__(self):
    self.stopped = threading.Event()
    self.changes = queue.SimpleQueue()
    self._lock = threading.Lock()
    self._process = None
    self._receiver_stop = None

  def attach(self, process, receiver_stop=None):
    with self._lock:
      self._process = process
      self._receiver_stop = receiver_stop
      if self.stopped.is_set():
        self._interrupt()
        return

    if receiver_stop is not None:
      # A paused game and a closed emulator can both go silent. Only an
      # actual process exit should wake the blocked frame reader here.
      def watch_exit():
        process.wait()
        receiver_stop.set()

      threading.Thread(target=watch_exit, name='DolphinExit', daemon=True).start()

  def stop(self):
    with self._lock:
      self.stopped.set()
      self._interrupt()

  def _interrupt(self):
    # Don't depend on another console.step() to close a paused/hung emulator.
    # libmelee owns controller teardown and temporary session files.
    # Wake the receiver too. Its pipe may be waiting on a paused game.
    if self._receiver_stop is not None:
      self._receiver_stop.set()
      self._receiver_stop = None
    process, self._process = self._process, None
    if process is None or process.poll() is not None:
      return
    try:
      # libmelee starts a dedicated POSIX session (including AppImage helpers).
      if os.name == 'posix' and os.getpgid(process.pid) == process.pid:
        os.killpg(process.pid, signal.SIGKILL)
      else:
        process.kill()
    except ProcessLookupError:
      pass  # Dolphin closed first.
    except OSError:
      logging.exception('Unable to interrupt Dolphin. Waiting for normal teardown.')

  def pending_picks(self):
    # Several changes can accumulate while playing. Only move each coin once.
    picks = {}
    while True:
      try:
        port, character = self.changes.get_nowait()
      except queue.Empty:
        return picks
      picks[port] = character
