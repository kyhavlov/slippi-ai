import http.server
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest


class DiscordPriorityTest(unittest.TestCase):
  def test_wait_pause_resume_endpoint_failure_and_cleanup(self):
    class Activity(http.server.BaseHTTPRequestHandler):
      active = 1
      fail = False

      def do_GET(self):
        self.send_response(503 if self.fail else 200)
        self.end_headers()
        self.wfile.write(json.dumps({'active_sessions': self.active}).encode())

      def log_message(self, *args):
        pass

    def until(predicate):
      deadline = time.monotonic() + 5
      while not predicate():
        if time.monotonic() >= deadline:
          self.fail('Timed out waiting for workload state')
        time.sleep(0.01)

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Activity)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
      with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        beats = root / 'beats'
        events = root / 'events.jsonl'
        pid_file = root / 'child.pid'
        # The grandchild exercises process-group suspension, not just the parent.
        worker = (
            'import os, pathlib, sys, time\n'
            'pathlib.Path(sys.argv[2]).write_text(str(os.getpid()))\n'
            'while True:\n'
            '  with open(sys.argv[1], "a") as f: f.write(".")\n'
            '  time.sleep(0.01)\n')
        parent = (
            'import subprocess, sys\n'
            'subprocess.run([sys.executable, "-c", *sys.argv[1:]], check=True)\n')
        command = [
            sys.executable, 'scripts/with_discord_priority.py',
            '--status-url', f'http://127.0.0.1:{server.server_port}/activity',
            '--poll-interval', '0.02', '--log-jsonl', str(events), '--',
            sys.executable, '-c', parent, worker, str(beats), str(pid_file),
        ]
        with (root / 'output.log').open('w') as output:
          process = subprocess.Popen(command, stdout=output, stderr=output)
          try:
            def records():
              if not events.exists():
                return []
              return [json.loads(line) for line in events.read_text().splitlines()]

            until(lambda: any(r['event'] == 'waiting' for r in records()))
            self.assertFalse(beats.exists())
            Activity.active = 0
            until(lambda: beats.exists() and beats.stat().st_size > 2)
            for failure in (False, True):
              Activity.fail = failure
              Activity.active = 0 if failure else 1
              expected_pauses = 2 if failure else 1
              until(lambda: sum(r['event'] == 'paused' for r in records())
                    == expected_pauses)
              time.sleep(0.05)
              size = beats.stat().st_size
              time.sleep(0.08)
              self.assertEqual(beats.stat().st_size, size)
              Activity.fail = False
              Activity.active = 0
              until(lambda: beats.stat().st_size > size)
            # Shutdown must also work while the workload is stopped.
            Activity.active = 1
            until(lambda: sum(r['event'] == 'paused' for r in records()) == 3)
          finally:
            process.terminate()
            process.wait(timeout=15)
          self.assertEqual(process.returncode, 143)
          final = records()[-1]
          self.assertEqual(final['event'], 'finished')
          self.assertGreater(final['paused_seconds'], 0)
          size = beats.stat().st_size
          time.sleep(0.05)
          self.assertEqual(beats.stat().st_size, size)
          pid = int(pid_file.read_text())
          stat = Path(f'/proc/{pid}/stat')
          self.assertTrue(not stat.exists() or stat.read_text().split()[2] == 'Z')
    finally:
      server.shutdown()
      server.server_close()
      thread.join()


if __name__ == '__main__':
  unittest.main()
