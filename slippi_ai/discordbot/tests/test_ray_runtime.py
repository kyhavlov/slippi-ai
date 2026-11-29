"""Filesystem retention and append-stream rollover, without starting Discord."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from slippi_ai.discordbot.ray_runtime import maintain_ray_logs, prune_ray_sessions


class RayLogRetentionTest(unittest.TestCase):
    def test_prunes_only_old_stopped_owned_sessions(self):
        child = subprocess.Popen([sys.executable, '-c', 'pass'])
        child.wait()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index in range(5):
                session = root / f'session_{index}'
                session.mkdir()
                (session / '.discordbot-owner').write_text(str(child.pid))
            active = root / 'session_active'
            active.mkdir()
            (active / '.discordbot-owner').write_text(str(os.getpid()))
            foreign = root / 'session_foreign'
            foreign.mkdir()
            (root / 'session_link').symlink_to(root / 'session_0', target_is_directory=True)
            prune_ray_sessions(root)
            self.assertEqual(
                {path.name for path in root.iterdir()},
                {'session_3', 'session_4', 'session_active', 'session_foreign', 'session_link'})

    def test_caps_only_owned_worker_streams_and_preserves_append_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = root / 'session_current'
            logs = session / 'logs'
            logs.mkdir(parents=True)
            (session / '.discordbot-owner').write_text(str(os.getpid()))
            path = logs / 'worker-example.err'
            unrelated = logs / 'application.log'
            unrelated.write_bytes(b'preserve')
            with path.open('ab', buffering=0) as writer:
                for index in range(3):
                    tail = bytes([index]) * (8 * 1024 * 1024)
                    writer.write(b'older diagnostic data' + tail)
                    maintain_ray_logs(root)
                    self.assertEqual(path.stat().st_size, 0)
                    self.assertEqual(path.with_name(path.name + '.1').read_bytes(), tail)
                writer.write(b'after rollover\n')
            self.assertEqual(path.read_bytes(), b'after rollover\n')
            self.assertEqual(path.with_name(path.name + '.2').read_bytes(), bytes([1]) * (8 * 1024 * 1024))
            self.assertFalse(path.with_name(path.name + '.3').exists())
            self.assertEqual(unrelated.read_bytes(), b'preserve')

    def test_does_not_truncate_another_running_services_stream(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = root / 'session_other'
            logs = session / 'logs'
            logs.mkdir(parents=True)
            (session / '.discordbot-owner').write_text(str(os.getppid()))
            path = logs / 'worker-other.out'
            path.write_bytes(b'x' * (8 * 1024 * 1024 + 1))
            maintain_ray_logs(root)
            self.assertEqual(path.stat().st_size, 8 * 1024 * 1024 + 1)


if __name__ == '__main__':
    unittest.main()
