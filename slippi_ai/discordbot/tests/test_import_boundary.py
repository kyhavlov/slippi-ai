from __future__ import annotations

import subprocess
import sys
import unittest


class ImportBoundaryTest(unittest.TestCase):
    def test_main_process_import_does_not_import_tensorflow_or_jax(self):
        code = (
            'import sys; import slippi_ai.discordbot.main; '
            'assert "tensorflow" not in sys.modules; '
            'assert "jax" not in sys.modules')
        subprocess.run([sys.executable, '-c', code], check=True)


if __name__ == '__main__':
    unittest.main()
