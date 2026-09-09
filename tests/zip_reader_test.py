import gzip
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

from slippi_db import utils


class ZipReaderTest(unittest.TestCase):
  def tearDown(self):
    utils._zip_reader.cache_clear()

  def test_literal_member_names_and_gzip(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'replays.zip'
      with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('é/[1]*.slp', b'literal replay')
        archive.writestr('é/1-extra.slp', b'another replay')
        archive.writestr('game.slp.gz', gzip.compress(b'gzip replay'))
      self.assertEqual(utils.ZipFile(str(path), 'é/[1]*.slp').read(), b'literal replay')
      self.assertEqual(utils.ZipFile(str(path), 'game.slp.gz').read(), b'gzip replay')
      with self.assertRaises(utils.FileReadException):
        utils.ZipFile(str(path), 'missing.slp').read()

  def test_archive_index_is_reused_and_rotated(self):
    with tempfile.TemporaryDirectory() as directory:
      paths = [Path(directory) / f'{i}.zip' for i in range(2)]
      for i, path in enumerate(paths):
        with zipfile.ZipFile(path, 'w') as archive:
          archive.writestr('game.slp', bytes([i]))
      with mock.patch.object(utils.zipfile, 'ZipFile', wraps=zipfile.ZipFile) as opened:
        for _ in range(3):
          self.assertEqual(utils.ZipFile(str(paths[0]), 'game.slp').read(), b'\x00')
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(utils.ZipFile(str(paths[1]), 'game.slp').read(), b'\x01')
        self.assertEqual(opened.call_count, 2)


if __name__ == '__main__':
  unittest.main()
