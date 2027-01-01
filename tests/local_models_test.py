"""Offline tests of the portable player's model cache."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from slippi_ai import local_models


class LocalModelsTest(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.folder = Path(tmp.name)
    self.path = self.folder / 'demo.onnx'
    self.content = b'example model'
    self.entry = dict(name='Demo', url='https://www.dropbox.com/scl/fi/id/demo.onnx?dl=1',
                      size=len(self.content), sha256=hashlib.sha256(self.content).hexdigest(),
                      characters=['fox', 'sheik'])
    self.catalog = json.dumps({'demo': self.entry}).encode()
    self.model = local_models.parse_catalog(self.catalog)['demo']
    self.download = self.enterContext(mock.patch('urllib.request.urlopen'))

  def test_roster_preview_and_offline_cache(self):
    self.download.return_value = io.BytesIO(self.catalog)
    models = local_models.refresh_catalog(self.folder)
    self.assertEqual(models['demo'].characters, ('fox', 'sheik'))
    self.assertFalse(self.path.exists())
    self.assertEqual(models, local_models.cached_catalog(self.folder))
    self.download.assert_called_once()

  def test_bad_update_preserves_valid_catalog(self):
    (self.folder / 'models.json').write_bytes(self.catalog)
    for bad in [b'{}', b'<html>', b'x' * (local_models.MAX_CATALOG+1),
                json.dumps({'../escape': self.entry}).encode(),
                json.dumps({'demo': dict(self.entry, url='file:///tmp/fake')}).encode(),
                json.dumps({'demo': dict(self.entry, characters=[])}).encode()]:
      self.download.return_value = io.BytesIO(bad)
      with self.assertRaises(ValueError):
        local_models.refresh_catalog(self.folder)
      self.assertEqual(local_models.cached_catalog(self.folder), {'demo': self.model})

  def test_download_then_reuse_offline(self):
    self.download.return_value = io.BytesIO(self.content)
    progress = []
    result = local_models.fetch(self.model, self.folder, lambda n, total: progress.append((n, total)))
    self.assertEqual(self.path, result)
    self.assertEqual(result.read_bytes(), self.content)
    self.assertEqual(progress[-1], (len(self.content), len(self.content)))
    self.assertEqual(local_models.fetch(self.model, self.folder), result)
    self.download.assert_called_once()

  def test_detects_same_size_corruption(self):
    self.path.write_bytes(b'x' * len(self.content))
    self.download.return_value = io.BytesIO(self.content)
    self.assertEqual(local_models.fetch(self.model, self.folder).read_bytes(), self.content)
    self.download.assert_called_once()

  def test_bad_download_never_replaces_file(self):
    self.path.write_bytes(b'old')
    for bad in (b'', b'html', b'x' * len(self.content), self.content + b'x'):
      self.download.return_value = io.BytesIO(bad)
      with self.assertRaises(ValueError):
        local_models.fetch(self.model, self.folder)
      self.assertEqual(self.path.read_bytes(), b'old')
      self.assertEqual(list(self.folder.iterdir()), [self.path])

  def test_cancel_removes_partial_file(self):
    self.download.return_value = io.BytesIO(self.content)

    def cancel(received, total):
      if received:
        raise InterruptedError()

    with self.assertRaises(InterruptedError):
      local_models.fetch(self.model, self.folder, cancel)
    self.assertFalse(list(self.folder.iterdir()))


if __name__ == '__main__':
  unittest.main()
