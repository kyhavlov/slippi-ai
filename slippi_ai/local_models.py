"""Public model catalog and verified, offline-capable ONNX downloads."""
import dataclasses
import hashlib
import json
import logging
from pathlib import Path, PureWindowsPath
import re
import ssl
import tempfile
import urllib.request

import certifi


CATALOG_URL = ('https://www.dropbox.com/scl/fi/fcll0joe5yolk79orj9yt/models.json'
               '?rlkey=8gh0voeh84tx2w7hz5xnhh8ju&dl=1')
MAX_CATALOG = 256 * 1024


@dataclasses.dataclass(frozen=True)
class Model:
  key: str
  name: str
  url: str
  size: int
  digest: str
  characters: tuple[str, ...]


def parse_catalog(data: bytes) -> dict[str, Model]:
  if len(data) > MAX_CATALOG:
    raise ValueError('Model catalog is too large')
  entries = json.loads(data)
  if not isinstance(entries, dict) or not entries:
    raise ValueError('Invalid model catalog')
  models = {}
  names = set()
  for key, item in entries.items():
    if (not re.fullmatch('[a-z0-9_-]{1,80}', key) or PureWindowsPath(key).is_reserved()
        or not isinstance(item, dict)):
      raise ValueError('Invalid model identifier')
    name, url, size = item.get('name'), item.get('url'), item.get('size')
    digest, roster = item.get('sha256'), item.get('characters')
    if (not isinstance(name, str) or not name.strip() or not name.isprintable()
        or name in names or len(name) > 80 or name == 'Open local file…'
        or not isinstance(url, str) or not url.startswith('https://www.dropbox.com/scl/fi/')
        or type(size) is not int or not 0 < size <= 2**31
        or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest)
        or not isinstance(roster, list) or not 1 <= len(roster) <= 26
        or not all(isinstance(c, str) and re.fullmatch('[a-z]{1,16}', c) for c in roster)
        or len(set(roster)) != len(roster)):
      raise ValueError(f'Invalid catalog entry for {key}')
    names.add(name)
    models[key] = Model(key, name, url, size, digest, tuple(roster))
  return models


def cached_catalog(directory: Path) -> dict[str, Model]:
  try:
    return parse_catalog((directory / 'models.json').read_bytes())
  except FileNotFoundError:
    return {}
  except (OSError, ValueError):
    logging.exception('Invalid cached catalog')
    return {}


def refresh_catalog(directory: Path) -> dict[str, Model]:
  context = ssl.create_default_context(cafile=certifi.where())
  with urllib.request.urlopen(CATALOG_URL, timeout=8, context=context) as response:
    data = response.read(MAX_CATALOG + 1)
  models = parse_catalog(data)
  part = None
  try:
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.part', delete=False) as tmp:
      part = Path(tmp.name)
      tmp.write(data)
    part.replace(directory / 'models.json')
  except OSError:
    logging.exception('Cannot cache the model catalog')
    if part is not None:
      part.unlink(missing_ok=True)
  return models


def verified(model: Model, path: Path) -> bool:
  if not path.is_file() or path.stat().st_size != model.size:
    return False
  with path.open('rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest() == model.digest


def fetch(model: Model, directory: Path, progress=lambda received, total: None) -> Path:
  directory.mkdir(parents=True, exist_ok=True)
  path = directory / (model.key + '.onnx')
  if verified(model, path):
    return path

  progress(0, model.size)
  context = ssl.create_default_context(cafile=certifi.where())
  with urllib.request.urlopen(model.url, timeout=30, context=context) as response:
    digest = hashlib.sha256()
    received = 0
    tmp = tempfile.NamedTemporaryFile(dir=directory, suffix='.part', delete=False)
    part = Path(tmp.name)
    try:
      with tmp:
        while chunk := response.read(256 * 1024):
          received += len(chunk)
          if received > model.size:
            raise ValueError('Model download exceeded the expected size.')
          tmp.write(chunk)
          digest.update(chunk)
          progress(received, model.size)
      if received != model.size or digest.hexdigest() != model.digest:
        raise ValueError('Model download failed verification. Please retry.')
      part.replace(path)
    finally:
      part.unlink(missing_ok=True)
  return path
