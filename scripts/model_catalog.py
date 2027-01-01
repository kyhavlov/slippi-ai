"""Add or refresh one ONNX release in the publisher's local copy of models.json."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

from slippi_ai.local_models import parse_catalog
from slippi_ai.onnx_policy import model_config, session


def update(catalog, path, key, name, link):
  url = urlsplit(link)
  query = parse_qs(url.query)
  download = urlunsplit((url.scheme, url.netloc, url.path,
                         urlencode({'rlkey': query['rlkey'][0], 'dl': 1}), ''))
  entries = json.loads(catalog.read_bytes()) if catalog.exists() else {}
  with path.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
  entries[key] = dict(name=name, url=download, size=path.stat().st_size, sha256=digest,
                      characters=model_config(session(path, 'cpu'))['characters'])
  data = (json.dumps(entries, indent=2, ensure_ascii=False) + '\n').encode()
  parse_catalog(data)
  catalog.write_bytes(data)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('catalog', type=Path)
  parser.add_argument('path', type=Path)
  parser.add_argument('key', help='Unique lowercase ID, e.g. experiment_10k')
  parser.add_argument('name', help='Label to show in the model picker')
  parser.add_argument('link', help='Dropbox view link for this file')
  args = parser.parse_args()
  update(**vars(args))
