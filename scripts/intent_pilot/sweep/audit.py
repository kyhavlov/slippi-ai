"""Check example IDs, disjoint splits, ordered timing and trial balance against source records."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from gallery import MODELS, PAIRS
from inputs import HISTORY, indices
from stats import code


def verify():
  known = json.loads(Path('sequences.json').read_text())
  fresh = json.loads(Path('../fresh/sequences.json').read_text())
  for field in ['rid', 'key']:
    assert len(set(a[field] for a in known + fresh)) == 600
  meta = json.loads(Path('manifest.json').read_text())
  s, o, g = indices('test')
  r = np.load('rows.npy', mmap_mode='r')
  assert np.allclose(r[o, 0] - r[s, 0], r[s, 9])
  assert np.allclose(r[o, 1] - r[s, 1], r[s, 10], atol=1e-4)
  chars = r[s, 8].astype(int)
  z = {name: code(name, 'test') for name in MODELS}
  seq = [v for v in known if v['split'] == 'test']
  offsets = np.cumsum([0] + [x['count'] for x in meta['sequences']])
  assert len(s) == offsets[-1]
  i = 0
  for name, model in meta['models'].items():
    for label, c in enumerate(model['codes']):
      if not c:
        continue
      assert np.sum(z[name] == label) == c['count']
      for a in c['examples']:
        pos = np.searchsorted(offsets, a, side='right') - 1
        start = HISTORY + 6 * (a - offsets[pos])
        assert s[a] == start + seq[pos]['offset'] and g[a] == pos // 2
        assert start + model['w'] <= seq[pos]['length']
        assert z[name][a] == label
        i += 1
  pairs = Counter()
  ids = set()
  for r in meta['trials']:
    a, b = r['models']
    pairs[a, b] += 1
    x, y, h = r['ids']
    assert {a, b} == set(PAIRS[r['pair']])
    assert len(set(g[[x, y, h]])) == 3 and chars[x] != chars[y] == chars[h]
    assert z[a][x] == z[a][y] != z[a][h] and z[b][x] == z[b][h] != z[b][y]
    ids.update((x, y, h))
  assert len(ids) == 3 * len(meta['trials']) and all(
    pairs[a, b] == pairs[b, a] == 10 for a, b in PAIRS
  )
  assert np.array_equal(z['hybrid'] // 4, z['hybrid:parent'])
  print(
    'verified', len(s), 'starts,', i, 'gallery examples,', len(meta['trials']), 'blind comparisons'
  )
  for model in ['time1-self', 'time2-self', 'hybrid']:
    assert np.array_equal(code(model, 'test'), z[model])


if __name__ == '__main__':
  verify()
