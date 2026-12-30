"""Create a blind comparison and an atlas using the pilot viewer's offline replay bundle."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from data import CATEGORIES, LABELS, NAMES, STRIDE
from pack import encode

from inputs import HISTORY, indices
from stats import code

# Short names only describe the experimental differences.
MODELS = {
  'hybrid:parent': 'Coarse · 16',
  'hybrid': 'Coarse × detail · 16 × 4',
  'time2-self': 'Two halves · 64',
  'time2-self32': 'Two halves · 32',
  'time2-self16': 'Two halves · 16',
  'time2-self8': 'Two halves · 8',
  'time2-full': 'Two halves + relative · 64',
  'time3-self': 'Three thirds · 64',
  'time1-self': 'Pooled focal · 64',
  'time1-full': 'Pooled relative · 64',
  'time1-self32': 'Pooled focal · 32',
  'time1-self16': 'Pooled focal · 16',
  'time1-self8': 'Pooled focal · 8',
  'time1-last': 'Pooled + initial spacing',
  'ordered-self': 'Ordered focal · 64',
  'compact64': 'Pooled focal · 50% context',
  'balance-full64': 'Shift consistency · 64',
  'mix42-64': 'Half context · 64',
  'weight65': 'Action emphasis · 64',
  'ctx64': 'Full context · 64',
  'w42k64': 'Window only · 64',
  'w42k32': 'Window only · 32',
  'w42k16': 'Window only · 16',
  'w42k8': 'Window only · 8',
  'w42k64:merged': 'Merged · 64 → 16',
  'km42-64': 'K-means · 64',
  'actions': 'Actions alone · 64',
  'ctx24-64': 'Short · 24f',
  'ctx66-64': 'Long · 66f',
  'ctx90-64': 'Long · 90f',
}
PAIRS = [
  ('w42k16', 'w42k64'),
  ('w42k64', 'ctx64'),
  ('time1-self', 'w42k64'),
  ('time1-self', 'time1-full'),
  ('time1-self', 'hybrid'),
  ('hybrid:parent', 'w42k16'),
  ('time1-self', 'ordered-self'),
  ('time1-self32', 'time1-self'),
  ('time2-self', 'time1-self'),
  ('time2-self', 'time2-full'),
]


def blind(codes, game, fighter):
  # Uniform reference anchors. Two distinct alternative games. Both candidates
  # must have the same fighter, different from the reference. Sample disagreements.
  rng = np.random.default_rng(219945)
  pool = {}
  for m, z in codes.items():
    if not any(m in pair for pair in PAIRS):
      continue
    for c in np.unique(z):
      pool[m, c] = np.flatnonzero(z == c)
  used = set()

  def draw(a, b):
    for _ in range(4000):
      i = int(rng.integers(len(game)))
      if i in used:
        continue

      def options(x, y):
        idx = pool[x, codes[x][i]]
        return idx[
          (game[idx] != game[i]) & (fighter[idx] != fighter[i]) & (codes[y][idx] != codes[y][i])
        ]

      ai = options(a, b)
      bi = options(b, a)
      possible = np.intersect1d(fighter[ai], fighter[bi])
      if not len(possible):
        continue
      ch = rng.choice(possible)
      j = int(rng.choice(ai[fighter[ai] == ch]))
      ok = bi[(fighter[bi] == ch) & (game[bi] != game[j])]
      if not len(ok):
        continue
      k = int(rng.choice(ok))
      if j in used or k in used:
        continue
      used.update((i, j, k))
      return dict(ids=[i, j, k], models=[a, b])
    raise ValueError((a, b))

  rounds = 20
  order = [rng.permutation(rounds) for _ in PAIRS]
  triples = []
  for t in range(rounds):
    for p in rng.permutation(len(PAIRS)):
      left, right = PAIRS[p]
      if order[p][t] % 2:
        left, right = right, left
      triples.append(dict(**draw(left, right), pair=int(p)))
  return triples


def objects(data, s, seq, first, model, z, w):
  x = data[s]
  y = data[s + w - 1]
  sign = np.where(x[:, 9] == 0, 2 * x[:, 5] - 1, np.sign(x[:, 9]))
  shift = np.stack([(y[:, 0] - x[:, 0]) * sign, y[:, 1] - x[:, 1], abs(y[:, 9]) - abs(x[:, 9])], 1)
  rng = np.random.default_rng(8801)
  rows = []
  for c in range(z.max() + 1):
    ix = np.flatnonzero(z == c)
    if not len(ix):
      rows.append(None)
      continue
    action = data[s[ix, None] + np.arange(w), 7].astype(np.int32)
    p = np.bincount(action.ravel(), minlength=len(LABELS)) / action.size
    chars = {NAMES[j]: int(n) for j, n in enumerate(np.bincount(x[ix, 8].astype(int))) if n}
    clips = []
    for i in rng.permutation(ix):
      if any(
        seq[i] // 2 == seq[a] // 2
        and abs((i - first[seq[i]]) - (a - first[seq[a]])) * STRIDE < w + 96
        for a in clips
      ):
        continue
      clips.append(int(i))
      if len(clips) >= 20:
        break
    assert clips
    rows.append(
      dict(
        count=len(ix),
        actions=[(LABELS[i], round(p[i] * 100, 1)) for i in p.argsort()[::-1][:4]],
        chars=chars,
        examples=clips,
        delta=np.median(shift[ix], 0).round(2).tolist(),
        ground=round(float(data[s[ix, None] + np.arange(w), 4].mean() * 100), 1),
      )
    )
  return dict(label=MODELS[model], w=w, codes=rows, raw=base64.b64encode(z.astype('u1')).decode())


def chunk(x):
  a = np.asarray(x, dtype='<f4')
  return base64.b64encode(a.tobytes()).decode()


def build(old, output):
  data = np.load('rows.npy', mmap_mode='r')
  s, o, game = indices('test')
  records = [v for v in json.loads(Path('sequences.json').read_text()) if v['split'] == 'test']
  seq = np.searchsorted([q['offset'] for q in records], s, side='right') - 1
  first = np.unique(seq, return_index=True)[1]
  fighter = data[s, 8].astype(int)
  for j, x in enumerate(records):
    x['size'] = int((seq == j).sum())
    assert np.all(s[seq == j] == x['offset'] + HISTORY + STRIDE * np.arange(x['size']))
    assert np.all(game[seq == j] == j // 2)
  old_db = json.loads((old / 'review.json').read_text())
  for x, y in zip(records, old_db['sequences'], strict=True):
    assert all(x[k] == y[k] for k in ('length', 'chars', 'side', 'stage'))
    y['count'] = x['size']
  codes = {m: code(m, 'test') for m in MODELS}
  models = {}
  for name, z in codes.items():
    spec = json.loads((Path('models') / name.split(':')[0] / 'run.json').read_text())['spec']
    models[name] = objects(data, s, seq, first, name, z, spec['w'])
    print(name, len(models[name]['codes']), flush=True)
  triples = blind(codes, game, fighter)
  sign = np.where(data[s, 9] == 0, 2 * data[s, 5] - 1, np.sign(data[s, 9]))

  # Match nearby starts without consulting future trajectories, outcomes or labels.
  def vec(t):
    r = data[t]
    return [
      r[:, 0] * sign / 28,
      r[:, 1] / 16,
      r[:, 2] * sign / 1.8,
      r[:, 3] / 2,
      r[:, 4],
      r[:, 7],
      r[:, 8],
    ]

  features = np.column_stack(vec(s) + vec(o) + [abs(data[s, 9]) / 18, data[s, 10] / 15])
  obj = dict(
    models=models,
    labels=LABELS,
    groups=CATEGORIES.tolist(),
    names=NAMES,
    sequences=old_db['sequences'],
    pairs=PAIRS,
    trials=triples,
    features=chunk(features),
  )
  Path('manifest.json').write_text(
    json.dumps(
      {**obj, 'features': None, 'models': {m: {**v, 'raw': None} for m, v in models.items()}},
      separators=(',', ':'),
    )
  )
  source = (old / 'intent_review.html').read_text()

  def between(a, b):
    return source.split(a, 1)[1].split(b, 1)[0]

  embed = source.index('<script type="application/octet-stream" id="results">')
  header = source[:embed]
  styles = between('<style>', '</style>')
  scripts = source[
    source.index('</script>', embed) : source.index('<script type="module">\nconst $ =', embed)
  ]
  template = Path(__file__).with_name('compare.html').read_text()
  build_fn = source[
    source.index('function build(){', source.index('<script type="module">\nconst $ =', embed)) :
  ]
  build_fn = build_fn.split('function draw(){', 1)[0]
  page = template.replace('<!--BASE-->', styles).replace('<!--BUILD-->', build_fn)
  page = page.replace('<!--CREDITS-->', between('<details><summary>Viewer credits', '</details>'))
  page = page.replace(
    '<!--BUNDLE-->',
    header[header.index('<script>\nfunction bytes(id)') :]
    + '<script type="application/octet-stream" id="results">'
    + encode(obj)
    + scripts,
  )
  output.write_text(page)
  print(output, output.stat().st_size)


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('pilot', type=Path)
  build(p.parse_args().pilot, Path('compare.html'))
