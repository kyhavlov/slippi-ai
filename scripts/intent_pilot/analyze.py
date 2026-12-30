"""Holdout checks, code summaries and review examples. No gradients or in-game rewards."""

import json
from pathlib import Path

import numpy as np
from data import LABELS, NAMES, STRIDE, WINDOW

K = 64
MODELS = ['alone', 'pooled', 'masked', 'motion', 'vq', 'kmeans']


def smooth(distance, penalty):
  # Dynamic programming over a single player's entire game. Never cross a reset.
  prev = np.empty(distance.shape, np.uint8)
  choices = np.arange(K)
  cost = distance[0].copy()
  for i in range(1, len(distance)):
    best = cost.argmin()
    switch = cost[best] + penalty
    prev[i] = np.where(cost <= switch, choices, best)
    cost = distance[i] + np.minimum(cost, switch)
  ids = np.empty(len(distance), np.uint8)
  ids[-1] = cost.argmin()
  for i in range(len(ids) - 1, 0, -1):
    ids[i - 1] = prev[i, ids[i]]
  return ids


def analyze():
  meta = json.loads(Path('sequences.json').read_text())
  seq = [g for g in meta if g['split'] == 'test']
  test = np.load('test.npy')
  rows = np.load('rows.npy', mmap_mode='r')
  starts = np.r_[0, np.cumsum([g['count'] for g in seq])]
  assert starts[-1] == len(test)
  for n, g in enumerate(seq):
    assert np.array_equal(
      test[starts[n] : starts[n + 1]], g['offset'] + np.arange(g['count']) * STRIDE
    )
  data = dict(
    sequences=[{k: g[k] for k in ('chars', 'stage', 'side', 'count', 'length')} for g in seq],
    names=NAMES,
    models={},
  )
  for model in MODELS:
    dv = np.load(f'{model}-validation.npy')
    d = np.load(f'{model}-test.npy')
    raw = d.argmin(1)
    paired = np.partition(dv, 1, axis=1)[:, :2]
    penalty = float(np.median(paired[:, 1] - paired[:, 0]) * 1.5)
    clean = np.concatenate([smooth(d[a:b], penalty) for a, b in zip(starts, starts[1:])])

    def stats(ids):
      lengths = np.diff(np.unique(np.r_[starts, np.flatnonzero(np.diff(ids)) + 1])) * STRIDE
      return {'mean': round(float(lengths.mean()), 1), 'median': float(np.median(lengths))}

    config = dict(
      raw=raw.tolist(),
      smooth=clean.tolist(),
      penalty=penalty,
      duration=stats(raw),
      smoothed=stats(clean),
      codes=[],
    )
    print('duration', config['duration'], config['smoothed'])
    rng = np.random.default_rng(131)
    for k in range(K):
      idx = np.flatnonzero(raw == k)
      s = test[idx]
      a, b = rows[s], rows[s + WINDOW - 1]
      action = rows[s[:, None] + np.arange(WINDOW), 7].astype(int)
      freq = np.bincount(action.ravel(), minlength=len(LABELS)) / action.size
      chars, counts = np.unique(a[:, 8].astype(int), return_counts=True)
      dx = (b[:, 0] - a[:, 0]) * np.sign(a[:, 9])
      gap = abs(b[:, 9]) - abs(a[:, 9])
      examples = []
      # Keep center examples separate from the random sample. No overlapping excerpts.
      for order, limit in [(idx[np.argsort(d[idx, k])], 5), (rng.permutation(idx), 25)]:
        for i in order:
          j = int(np.searchsorted(starts, i, side='right') - 1)
          t = int(i - starts[j]) * STRIDE
          if all(j // 2 != other // 2 or abs(t - at) >= 150 for other, at in examples):
            assert raw[starts[j] + t // STRIDE] == k
            examples.append((j, t))
            if len(examples) == limit:
              break
        assert len(examples) == limit
      config['codes'].append(
        dict(
          count=len(idx),
          examples=examples[5:] + examples[:5],
          actions=[[LABELS[j], round(100 * freq[j], 1)] for j in freq.argsort()[::-1][:4]],
          chars={NAMES[c]: int(n) for c, n in zip(chars, counts)},
          dx=round(float(np.median(dx)), 1),
          gap=round(float(np.median(gap)), 1),
          toward=round(float(100 * (dx > 0).mean()), 1),
          away=round(float(100 * (dx < 0).mean()), 1),
          dy=round(float(np.median(b[:, 1] - a[:, 1])), 1),
        )
      )
    data['models'][model] = config
  Path('review.json').write_text(json.dumps(data, separators=(',', ':')))


if __name__ == '__main__':
  analyze()
