"""Cross-fighter summaries, held-out identities and temporal stability."""

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
from data import LABELS

from inputs import indices
from stats import code


def signals(split, w):
  with contextlib.chdir('../fresh' if split == 'fresh' else '.'):
    rows = np.load('rows.npy', mmap_mode='r')
    s, o, g = indices('test' if split == 'fresh' else split)
  d = rows[s, 9]
  sign = np.where(d == 0, 2 * rows[s, 5] - 1, np.sign(d))

  def hist(t):
    a = rows[t[:, None] + np.arange(w), 7].astype(np.int32)
    n = len(LABELS)
    agg = np.concatenate(
      [
        np.bincount(
          (a[i : i + 4096] + np.arange(len(a[i : i + 4096]))[:, None] * n).ravel(),
          minlength=n * len(a[i : i + 4096]),
        ).reshape(-1, n)
        for i in range(0, len(a), 4096)
      ]
    )
    return (agg / w).astype(np.float32)

  y = np.column_stack(
    [
      (rows[s + w - 1, 0] - rows[s, 0]) * sign,
      rows[s + w - 1, 1] - rows[s, 1],
      abs(rows[s + w - 1, 9]) - abs(d),
      abs(d),
      (rows[o + w - 1, 0] - rows[o, 0]) * sign,
      hist(s),
      hist(o),
    ]
  )
  return rows[s, 8].astype(np.int32), g, y


def score(name, split, train, val):
  # Code centroids from other characters in the training games. No current game or character data.
  id1, _, x = train
  id2, g, y = val
  a, b = code(name, 'train'), code(name, split)
  key = id1 * 64 + a
  count = np.bincount(key, minlength=64 * 23).reshape(23, 64)

  def leave(v):
    return v.sum(0, keepdims=True) - v

  n = leave(count)
  buf = np.stack([np.bincount(key, weights=c, minlength=64 * 23).reshape(23, 64) for c in x.T], 2)
  sums = leave(buf)
  base = sums.sum(1) / n.sum(1)[:, None]
  estimate = np.where(n[:, :, None] > 0, sums / n[:, :, None].clip(1), base[:, None])
  pred = estimate[id2, b]
  cuts = 5 + len(LABELS)

  def error(p):
    d = (y - p) ** 2
    err = np.column_stack([d[:, :5], d[:, 5:cuts].sum(1), d[:, cuts:].sum(1)])
    return np.stack([np.bincount(g, weights=t) / np.bincount(g) for t in err.T], 1).mean(0)

  return (100 * (1 - error(pred) / error(base[id2]))).round(2).tolist()


def ari(a, b):
  def pair(x):
    return (x * (x - 1)).sum() / 2

  n = len(a)
  pair_a = pair(np.bincount(a))
  pair_b = pair(np.bincount(b))
  pair_ab = pair(np.bincount(a * 64 + b))
  exp = pair_a * pair_b / (n * (n - 1) / 2)
  return float((pair_ab - exp) / (0.5 * (pair_a + pair_b) - exp))


def main(names, split):
  dest = Path('transfer-' + split + '.json')
  out = {}
  a, b = signals('train', 42), signals(split, 42)
  columns = ['dx', 'dy', 'gap', 'start_gap', 'opp_dx', 'act', 'opp_act']
  print('All use 42f', *columns)
  for name in names:
    r = score(name, split, a, b)
    out[name] = dict(zip(columns, r))
    print(name, *r, flush=True)
  for name in names:
    model, _, kind = name.partition(':')
    derived = [model + f'-seed{i}' + (':' + kind if kind else '') for i in (8, 9)]
    if not all(n in names for n in derived):
      continue
    labels = [code(n, split) for n in [name, *derived]]
    pairs = [ari(labels[i], labels[j]) for i, j in [(0, 1), (0, 2), (1, 2)]]
    out[name]['ari'] = round(float(np.mean(pairs)), 3)
    print('ARI', name, out[name]['ari'])
  dest.write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('--split', default='validation')
  p.add_argument('names', nargs='+')
  args = p.parse_args()
  main(args.names, args.split)
