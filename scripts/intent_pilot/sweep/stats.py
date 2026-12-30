"""Metrics on raw labels. Equal weight per game for probe losses and confidence intervals."""

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
from data import STRIDE

from inputs import indices


def merge(name, n=16):
  from scipy.cluster.hierarchy import cut_tree, linkage

  d = Path('models') / name
  # Ward on the 64 embedding vectors, no game labels or evaluation frames.
  centers = np.load(d / 'weights.npz')['book']
  ids = cut_tree(linkage(centers, 'ward'), n_clusters=[n]).ravel()
  assert np.unique(ids).size == n
  np.save(d / 'ward.npy', ids.astype(np.uint8))


def code(name, split):
  if split == 'fresh':
    with contextlib.chdir('../fresh'):
      return code(name, 'test')
  base, _, role = name.partition(':')
  path = Path('models') / base
  x = np.load(path / f'{split}.npy').astype(int)
  if role == 'parent':
    return x // 4
  if role == 'merged':
    return np.load(path / 'ward.npy')[x].astype(int)
  return x


def agreement(z, starts, n):
  ok = starts[n:] - starts[:-n] == STRIDE * n
  same = z[n:] == z[:-n]
  return (ok & same).sum() / ok.sum()


def paired(a, b):
  idx = np.random.default_rng(146).integers(0, len(a), size=(2500, len(a)))
  pct = 100 * (1 - b.mean() / a.mean())
  interval = np.quantile(100 * (1 - b[idx].mean(1) / a[idx].mean(1)), [0.025, 0.975])
  return [round(float(v), 3) for v in (pct, *interval)]


def summary(path, split):
  with contextlib.chdir('../fresh' if split == 'fresh' else '.'):
    starts, _, game = indices('test' if split == 'fresh' else split)
    rows = np.load('rows.npy', mmap_mode='r')
  truth = rows[starts + 20, 13]
  reaction = (
    (truth < 14)
    | ((truth >= 75) & (truth <= 91))
    | ((truth >= 223) & (truth <= 232))
    | ((truth >= 239) & (truth <= 243))
  )
  ref = np.load(path / 'none.npz')[split]
  results = {}
  for file in sorted(path.glob('*.npz')):
    item = np.load(file)
    if split not in item:
      continue
    b = item[split]
    name = file.stem
    s = dict(
      gain=(100 * (1 - b.mean(0) / ref.mean(0))).round(3).tolist(), mean=b.mean(0).round(6).tolist()
    )
    if name not in ('none', 'random'):
      z = code(name, split)
      p = np.bincount(z) / len(z)
      s['eff'] = round(float(np.exp(-np.dot(p[p > 0], np.log(p[p > 0])))), 1)
      s['n'] = int((p > 0).sum())
      s['raw'] = round(
        float(STRIDE * len(z) / (len(z) - ((np.diff(z) == 0) & (np.diff(starts) == STRIDE)).sum())),
        2,
      )
      s['same24'] = round(float(agreement(z, starts, 4)), 3)
      s['same42'] = round(float(agreement(z, starts, 7)), 3)
      s['react'] = int((np.bincount(z, reaction) > np.bincount(z) * 0.5).sum())
    results[name] = s
  (path / f'{split}.json').write_text(json.dumps(results, indent=2))
  return results


def table(data, names):
  print(
    'Code                  eff  run  same24  own  other  A24    X24    G24    A42    X42    G42    A66    X66    G66    A90    X90    G90'
  )
  for n in names or data:
    r = data[n]
    print(
      f'{n:19s} {r.get("eff", 0):4.1f} {r.get("raw", 0):4.1f} {r.get("same24", 0):5.2f}'
      + ''.join(f'{v:7.2f}' for v in r['gain'])
    )


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('--probes', type=Path, default=Path('probes62'))
  p.add_argument('--split', default='validation')
  p.add_argument('names', nargs='*')
  a = p.parse_args()
  table(summary(a.probes, a.split), a.names)
