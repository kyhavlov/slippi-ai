"""Group codes in fours using training transitions between adjacent raw windows."""

import json
from pathlib import Path

import numpy as np

from inputs import STRIDE, indices


def optimize(edges):
  # Greedy pairing followed by swaps. Every group contains exactly four codes.
  np.fill_diagonal(edges, 0.0)
  rng = np.random.default_rng(121)
  best = (-1.0, None)
  for _ in range(24):
    groups = rng.permutation(64) // 4
    while True:
      m = edges @ np.eye(16)[groups]
      delta = m[:, groups] - m[np.arange(64), groups, None] - edges
      gain = np.where(groups[:, None] != groups, delta + delta.T, -np.inf)
      a, b = np.unravel_index(np.argmax(gain), gain.shape)
      if gain[a, b] <= 1e-10:
        break
      groups[a], groups[b] = groups[b], groups[a]
    score = m[np.arange(64), groups].sum()
    if score > best[0]:
      best = score, groups.copy()
  return best[1].argsort(kind='stable').argsort().astype(np.uint8)


def fit(base, kind, s):
  old = Path('models') / base
  x = np.load(old / 'train.npy').astype(int)
  assert len(x) == len(s) and np.unique(x).size == 64
  if kind == 'space':
    book = np.load(old / 'weights.npz')['book']
    weights = 1.0 + book @ book.T
  else:
    weights = np.zeros((64, 64))
    for d in [1, 2, 3] if kind == 'flow' else [7, 8, 9]:
      good = s[d:] - s[:-d] == d * STRIDE
      counts = np.bincount((64 * x[d:] + x[:-d])[good], minlength=4096).reshape(64, 64)
      weights += counts + counts.T
    p = np.bincount(x)
    weights /= np.sqrt(p[:, None] * p[None])
  order = optimize(weights.astype(float))
  assert np.array_equal(np.sort(order), np.arange(64))
  folder = Path('models') / (kind + '-' + base)
  folder.mkdir(exist_ok=True)
  for split in ('train', 'validation', 'test'):
    ids = order[np.load(old / (split + '.npy'))]
    np.save(folder / (split + '.npy'), ids)
  np.save(folder / 'order.npy', order)
  spec = dict(family='regroup', w=42, name=folder.name, k=16)
  (folder / 'run.json').write_text(json.dumps(dict(spec=spec, base=base)))
  print(folder.name + ':parent')


if __name__ == '__main__':
  s = indices('train')[0]
  for name in ('w42k64', 'ctx64', 'mix42-64', 'balance-full64', 'balance-self64', 'compact64'):
    for kind in ('space', 'flow', 'apart'):
      fit(name, kind, s)
    if name in ('balance-full64', 'compact64'):
      for seed in (8, 9):
        fit(name + '-seed' + str(seed), 'flow', s)
