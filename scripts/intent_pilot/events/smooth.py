"""Hindsight decoding with a small code-switch cost and unsupervised hierarchy."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage

from fit import Spec, dataset, j, jax, make, weights


def logits(name, data):
  path = Path('fits') / name
  s = Spec(**json.load(path.with_suffix('.json').open())['spec'])
  bundle = dict(np.load(path.with_suffix('.npz')))
  book = bundle.pop('book')
  p = {k[:-1]: (v, bundle[k[:-1] + 'b']) for k, v in bundle.items() if k.endswith('W')}
  p.update({k: bundle[k] for k in ('raw', 'act')})
  w = weights(s)
  fn = make(s.arch, s.width, s.steps, s.smooth > 0, s.pairs > 0)[2]
  out = []
  for i in range(0, len(data[0]), 4096):
    _, raw = fn(p, book, data, j.arange(4096) + i, w)
    out.append(np.array(raw @ book[: s.k].T))
  scores = np.concatenate(out)[: len(data[0])]
  z = np.load(path.with_suffix('.npy'))
  diff = np.mean(scores.argmax(1) != z)
  assert diff < 0.0001, diff
  return scores, book[: s.k]


def viterbi(scores, segments, penalty):
  starts = np.flatnonzero(np.r_[True, np.diff(segments) != 0])
  lengths = np.diff(np.r_[starts, len(scores)])
  order = np.argsort(-lengths)
  # A path ending in class k either stays or switches from the previous best.
  seq = starts[order]
  n = len(seq)
  count = np.cumsum(np.bincount(lengths)[::-1])[::-1]
  best = np.empty(len(scores), np.uint8)
  stay = np.zeros(scores.shape, dtype=bool)
  value = scores[seq]
  best[seq] = value.argmax(1)
  for i in range(1, max(lengths)):
    n = count[i + 1]
    here = seq[:n] + i
    bound = value[:n].max(1, keepdims=True) - penalty
    stay[here] = value[:n] >= bound
    value = scores[here] + np.maximum(value[:n], bound)
    best[here] = value.argmax(1)
  for i in range(max(lengths) - 1, 0, -1):
    here = seq[: count[i + 1]] + i
    keep = stay[here, best[here]]
    best[here[keep] - 1] = best[here[keep]]
  return best


def group(z, book, seg, train):
  ix = np.where((seg[:-1] == seg[1:]) & train[:-1])[0]
  K = len(book)
  edges = np.bincount(z[ix].astype(int) * K + z[ix + 1], minlength=K * K).reshape(K, K)
  edges = edges + edges.T
  degree = edges.sum(1).clip(1)
  # No manual assignments or equal-size constraint.
  for method, features in [('book', book), ('flow', np.sqrt(edges / degree[:, None]))]:
    tree = linkage(features, method='ward')
    for size in sorted({K // 2, 16}):
      if size < K:
        yield method + str(size), cut_tree(tree, n_clusters=size).ravel().astype('u1')


def main(names):
  assert jax.default_backend() == 'gpu'
  data, _ = dataset()
  seg = np.array(data[0])
  train = np.load('events.npz')['split'] == 0
  for name in names:
    start = time.perf_counter()
    sim, book = logits(name, data)
    raw = sim.argmax(1).astype('u1')
    for cost in (0.06, 0.16, 0.32, 0.64):
      z = viterbi(sim, seg, cost)
      np.save(f'fits/{name}-cost{int(cost * 100)}.npy', z)
    if name.startswith('leave'):
      continue
    for label, ix in group(raw, book, seg, train):
      np.save(f'fits/{name}-{label}.npy', ix[raw])
    print(name, round(time.perf_counter() - start, 2), flush=True)


if __name__ == '__main__':
  main(sys.argv[1:])
