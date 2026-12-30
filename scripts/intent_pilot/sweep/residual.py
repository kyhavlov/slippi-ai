"""Does a code carry more than the most frequent action or a rough displacement?"""

import argparse
import json
from pathlib import Path

import numpy as np
from data import LABELS

from stats import code
from transfer import signals


def setup(split):
  char, game, y = signals(split, 42)
  raw = y[:, 5 : 5 + len(LABELS)]
  act = raw.argmax(1)
  move = np.digitize(y[:, 0], [-24, -8, 8, 24]) * 5 + np.digitize(y[:, 1], [-24, -8, 8, 24])
  return char, game, y, act, move


def predict(train, ev, n, name, split, i, target):
  a, g, x, *conditions = train
  b, h, y, *ev_conditions = ev
  key = conditions[i]
  k = ev_conditions[i]
  t = key * 64 + code(name, 'train')
  te = k * 64 + code(name, split)
  composite = a * n * 64 + t

  def exclude_self(column=None):
    a = np.bincount(composite, weights=column, minlength=23 * n * 64).reshape(23, n, 64)
    return a.sum(0, keepdims=True) - a

  count = exclude_self()
  sums = np.stack([exclude_self(c) for c in x[:, target].T], 3)
  fallback = sums.sum(2) / count.sum(2)[:, :, None].clip(1)
  # Rarely seen code-conditional cells shrink toward the baselines.
  means = (sums + 32 * fallback[:, :, None]) / (count[:, :, :, None] + 32)
  base = fallback[b, k]
  estimate = means.reshape(23, n * 64, -1)[b, te]

  def err(z):
    d = (y[:, target] - z) ** 2
    return np.array([np.bincount(h, weights=t) / np.bincount(h) for t in d.T]).mean(1)

  ee, rr = err(estimate), err(base)
  if i == 1:
    return float(100 * (1 - ee.sum() / rr.sum()))
  return (100 * (1 - ee / rr)).tolist()


def run(names, split):
  train = setup('train')
  target = setup(split)
  result = {}
  for name in names:
    a = predict(train, target, len(LABELS), name, split, 0, [0, 1, 2])
    b = predict(train, target, 25, name, split, 1, slice(5, 5 + len(LABELS)))
    result[name] = np.round([*a, b], 2).tolist()
    print(name, *result[name], flush=True)
  Path('residual-' + split + '.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('names', nargs='+')
  p.add_argument('--split', default='fresh')
  a = p.parse_args()
  run(a.names, a.split)
