"""Check how well the code conveys temporal order beyond whole-window summaries."""

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
from data import LABELS

from inputs import indices
from residual import predict


def signals(split):
  with contextlib.chdir('../fresh' if split == 'fresh' else '.'):
    s, _, g = indices('test' if split == 'fresh' else split)
    rows = np.load('rows.npy', mmap_mode='r')
  char = rows[s, 8].astype(int)
  sign = np.where(rows[s, 9] == 0, 2 * rows[s, 5] - 1, np.sign(rows[s, 9]))
  delta = rows[s + 41, :2] - rows[s, :2]
  middle = (rows[s + 20, :2] + rows[s + 21, :2]) / 2
  bend = middle - rows[s, :2] - delta / 2
  bend[:, 0] *= sign
  delta[:, 0] *= sign
  move = np.digitize(delta[:, 0], [-24, -8, 8, 24]) * 5 + np.digitize(delta[:, 1], [-24, -8, 8, 24])
  n = len(LABELS)

  def hist(t):
    result = []
    for i in range(0, len(t), 4096):
      r = t[i : i + 4096]
      a = rows[r[:, None] + np.arange(21), 7].astype(np.int32)
      bins = (a + n * np.arange(len(r))[:, None]).ravel()
      result.append(np.bincount(bins, minlength=len(r) * n).astype(np.int8).reshape(len(r), n))
    return np.concatenate(result)

  first = hist(s)
  last = hist(s + 21)
  dominant = (first + last).argmax(1)
  return char, g, np.column_stack((bend, last - first)), move, dominant


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('names', nargs='+')
  parser.add_argument('--split', default='fresh')
  args = parser.parse_args()
  ref = signals('train')
  sample = signals(args.split)
  report = {}
  for name in args.names:
    xy = predict(ref, sample, 25, name, args.split, 0, [0, 1])
    change = predict(ref, sample, len(LABELS), name, args.split, 1, slice(2, None))
    report[name] = np.round([*xy, change], 2).tolist()
    print(name, *report[name], flush=True)
  Path('dynamics-' + args.split + '.json').write_text(json.dumps(report, indent=2))
