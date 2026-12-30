"""Do codes group actions and spacing across characters? No tactical labels."""

import sys
import json
from pathlib import Path
import numpy as np

from data import LABELS, WINDOW, STRIDE


def transfer(y, codes, char, game):
  # For every window, predict the descriptor from other games and other fighters.
  # Subtract same game even when it features a different fighter perspective.
  def sums(keys):
    table = np.zeros((keys.max() + 1, y.shape[1] + 1))
    np.add.at(table, keys, np.c_[np.ones(len(y)), y])
    return table[keys]

  def predict(idx, k):
    v = sums(idx) - sums(char * k + idx) - sums(game * k + idx) + sums((game * 32 + char) * k + idx)
    return v[:, 1:] / np.maximum(v[:, :1], 1)

  pred = predict(codes, 64)
  ref = predict(np.zeros_like(codes), 1)
  return 1 - ((pred - y) ** 2).sum() / ((ref - y) ** 2).sum()


def compare(split, models):
  rows = np.load('rows.npy', mmap_mode='r')
  s = np.load(split + '.npy')
  first, last = rows[s], rows[s + WINDOW - 1]
  seq = [g for g in json.loads(Path('sequences.json').read_text()) if g['split'] == split]
  game = np.repeat(np.arange(len(seq)) // 2, [g['count'] for g in seq])
  char = first[:, 8].astype(int)
  gap = np.abs(last[:, 9]) - np.abs(first[:, 9])
  dx = (last[:, 0] - first[:, 0]) * np.sign(first[:, 9])
  desc = [dx[:, None], (last[:, 1] - first[:, 1])[:, None], gap[:, None], abs(first[:, 9:10])]
  act = rows[s[:, None] + np.arange(WINDOW), 7].astype(int)
  hist = np.zeros((len(s), len(LABELS)), np.float32)
  np.add.at(hist, (np.arange(len(s))[:, None], act), 1 / WINDOW)
  print(
    split,
    'code | cross-character R2 for x, y, gap change, initial gap, action histogram | raw mean duration | largest character share',
  )
  for name in models:
    f = Path(f'{name}-{split}.npy')
    z = np.load(f).argmin(1)
    r2 = [round(float(transfer(v, z, char, game)), 3) for v in [*desc, hist]]
    same = (np.diff(s) == STRIDE) & (np.diff(z) == 0)
    peak = max(np.bincount(char[z == k]).max() / (z == k).sum() for k in np.unique(z))
    print(
      name, r2, round(STRIDE * len(s) / (len(s) - same.sum()), 1), round(float(peak), 3), flush=True
    )


if __name__ == '__main__':
  compare(sys.argv[1], sys.argv[2:])
