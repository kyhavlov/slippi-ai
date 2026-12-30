"""Auxiliary labels for evaluating codes. The recognizer never gets these inputs."""

import json
import tarfile
from pathlib import Path

import numpy as np
from data import STRIDE, col, read_game
from slippi_ai import types
from slippi_ai.action_space import custom_v1 as cv1

HISTORY = 48
# W <= 90, with 24 extra frames to audit a disjoint continuation.
FUTURE = 114


def indices(split):
  tracks = [s for s in json.loads(Path('sequences.json').read_text()) if s['split'] == split]
  indices, other, games = [], [], []
  for j, seq in enumerate(tracks):
    opp = tracks[j ^ 1]
    assert seq['key'] == opp['key'] and seq['side'] != opp['side']
    t = np.arange(HISTORY, seq['length'] - FUTURE + 1, STRIDE, dtype=np.int32)
    assert t.size and t[-1] + FUTURE <= seq['length']
    indices.append(seq['offset'] + t)
    other.append(opp['offset'] + t)
    games.append(np.full(t.size, j // 2, np.int32))
  return tuple(np.concatenate(v) for v in (indices, other, games))


def buttons():
  cfg = cv1.Config.default().create_bucketer()
  records = []
  with tarfile.open('sample.tar') as tar:
    games = json.load(tar.extractfile('index.json'))
    for g in games:
      batch = read_game(tar, g)
      for p in g['ports']:
        player = batch.field(f'p{p}')
        c = player.field('controller')

        def stick(name):
          return types.Stick(*(col(c.field(name), k) for k in ['x', 'y']))

        pad = types.Controller(
          stick('main_stick'),
          stick('c_stick'),
          col(c, 'shoulder'),
          types.Buttons(*(col(c.field('buttons'), k) for k in types.Buttons._fields)),
        )

        def encode(pad):
          return np.column_stack(
            (
              *cfg.button_bucketer.controller_to_button_combination(pad),
              cfg.main_stick_bucketer.bucket(pad.main_stick),
            )
          )

        records.append(
          np.column_stack(
            (
              encode(pad),
              col(player, 'percent'),
              col(player, 'shield_strength'),
              col(player, 'stocks_left'),
            )
          ).astype(np.float32)
        )
  rows = np.load('rows.npy', mmap_mode='r')
  values = np.concatenate(records)
  assert len(values) == len(rows) and np.isfinite(values).all()
  print('physical rows', len(rows), 'limits', values.max(0))
  np.save('control.npy', values)


if __name__ == '__main__':
  buttons()
