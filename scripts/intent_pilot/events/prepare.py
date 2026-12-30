"""Build local dense tracks with animation counters. Only selected columns reach the model."""

import json
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from data import col, read_game
from pack import timing_records


def prepare():
  frames, stats, meta = [], [], []
  base = 0
  with tempfile.TemporaryDirectory() as storage, tarfile.open('timing.tar') as train:
    for directory in ('work', 'fresh'):
      with tarfile.open(f'{directory}/sample.tar') as sample:
        games = json.load(sample.extractfile('index.json'))
        test = timing_records(
          sample, [g for g in games if g['split'] == 'test'], Path(storage) / directory
        )
        if directory == 'work':
          fit = timing_records(
            train, [g for g in games if g['split'] != 'test'], Path(storage) / 'fit'
          )
        for g in games:
          timings = (test if g['split'] == 'test' else fit).read(
            g['rid'], g['key'], g['length'], 0, g['length']
          )
          frame = read_game(sample, g)
          for p in g['ports']:
            t = timings[p]
            assert t['available'].all()
            pad = frame.field(f'p{p}').field('controller')
            a = col(pad.field('buttons'), 'A')
            stats.append(np.stack([t['animation'], t['hitlag'], a], 1))
      for rec in json.load(open(f'{directory}/sequences.json')):
        rec['offset'] += base
        rec['sample'] = directory
        meta.append(rec)
      frames.append(np.load(f'{directory}/rows.npy'))
      base += len(frames[-1])
  assert len(set(g['key'] for g in meta)) == 600
  r = np.concatenate(frames)
  np.save('frames', r)
  t = np.concatenate(stats)
  assert len(t) == len(r)
  np.save('clock', t)
  Path('meta.json').write_text(json.dumps(meta))
  a, c = r[:, 13], r[:, 8]
  tick, h, b = t.T
  same = (a == np.roll(a, 1)) & (c == np.roll(c, 1))
  stall = same & (tick == np.roll(tick, 1)) & (h == 0) & (np.roll(h, 1) == 0)
  print('resets', Counter(a[same & (tick < np.roll(tick, 1))].astype(int)).most_common(40))
  sm = ((a >= 58) & (a <= 64)) | ((c == 9) & (a >= 349) & (a <= 351))
  print(
    'stalls',
    Counter(
      zip(c[sm & stall].astype(int), a[sm & stall].astype(int), tick[sm & stall])
    ).most_common(60),
  )
  print('A held', b[sm & stall].mean(), b[sm].mean())
  print('smashes', np.sum(sm & ~same), 'charging', np.sum(stall & sm & ~np.roll(stall, 1)))
  print('cases')
  for i in np.where(sm & stall & ~np.roll(stall, 1))[0][:10]:
    print(
      int(c[i]),
      int(a[i]),
      list(zip(tick[i - 2 : i + 8].astype(int).tolist(), b[i - 2 : i + 8].astype(int).tolist())),
    )


if __name__ == '__main__':
  prepare()
