"""Compress actual uses of actions, retaining their original phases and physical paths."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from data import NAMES

ROOT = Path(__file__).parent


def mapping():
  lut = np.full((23, 376), -1, np.int32)
  raw = lut.copy()
  texts = ['Break']
  rows = []
  for j, row in enumerate(list(csv.reader((ROOT / 'states.tsv').open(), delimiter='\t'))[1:]):
    c, k, name, label = row[:4]
    a = int(k)
    idx = slice(None) if c == 'Shared' else next(i for i, n in NAMES.items() if n == c)
    assert np.all(raw[idx, a] == -1)
    if label not in texts:
      texts.append(label)
    lut[idx, a] = texts.index(label)
    raw[idx, a] = j + 1
    rows.append((c, a, name, label))
  texts += ['Aerial', 'Side aerial', 'Smash', 'Tilt', 'Charged smash']
  groups = np.tile(np.arange(len(texts)), (4, 1))
  for i, name in enumerate(texts):
    if name.endswith(' aerial'):
      groups[0, i] = texts.index('Aerial')
    if name in ('Forward aerial', 'Back aerial'):
      groups[1, i] = texts.index('Side aerial')
    if name.endswith(' smash'):
      groups[0, i] = texts.index('Smash')
    if name.endswith(' tilt'):
      groups[:2, i] = texts.index('Tilt')
  groups[3] = groups[0]
  assert len(rows) == 538 and len(texts) <= 64
  return lut, raw, texts, groups, rows


LUT, RAW, NAMES_ACT, GROUPS, MAP = mapping()
ID = NAMES_ACT.index


def extract():
  r = np.load('frames.npy', mmap_mode='r')
  counter, lag, held = np.load('clock.npy').T
  tracks = json.loads(Path('meta.json').read_text())
  starts = np.array([g['offset'] for g in tracks])
  split = np.array(
    [('train', 'validation', 'test').index(g['split']) + (g['sample'] == 'fresh') for g in tracks]
  )
  a, c = r[:, 13].astype(np.int16), r[:, 8].astype(np.int16)
  raw = RAW[c, a]
  assert raw.min() > 0
  change = raw != np.roll(raw, 1)
  change[starts] = True
  # Animation loops in running, falls, shields, special phases, etc. are not new uses.
  attack = ((a >= 50) & (a <= 69)) | ((c == 9) & (a >= 344) & (a <= 351))
  restart = (~change) & attack & (counter < np.roll(counter, 1)) & (counter <= 2)
  change |= restart
  sm = ((a >= 58) & (a <= 64)) | ((c == 9) & (a >= 349) & (a <= 351))
  pause = sm & ~change & (counter == np.roll(counter, 1)) & (lag == 0) & (np.roll(lag, 1) == 0)
  print(
    'Attack restarts',
    restart.sum(),
    'charge stalls',
    pause.sum(),
    'A on either frame',
    (held[pause] + np.roll(held, 1)[pause] > 0).mean(),
  )
  # Group phases into uses independently of how directional attacks are decoded.
  s = np.flatnonzero(change)
  track = starts.searchsorted(s, 'right') - 1
  h = a[s]
  fighter = c[s]
  label = LUT[fighter, h]
  segment = np.cumsum((label == 0) | np.isin(s, starts)).astype('i')
  # Keep a canceled squat as an input phase of the next use only.
  squat = np.isin(h, [24, 310])
  joined = squat & (np.roll(segment, -1) == segment) & ~np.isin(np.roll(h, -1), [25, 26, 312])
  prefix = (label == ID('Turn')) | joined
  ii = np.flatnonzero((label > 0) & ~prefix)
  prev = np.roll(ii, 1)
  new = (
    (label[ii] != label[prev]) | (segment[ii] != segment[prev]) | (prev + 1 != ii) | attack[s[ii]]
  )
  # Adjacent moves with the same coarse special target are distinct uses.
  for who, first in [(18, 349), (2, 357)]:
    new |= (fighter[ii] == who) & (h[ii] >= first) & (h[prev] < first)
  assert new[0]
  lo = ii[new]
  hi = np.r_[prev[new][1:], ii[-1]]
  take = np.maximum(0, np.roll(hi, 1) + 1)
  take[0] = 0
  take = np.maximum(
    take, np.maximum.accumulate(np.where(label == 0, np.arange(len(s)) + 1, 0))[lo]
  )
  assert np.all(take <= lo)
  # Prevent prefix spill across tracks, even when a recording begins mid-action.
  take = np.maximum(take, np.searchsorted(s, starts[track[lo]]))
  start = s[take]
  onset = s[lo]
  end = np.r_[s, len(r)][hi + 1] - 1
  t = track[lo]
  assert np.all(end < starts[t] + np.array([q['length'] for q in tracks])[t])
  assert np.all(start[1:] > end[:-1]) and np.all(end >= start)
  y = label[lo].copy()

  def any_in(v, left, right):
    p = np.r_[0, np.cumsum(v, dtype='i')]
    return p[right + 1] > p[left]

  y[(y == ID('Charge')) & any_in(np.isin(h, [344, 348]), lo, hi)] = ID('Projectile')
  charge = any_in(pause, start, end)
  targets = GROUPS[:, y].T.copy()
  targets[charge, 3] = ID('Charged smash')
  print(
    'Events',
    len(y),
    'Phases',
    len(s),
    'long (>6 phases)',
    (hi - take >= 6).sum(),
    'turns',
    (label == ID('Turn')).sum(),
    'canceled',
    joined.sum(),
  )
  print(
    'Charged', np.bincount(split[t[charge]]), 'total smashes', np.bincount(split[t[sm[onset]]])
  )
  print(
    'Events by split', np.bincount(split[t]), 'represented frames', int((end - start + 1).sum())
  )
  print(Counter(np.array(NAMES_ACT)[y].tolist()))
  span = hi - take + 1
  ix = take[:, None] + np.rint(np.linspace(0, 1, 6)[None, :] * (span - 1)[:, None]).astype('i')
  short = span <= 6
  ix[short] = np.minimum(take[short, None] + np.arange(6), hi[short, None])
  phases = np.where((np.arange(6) < span[:, None]), raw[s[ix]], 0)
  assert np.all((phases > 0).sum(1) == np.minimum(6, span))
  seg = segment[lo]
  assert np.all(seg[:-1] <= seg[1:])
  for n in (3, 5, 7, 9):
    w = end[n - 1 :] - start[: len(start) - n + 1] + 1
    print(n, 'events', np.percentile(w[seg[n - 1 :] == seg[: len(w)]], [10, 50, 90]))

  # Real apex, drift and gap at endpoints plus midpoint. No durations or outcome labels.
  def extremes(col, op):
    z = op.reduceat(r[:, col], np.stack([start, end + 1], 1).ravel()[:-1])[::2]
    z[-1] = op.reduce(r[start[-1] : end[-1] + 1, col])
    return z

  path = r[np.stack([start, (start + end) // 2, end], 1)][:, :, [0, 1, 9, 10, 4, 5]].copy()
  ymin, ymax = extremes(1, np.minimum), extremes(1, np.maximum)
  xmin, xmax = extremes(0, np.minimum), extremes(0, np.maximum)
  feat = np.column_stack(
    [path.reshape(len(t), -1), xmin, xmax, ymin, ymax, r[start, 12], charge]
  ).astype('f')
  np.savez(
    'events.npz',
    start=start,
    end=end,
    onset=onset,
    track=t,
    split=split[t],
    seg=seg,
    y=y,
    charged=charge,
    targets=targets,
    phases=phases,
    feat=feat,
    fighter=fighter[lo],
    a=a[onset],
  )
  with open('targets.csv', 'w') as f:
    w = csv.writer(f)
    w.writerow(['fighter', 'id', 'state', 'coarse', 'middle', 'fine', 'coarse+charge'])
    for who, i, state, label in MAP:
      v = [NAMES_ACT[k] for k in GROUPS[:, ID(label)]]
      if label.endswith(' smash'):
        v[-1] += ' / Charged smash'
      if label == 'Charge':
        v = ['Charge / Projectile'] * 4
      if label == 'Turn':
        v = ['Input only'] * 4
      if i in [24, 310]:
        v = [
          'Jump if launched or interrupted at a break, input only if canceled into next move'
        ] * 4
      w.writerow([who, i, state] + v)


if __name__ == '__main__':
  extract()
