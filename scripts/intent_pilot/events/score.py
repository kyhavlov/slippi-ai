"""Compare all groupings on exactly the same anchors with fixed, common outcomes."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from events import ID

e = dict(np.load('events.npz'))
s = e['split']
tracks = json.load(open('meta.json'))
t = e['track']
seg = e['seg']
idx = np.arange(len(s))
y = e['y']
f = e['feat']
# Common directional target and unified action family. Nothing depends on fit granularity.
coarse = e['targets'][:, 0]


def step(delta):
  dest = (idx + delta).clip(0, len(y) - 1)
  return np.where(seg[dest] == seg, dest, idx)


prev, nxt = step(-1), step(1)
before, after = step(-2), step(2)
jump, grab, throw, land, shield = [ID(k) for k in ('Jump', 'Grab', 'Throw', 'Land', 'Shield')]
isair = coarse == ID('Aerial')
isattack = isair | np.isin(coarse, [ID('Tilt'), ID('Smash')])
transition = nxt != idx
combos = {
  'grabThrow': (y == grab) & (y[nxt] == throw),
  'shieldGrab': (y == shield) & (y[nxt] == grab),
  'jumpAir': (y == jump) & isair[nxt],
  'jumpShot': (y == jump) & (y[nxt] == ID('Projectile')),
  'airLand': isair & (y[nxt] == land),
  'dodgeSlide': (y == ID('Air dodge')) & (y[nxt] == ID('Special landing')),
}
movesign = np.where(f[:, 2] < 0, -1.0, 1.0)
# Event-local motion, horizontal distance from opponent, height difference, stage.
movement = np.column_stack(
  [
    (f[:, 12] - f[:, 0]) * movesign / 21,
    (f[:, 13] - f[:, 1]) / 20,
    (f[:, 21] - f[:, 1]) / 20,
    (f[:, 20] - f[:, 1]) / 20,
  ]
).clip(-2, 2)
approach = np.column_stack(
  [
    (f[nxt, 12] - f[prev, 0]) * movesign / 30.0,
    (f[nxt, 13] - f[prev, 1]) / 24,
    (f[:, 0] - f[prev, 0]) * movesign / 20.0,
    (f[:, 1] - f[prev, 1]) / 18.0,
  ]
).clip(-2, 2)
spacing = np.column_stack([(abs(f[:, 2]) / 44.0), f[:, 3] / 26.0]).clip(-2, 2)
stage = np.column_stack([(abs(f[:, 0]) - f[:, 22]) / 32.0, f[:, 1] / 26.0]).clip(-2, 2)


def valid(v):
  return (v != idx) & (seg[v] == seg)


def mean(v):
  return 100 * np.mean(v) if len(v) else 0.0


def hist(z, x, rows, m=64):
  return np.bincount((z * 64 + x)[rows], minlength=m * 64).reshape(m, 64)


def details(z, split):
  train = s == 0
  take = np.isin(s, split)

  # Empirical top code for a class and modal center action per code.
  def purity(label, mask):
    records = hist(z, label, mask & take)
    return 100 * records.max(1).sum() / max(records.sum(), 1)

  def log_gain(dest):
    kept = valid(dest)
    train_ix = train & kept
    ix = take & kept
    lab = coarse[dest]
    base = hist(y, lab, train_ix) + 0.01
    base = base / base.sum(1, keepdims=True)
    joint = y * 64 + z
    cond = hist(joint, lab, train_ix, 64 * 64) + 8 * np.repeat(base, 64, axis=0)
    cond = cond / cond.sum(1, keepdims=True)
    ce = -np.log(base[y[ix], lab[ix]]).mean()
    return float(100 * (1 + np.log(cond[joint[ix], lab[ix]]).mean() / ce))

  # Held-out error reduction relative to the mean for that central move.
  def r2(m, subset=None):
    tr = train if subset is None else train & subset
    ev = take if subset is None else take & subset
    p = 0.0
    q = 0.0
    yz = y * 64 + z
    bct = np.bincount(y[tr], minlength=64)
    ict = np.bincount(yz[tr], minlength=4096)
    for u in m.T:
      bm = np.bincount(y[tr], u[tr], minlength=64) / bct.clip(1)
      pred = (np.bincount(yz[tr], u[tr], minlength=4096) + 8 * bm.repeat(64)) / (ict + 8)
      p += np.sum((u[ev] - pred[yz[ev]]) ** 2)
      q += np.sum((u[ev] - bm[y[ev]]) ** 2)
    return 100 * (1 - p / q)

  cnt = np.bincount(z[take], minlength=64)
  probs = cnt / cnt.sum()
  out = dict(
    eff=np.exp(-np.sum(probs * np.log(probs.clip(1e-10)))),
    largest=100 * probs.max(),
    fine=purity(y, s >= 0),
    broad=purity(coarse, s >= 0),
    same=mean((z == z[nxt])[take & transition]),
    neighbor=(log_gain(prev) + log_gain(nxt)) / 2,
    distant=(log_gain(before) + log_gain(after)) / 2,
    motion=r2(movement),
    three=r2(approach, (prev != idx) & transition),
    gap=r2(spacing),
    stage=r2(stage),
  )
  for k, subset in combos.items():
    out[k] = mean((z == z[nxt])[take & subset])
  out['chain'] = np.mean([out[k] for k in combos])
  for key, subset in [
    ('aerial', isair),
    ('tilt', coarse == ID('Tilt')),
    ('smash', coarse == ID('Smash')),
  ]:
    out[key] = purity(y, subset)
  return {k: round(float(v), 3) for k, v in out.items()}


def save_csv(path, records):
  with open(path, 'w') as file:
    writer = csv.DictWriter(file, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)


def codes(n):
  return np.load(f'fits/{n}.npy').astype('i')


if __name__ == '__main__':
  split = [1] if sys.argv[1] == 'val' else [2, 3]
  names = sys.argv[2:] or sorted(i.stem for i in Path('fits').glob('*.npy'))
  rows = []
  for n in names:
    v = details(codes(n), split)
    rows.append(dict(name=n, **v))
    print(f'{n:18}', ' '.join('%4.1f' % x for x in v.values()), flush=True)
  save_csv(sys.argv[1] + '.csv', rows)
