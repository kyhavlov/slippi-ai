"""Tests independent of the training target granularity. Includes phase and geometry controls."""

import sys
from pathlib import Path

import numpy as np

from score import (
  ID,
  coarse,
  codes,
  e,
  f,
  grab,
  isair,
  jump,
  land,
  mean,
  nxt,
  prev,
  s,
  save_csv,
  step,
  throw,
  y,
)

types = [
  'Jab',
  'Spotdodge',
  'Grab',
  'Throw',
  'Roll',
  'Dash attack',
  'Tilt',
  'Smash',
  'Aerial',
  'Up special',
  'Travel special',
  'Projectile',
  'Reflector',
  'Air dodge',
  'Tech',
  'Tech roll',
  'Ledge hold',
  'Ledge jump',
  'Float',
  'Item pull',
]
formation = (y[prev] == jump) & isair & (y[nxt] == land)
projectile = (y[prev] == jump) & (y == ID('Projectile')) & (y[nxt] == land)
# Same move, different displacement. Measure out-of-game explained error, after fighter + aerial.
dist = ((f[nxt, 0] - f[prev, 0]) * np.sign(f[prev, 2])).clip(-60, 60)
gap = abs(f[prev, 2]).clip(0, 90)
vert = (np.maximum(f[prev, 21], f[:, 21]) - f[prev, 1]).clip(0, 55)


def geom(z, ev, subset, response):
  v = subset & ev
  tr = subset & (s == 0)
  context = y * 23 + e['fighter']
  full = context * 64 + z
  m = 64 * 23
  base = np.bincount(context[tr], response[tr], minlength=m) / np.bincount(
    context[tr], minlength=m
  ).clip(1)
  model = (np.bincount(full[tr], response[tr], minlength=m * 64) + 6 * base.repeat(64)) / (
    np.bincount(full[tr], minlength=m * 64) + 6
  )
  return 100 * (
    1
    - np.sum((response[v] - model[full[v]]) ** 2) / np.sum((response[v] - base[context[v]]) ** 2)
  )


def stats(z, ev):
  pos = np.flatnonzero(ev)
  keep = z[pos]
  total = np.bincount(keep, minlength=64)

  # Identify top code in train. Score that fixed choice on other games.
  def hist(y, z):
    return np.bincount(64 * y + z, minlength=4096).reshape(64, 64)

  top = hist(coarse[s == 0], z[s == 0]).argmax(1)
  init = hist(coarse[pos], keep)
  rec = 100 * init[np.arange(64), top] / init.sum(1).clip(1)
  tables = np.zeros_like(init)
  for off in (0, -1, 1, -2, 2):
    a = coarse[step(off)[pos]]
    unique = np.ones_like(pos, bool)
    for d in (0, -1, 1, -2, 2):
      if d == off:
        break
      unique &= a != coarse[step(d)[pos]]
    tables += hist(a[unique], keep[unique])
  precision = 100 * tables[np.arange(64), top] / total[top].clip(1)
  labels = [ID(k) for k in types]
  macro = (2 * precision * rec / (precision + rec).clip(0.0001))[labels].mean()
  # Analyze sequence persistence. Triple checks include all three positions.
  both = (z[prev] == z) & (z[nxt] == z)

  def within(where):
    return mean(both[ev & where])

  grabchain = (y[prev] == ID('Shield')) & (y == grab) & (y[nxt] == throw)
  return dict(
    coverage=rec[labels].mean(),
    near=precision[labels].mean(),
    joint=macro,
    air3=within(formation),
    shot3=within(projectile),
    grab3=within(grabchain),
    airDX=geom(z, ev, formation, dist),
    airY=geom(z, ev, formation, vert),
    airGap=geom(z, ev, formation, gap),
    laserDX=geom(z, ev, projectile, dist),
    laserGap=geom(z, ev, projectile, gap),
  )


if __name__ == '__main__':
  names = sys.argv[2:] or sorted(p.stem for p in Path('fits').glob('*.npy'))
  lines = []
  select = s == 1 if sys.argv[1] == 'val' else s >= 2
  for n in names:
    record = stats(codes(n), select)
    print(f'{n:19}', *(f'{v:4.1f}' for v in record.values()), flush=True)
    lines.append(dict(name=n, **{k: round(v, 3) for k, v in record.items()}))
  save_csv('quality-' + sys.argv[1] + '.csv', lines)
