"""Movement clustering and product vocabularies. All training outside the review set."""

import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from inputs import indices
from stats import merge
from sweep import Trial, frame_features, paths, pilot, run


def project(rows, starts, w, summary):
  target = frame_features(rows[starts[:, None] + j.arange(w)])[0]
  if summary:
    # Mirror the neural objective by blending mean and framewise action identity.
    act = target[:, :, pilot.C :]
    return j.concatenate(
      (pilot.flat(target.at[:, :, pilot.C :].set(0.33 * act)) / np.sqrt(w), act.mean(1) * 0.85), 1
    )
  return pilot.flat(target) / np.sqrt(w)


@lru_cache(None)
def kfunctions(w, summary, k):
  def mapper(rows, s):
    return project(rows, s, w, summary)

  @jax.jit
  def assign(rows, s, centers):
    return pilot.distances(mapper(rows, s), centers)

  @jax.jit
  def update(xs, centers):
    ids = pilot.distances(xs, centers).argmin(1)
    m = jax.nn.one_hot(ids, k).T
    return (m @ xs) / m.sum(1, keepdims=True).clip(1)

  return jax.jit(mapper), assign, update


def fit(rows, idx, spec):
  path = paths(spec)
  if (path / 'run.json').exists():
    return
  path.mkdir(exist_ok=True, parents=True)
  mapper, assign, update = kfunctions(spec.w, spec.family == 'summary', spec.k)
  s = np.random.default_rng(spec.seed).choice(idx['train'], 65536, replace=False)
  xs = mapper(rows, s)
  centers = xs[: spec.k]
  for _ in range(40):
    centers = update(xs, centers)
  np.savez(path / 'weights.npz', centers=np.array(centers))
  for split, v in idx.items():
    z = np.concatenate(
      [
        np.array(assign(rows, np.resize(v[i : i + 4096], 4096), centers).argmin(1), np.uint8)
        for i in range(0, len(v), 4096)
      ]
    )[: len(v)]
    assert np.unique(z).size == spec.k
    np.save(path / (split + '.npy'), z)
  (path / 'run.json').write_text(json.dumps(dict(spec=asdict(spec))))
  print(spec.name, flush=True)


def products():
  for w in [42, 66, 90]:
    for p in [8, 16]:
      yield f'prod{w}-{p}', f'w{w}k{p}', f'w24k{64 // p}', 64 // p
      if p == 16:
        yield f'condprod{w}', ('ctx16' if w == 42 else f'ctx{w}-16'), 'short4', 4


def combine(name, a, b, width, splits):
  path = Path('models') / name
  path.mkdir(exist_ok=True)
  for split in splits:

    def z(m):
      return np.load(f'models/{m}/{split}.npy')

    seq = z(a) * width + z(b)
    np.save(path / f'{split}.npy', seq)
  w = json.load(open(f'models/{a}/run.json'))['spec']['w']
  (path / 'run.json').write_text(
    json.dumps(dict(spec=asdict(Trial(name, w, 64, 'product')), parts=[a, b, width]))
  )


if __name__ == '__main__':
  run([Trial('w24k4', 24, 4), Trial('short4', 24, 4, context=1.0)])
  rows = jax.device_put(np.load('rows.npy'))
  idx = {s: indices(s)[0] for s in ('train', 'validation', 'test')}
  for args in products():
    combine(*args, idx)
  for w in (24, 42, 66, 90):
    merge(f'w{w}k64')
    for k in (16, 64):
      fit(rows, idx, Trial(f'km{w}-{k}', w, k, 'kmeans'))
  for k in (16, 32, 64):
    fit(rows, idx, Trial(f'avg{k}', 42, k, 'summary'))
