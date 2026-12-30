"""Probe each relative offset separately. All comparisons use the same controller targets."""

import argparse
import contextlib
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from inputs import indices
from probe import CTRL, LIMITS, init, model_codes, pilot, prepare

# t is the controller target. A positive offset uses the code starting before t.
OFF = (-12, 0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 84)


def data(split):
  pairs, sel, g = prepare(split)
  with contextlib.chdir('../fresh' if split == 'fresh' else '.'):
    s = indices('test' if split == 'fresh' else split)[0]
  hi, lo = max(OFF) // 6, min(OFF) // 6
  ix = np.flatnonzero((sel >= hi) & (sel - lo < len(s)))[:: 1 if split == 'train' else 3]
  ok = (s[sel[ix] - lo] - s[sel[ix] - hi]) == 6 * (hi - lo)
  ix = ix[ok]
  at = sel[ix]
  return tuple((x[ix], y[ix]) for x, y in pairs[:2]), at, g[at], len(g)


def score(p, x, y, labels):
  x = j.concatenate([x.astype(j.float32), jax.nn.one_hot(labels, 64) * 3], 1)
  for layer in p[:-1]:
    x = jax.nn.gelu(pilot.layer(x, layer))
  logits = pilot.layer(x, p[-1])
  ce = []
  for left, right in zip(np.cumsum([0, *LIMITS]), np.cumsum(LIMITS)):
    ce.append(
      optax.softmax_cross_entropy(logits[:, left:right], y[:, left:right].astype(j.float32))
    )
  return j.stack(ce, 1)


def fit(names, split, steps=3000, seed=62):
  assert jax.default_backend() == 'gpu'
  start = time.perf_counter()
  tx = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.15))
  tr, idx, _, n = data('train')
  te, sel, g, m = data(split)
  print('rows', len(idx), len(sel))
  # Post-hoc accounting only. Keep the full training and scoring batches.
  with contextlib.chdir('../fresh' if split == 'fresh' else '.'):
    s = indices('test' if split == 'fresh' else split)[0]
    a = np.load('rows.npy', mmap_mode='r')[:, 13]
    flags = (
      (a < 14) | ((a >= 75) & (a <= 91)) | ((a >= 223) & (a <= 232)) | ((a >= 239) & (a <= 243))
    )
    cumulative = np.r_[0, np.cumsum(flags)]
    starts = s[sel[None, :] - np.array(OFF)[:, None] // 6]
    clear = (cumulative[starts + 42] - cumulative[starts]) == 0
    print('clear windows', round(100 * clear.mean(), 2))
  tr = jax.device_put(tr)
  te = jax.device_put(te)
  first = init(jax.random.key(seed), tr[0][0].shape[1], CTRL)
  params = jax.tree.map(lambda x: j.broadcast_to(x, (len(OFF) * 2,) + x.shape), first)
  order = np.random.default_rng(seed).integers(0, len(idx), size=(steps, 512), dtype=np.int32)

  def apply(p, xy, z, b):
    res = []
    for i, (x, y) in enumerate(xy):
      sub = jax.tree.map(lambda x: x[i * len(OFF) : (i + 1) * len(OFF)], p)
      res.append(jax.vmap(score, in_axes=(0, None, None, 0))(sub, x[b], y[b], z[:, b]))
    return j.stack(res)

  predict = jax.jit(apply)

  @jax.jit
  def step(state, xy, z, b):
    p, opt = state
    grad = jax.grad(lambda p: apply(p, xy, z, b).sum() / len(b))(p)
    update, opt = tx.update(grad, opt, p)
    return optax.apply_updates(p, update), opt

  path = Path(f'timing{seed}')
  path.mkdir(exist_ok=True)
  print('setup', time.perf_counter() - start, flush=True)
  for name in ['none', 'random', *names]:
    t = time.perf_counter()
    dest = path / (name + '-' + split + '.npz')
    if not dest.exists():

      def codes(z, i):
        return j.asarray(z[i[None, :] - np.array(OFF)[:, None] // 6], j.int32)

      z = codes(model_codes(name, 'train', n), idx)
      state = params, tx.init(params)
      for batch in order:
        state = step(state, tr, z, batch)
      z = codes(model_codes(name, split, m), sel)
      losses = []
      for i in range(0, len(g), 1024):
        a = (np.arange(1024) + i) % len(g)
        arr = np.asarray(predict(state[0], te, z, a))
        losses.append(arr[:, :, : len(g) - i])
      values = np.concatenate(losses, 2)
      assert np.isfinite(values).all()
      membership = np.eye(g.max() + 1, dtype=np.float32)[g].T
      sums = np.einsum('af,sifk->asik', membership, values, optimize=True)
      avg = sums / membership.sum(1)[:, None, None, None]
      denom = membership @ clear.T.astype(np.float32)
      assert (denom > 0).all()
      subset = np.einsum(
        'af,sifk->asik', membership, values * clear[None, :, :, None], optimize=True
      )
      np.savez(dest, ce=avg, offsets=OFF, clear=subset / denom[:, None, :, None], count=denom)
    ce = np.load(dest)['ce'].sum(-1).mean(0)
    if name == 'none':
      ref = ce
    print(name, round(time.perf_counter() - t, 2), np.round(100 * (1 - ce / ref), 2), flush=True)


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('names', nargs='+')
  p.add_argument('--seed', type=int, default=62)
  p.add_argument('--split', default='validation')
  a = p.parse_args()
  fit(a.names, a.split, seed=a.seed)
