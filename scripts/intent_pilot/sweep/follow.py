"""Re-read the same hindsight code as the 18/6 policy observes more of a play."""

import argparse
import contextlib
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from inputs import indices
from probe import CTRL, LIMITS, context, controls, init, model_codes, pilot

OFFSETS = (0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84)
B = 512


def load(split):
  with contextlib.chdir('../fresh' if split == 'fresh' else '.'):
    rows = jax.device_put(np.load('rows.npy'))
    pads = jax.device_put(np.load('control.npy'))
    s, o, g = indices('test' if split == 'fresh' else split)
    return rows, pads, j.asarray(s), j.asarray(o), g


def objective(params, rows, pads, s, o, z, shift):
  # Each block receives NEW observations and its actual previous controls.
  t = s + 6 * shift
  prev = controls(pads, t - 6)
  x = j.concatenate(
    (
      context(rows, pads, t - 19, o + 6 * shift - 19),
      prev.mean(1),
      prev[:, -1],
      jax.nn.one_hot(shift, len(OFFSETS)),
      jax.nn.one_hot(z, 64) * 3,
    ),
    1,
  )
  for layer in params[:-1]:
    x = jax.nn.gelu(pilot.layer(x, layer))
  logits = pilot.layer(x, params[-1])
  target = controls(pads, t).mean(1)
  total = 0
  for left, right in zip(np.cumsum([0, *LIMITS]), np.cumsum(LIMITS)):
    total -= j.sum(jax.nn.log_softmax(logits[:, left:right]) * target[:, left:right], 1)
  return total


def main(args):
  train = load('train')
  evaluation = load(args.split)
  t0 = time.perf_counter()
  size = context(*train[:2], train[2][:1], train[3][:1]).shape[-1] + 2 * CTRL + len(OFFSETS)
  first = init(jax.random.key(args.seed), size, CTRL)
  tx = optax.adam(optax.cosine_decay_schedule(0.002, args.steps, alpha=0.12))

  @jax.jit
  def step(state, r, c, s, o, labels, key):
    p, opt = state
    a, b = jax.random.split(key)
    idx = jax.random.randint(a, (B,), 0, len(s))
    off = jax.random.randint(b, (B,), 0, len(OFFSETS))

    def loss(q):
      return objective(q, r, c, s[idx], o[idx], labels[idx], off).mean()

    grad = jax.grad(loss)(p)
    updates, opt = tx.update(grad, opt, p)
    return optax.apply_updates(p, updates), opt

  predict = jax.jit(objective)
  keys = jax.random.split(jax.random.key(args.seed + 38), args.steps)
  g = evaluation[4]
  select = np.arange(0, len(g), 6)
  gs = g[select]
  out = Path(f'follow{args.seed}')
  out.mkdir(exist_ok=True)
  for name in ['none', 'random', *args.names]:
    dest = out / (name + '-' + args.split + '.npy')
    if not dest.exists():
      t = time.perf_counter()
      z = j.asarray(model_codes(name, 'train', len(train[2])))
      state = first, tx.init(first)
      for i in range(args.steps):
        state = step(state, *train[:4], z, keys[i])
      ev = model_codes(name, args.split, len(g))[select]
      means = []
      s, o = (np.asarray(v)[select] for v in evaluation[2:4])
      num = 4096
      idx = np.arange(num)
      for k, offset in enumerate(OFFSETS):
        pred = []
        for b in range(0, len(select), num):
          sub = (idx + b) % len(s)
          pred.append(
            np.asarray(
              predict(state[0], *evaluation[:2], s[sub], o[sub], ev[sub], np.full(num, k, np.int32))
            )[: len(s) - b]
          )
        means.append(np.bincount(gs, weights=np.concatenate(pred)) / np.bincount(gs))
      a = np.stack(means, 1)
      assert np.isfinite(a).all()
      np.save(dest, a)
      print(name, round(time.perf_counter() - t, 2), flush=True, end=' ')
    a = np.load(dest)
    if name == 'none':
      ref = a
    print(name, (100 * (1 - a.mean(0) / ref.mean(0))).round(2), flush=True)
  print('total', time.perf_counter() - t0)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('names', nargs='+')
  parser.add_argument('--split', choices=['validation', 'fresh'], default='validation')
  parser.add_argument('--seed', type=int, default=146)
  parser.add_argument('--steps', type=int, default=6000)
  main(parser.parse_args())
