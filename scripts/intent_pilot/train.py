"""Small, discrete trajectory autoencoder, using no policy weights or controller inputs."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from slippi_ai import jax_cache
import jax
import jax.numpy as jnp
import optax

from data import LABELS, WINDOW, STRIDE

K, D, B = 64, 32, 512
A = len(LABELS)
# Continuous targets: movement (4), relationship (3), stage (2), state (3).
C = 12
GROUPS = [(0, 4), (4, 7), (7, 9), (9, 12)]
SCALES = (1.0, 0.55, 0.25, 0.45)
WEIGHT = 0.55
METRICS = [
  'loss',
  'movement',
  'relative',
  'stage',
  'state',
  'action_ce',
  'action_acc',
  'end_x_mae',
  'end_y_mae',
  'end_gap_mae',
]
jax_cache.configure()
jax.config.update('jax_default_matmul_precision', 'high')


def features(rows, starts):
  r = rows[starts[:, None] + jnp.arange(WINDOW)]
  x, y, vx, vy, ground, face, jumps, act, char, dx, dy, opp, edge, _ = jnp.moveaxis(r, -1, 0)
  sign = jnp.where(dx[:, :1] == 0, 2 * face[:, :1] - 1, jnp.sign(dx[:, :1]))

  def diff(a):
    return a - a[:, :1]

  f = jnp.stack(
    [
      diff(x) * sign / 30,
      diff(y) / 26,
      vx * sign / 2,
      vy / 2.5,
      dx * sign / 60,
      dy / 40,
      diff(jnp.abs(dx)) / 36,
      (edge - jnp.abs(x)) / 45,
      y / 35,
      2 * ground - 1,
      (2 * face - 1) * sign,
      jumps - 1,
    ],
    axis=-1,
  ).clip(-2.5, 2.5)
  actions = jax.nn.one_hot(act, A)
  target = jnp.concatenate((f, actions), -1)
  context = jnp.concatenate(
    (target[:, 0], jax.nn.one_hot(char[:, 0], 23), jax.nn.one_hot(opp[:, 0], 23)), 1
  )
  return target, context


def normalize(x):
  return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-8)


def layer(x, params):
  w, b = params
  return x @ w + b


def initialize(key, mode):
  keys = iter(jax.random.split(key, 8))

  def weights(size, width):
    return (jax.random.normal(next(keys), (size, width)) * np.sqrt(1.6 / size), jnp.zeros(width))

  params = dict(
    decode=[weights(C + A + 46 + D, 256), weights(256, 7 * 64), weights(64, STRIDE * (A + C))]
  )
  if mode not in ('kmeans', 'start'):
    params['encode'] = [weights(STRIDE * (C + A + 1), 64), weights(7 * 64, 256), weights(256, D)]
  return params


def encode(params, x, mask):
  a, b, c = params['encode']
  x = jnp.concatenate((x * mask, mask), axis=2)
  x = jax.nn.gelu(layer(x.reshape(len(x), 7, -1), a))
  return normalize(layer(jax.nn.gelu(layer(x.reshape(len(x), -1), b)), c))


def decode(params, z, context):
  a, b, c = params['decode']
  x = jnp.concatenate((context, z * 4), axis=1)
  x = jax.nn.gelu(layer(x, a))
  x = jax.nn.gelu(layer(x, b).reshape(len(x), 7, 64))
  return layer(x, c).reshape(len(x), WINDOW, -1)


def distances(x, centers):
  return (
    jnp.sum(x * x, axis=1)[:, None] + jnp.sum(centers * centers, axis=1)[None] - 2 * x @ centers.T
  ).clip(0)


def flat(x):
  scale = [np.sqrt(w / (b - a)) for (a, b), w in zip(GROUPS, SCALES) for _ in range(b - a)]
  return (x * jnp.array(scale + [np.sqrt(WEIGHT)] * A, dtype=x.dtype)).reshape(len(x), -1)


def loss_stats(pred, target, rows, starts):
  err = pred[:, :, :C] - target[:, :, :C]
  groups = jnp.stack([jnp.mean(err[:, :, a:b] ** 2) for a, b in GROUPS])
  logits, act = pred[:, :, C:], target[:, :, C:]
  ce = optax.softmax_cross_entropy(logits, act).mean()
  correct = jnp.mean(logits.argmax(2) == act.argmax(2))
  loss = jnp.vdot(groups, jnp.array(SCALES)) + WEIGHT * ce
  first, last = rows[starts], rows[starts + WINDOW - 1]
  sign = jnp.where(first[:, 9] == 0, 2 * first[:, 5] - 1, jnp.sign(first[:, 9]))
  actual = jnp.stack(
    (
      (last[:, 0] - first[:, 0]) * sign,
      last[:, 1] - first[:, 1],
      abs(last[:, 9]) - abs(first[:, 9]),
    ),
    1,
  )
  end = jnp.abs(pred[:, -1, jnp.array([0, 1, 6])] * jnp.array([30, 26, 36]) - actual).mean(0)
  return jnp.concatenate((loss[None], groups, ce[None], correct[None], end))


# All ablations operate on every frame and every category identically.
# (framewise CE weight, window-average CE weight, bounded path weight)
LOSSES = {
  'motion': (0.12, 0.0, 0.0),
  'pooled': (0.05, 0.24, 0.0),
  'path': (0.12, 0.0, 0.65),
  'both': (0.05, 0.24, 0.65),
  'alone': (0.05, 0.24, 0.0),
  'plain': (0.12, 0.0, 0.0),
  'geometry': (0.05, 0.24, 0.0),
  'distribution': (0.0, 0.36, 0.0),
  'temporal': (0.05, 0.24, 0.0),
}


def forward(params, book, rows, starts, mask, mode, weights=(WEIGHT, 0.0, 0.0)):
  x, ctx = features(rows, starts)
  if mode not in ('kmeans', 'start'):
    e = encode(params, x, mask)
    dist = distances(e, book)
    nearest = book[dist.argmin(1)]
    z = e + jax.lax.stop_gradient(nearest - e)
    commit = ((e - jax.lax.stop_gradient(nearest)) ** 2).sum(1).mean()
  else:
    e = jnp.zeros((len(x), D))
    dist = distances(flat(x), book) if mode == 'kmeans' else jnp.zeros((len(x), 1))
    z = params['code'][dist.argmin(1)] if mode == 'kmeans' else e
    commit = 0.0
  if mode == 'geometry':
    ctx = ctx.at[:, C:].set(0)
  if mode == 'alone':
    ctx = jnp.zeros_like(ctx)
  pred = decode(params, z, ctx)
  stats = loss_stats(pred, x, rows, starts)
  per_frame, pooled, path = weights
  loss = stats[0] + (per_frame - WEIGHT) * stats[5] + 0.12 * commit
  if pooled:
    # Match the action distribution without requiring exact timing.
    p = jax.nn.softmax(pred[:, :, C:], -1).mean(1)
    loss -= pooled * jnp.mean((x[:, :, C:].mean(1) * jnp.log(p + 1e-7)).sum(1))
  if path:
    # Retain short displacements while limiting the leverage of extreme motion.
    def trajectory(a):
      return jnp.tanh(1.7 * a[:, :, jnp.array([0, 1, 4, 5, 6])])

    loss += path * jnp.mean((trajectory(pred) - trajectory(x)) ** 2)
  return loss, (stats, dist, e)


def kmeans(rows, train):
  rng = np.random.default_rng(1123)
  xs = jax.jit(lambda data, s: flat(features(data, s)[0]))(
    rows, jnp.asarray(rng.choice(train, 65536, replace=False))
  )

  @jax.jit
  def update(centers, xs):
    ids = distances(xs, centers).argmin(1)
    sums = jax.nn.one_hot(ids, K).T
    return (sums @ xs) / sums.sum(1, keepdims=True).clip(1)

  centers = xs[:K]
  for _ in range(40):
    centers = update(centers, xs)
  return centers


def make_step(mode, masked, steps, weights_for_loss, temporal):
  tx = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.12))

  @jax.jit
  def step(state, rows, starts, key):
    params, opt, book = state
    # Hide 0, 1 or 2 complete six-frame blocks. All 42 frames remain targets.
    mask = jnp.ones((B, WINDOW, 1))
    if masked:
      ka, kb = jax.random.split(key)
      length = jax.random.randint(ka, (B, 1), 0, 3)
      offset = jax.random.randint(kb, (B, 1), 0, 8 - length)
      pos = jnp.arange(WINDOW) // STRIDE - offset
      mask = ((pos < 0) | (pos >= length))[:, :, None].astype(jnp.float32)

    def objective(p):
      loss, (stats, dist, e) = forward(p, book, rows, starts, mask, mode, weights_for_loss)
      if temporal:
        # Neighbors overlap by 36 frames, with separate masks and separate codes.
        loss += 0.22 * jnp.mean(1 - jnp.sum(e[::2] * e[1::2], axis=1))
      return loss, (stats, dist, e)

    (_, (stats, dist, e)), grad = jax.value_and_grad(objective, has_aux=True)(params)
    updates, opt = tx.update(grad, opt, params)
    params = optax.apply_updates(params, updates)
    if mode not in ('kmeans', 'start'):
      # Spherical online k-means. Only the encoder gets straight-through gradients.
      assign = jax.nn.one_hot(dist.argmin(1), K).T
      avg = normalize(assign @ e)
      book = normalize(0.92 * book + 0.08 * avg)
    return (params, opt, book), stats

  return tx, step


def evaluate(state, rows, starts, fn):
  params, _, book = state
  chunk = 2048
  stats, dist = [], []
  for i in range(0, len(starts), chunk):
    values = starts[i : i + chunk]
    a, d = fn(params, book, rows, jnp.asarray(values))
    stats.append(np.asarray(a) * len(values))
    dist.append(np.asarray(d))
  d = np.concatenate(dist)
  p = np.bincount(d.argmin(1), minlength=d.shape[1]) / len(d)
  freq = p[p > 0]
  m = dict(zip(METRICS, map(float, np.sum(stats, 0) / len(starts))))
  m.update(
    used=len(freq),
    perplexity=float(np.exp(-np.sum(freq * np.log(freq)))),
    largest=float(freq.max()),
  )
  return m, d


def train(name, rows, train_starts, steps, seed, final):
  masked = name == 'masked' or name in LOSSES
  mode = 'alone' if name in ('alone', 'plain', 'distribution', 'temporal') else name
  weights_for_loss = LOSSES.get(name, (WEIGHT, 0.0, 0.0))
  tx, step = make_step(mode, masked, steps, weights_for_loss, name == 'temporal')
  t0 = time.perf_counter()
  rng = np.random.default_rng(917)
  key = jax.random.key(seed)
  params = initialize(key, mode)
  if mode not in ('kmeans', 'start'):
    key1 = jnp.asarray(rng.choice(train_starts, K))
    book = encode(params, features(rows, key1)[0], jnp.ones((K, WINDOW, 1)))
  elif mode == 'kmeans':
    book = kmeans(rows, train_starts)
    params['code'] = normalize(jax.random.normal(key, (K, D)))
  else:
    book = jnp.zeros((1, D))
  state = (params, tx.init(params), book)
  size = sum(x.size for x in jax.tree.leaves(params))
  print(name, 'parameters', size, '+ book', book.size, flush=True)
  samples = np.random.default_rng(4402).choice(train_starts, (steps, B))
  if name == 'temporal':
    i = np.searchsorted(train_starts, samples[:, ::2])
    neighbor = np.where(
      train_starts[(i + 1) % len(train_starts)] - samples[:, ::2] == STRIDE, i + 1, i - 1
    )
    samples[:, 1::2] = train_starts[neighbor]
    assert (np.abs(samples[:, 1::2] - samples[:, ::2]) == STRIDE).all()
  keys = jax.random.split(jax.random.key(830), steps)
  report = {}
  for i in range(1, steps + 1):
    state, stats = step(state, rows, samples[i - 1], keys[i - 1])
    if i in (1, 100, 500, steps) or i % 1000 == 0:
      values = np.asarray(stats)
      assert np.isfinite(values).all()
      elapsed = time.perf_counter() - t0
      if i == 100:
        warm = elapsed
      report[i] = [round(elapsed, 3), round(float(values[0]), 5)]
      print(f'{i:5} steps in {elapsed:6.2f}s   batch loss {values[0]:.4f}', flush=True)

  @jax.jit
  def predict(params, book, rows, s):
    _, (values, dist, _) = forward(params, book, rows, s, jnp.ones((len(s), WINDOW, 1)), mode)
    return values, dist

  info = dict(
    parameters=size,
    seed=seed,
    weights_for_loss=weights_for_loss,
    history=report,
    steps=steps,
    batch=B,
    warm_ms=1000 * (elapsed - warm) / (steps - 100),
  )
  for split in ['validation', 'test'] if final else ['validation']:
    ids = np.load(split + '.npy')
    sub, d = evaluate(state, rows, ids, predict)
    assert mode == 'start' or (d.shape[1] == K and sub['used'] > 1)
    info[split] = sub
    print(name, split, json.dumps({k: round(v, 4) for k, v in sub.items()}), flush=True)
    if mode != 'start':
      prefix = name if seed == 7 else f'{name}-seed{seed}'
      np.save(f'{prefix}-{split}.npy', d)
  if seed != 7:
    name += '-seed' + str(seed)
  Path(name + '.json').write_text(json.dumps(info, indent=2))
  np.savez(
    name + '.npz',
    book=np.array(state[2]),
    **{
      '/'.join(str(k.key if hasattr(k, 'key') else k.idx) for k in path): np.asarray(x)
      for path, x in jax.tree_util.tree_leaves_with_path(state[0])
    },
  )
  print('Total', name, round(time.perf_counter() - t0, 2), 's', flush=True)


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('models', nargs='+', choices=['vq', 'masked', 'start', 'kmeans', *LOSSES])
  ap.add_argument('--steps', type=int, default=6000)
  ap.add_argument('--seed', type=int, default=7)
  ap.add_argument('--test', action='store_true')
  args = ap.parse_args()
  assert args.steps > 100 and jax.default_backend() == 'gpu'
  print(jax.devices())
  rows = jax.device_put(np.load('rows.npy'))
  starts = np.load('train.npy')
  for name in args.models:
    train(name, rows, starts, args.steps, args.seed, args.test)
