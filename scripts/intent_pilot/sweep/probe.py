"""Identical fresh decoders for comparing the information in frozen hindsight codes."""

import argparse
import contextlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from inputs import indices
from sweep import A, pilot

HORIZONS = (24, 42, 66, 90)
B = 512
# ControllerV1 factors, before packing the buttons into their joint label.
LIMITS = (2, 2, 2, 7, 13, 85)
CTRL = sum(LIMITS)
OUT = A + 3
MEASURES = ['own', 'other'] + [str(w) + what for w in HORIZONS for what in ['act', 'xy', 'gap']]


def context(r, c, s, o):
  # The counterpart's motion comes from its own row. No controller inputs in this state.
  a = s[:, None] + j.array([-18, -12, -6, 0])
  b = o[:, None] + j.array([-18, -12, -6, 0])

  def player(i):
    x = r[i]
    scalars = j.stack(
      (
        x[:, :, 0] / 70,
        x[:, :, 1] / 40,
        x[:, :, 2] / 2,
        x[:, :, 3] / 2,
        x[:, :, 4],
        x[:, :, 5],
        x[:, :, 6] / 2,
        c[i, -3] / 150,
        c[i, -2] / 60,
        c[i, -1] / 4,
      ),
      -1,
    )
    return j.concatenate((scalars.clip(-3, 3), jax.nn.one_hot(x[:, :, 7], A)), -1).reshape(
      len(i), -1
    )

  return j.concatenate(
    [
      player(a),
      player(b),
      jax.nn.one_hot(r[s, 8], 23),
      jax.nn.one_hot(r[o, 8], 23),
      r[s, 12:13] / 80,
    ],
    1,
  )


def controls(c, start):
  k = c[start[:, None] + j.arange(6), :6]
  return j.concatenate([jax.nn.one_hot(k[:, :, i], n) for i, n in enumerate(LIMITS)], 2)


@jax.jit
def features(r, c, s, o):
  # Observation s-19 and the already-committed s-6..s-1 inputs match the
  # indexing of _imitation_block_loss. Each controller probe sees only its
  # own past commands. The two probes have identical physical observations.
  obs = context(r, c, s - 19, o - 19)

  def control(side):
    prev = controls(c, side - 6)
    x = j.concatenate((obs, prev.mean(1), prev[:, -1]), 1)
    return x, controls(c, side).mean(1)

  current = context(r, c, s, o)
  sign = j.where(r[s, 9] == 0, 2 * r[s, 5] - 1, j.sign(r[s, 9]))
  future = []
  for w in HORIZONS:
    # Skip the already visible initial frame. Same scoring anchors for every method.
    end = r[s + w - 1]
    move = j.stack(
      (
        (end[:, 0] - r[s, 0]) * sign / 36,
        (end[:, 1] - r[s, 1]) / 30,
        (abs(end[:, 9]) - abs(r[s, 9])) / 42,
      ),
      1,
    ).clip(-2.5, 2.5)
    actions = jax.nn.one_hot(r[s[:, None] + j.arange(1, w), 7], A).mean(1)
    future.append(j.concatenate((actions, move), 1))
  return jax.tree.map(
    lambda x: x.astype(j.float16), (control(s), control(o), (current, j.concatenate(future, 1)))
  )


def init(key, d, h):
  def mat(k, i, o):
    return jax.random.normal(k, (i, o)) * np.sqrt(1.5 / i), j.zeros(o)

  a, b, c = jax.random.split(key, 3)
  return [mat(a, d + 64, 192), mat(b, 192, 128), mat(c, 128, h)]


def losses(params, xy, codes):
  z = jax.nn.one_hot(codes, 64) * 3

  def net(p, x):
    x = j.concatenate((x.astype(j.float32), z), 1)
    for layer in p[:-1]:
      x = jax.nn.gelu(pilot.layer(x, layer))
    return pilot.layer(x, p[-1])

  def ce(a, t):
    return -(jax.nn.log_softmax(a) * t).sum(-1)

  metrics = []
  for i in range(2):
    logits = net(params[i], xy[i][0])
    y = xy[i][1].astype(j.float32)
    scores = 0.0
    cursor = 0
    for n in LIMITS:
      scores += ce(logits[:, cursor : cursor + n], y[:, cursor : cursor + n])
      cursor += n
    metrics.append(scores)
  pred = net(params[2], xy[2][0]).reshape(-1, len(HORIZONS), OUT)
  target = xy[2][1].astype(j.float32).reshape(pred.shape)
  acts = ce(pred[:, :, :A], target[:, :, :A])
  err = (pred[:, :, A:] - target[:, :, A:]) ** 2
  for i in range(len(HORIZONS)):
    metrics.extend([acts[:, i], err[:, i, :2].mean(1), err[:, i, 2]])
  return j.stack(metrics, axis=1)


def trainer(steps):
  tx = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.15))

  @jax.jit
  def step(state, xy, labels, idx):
    params, opt = state

    def objective(p):
      loss = losses(p, jax.tree.map(lambda x: x[idx], xy), labels[idx])
      return loss[:, :2].mean() + loss[:, 2:].mean()

    grad = jax.grad(objective)(params)
    updates, opt = tx.update(grad, opt, params)
    return optax.apply_updates(params, updates), opt

  return step, tx


def load_xy(rows, ctrl, sides):
  parts = []
  for i in range(0, len(sides[0]), 4096):
    batch = [x[i : i + 4096] for x in sides]
    parts.append(jax.device_get(features(rows, ctrl, *[np.resize(v, 4096) for v in batch])))
  return jax.tree.map(lambda *x: np.concatenate(x)[: len(sides[0])], *parts)


def model_codes(name, split, n):
  if split == 'fresh':
    with contextlib.chdir('../fresh'):
      return model_codes(name, 'test', n)
  if name == 'none':
    return np.full(n, -1, np.int32)
  if name == 'random':
    return np.random.default_rng(15 + n).integers(0, 64, n, dtype=np.int32)
  root = 'models/' + name.split(':')[0] + '/'
  codes = np.load(root + split + '.npy')
  if name.endswith(':parent'):
    codes = codes // 4
  if name.endswith(':merged'):
    codes = np.load(root + 'ward.npy')[codes]
  assert len(codes) == n and codes.max() < 64
  return codes


def prepare(split):
  if split == 'fresh':
    with contextlib.chdir('../fresh'):
      return prepare('test')
  directory = Path('features')
  directory.mkdir(exist_ok=True)
  data = directory / (split + '.npz')
  s, o, g = indices(split)
  if not data.exists():
    select = (
      np.random.default_rng(239).choice(len(s), 393216, replace=False)
      if split == 'train'
      else np.arange(len(s))
    )
    xy = load_xy(
      jax.device_put(np.load('rows.npy')),
      jax.device_put(np.load('control.npy')),
      (s[select], o[select]),
    )
    np.savez(data, select=select, **{str(i): v for i, v in enumerate(jax.tree.leaves(xy))})
  with np.load(data) as f:
    xy = tuple((f[str(i)], f[str(i + 1)]) for i in (0, 2, 4))
    return xy, f['select'], g


def run(models, splits, steps, seed):
  assert jax.default_backend() == 'gpu'
  root = Path(f'probes{seed}')
  root.mkdir(exist_ok=True)
  xy, sel, g = prepare('train')
  test = {split: prepare(split) for split in splits}
  xy = jax.device_put(xy)
  step, tx = trainer(steps)
  evaluate = jax.jit(losses)
  keys = jax.random.split(jax.random.key(seed), 3)
  first = tuple(init(k, x.shape[1], y.shape[1]) for k, (x, y) in zip(keys, xy))
  order = np.random.default_rng(seed).integers(len(sel), size=(steps, B), dtype=np.int32)
  for name in models:
    path = root / (name + '.npz')
    if path.exists():
      with np.load(path) as saved:
        if all(s in saved for s in splits):
          continue
    t = time.perf_counter()
    codes = jax.device_put(model_codes(name, 'train', len(g))[sel])
    state = first, tx.init(first)
    for i in range(steps):
      state = step(state, xy, codes, order[i])
    results = {}
    for split, (x, idx, groups) in test.items():
      z = model_codes(name, split, len(groups))[idx]
      chunks = []
      for i in range(0, len(idx), 2048):
        sub = (i + np.arange(2048)) % len(idx)
        scores = evaluate(state[0], jax.tree.map(lambda v: v[sub], x), z[sub])
        chunks.append(np.asarray(scores)[: len(idx) - i])
      metrics = np.concatenate(chunks)
      assert np.isfinite(metrics).all()
      group = groups[idx]
      sums = np.stack([np.bincount(group, weights=y) for y in metrics.T], 1)
      results[split] = sums / np.bincount(group)[:, None]
      print(
        name,
        split,
        f'{time.perf_counter() - t:.1f}s',
        results[split].mean(0)[:5].round(4),
        flush=True,
      )
    np.savez(path, **results)
  (root / 'measures.json').write_text(json.dumps(dict(columns=MEASURES, steps=steps, seed=seed)))


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('models', nargs='*')
  p.add_argument('--test', action='store_true')
  p.add_argument('--fresh', action='store_true')
  p.add_argument('--seed', type=int, default=62)
  p.add_argument('--steps', type=int, default=3000)
  a = p.parse_args()
  names = a.models
  if not names:
    for p in sorted(Path('models').glob('*/run.json')):
      if p.parent.name.startswith(('flow-', 'space-', 'apart-', 'check')):
        continue
      names.append(p.parent.name)
      if json.loads(p.read_text())['spec']['family'].startswith('hier'):
        names.append(p.parent.name + ':parent')
      if (p.parent / 'ward.npy').exists():
        names.append(p.parent.name + ':merged')
  run(
    ['none', 'random'] + names,
    ['validation', 'fresh'] if a.fresh else ['validation', 'test'] if a.test else ['validation'],
    a.steps,
    a.seed,
  )
