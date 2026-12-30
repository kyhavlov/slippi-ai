"""Small frozen-vocabulary sweep. Files are local to the current run directory."""

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax
import train as pilot
from data import STRIDE

from inputs import indices

A, C, D, B = pilot.A, pilot.C, pilot.D, pilot.B
MAX = 64


@dataclass(frozen=True)
class Trial:
  name: str
  w: int = 42
  k: int = 64
  family: str = 'flat'
  view: str = 'full'
  perturb: str = 'mask'
  context: float = 0.0
  action: float = 0.05
  pooled: float = 0.24
  seed: int = 7
  steps: int = 6000
  consistency: float = 0.0


def grid():
  for w in (42, 24, 66, 90):
    for k in (64, 32, 16, 8):
      yield Trial(f'w{w}k{k}', w, k)


def initialize(w, key, family):
  keys = iter(jax.random.split(key, 8))

  def mat(a, b):
    return (jax.random.normal(next(keys), (a, b)) * np.sqrt(1.6 / a), j.zeros(b))

  n = w // STRIDE
  decoder = [mat(C + A + 46 + D, 256), mat(256, n * 64), mat(64, STRIDE * (A + C))]
  if family.startswith('bag') or family == 'hierbag':
    bins = 1 if family == 'hierbag' else int(family[3:])
    assert w % bins == 0
    encoder = [mat(C + A + 1, 64), mat(bins * 64, 256), mat(256, D)]
  else:
    encoder = [mat(STRIDE * (C + A + 1), 64), mat(n * 64, 256), mat(256, D)]
  return dict(decode=decoder, encode=encoder)


def frame_features(r):
  x, y, vx, vy, ground, face, jumps, act, char, dx, dy, opp, edge, _ = j.moveaxis(r, -1, 0)
  sign = j.where(dx[:, :1] == 0, 2 * face[:, :1] - 1, j.sign(dx[:, :1]))

  def delta(x):
    return x - x[:, :1]

  f = j.stack(
    [
      delta(x) * sign / 30,
      delta(y) / 26,
      vx * sign / 2,
      vy / 2.5,
      dx * sign / 60,
      dy / 40,
      delta(abs(dx)) / 36,
      (edge - abs(x)) / 45,
      y / 35,
      2 * ground - 1,
      (2 * face - 1) * sign,
      jumps - 1,
    ],
    -1,
  ).clip(-2.5, 2.5)
  target = j.concatenate((f, jax.nn.one_hot(act, A)), -1)
  ctx = j.concatenate(
    (target[:, 0], jax.nn.one_hot(char[:, 0], 23), jax.nn.one_hot(opp[:, 0], 23)), 1
  )
  return target, ctx


def encode(params, x, mask, family):
  a, b, c = params['encode']
  x = j.concatenate((x * mask, mask), axis=2)
  if family.startswith('bag') or family == 'hierbag':
    z = jax.nn.gelu(pilot.layer(x, a)) * mask
    bins = 1 if family == 'hierbag' else int(family[3:])
    m = mask.reshape(len(x), bins, -1, 1).mean(2)
    x = z.reshape(len(x), bins, -1, 64).mean(2) / m.clip(0.01)
  else:
    x = jax.nn.gelu(pilot.layer(x.reshape(len(x), x.shape[1] // STRIDE, -1), a))
  return pilot.normalize(pilot.layer(jax.nn.gelu(pilot.layer(x.reshape(len(x), -1), b)), c))


def decode(params, z, context, w):
  a, b, c = params['decode']
  x = j.concatenate((context, z * 4), axis=1)
  x = jax.nn.gelu(pilot.layer(x, a))
  x = jax.nn.gelu(pilot.layer(x, b).reshape(len(x), w // STRIDE, 64))
  return pilot.layer(x, c).reshape(len(x), w, -1)


def assignment(e, book, k):
  d = pilot.distances(e, book)
  return j.where(j.arange(MAX) < k, d, 1e4)


def update(book, e, ids):
  avg = pilot.normalize(jax.nn.one_hot(ids, MAX).T @ e)
  return pilot.normalize(0.92 * book + 0.08 * avg)


def objective(pred, x, weights):
  err = pred[:, :, :C] - x[:, :, :C]
  groups = j.stack([j.mean(err[:, :, a:b] ** 2) for a, b in pilot.GROUPS])
  logits, act = pred[:, :, C:], x[:, :, C:]
  ce = optax.softmax_cross_entropy(logits, act).mean()
  avg = jax.nn.softmax(logits, -1).mean(1)
  pooled = -(act.mean(1) * j.log(avg + 1e-7)).sum(1).mean()
  return j.vdot(groups, j.array(pilot.SCALES)) + weights[0] * ce + weights[1] * pooled


def transforms(w, perturb, key):
  mask = j.ones((B, w, 1))
  ka, kb, kc = jax.random.split(key, 3)
  if perturb in ('mask', 'warp', 'crop', 'shift'):
    length = jax.random.randint(ka, (B, 1), 0, 3)
    offset = jax.random.randint(kb, (B, 1), 0, w // STRIDE + 1 - length)
    pos = j.arange(w) // STRIDE - offset
    mask = ((pos < 0) | (pos >= length))[:, :, None].astype(j.float32)
  ix = j.arange(w)[None, :]
  if perturb == 'warp':
    # Shift the middle knot while retaining both endpoints and time order.
    shift = jax.random.uniform(kc, (B, 1), minval=-0.18, maxval=0.18)
    ix = j.rint(ix + 2 * shift * j.minimum(ix, w - 1 - ix)).astype(j.int32)
  if perturb == 'crop':
    cut = jax.random.randint(kc, (B, 1), 0, w // 3 + 1)
    start = jax.random.randint(jax.random.fold_in(kc, 3), (B, 1), 0, cut + 1)
    ix = start + j.rint(ix * ((w - 1 - cut) / (w - 1))).astype(j.int32)
  return mask, ix


def input_view(x, view):
  if view == 'full':
    return x
  if view == 'anchor':
    # Freeze the opponent at its initial position in the perspective mirror.
    dx = x[:, 0:1, 4] * 60 - x[:, :, 0] * 30
    dy = x[:, 0:1, 5] * 40 - x[:, :, 1] * 26
    gap = abs(dx) - abs(dx[:, :1])
    return x.at[:, :, 4:7].set(j.stack([dx / 60, dy / 40, gap / 36], -1).clip(-2.5, 2.5))
  if view == 'self':
    return x.at[:, :, 4:7].set(0)
  if view == 'path':
    # Start-relative focal motion, independent of the stage and current opponent.
    return x.at[:, :, 4:9].set(0)
  if view == 'last':
    # Only the initial spacing is visible. No later opponent positions.
    return x.at[:, :, 4:7].set(j.broadcast_to(x[:, :1, 4:7], x[:, :, 4:7].shape))
  if view == 'noact':
    return x.at[:, :, C:].set(0)
  if view == 'actions':
    return x.at[:, :, :C].set(0)
  if view == 'relative':
    return x.at[:, :, 7:9].set(0)
  if view == 'body':
    sign = x[:, 0:1, 10]
    return x.at[:, :, j.array([0, 2, 4, 10])].multiply(sign[:, :, None])
  if view == 'novel':
    return x.at[:, :, 2:4].set(0)
  if view == 'deltas':
    # Retain changes only for spacing and stage.
    return x.at[:, :, 4:9].set(x[:, :, 4:9] - x[:, 0:1, 4:9])
  if view == 'minimal':
    return x.at[:, :, 4:9].set(0).at[:, :, 10:].set(0)
  raise ValueError(view)


@lru_cache(None)
def build(w, family, view, perturb, steps):
  tx = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.12))

  def get(rows, starts):
    return frame_features(rows[starts[:, None] + j.arange(w)])

  @jax.jit
  def init(rows, initial, key):
    params = initialize(w, key, family)
    x, _ = get(rows, initial)
    book = encode(params, input_view(x, view), j.ones((MAX, w, 1)), family)
    res = 0.1 * pilot.normalize(jax.random.normal(jax.random.fold_in(key, 1), (MAX, D)))
    return params, tx.init(params), book, res

  @jax.jit
  def step(state, rows, starts, key, k, settings):
    params, opt, book, res = state
    mask, ix = transforms(w, perturb, key)
    x, ctx = get(rows, starts)
    feat = input_view(x, view)[j.arange(B)[:, None], ix]
    if perturb == 'shift':
      delta = jax.random.choice(jax.random.fold_in(key, 73), j.array([-12, -6, 6, 12]), (len(x),))
      shifted = input_view(get(rows, starts + delta)[0], view)
    target = get(rows, starts + w)[0] if family == 'predict' else x

    def loss(p):
      e = encode(p, feat, mask, family)
      dist = assignment(e, book, k)
      ids = dist.argmin(1)
      nearest = book[ids]
      child = ids
      if family.startswith('hier'):
        refinements = pilot.distances(e - nearest, res)
        child = j.where((j.arange(MAX) // 4) == ids[:, None], refinements, 1e4).argmin(1)
        keep = jax.random.bernoulli(jax.random.fold_in(key, 3), 0.5, (B, 1))
        nearest = nearest + res[child] * keep
      z = e + jax.lax.stop_gradient(nearest - e)
      show = jax.random.bernoulli(jax.random.fold_in(key, 6), settings[2], (B, 1))
      if family == 'hier_detail':
        show = keep
      if family == 'hier_coarse':
        show = ~keep
      pred = decode(p, z, ctx * show, w)
      rec = objective(pred, target, settings[:2])
      commit = ((e - jax.lax.stop_gradient(nearest)) ** 2).sum(1).mean()
      if perturb == 'shift':
        e2 = encode(p, shifted, j.ones_like(mask), family)
        commit += settings[3] * ((e - e2) ** 2).sum(1).mean()
      return rec + 0.12 * commit, (rec, e, ids, child)

    (_, (rec, e, ids, child)), grad = jax.value_and_grad(loss, has_aux=True)(params)
    updates, opt = tx.update(grad, opt, params)
    if family.startswith('hier'):
      one = jax.nn.one_hot(child, MAX).T
      means = one @ (e - book[ids]) / one.sum(1, keepdims=True).clip(1)
      res = j.where(one.sum(1, keepdims=True) > 0, 0.93 * res + 0.07 * means, res)
    return (optax.apply_updates(params, updates), opt, update(book, e, ids), res), rec

  @jax.jit
  def assign(params, book, res, rows, starts, k):
    x, _ = get(rows, starts)
    e = encode(params, input_view(x, view), j.ones((len(x), w, 1)), family)
    dist = assignment(e, book, k)
    if family.startswith('hier'):
      ids = dist.argmin(1)
      child = pilot.distances(e - book[ids], res)
      dist = j.where(j.arange(MAX) // 4 == ids[:, None], child, 1.0e4)
    return dist

  return init, step, assign


def paths(spec):
  return Path('models') / spec.name


def save_codes(spec, rows, idx, params, book, res, assign, prefix=''):
  path = paths(spec)
  for split, starts in idx.items():
    ids = []
    for i in range(0, len(starts), 4096):
      s = starts[i : i + 4096]
      d = assign(params, book, res, rows, j.asarray(np.resize(s, 4096)), spec.k)
      ids.append(np.array(d.argmin(1), dtype=np.uint8)[: len(s)])
    codes = np.concatenate(ids)
    np.save(path / f'{prefix}{split}.npy', codes)
    if split != 'train':
      probs = np.bincount(codes) / len(codes)
      probs = probs[probs > 0]
      print(
        split, len(probs), f'eff={np.exp(-np.dot(probs, np.log(probs))):.2f}', end=' ', flush=True
      )
  print(flush=True)


def train(spec, rows, idx):
  path = paths(spec)
  path.mkdir(exist_ok=True, parents=True)
  w, k = spec.w, spec.k
  assert w % STRIDE == 0 and w * (1 + (spec.family == 'predict')) <= 114
  assert not spec.family.startswith('hier') or k == 16
  print(spec.name, end=' ', flush=True)
  train_idx = idx['train']
  init, step, assign = build(w, spec.family, spec.view, spec.perturb, spec.steps)
  t = time.perf_counter()
  rng = np.random.default_rng(917)
  key = jax.random.key(spec.seed)
  state = init(rows, rng.choice(train_idx, MAX), key)
  samples = np.random.default_rng(4402).choice(train_idx, (spec.steps, B))
  keys = jax.random.split(jax.random.key(830), spec.steps)
  settings = j.asarray([spec.action, spec.pooled, spec.context, spec.consistency], j.float32)
  for i in range(spec.steps):
    state, loss = step(state, rows, samples[i], keys[i], k, settings)
    if i == 99:
      initial = float(loss)
      begin = time.perf_counter()
  final = float(loss)
  assert np.isfinite(final)
  end = time.perf_counter()
  params, _, book, res = state
  saved = {'book': book, 'res': res}
  for name, layers in params.items():
    for i, (a, b) in enumerate(layers):
      saved[f'{name}{i}a'] = a
      saved[f'{name}{i}b'] = b
  np.savez(path / 'weights.npz', **saved)
  print(
    f'{initial:.3f} -> {final:.3f} {end - t:.2f}s {(end - begin) * 1e3 / (spec.steps - 100):.3f} ms',
    end=' ',
    flush=True,
  )
  save_codes(spec, rows, idx, params, book, res, assign)
  (path / 'run.json').write_text(
    json.dumps(
      dict(
        spec=asdict(spec),
        seconds=end - t,
        warm_ms=(end - begin) * 1e3 / (spec.steps - 100),
        total=time.perf_counter() - t,
        loss=final,
      ),
      indent=2,
    )
  )


def restore(path):
  spec = Trial(**json.loads((path / 'run.json').read_text())['spec'])
  data = np.load(path / 'weights.npz')
  params = {
    key: [(data[f'{key}{i}a'], data[f'{key}{i}b']) for i in range(3)]
    for key in ('encode', 'decode')
  }
  return (
    spec,
    params,
    data['book'],
    data['res'],
    build(spec.w, spec.family, spec.view, spec.perturb, spec.steps)[2],
  )


def trials(group):
  if group == 'grid':
    yield from grid()
  elif group == 'extra':
    for w in [24, 42, 66, 90]:
      yield Trial(f'h{w}', w, 16, 'hier')
    for k in [16, 32, 64]:
      yield Trial(f'ctx{k}', k=k, context=1.0)
      yield Trial(f'warp{k}', k=k, perturb='warp')
      yield Trial(f'pred{k}', w=24, k=k, family='predict')
    for v in ['anchor', 'self', 'noact', 'actions', 'relative']:
      yield Trial(v, view=v)
    yield Trial('nomask', perturb='none')
    yield Trial('framewise', action=0.55, pooled=0.0)
    yield Trial('motion', action=0.12, pooled=0.0)
    yield Trial('p42', family='predict')
  elif group == 'views':
    for w in [24, 42, 66, 90]:
      for k in [16, 64]:
        if w != 42:
          yield Trial(f'ctx{w}-{k}', w, k, context=1.0)
        yield Trial(f'mix{w}-{k}', w, k, context=0.5)
    for v in ['body', 'novel', 'deltas', 'minimal']:
      yield Trial(v, view=v)
    for k in [16, 64]:
      yield Trial(f'crop{k}', k=k, perturb='crop')
      yield Trial(f'own{k}', k=k, view='self', context=1.0)
      yield Trial(f'anchor{k}', k=k, view='anchor', context=1.0)
      yield Trial(f'act{k}', k=k, view='actions', context=1.0)
    yield Trial('hybrid', 42, 16, 'hier', context=0.5)
    yield Trial('condition', 42, 16, 'hier', context=1.0)
    yield Trial('cond_h66', 66, 16, 'hier', context=1.0)
    yield Trial('predictCtx', 24, 64, 'predict', context=1.0)
  elif group == 'persistence':
    for context, name in [(0, 'window'), (0.5, 'mix'), (1.0, 'ctx')]:
      for strength in [0.25, 1.0, 4.0]:
        yield Trial(
          f'{name}-s{int(100 * strength)}', perturb='shift', context=context, consistency=strength
        )
    for context in [0.25, 0.75]:
      yield Trial(f'part{int(100 * context)}', context=context)
    for w in [30, 36, 48, 54]:
      for context, name in [(0.0, 'plain'), (0.5, 'part'), (1.0, 'ctx')]:
        yield Trial(f'{name}{w}f', w=w, context=context)
    for strength in [0.35, 0.65, 1.0]:
      yield Trial(f'weight{int(100 * strength)}', context=0.5, pooled=strength)
    yield Trial('direction', context=0.5, view='deltas')
    yield Trial('partself', context=0.5, view='self')
  elif group == 'pooled':
    for bins in (1, 2, 3, 7):
      for ctx, label in [(0.0, 'plain'), (0.5, 'part'), (1.0, 'ctx')]:
        yield Trial(f'{label}-bag{bins}', family=f'bag{bins}', context=ctx)
    for w in (42, 66):
      for style in ['detail', 'coarse']:
        yield Trial(f'{style}{w}', w, 16, 'hier_' + style)
    for k in (16, 32, 64):
      for view in ['full', 'self']:
        yield Trial(
          f'balance-{view}{k}',
          k=k,
          view=view,
          context=0.5,
          pooled=0.5,
          perturb='shift',
          consistency=1.0,
        )
    yield Trial('broad', 42, 16, 'hier', context=0.5, pooled=0.5, perturb='shift', consistency=1.0)
    yield Trial(
      'broadself',
      42,
      16,
      'hier',
      view='self',
      context=0.5,
      pooled=0.5,
      perturb='shift',
      consistency=1.0,
    )
  elif group == 'simple':
    for view in ('full', 'self', 'last', 'path'):
      for k in (32, 64):
        yield Trial(f'pool-{view}{k}', k=k, view=view, context=0.5, pooled=0.5, family='bag1')
    for view in ('path', 'last'):
      yield Trial(
        f'balance-{view}64', view=view, context=0.5, pooled=0.5, perturb='shift', consistency=1.0
      )
    for bins in (1, 2, 3):
      for view in ('full', 'self'):
        yield Trial(f'time{bins}-{view}', family=f'bag{bins}', view=view, context=0.75, pooled=0.35)
    for k in (16, 32, 64):
      yield Trial(f'compact{k}', k=k, context=0.5, view='self', pooled=0.35, family='bag1')
    yield Trial(
      'compact-nomask', context=0.5, view='self', pooled=0.35, family='bag1', perturb='none'
    )
    yield Trial('compact-motion', context=0.5, view='noact', pooled=0.35, family='bag1')
  elif group == 'last':
    for view in ['self', 'full']:
      for k in (8, 16, 32):
        yield Trial(f'time1-{view}{k}', k=k, family='bag1', view=view, context=0.75, pooled=0.35)
      yield Trial(f'ordered-{view}', view=view, context=0.75, pooled=0.35)
      yield Trial(
        f'pooled-hier-{view}', k=16, view=view, family='hierbag', context=0.75, pooled=0.35
      )
    for view in ['last', 'path', 'actions', 'noact', 'deltas']:
      yield Trial(f'time1-{view}', family='bag1', view=view, context=0.75, pooled=0.35)
    for seed in [7, 8]:
      yield Trial(f'check{seed}', seed=seed)
  elif group == 'halves':
    for m in trials('simple'):
      if m.name in ['time2-self', 'time2-full', 'time3-self']:
        for seed in (8, 9):
          yield replace(m, name=f'{m.name}-seed{seed}', seed=seed)
  elif group == 'sizes':
    for k in [8, 16, 32]:
      base = Trial(f'time2-self{k}', k=k, family='bag2', view='self', context=0.75, pooled=0.35)
      for seed in [7, 8, 9]:
        yield replace(base, name=base.name if seed == 7 else f'{base.name}-seed{seed}', seed=seed)
  elif group == 'match':
    for m in trials('last'):
      if m.name in ['ordered-self', 'ordered-full', 'time1-self32', 'time1-self16']:
        for seed in (8, 9):
          yield replace(m, name=f'{m.name}-seed{seed}', seed=seed)
  elif group == 'confirm':
    for g in ['simple', 'pooled']:
      for m in trials(g):
        if m.name in [
          'balance-full64',
          'balance-self64',
          'balance-full32',
          'part-bag1',
          'ctx-bag1',
          'compact64',
          'compact32',
          'time1-full',
          'time1-self',
          'pool-full64',
        ]:
          for seed in (8, 9):
            yield replace(m, name=f'{m.name}-seed{seed}', seed=seed)
  elif group == 'replicate':
    for g in ['grid', 'extra', 'views', 'persistence']:
      for m in trials(g):
        if m.name in [
          'w42k64',
          'ctx64',
          'mix42-64',
          'hybrid',
          'h42',
          'ctx24-64',
          'ctx66-64',
          'w42k16',
          'ctx16',
          'own64',
          'mix-s100',
          'weight65',
          'partself',
        ]:
          for seed in (8, 9):
            yield replace(m, name=f'{m.name}-seed{seed}', seed=seed)
  else:
    raise ValueError(group)


def run(specs):
  assert jax.default_backend() == 'gpu'
  idx = {split: indices(split)[0] for split in ['train', 'validation', 'test']}
  rows = jax.device_put(np.load('rows.npy'))
  print(jax.devices(), [len(s) for s in idx.values()])
  for spec in specs:
    if not (paths(spec) / 'run.json').exists():
      train(spec, rows, idx)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('groups', nargs='+')
  opts = parser.parse_args()
  run([t for g in opts.groups for t in trials(g)])
