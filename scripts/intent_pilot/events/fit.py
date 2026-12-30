"""One discrete code reconstructs a sequence of moves, coarse trajectory and spacing."""

import json
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from slippi_ai.jax_cache import configure

configure()
import jax
import jax.numpy as j
import numpy as np
import optax
from sweep import update
from train import layer, normalize

D = 32
B = 512
T = 9
MID = T // 2


@dataclass(frozen=True)
class Spec:
  name: str
  k: int = 64
  target: int = 1  # coarse, intermediate, fine, coarse with charge
  radius: int = 2
  focus: float = 0.5
  ordered: float = 0.62
  motion: float = 0.8
  gap: float = 0.16
  stage: float = 0.10
  mask: float = 0.12
  extra: int = 0
  raw: float = 1.0
  group: float = 1.0
  spacing: float = 1.0
  body: float = 1.0
  context: float = 0.0
  smooth: float = 0.0
  rarity: float = 0.0
  view: int = 0
  arch: str = 'flat'
  width: int = 64
  pairs: float = 0.0
  travel: float = 0.0
  height: float = 0.0
  local: float = 0.0
  clock: int = 0
  seed: int = 7
  steps: int = 4000


def weights(s):
  args = asdict(s)
  return {
    k: j.float32(v)
    for k, v in args.items()
    if k not in ('name', 'seed', 'arch', 'width', 'steps')
  }


def matrix(key, n, m):
  return (jax.random.normal(key, (n, m)) * np.sqrt(1.65 / n), j.zeros(m))


def init(key, arch, h, pair):
  keys = iter(jax.random.split(key, 15))

  def mat(a, b):
    return matrix(next(keys), a, b)

  p = {
    'raw': jax.random.normal(next(keys), (544, 16)) * 0.35,
    'act': jax.random.normal(next(keys), (64, 24)) * 0.45,
    'proj': mat(16 * 3 + 24 + 32, h),
  }
  if arch == 'lstm':
    p['gate'] = mat(2 * h, h * 4)
    size = 2 * h
  else:
    size = h * (T if arch == 'flat' else 3)
  p['mid'] = mat(size, 2 * h)
  p['out'] = mat(2 * h, D)
  dec = [mat(D + 8, 192), mat(192, T * 48), mat(48, 64 + 10 + 4 + 2)]
  if pair:
    dec.append(mat(192, 960))
  return p, dec


def features(data, idx, w):
  seg, raw, ys, targets, f, counts, pair_lut, midpts = data
  d = j.arange(T) - MID
  ix = (idx[:, None] + d).clip(0, len(seg) - 1)
  valid = seg[ix] == seg[idx, None]
  valid = valid & ((w['clock'] == 0) | (j.abs(midpts[ix] - midpts[idx, None]) <= w['clock'] / 2))
  base = valid & (j.abs(d) <= w['radius'])
  view = valid & (j.abs(d) <= w['radius'] + w['extra'])
  z = f[ix]
  xy = z[:, :, :18].reshape(len(idx), T, 3, 6)
  x, y, gx, gy, ground, face = j.moveaxis(xy, -1, 0)
  sign = j.where(gx[:, MID, 0] < 0, -1.0, 1.0)[:, None, None]
  xx = (x - x[:, MID : MID + 1, :1]) * sign
  yy = y - y[:, MID : MID + 1, :1]

  def vec(*args):
    return j.concatenate(args, 2).clip(-2.0, 2.0)

  rel = vec(gx * sign / 52.0, gy / 36.0)
  abspos = vec(x * sign / z[:, :, 22:23], y / 32.0)
  # Horizontal positions share the side of the opponent at the anchor event.
  extx = (z[:, :, 18:20] - x[:, MID : MID + 1, :1]) * sign
  exty = z[:, :, 20:22] - y[:, MID : MID + 1, :1]
  path = vec(
    xx / 23.0,
    yy / 19.0,
    extx.min(2, keepdims=True) / 23.0,
    extx.max(2, keepdims=True) / 23.0,
    exty / 19.0,
  )
  body = vec(2 * ground - 1, (2 * face - 1) * sign)
  g = rel
  if_first = j.broadcast_to(rel[:, MID : MID + 1], rel.shape)
  g = j.where(w['view'] == 1, if_first, g)
  cont = vec(
    path * w['body'],
    abspos * w['body'],
    g * w['spacing'],
    body * w['body'],
    z[:, :, 23:24].clip(0, 1),
    j.ones_like(z[:, :, :3]),
  )
  # Reconstruct a coarser path and two spacing snapshots, no action timers.
  target = vec(path, rel[:, :, [0, 2, 3, 5]], abspos[:, :, [0, 3]])
  # Experimental alternative. Decode the path local to each use, without its slot.
  x0 = x[:, :, :1]
  y0 = y[:, :, :1]
  side = j.where(gx[:, :, :1] < 0, -1.0, 1.0)
  mx = (x - x0) * side
  my = y - y0
  left = j.where(
    j.roll(base, 1, axis=1).at[:, 0].set(False), j.roll(x[:, :, 0], 1, axis=1), x[:, :, 0]
  )
  right = j.where(
    j.roll(base, -1, axis=1).at[:, -1].set(False), j.roll(x[:, :, 2], -1, axis=1), x[:, :, 2]
  )
  drift = vec(
    mx[:, :, 1:] / 15.0,
    my[:, :, 1:] / 15.0,
    (z[:, :, 20:22] - y0) / 16.0,
    (right - left)[:, :, None] * side / 28.0,
    (x0 - left[:, :, None]) * side / 18.0,
    (right[:, :, None] - x[:, :, 2:]) * side / 18.0,
    j.abs(mx[:, :, 2:]) / 16.0,
  )
  local = vec(
    drift, gx[:, :, [0, 2]] * side / 42.0, gy[:, :, [0, 2]] / 28.0, abspos[:, :, [0, 3]]
  )
  target = target * (1 - w['local']) + local * w['local']

  # Total vertical excursion in the local 3-event neighborhood. No move-specific rule.
  def nearby(u, k):
    ok = j.roll(base, k, axis=1).at[:, 0 if k == 1 else -1].set(False)
    return j.where(ok, j.roll(u, k, axis=1), u)

  def envelope(u, fn):
    return fn(fn(nearby(u, 1), nearby(u, -1)), u)

  excursion = envelope(z[:, :, 21], j.maximum) - envelope(z[:, :, 20], j.minimum)
  height = ((excursion - 20) / 20).clip(-1.5, 2.0)
  target = target.at[:, :, 9].set(j.where(w['height'] > 0, height, target[:, :, 9]))
  ctx = vec(
    abspos[:, :, [0, 3]],
    rel[:, :, [0, 3]],
    body[:, :, [0, 3]],
    z[:, :, 22:23] / 80.0,
    j.ones_like(z[:, :, 22:23]),
  )[:, MID]
  yid = targets[ix, w['target'].astype(j.int32)]
  return (
    raw[ix],
    ys[ix],
    cont,
    view,
    yid,
    base,
    target,
    ctx,
    counts[ix],
    pair_lut[w['target'].astype(j.int32), yid[:, :-1] * 64 + yid[:, 1:]],
  )


def encode(p, inputs, w, rng):
  raw, groups, cont, view = inputs[:4]
  if rng is not None:
    hide = jax.random.uniform(rng, view.shape) < w['mask']
    view = view & ~hide.at[:, MID].set(False)
  ph = p['raw'][raw] * (raw > 0)[:, :, :, None]
  # First, last, average phase, including any prefix and the terminal phase.
  last = j.take_along_axis(ph, ((raw > 0).sum(-1) - 1)[:, :, None, None], 2)[:, :, 0, :]
  phase = j.concatenate(
    (ph[:, :, 0], last, ph.sum(2) / ((raw > 0).sum(-1).clip(1)[:, :, None])), 2
  )
  x = j.concatenate((phase * w['raw'], p['act'][groups] * w['group'], cont), 2)
  x = jax.nn.gelu(layer(x, p['proj'])) * view[:, :, None]
  if 'gate' in p:

    def recur(xs, m):
      def run(carry, row):
        h, c = carry
        v, valid = row
        i, f, g, o = j.split(layer(j.concatenate((v, h), 1), p['gate']), 4, 1)
        cell = jax.nn.sigmoid(f + 1) * c + jax.nn.sigmoid(i) * j.tanh(g)
        return (
          j.where(valid, jax.nn.sigmoid(o) * j.tanh(cell), h),
          j.where(valid, cell, c),
        ), None

      zero = j.zeros_like(xs[:, 0])
      return jax.lax.scan(run, (zero, zero), (xs.swapaxes(0, 1), m.T[:, :, None]))[0][0]

    x = j.concatenate(
      [
        recur(x[:, : MID + 1], view[:, : MID + 1]),
        recur(j.flip(x[:, MID:], 1), j.flip(view[:, MID:], 1)),
      ],
      1,
    )
  elif p['mid'][0].shape[0] == 3 * x.shape[-1]:
    x = j.concatenate([x[:, :MID].sum(1) / 2, x[:, MID], x[:, MID + 1 :].sum(1) / 2], 1)
  h = jax.nn.gelu(layer(x.reshape(len(x), -1), p['mid']))
  return normalize(layer(h, p['out']))


def assign(e, book, w):
  return j.where(j.arange(64) < w['k'], e @ book.T, -100.0).argmax(1)


def reconstruct(dec, z, inputs, w, key):
  _, _, _, _, yid, mask, target, ctx, count, links = inputs
  a, b, c = dec[:3]
  give = jax.random.uniform(key, (len(z), 1)) < w['context']
  h = jax.nn.gelu(layer(j.concatenate([4 * z, ctx * give], 1), a))
  out = layer(jax.nn.gelu(layer(h, b).reshape(len(z), T, -1)), c)
  logits = out[:, :, :64]
  d = j.abs(j.arange(T) - MID)
  mass = mask * j.exp(-w['focus'] * d) * (count ** w['rarity'])
  mass /= mass.sum(1, keepdims=True).clip(0.0001)
  one = jax.nn.one_hot(yid, 64)
  act = optax.softmax_cross_entropy(logits, one)

  def pool(x):
    return (x * mass[:, :, None]).sum(1)

  bag = -(pool(one) * j.log(pool(jax.nn.softmax(logits)) + 1e-7)).sum(1)
  # For the alternative target the decoder shares one trajectory estimate across slots.
  pred = out[:, :, 64:]
  pred = (1 - w['local']) * pred + w['local'] * pred.mean(1, keepdims=True)
  mse = (pred - target) ** 2
  errors = j.stack(
    [(mass * act).sum(1), bag]
    + [(mass * mse[:, :, i:j_].mean(-1)).sum(1) for i, j_ in [(0, 10), (10, 14), (14, 16)]],
    1,
  ).mean(0)
  total = errors @ j.array(
    [w['ordered'], 1 - w['ordered'] - w['pairs'], w['motion'], w['gap'], w['stage']]
  )
  total += w['height'] * (mass * mse[:, :, 9]).sum(1).mean()
  total += w['travel'] * (mass * mse[:, :, 6]).sum(1).mean()
  if len(dec) > 3:
    pair_mass = j.sqrt(mass[:, :-1] * mass[:, 1:])
    n = pair_mass.sum(1)
    est = jax.nn.log_softmax(layer(h, dec[3]))
    logp = j.take_along_axis(est, links, 1)
    loss = j.where(n > 0, -0.5 * (logp * pair_mass).sum(1) / n.clip(0.00001), bag)
    total += w['pairs'] * loss.mean()
  return total, errors


@lru_cache(None)
def make(arch, h, steps, smooth, pair):
  tx = optax.adam(optax.cosine_decay_schedule(0.0018, steps, alpha=0.12))

  @jax.jit
  def initial(key, data, idx, w):
    p, dec = init(key, arch, h, pair)
    book = encode(p, features(data, idx, w), w, None)
    return (p, dec), tx.init((p, dec)), book

  @jax.jit
  def train(state, data, idx, w, key):
    pars, opt, book = state
    x = features(data, idx, w)
    ka, kb, kc = jax.random.split(key, 3)

    def loss(params):
      p, dec = params
      e = encode(p, x, w, ka)
      ids = assign(e, book, w)
      near = book[ids]
      z = e + jax.lax.stop_gradient(near - e)
      rec, stats = reconstruct(dec, z, x, w, kb)
      reg = 0.25 * ((e - near) ** 2).sum(1).mean()
      if smooth:
        jdx = (idx + jax.random.choice(kc, j.array([-1, 1]), idx.shape)).clip(0, len(data[0]) - 1)
        ne = encode(p, features(data, jdx, w), w, None)
        reg += w['smooth'] * (((e - ne) ** 2).sum(1) * (data[0][jdx] == data[0][idx])).mean()
      return rec + reg, (stats, e, ids)

    (_, (stats, e, ids)), grad = jax.value_and_grad(loss, has_aux=True)(pars)
    up, opt = tx.update(grad, opt, pars)
    return (optax.apply_updates(pars, up), opt, update(book, e, ids)), stats

  @jax.jit
  def predict(p, book, data, idx, w):
    e = encode(p, features(data, idx, w), w, None)
    return assign(e, book, w), e

  return initial, train, predict


def dataset():
  d = dict(np.load('events.npz'))
  train = np.where(d['split'] == 0)[0].astype('i')
  counts = np.bincount(d['y'][train], minlength=64)
  rarity = (len(train) / 30 / counts.clip(1)).clip(0.2, 10).astype('f')[d['y']]
  lookup = np.zeros((4, 4096), 'i')
  paired = np.where((d['seg'][:-1] == d['seg'][1:]) & (d['split'][:-1] == 0))[0]
  for slot, target in enumerate(d['targets'].T):
    keys = np.unique(64 * target[paired] + target[paired + 1])
    assert len(keys) < 960
    lookup[slot, keys] = np.arange(1, len(keys) + 1)
  mid = ((d['start'] + d['end']) // 2).astype('i')
  return jax.device_put(
    (d['seg'], d['phases'], d['y'], d['targets'], d['feat'], rarity, lookup, mid)
  ), train


def save(name, p, book):
  payload = {'book': book}
  for k, item in p.items():
    if isinstance(item, tuple):
      payload[k + 'W'], payload[k + 'b'] = item
    else:
      payload[k] = item
  np.savez(f'fits/{name}.npz', **payload)


def run(s, data, anchors):
  path = Path('fits') / s.name
  if path.with_suffix('.json').exists():
    assert Spec(**json.load(open(str(path) + '.json'))['spec']) == s
    return
  start = time.perf_counter()
  ini, step, predict = make(s.arch, s.width, s.steps, s.smooth > 0, s.pairs > 0)
  w = weights(s)
  seed = s.seed
  state = ini(
    jax.random.key(seed), data, np.random.default_rng(100 + seed).choice(anchors, 64), w
  )
  draws = np.random.default_rng(360 + seed).choice(anchors, (s.steps, B))
  keys = jax.random.split(jax.random.key(1300 + seed), s.steps)
  for i in range(s.steps):
    state, stats = step(state, data, draws[i], w, keys[i])
    if i == 99:
      stats.block_until_ready()
      t = time.perf_counter()
  assert np.isfinite(np.array(stats)).all()
  ms = 1000 * (time.perf_counter() - t) / (s.steps - 100)
  (p, dec), opt, book = state
  n = sum(x.size for x in jax.tree.leaves(p))

  def label(i):
    ids, _ = predict(p, book, data, j.arange(4096) + i, w)
    return np.array(ids, np.uint8)

  codes = np.concatenate([label(i) for i in range(0, len(data[0]), 4096)])[: len(data[0])]
  cnt = np.bincount(codes) / len(codes)
  eff = np.exp(-(cnt * np.log(cnt.clip(1e-9))).sum())
  assert codes.max() < s.k
  save(s.name, p, book)
  np.save(str(path) + '.npy', codes)
  elapsed = time.perf_counter() - start
  print(
    f'{s.name:21} {n:7} {elapsed:.2f}s  {ms:.3f}ms  eff {eff:.1f} max {cnt.max():.3f}  loss',
    np.round(stats, 3),
    flush=True,
  )
  path.with_suffix('.json').write_text(
    json.dumps(
      dict(
        spec=asdict(s),
        params=n,
        seconds=elapsed,
        warm_ms=ms,
        effective=eff.item(),
        stats=stats.tolist(),
      )
    )
  )


def recommended(name='xy-both', seed=7):
  return Spec(
    name=name,
    seed=seed,
    target=0,
    ordered=0.0,
    pairs=0.7,
    focus=0.48,
    rarity=0.45,
    local=1.0,
    motion=1.5,
    gap=0.3,
    stage=0.12,
    height=0.4,
    travel=0.30,
  )


def grid():
  for k in [64, 32, 16]:
    for a, label in enumerate(['coarse', 'middle', 'fine', 'charge']):
      yield Spec(f'{label}{k}', k=k, target=a)
  for k in [32, 64]:
    for r in [0, 1, 3, 4]:
      yield Spec(f'r{r}-{k}', k=k, radius=r)
    for label, opts in [
      ('equal', dict(focus=0.0)),
      ('sharp', dict(focus=1.4)),
      ('prior', dict(extra=1)),
      ('lead', dict(extra=2)),
      ('nomask', dict(mask=0.0)),
      ('bag', dict(ordered=0.0)),
      ('order', dict(ordered=1.0)),
      ('raw', dict(group=0.0)),
      ('group', dict(raw=0.0)),
      ('focal', dict(spacing=0.0, gap=0.0)),
      ('anchor', dict(view=1)),
      ('moves', dict(body=0.0, spacing=0.0, gap=0.0, motion=0.0, stage=0.0)),
      ('path', dict(group=0.0, raw=0.0)),
      ('space', dict(gap=1.0, stage=0.5)),
      ('motion', dict(motion=3.0)),
      ('balanced', dict(rarity=0.45)),
      ('ctx', dict(context=0.8)),
      ('pool', dict(arch='pool')),
      ('wide', dict(width=128)),
      ('large', dict(width=224)),
      ('lstm', dict(arch='lstm')),
      ('biglstm', dict(arch='lstm', width=144)),
      ('smooth', dict(smooth=0.4)),
      ('smooth2', dict(smooth=1.2)),
    ]:
      yield Spec(f'{label}{k}', k=k, **opts)


if __name__ == '__main__':
  print(jax.devices())
  assert jax.default_backend() == 'gpu'
  Path('fits').mkdir(exist_ok=True)
  data, anchors = dataset()
  if len(sys.argv) == 1:
    run(recommended(), data, anchors)
  else:
    for spec in grid():
      if '--grid' in sys.argv or spec.name in sys.argv[1:]:
        run(spec, data, anchors)
