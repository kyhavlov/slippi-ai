"""How much of a hindsight label can be anticipated before the first action?"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from probe import init, model_codes, pilot, prepare


def score(p, x, y, prior):
  for layer in p[:-1]:
    x = jax.nn.gelu(pilot.layer(x, layer))
  logits = pilot.layer(x, p[-1])
  target = jax.nn.one_hot(y, 64)
  prob = jax.nn.softmax(logits)
  choice = logits.argmax(1)
  return j.stack(
    [
      optax.softmax_cross_entropy(logits, target),
      -j.log(prior[y]),
      (choice == y).astype(j.float32),
      (prior.argmax() == y).astype(j.float32),
      (jax.lax.top_k(logits, 5)[1] == y[:, None]).any(1).astype(j.float32),
      j.sum(prob**2, axis=1) - 2 * j.sum(prob * target, axis=1) + 1,
    ],
    1,
  )


def run(names, split, steps=3000):
  assert jax.default_backend() == 'gpu'
  x, sel, g = prepare('train')
  tests, ev, game = prepare(split)
  root = Path('prior')
  root.mkdir(exist_ok=True)
  train = jax.device_put(x[0][0].astype(np.float32))
  features = jax.device_put(tests[0][0].astype(np.float32))
  tx = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.12))

  @jax.jit
  def step(state, idx, labels, train):
    def loss(p):
      return score(p, train[idx], labels[idx], j.ones(64))[:, 0].mean()

    p, opt = state
    update, opt = tx.update(jax.grad(loss)(p), opt, p)
    return optax.apply_updates(p, update), opt

  predict = jax.jit(score)
  p = init(jax.random.key(934), train.shape[1] - 64, 64)
  order = np.random.default_rng(239).integers(0, len(train), size=(steps, 512), dtype=np.int32)
  result = {}
  for name in [*names, 'random']:
    y = model_codes(name, 'train', len(g)).astype(np.int32)
    counts = np.bincount(y, minlength=64) + 0.01
    prior = j.asarray(counts / counts.sum())
    labels = jax.device_put(y[sel])
    state = p, tx.init(p)
    for idx in order:
      state = step(state, idx, labels, train)
    test = model_codes(name, split, len(game))[ev].astype(np.int32)
    stats = np.concatenate(
      [
        np.array(predict(state[0], features[i : i + 4096], test[i : i + 4096], prior))
        for i in range(0, len(test), 4096)
      ]
    )
    assert np.isfinite(stats).all()
    means = (
      np.stack([np.bincount(game[ev], weights=a) for a in stats.T], 1)
      / np.bincount(game[ev])[:, None]
    )
    np.save(root / (name + '-' + split + '.npy'), means)
    ce, base, acc, most, top5, brier = means.mean(0)
    r = dict(
      accuracy=acc,
      frequent=most,
      top5=top5,
      perplexity=float(np.exp(ce)),
      gain_bits=float((base - ce) / np.log(2)),
      marginal_bits=float(base / np.log(2)),
      brier=brier,
    )
    result[name] = r
    print(name, *np.round(list(r.values()), 3), flush=True)
  (root / (split + '.json')).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('names', nargs='+')
  p.add_argument('--split', default='validation')
  a = p.parse_args()
  run(a.names, a.split)
