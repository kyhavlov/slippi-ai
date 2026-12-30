"""How much does a fixed label change under controlled edits of the encoder inputs?"""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from inputs import indices
from sweep import assignment, encode, frame_features, input_view, pilot, restore


@partial(jax.jit, static_argnums=(0, 1, 2))
def test(family, view, k, p, book, res, rows, idx):
  t = j.arange(42)

  def classify(x):
    embed = encode(p, input_view(x, view), j.ones((len(x), 42, 1)), family)
    parent = assignment(embed, book, k).argmin(1)
    if family.startswith('hier'):
      d = pilot.distances(embed - book[parent], res)
      return j.where(j.arange(64) // 4 == parent[:, None], d, 1e4).argmin(1)
    return parent

  r = rows[idx[:, None] + t]
  x = frame_features(r)[0]
  fixed = r.at[:, :, 9:11].set(r[:, :1, 9:11] + (r[:, :1, 0:2] - r[:, :, 0:2]))
  # The same opponent at frame zero is essential for the initial mirror.
  fixed = fixed.at[:, 0, 9:11].set(r[:, 0, 9:11])
  warp = j.rint(t + 0.24 * j.minimum(t, 41 - t)).astype(j.int32)
  # Reverse feature rows after computing all displacements relative to the original start.
  # This is a permutation test, not a physically possible game.
  variants = [x, frame_features(fixed)[0], x[:, warp], x[:, ::-1]]
  for d in (1, 3, 6):
    variants.append(frame_features(rows[idx[:, None] + d + t])[0])
  return jax.lax.map(classify, j.stack(variants))


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('names', nargs='+')
  args = parser.parse_args()
  rows = jax.device_put(np.load('rows.npy'))
  index = indices('test')[0]
  out = {}
  for name in args.names:
    spec, p, book, res, _ = restore(Path('../work/models') / name)
    assert spec.w == 42
    z = np.concatenate(
      [
        np.array(
          test(
            spec.family, spec.view, spec.k, p, book, res, rows, np.resize(index[i : i + 2048], 2048)
          )
        )
        for i in range(0, len(index), 2048)
      ],
      1,
    )[:, : len(index)]
    orig = np.load(Path('models') / name / 'test.npy')
    mismatch = (z[0] != orig).mean()
    assert mismatch < 0.0001, (name, mismatch)
    if spec.view == 'self':
      assert np.array_equal(z[0], z[1])
    result = dict(
      zip(
        ['reference_drift', 'fixed_opponent', 'retime', 'reverse', 'shift1', 'shift3', 'shift6'],
        [float(mismatch * 100), *np.round((z[1:] != z[0]).mean(1) * 100, 3)],
      )
    )
    out[name] = result
    print(name, *result.values(), flush=True)
  Path('robustness.json').write_text(json.dumps(out, indent=2))
