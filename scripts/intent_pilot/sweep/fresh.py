"""Reserved controls for a different set of games. Run in the fresh sample directory."""

import json
import tarfile
from pathlib import Path

import jax
import numpy as np
from data import EDGE_BOUNDS, read_game, rows

from baselines import kfunctions
from inputs import buttons, indices
from sweep import restore


def prepare():
  src = Path('../work')
  known = json.loads((src / 'sequences.json').read_text())
  with tarfile.open('sample.tar') as f:
    games = json.load(f.extractfile('index.json'))
    assert len(games) == len(set(g['key'] for g in games)) == 100
    for k in ('key', 'rid'):
      assert not set(g[k] for g in games).intersection(g[k] for g in known)
    tracks = []
    data = []
    start = 0
    for g in games:
      x = read_game(f, g)
      pair = [x.field(f'p{p}') for p in g['ports']]
      for i, p in enumerate(pair):
        data.append(rows(p, pair[1 - i], *EDGE_BOUNDS[g['stage']]))
        tracks.append(dict(**g, side=i, offset=start))
        start += len(p)
  assert np.isfinite(np.concatenate(data)).all()
  Path('sequences.json').write_text(json.dumps(tracks))
  np.save('rows.npy', np.concatenate(data))
  buttons()
  print(len(games), 'fresh games', len(indices('test')[0]), 'aligned samples')


def label(names):
  # Reuse saved encoders. Never update the vocabulary on fresh trajectories.
  root = Path('../work/models')
  s = indices('test')[0]
  data = jax.device_put(np.load('rows.npy'))

  def infer(name):
    name = name.split(':')[0]
    out = Path('models') / name
    source = root / name
    out.mkdir(exist_ok=True, parents=True)
    if (out / 'test.npy').exists():
      return
    config = json.loads((source / 'run.json').read_text())
    spec = config['spec']
    if spec['family'] == 'regroup':
      infer(config['base'])
      z = np.load(source / 'order.npy')[np.load(Path('models') / config['base'] / 'test.npy')]
    elif spec['family'] == 'product':
      a, b, width = config['parts']
      infer(a)
      infer(b)
      z = np.load(Path('models') / a / 'test.npy') * width + np.load(
        Path('models') / b / 'test.npy'
      )
    else:
      if spec['family'] in ['kmeans', 'summary']:
        book = np.load(source / 'weights.npz')['centers']
        fn = kfunctions(spec['w'], spec['family'] == 'summary', spec['k'])[1]

        def predict(ix):
          return fn(data, ix, book)
      else:
        trial, p, book, res, assign = restore(source)

        def predict(ix):
          return assign(p, book, res, data, ix, trial.k)

      z = np.concatenate(
        [
          np.array(predict(np.resize(s[i : i + 4096], 4096)).argmin(1), np.uint8)
          for i in range(0, len(s), 4096)
        ]
      )[: len(s)]
    np.save(out / 'test.npy', z)
    if (source / 'ward.npy').exists():
      np.save(out / 'ward.npy', np.load(source / 'ward.npy'))
    print(name, len(z), len(np.unique(z)), flush=True)

  for name in names:
    infer(name)


if __name__ == '__main__':
  import sys

  if not Path('control.npy').exists():
    prepare()
  if sys.argv[1:]:
    label(sys.argv[1:])
