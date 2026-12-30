"""Consolidate per-game checks from the local runs. No training or selection here."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from stats import paired, summary


def combined(*paths):
  result = {}
  for path in paths:
    if Path(path).exists():
      result.update(json.loads(Path(path).read_text()))
  return result


def table(path, rows):
  columns = list(dict.fromkeys(k for row in rows for k in row))
  with open(path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)


def metrics(split):
  parts = Path('probes62')
  fields = json.loads((parts / 'measures.json').read_text())['columns']
  components = summary(parts, split)
  controls = combined(f'prior/{split}.json')
  transfer = combined(f'transfer-{split}.json')
  dynamics = combined(f'dynamics-{split}.json')
  residual = combined('residual-' + split + '.json')
  stable = combined('../fresh/robustness.json') if split == 'fresh' else {}
  results = []
  for name, info in components.items():
    cfg = Path('models') / name.split(':')[0] / 'run.json'
    spec = {}
    if cfg.exists():
      spec = json.loads(cfg.read_text())['spec']
      spec.pop('name')
    row = {'model': name, **spec, **{k: v for k, v in info.items() if k not in ['mean', 'gain']}}
    row.update({'gain_pct_' + k: v for k, v in zip(fields, info['gain'], strict=True)})
    row.update({'other_char_' + k: v for k, v in transfer.get(name, {}).items()})
    row.update({'prior_' + k: round(v, 4) for k, v in controls.get(name, {}).items()})
    row.update(
      dict(
        zip(
          ['within_action_x', 'within_action_y', 'within_action_gap', 'within_move_action'],
          residual.get(name, []),
        )
      )
    )
    row.update(dict(zip(['midpoint_x', 'midpoint_y', 'order'], dynamics.get(name, []))))
    row.update({'change_pct_' + k: v for k, v in stable.get(name, {}).items()})
    results.append(row)
  table('screen.csv' if split == 'validation' else 'confirmation.csv', results)
  print(split, len(results), 'entries, including controls')


def controller():
  output = []
  path = Path('timing62')

  def read(file):
    return np.load(file)['ce'].sum(-1)

  ref = read(path / 'none-fresh.npz')
  for file in sorted(path.glob('*-fresh.npz')):
    name = file.name.removesuffix('-fresh.npz')
    offsets = np.load(file)['offsets']
    data = read(file)
    for i, col in enumerate(('focal', 'opponent')):
      d, r = data[:, i], ref[:, i]
      out = {'model': name, 'inputs': col}
      out.update(zip(offsets, np.round(100 * (1 - d.mean(0) / r.mean(0)), 3)))
      val = paired(r[:, 1:8].mean(1), d[:, 1:8].mean(1))
      out.update(dict(zip(['first_42f', 'ci_low', 'ci_high'], val)))
      output.append(out)
  table('timing.csv', output)
  rows = []
  path = Path('timing63')
  for file in sorted(path.glob('*-fresh.npz')):
    name = file.name.removesuffix('-fresh.npz')
    data = np.load(file)
    ref = np.load(path / 'none-fresh.npz')
    for key in ['ce', 'clear']:
      for i, col in enumerate(('focal', 'opponent')):

        def score(archive):
          return archive[key][:, i, 1:8].sum(-1).mean(1)

        pct, low, high = paired(score(ref), score(data))
        rows.append(
          dict(
            model=name,
            inputs=col,
            subset='all' if key == 'ce' else 'no_event',
            gain_pct=pct,
            ci_low=low,
            ci_high=high,
          )
        )
  table('reaction_check.csv', rows)


def compare(a, b):
  def measure(name):
    a = np.load('probes62/' + name + '.npz')['fresh']
    alt = ['probes62/' + name + f'-seed{i}.npz' for i in (8, 9)]
    if all(Path(p).exists() for p in alt):
      return np.mean([a] + [np.load(p)['fresh'] for p in alt], 0)
    return a

  r, s = measure(a), measure(b)
  ref = measure('none')
  ix = np.random.default_rng(72).integers(0, len(r), (5000, len(r)))
  diff = 100 * (r - s)
  changes = diff[ix].mean(1) / ref[ix].mean(1)
  return np.round(
    np.stack([diff.mean(0) / ref.mean(0), *np.quantile(changes, [0.025, 0.975], axis=0)], 1)[
      [0, 5, 6, 7]
    ],
    2,
  )


if __name__ == '__main__':
  metrics('validation')
  metrics('fresh')
  controller()
  specs = [
    json.loads(p.read_text())
    for p in Path('models').glob('*/run.json')
    if not p.parent.name.startswith('check')
  ]
  print('families', Counter(s['spec']['family'] for s in specs))
  neural = [s for s in specs if 'warm_ms' in s]
  print(
    len(neural),
    'neural runs',
    np.quantile([s['warm_ms'] for s in neural], [0.1, 0.5, 0.9]),
    'median total',
    np.median([s['total'] for s in neural]),
  )
  for other in ['time1-self32', 'time1-self', 'time2-full', 'time3-self', 'ordered-self', 'w42k64']:
    print(other, '→ time2-self', compare(other, 'time2-self').tolist())
  print('32→64', compare('time2-self32', 'time2-self').tolist())
