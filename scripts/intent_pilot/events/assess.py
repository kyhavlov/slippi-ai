"""Parallel CPU report of every training configuration and derived codebook."""

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

from quality import stats
from score import codes, details, s, save_csv


def main(arg):
  name, subset = arg
  z = codes(name)
  d = details(z, [1] if subset == 'val' else [2, 3])
  q = stats(z, s == 1 if subset == 'val' else s >= 2)
  return dict(name=name, **d, **{k: round(float(v), 3) for k, v in q.items()})


if __name__ == '__main__':
  subset = sys.argv[1]
  outfile = Path('results-' + subset + '.csv')
  past = (
    {} if not outfile.exists() else {row['name']: row for row in csv.DictReader(outfile.open())}
  )
  names = sys.argv[2:] or sorted(i.stem for i in Path('fits').glob('*.npy'))
  work = [(n, subset) for n in names if n not in past]
  with Pool(4) as pool:
    for r in pool.imap_unordered(main, work):
      past[r['name']] = r
  save_csv(outfile, [past[n] for n in sorted(past)])
  print(len(work), 'new of', len(past))
