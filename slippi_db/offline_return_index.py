"""Compact replay reward-event index for offline imitation training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import itertools
import json
from multiprocessing import get_context
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

import numpy as np
import zstandard

from slippi_ai import offline_returns
from slippi_db import arrow_frames, corpus

_VERSION = 2


class RewardIndex:
  def __init__(self, path):
    self.db = sqlite3.connect(corpus.read_only(path), uri=True)
    self.decoder = zstandard.ZstdDecompressor()
    if self.db.execute('PRAGMA user_version').fetchone() != (_VERSION,):
      raise ValueError(f'Unsupported offline reward index {path}')

  def read(self, shard, batch, finish, sides):
    row = self.db.execute(
      'SELECT events FROM traces WHERE shard=? AND batch=? AND finish=? AND sides=?',
      (shard, batch, finish, json.dumps(sides)),
    ).fetchone()
    if row is None:
      raise ValueError(f'Offline reward index missing {shard} batch {batch} ending at {finish}')
    return np.frombuffer(self.decoder.decompress(row[0]), dtype='<f4').reshape(3, finish + 1)


def _encode(row):
  shard, batch, mode, players_json, count, origin = row
  record = arrow_frames.open_recording(shard, batch)
  if record.num_rows != count:
    raise ValueError(f'Catalog length differs from {shard} batch {batch}')
  players = {p['port']: p for p in json.loads(players_json)}
  sides = tuple(sorted(offline_returns.team_sides(players, min(players), mode == 'singles')))
  # Index every possible visible team stockout. The reader uses the outcome from
  # the full-game metadata to choose one or to use no full-match return.
  ends = sorted(set(record.last_alive(side) + 1 for side in sides) - {0, count})
  if not ends:
    return []
  game = record.slice(0, max(ends) + 1).column('game')
  encoder = zstandard.ZstdCompressor(level=1)
  return [
    (
      shard,
      batch,
      finish,
      json.dumps(sides),
      encoder.compress(
        offline_returns.recorded_events(
          game.slice(0, finish + 1), sides, finish, human=origin == 'human'
        ).astype('<f4', copy=False)
      ),
    )
    for finish in ends
  ]


def build(catalog, output, workers):
  output = Path(output)
  if output.exists():
    raise FileExistsError(output)
  # Publish the complete database without replacing an earlier index.
  with NamedTemporaryFile(dir=output.parent, prefix=output.name + '.', delete=False) as temp:
    staging = Path(temp.name)
  try:
    with (
      closing(sqlite3.connect(corpus.read_only(catalog), uri=True)) as source,
      closing(sqlite3.connect(staging)) as db,
      db,
      ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool,
    ):
      db.execute(f'PRAGMA user_version={_VERSION}')
      db.execute("""CREATE TABLE traces(
          shard TEXT, batch INTEGER, finish INTEGER, sides TEXT, events BLOB,
          PRIMARY KEY(shard, batch, finish, sides)) WITHOUT ROWID""")
      rows = source.execute("""
          SELECT shard, batch, mode, players, frames, origin
          FROM recordings WHERE mode IN ('singles', 'doubles') ORDER BY shard, batch
      """)
      total = scanned = 0
      while chunk := list(itertools.islice(rows, 512)):
        for entries in pool.map(_encode, chunk, chunksize=16):
          db.executemany('INSERT INTO traces VALUES (?, ?, ?, ?, ?)', entries)
          total += len(entries)
        scanned += len(chunk)
        if scanned % 65_536 == 0:
          print(f'Scanned {scanned:,} recordings, wrote {total:,} stockout traces', flush=True)
    output.hardlink_to(staging)
  finally:
    staging.unlink()
  return total


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('catalog')
  parser.add_argument('output')
  parser.add_argument('--workers', type=int, default=8)
  args = parser.parse_args()
  print(f'Indexed {build(args.catalog, args.output, args.workers):,} stockout reward traces')


if __name__ == '__main__':
  main()
