"""Repack corpus recordings into indexed frame blocks without changing their addresses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import dataclasses
from hashlib import blake2b
import json
import multiprocessing
import os
from pathlib import Path
import random
import sqlite3
import stat
import tempfile
import tomllib

import numpy as np
import pyarrow as pa
from pyarrow import ipc
import zstandard

from slippi_ai import reward
from slippi_ai.corpus_data import _reward_game, ordered_ports, reward_cache_key
from slippi_db import arrow_frames
from slippi_db.corpus import read_only


def _digest_record(digest, coded, decoder):
  digest.update(coded.column('frames').buffers()[1])
  digest.update(coded.column('last_alive').values.buffers()[1])
  for block in coded.column('blocks')[0].values:
    digest.update(decoder.decompress(block.as_buffer()))
  traces = coded.column('rewards')[0]
  if traces.is_valid:
    digest.update(decoder.decompress(traces.as_buffer()))


def _encode(record, row, config, encoder, digest):
  count = record.num_rows
  game = record.column('game')
  last_alive = []
  for port in range(4):
    alive = np.flatnonzero(game.field(f'p{port}').field('stocks_left').to_numpy() > 0)
    last_alive.append(int(alive[-1]) if alive.size else -1)

  size = arrow_frames.BLOCK_FRAMES
  compressed = []
  digest.update(np.asarray([count, *last_alive], dtype='<i4'))
  for start in range(0, count, size):
    payload = record.slice(start, size).serialize()
    digest.update(payload)
    compressed.append(encoder.compress(payload))

  encoded_rewards = None
  if row is not None and row[0] in ('singles', 'doubles'):
    mode, players_json = row
    players = {p['port']: p for p in json.loads(players_json)}
    values = np.zeros((8, count - 1), dtype='<f4')
    for port in players:
      for flip in (False, True):
        order = ordered_ports(players, port, mode == 'singles', flip)
        values[2 * port + int(flip)] = reward.compute_rewards(_reward_game(game, order), **config)
    digest.update(values)
    encoded_rewards = encoder.compress(values)

  return [[compressed], [count], [last_alive], [encoded_rewards]]


class Repacker:
  def __init__(self, catalog, root, output, config):
    self.catalog = catalog
    self.root = root
    self.output = output
    self.config = config
    self.reward_key = reward_cache_key(config)

  def __call__(self, shard):
    source = Path(shard).resolve()
    relative = source.relative_to(self.root)
    target = self.output / relative
    with pa.memory_map(str(source), 'r') as mapping:
      reader = ipc.open_file(mapping)
      self.schema = arrow_frames.block_schema(
          self.reward_key, legacy=arrow_frames.is_legacy(reader.schema))
      size = source.stat().st_size
      if source == target and reader.schema.equals(self.schema, check_metadata=True):
        return 0, reader.num_record_batches, 0, size, size
      return self._rewrite(shard, source, target, reader.num_record_batches, size)

  def _rewrite(self, shard, source, target, count, old_size):
    with closing(sqlite3.connect(read_only(self.catalog), uri=True)) as db:
      metadata = dict((batch, (mode, players)) for batch, mode, players in db.execute(
          'SELECT batch,mode,players FROM recordings WHERE shard=?', (shard,)))
    target.parent.mkdir(parents=True, exist_ok=True)
    source_stat = source.stat()
    encoder = zstandard.ZstdCompressor(level=3)
    decoder = zstandard.ZstdDecompressor()
    expected = blake2b()
    frames = 0
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f'.{target.name}.',
                                     suffix='.partial', delete=False) as f:
      temporary = Path(f.name)
      try:
        with ipc.new_file(f, self.schema) as writer:
          for batch in range(count):
            record = arrow_frames.read_batch(shard, batch)
            frames += record.num_rows
            writer.write_batch(pa.record_batch(
                _encode(record, metadata.get(batch), self.config, encoder, expected),
                schema=self.schema))
        f.flush()
        os.fsync(f.fileno())

        got = blake2b()
        with pa.memory_map(str(temporary), 'r') as mapping:
          reader = ipc.open_file(mapping)
          if reader.num_record_batches != count or not reader.schema.equals(self.schema, check_metadata=True):
            raise ValueError(f'Unexpected Arrow blocks in {target}')
          for batch in range(count):
            _digest_record(got, reader.get_batch(batch), decoder)
        if got.digest() != expected.digest():
          raise ValueError(f'Repacked Arrow checksum differs for {source}')
        current = source.stat()
        if (current.st_ino, current.st_size, current.st_mtime_ns) != (
            source_stat.st_ino, source_stat.st_size, source_stat.st_mtime_ns):
          raise RuntimeError(f'Source changed during repack: {source}')

        new_size = temporary.stat().st_size
        temporary.chmod(stat.S_IMODE(source_stat.st_mode))
        os.replace(temporary, target)
        fd = os.open(target.parent, os.O_RDONLY)
        try:
          os.fsync(fd)
        finally:
          os.close(fd)
      finally:
        temporary.unlink(missing_ok=True)
    return 1, count, frames, old_size, new_size


_worker = None


def _initialize(*args):
  global _worker
  _worker = Repacker(*args)


def _repack(shard):
  return _worker(shard)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('run', type=Path)
  parser.add_argument('--workers', type=int, default=8)
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument('--replace', action='store_true', help='Replace each shard after verifying its frame bytes')
  mode.add_argument('--output', type=Path, help='Write a second copy of the shards')
  parser.add_argument('--sample', type=int, help='Write this many shards per bank to --output')
  args = parser.parse_args()
  if args.sample is not None and (not args.output or args.sample <= 0):
    parser.error('--sample requires --output and a positive count')

  with args.run.open('rb') as f:
    run = tomllib.load(f)
  config = dataclasses.asdict(reward.RewardConfig(**run['learner']['reward']))
  config.pop('win_reward')
  catalog = Path(run['dataset']['catalog']).resolve()
  root = catalog.parent
  output = args.output.resolve() if args.output else root
  if args.output and (output == root or root in output.parents):
    parser.error('--output must be outside the corpus')
  with closing(sqlite3.connect(read_only(catalog), uri=True)) as db:
    shards = [r[0] for r in db.execute('SELECT DISTINCT shard FROM recordings ORDER BY shard')]
  if args.sample:
    banks = {}
    for shard in shards:
      banks.setdefault(Path(shard).resolve().relative_to(root).parts[0], []).append(shard)
    rng = random.Random(41)
    shards = [shard for bank in banks.values() for shard in rng.sample(bank, min(args.sample, len(bank)))]
  print(f'Repacking {len(shards):,} shards with {args.workers} workers', flush=True)
  totals = np.zeros(5, dtype=np.int64)
  with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'),
                           initializer=_initialize, initargs=(catalog, root, output, config)) as pool:
    for i, measured in enumerate(pool.map(_repack, shards, chunksize=4), 1):
      totals += measured
      if i % 100 == 0 or i == len(shards):
        written, records, frames, before, after = totals
        print(f'{i:,}/{len(shards):,} shards, {written:,} written, {records:,} recordings, '
              f'{frames:,} frames, {before/1e9:.2f} to {after/1e9:.2f} GB', flush=True)


if __name__ == '__main__':
  main()
