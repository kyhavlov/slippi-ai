"""Indexed Arrow IPC shards shared by full games and demonstration clips."""

from collections import OrderedDict
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from threading import local
from typing import NamedTuple
from uuid import uuid4

import numpy as np
import pyarrow as pa
from pyarrow import ipc
import zstandard

from slippi_ai import types


SCHEMA_VERSION = 2
_VERSION_KEY = b'slippi_ai.frames'
_VERSION_VALUE = str(SCHEMA_VERSION).encode()

SCHEMA = pa.schema([
    ('game', types.GAME_TYPE),
    ('frame_id', pa.int32()),
    ('action_ports', pa.uint8()),
], metadata={_VERSION_KEY: _VERSION_VALUE})
PACKED_SCHEMA = pa.schema([('record', pa.binary())], metadata={
    _VERSION_KEY: _VERSION_VALUE,
    b'slippi_ai.record_compression': b'zstd',
    b'slippi_ai.record_schema': SCHEMA.serialize().to_pybytes(),
})
CODECS = ('zstd', 'ipc-zstd', 'lz4', 'none')


def frame_batch(game, frame_ids, action_ports):
  """Build one trajectory. Action bits refer to ports on the same row."""
  length = len(game)
  if not length or len(frame_ids) != length or len(action_ports) != length:
    raise ValueError('trajectory columns must have the same nonzero length')
  if game.type != types.GAME_TYPE:
    raise ShardWriteError('Arrow trajectory does not match the complete Game schema')
  return pa.RecordBatch.from_arrays([
      game,
      pa.array(frame_ids, type=pa.int32()),
      pa.array(action_ports, type=pa.uint8()),
  ], schema=SCHEMA)


class Location(NamedTuple):
  shard: str
  batch: int


class ShardWriteError(RuntimeError):
  pass


class ShardWriter:
  def __init__(self, path, writer, codec_name):
    self.path = path
    self.writer = writer
    self.codec = codec_name
    self.encoder = zstandard.ZstdCompressor(level=3) if codec_name == 'zstd' else None
    self.count = 0

  def add(self, record):
    try:
      if self.encoder is not None:
        # Compress the serialized batch as a unit to share redundancy across columns.
        payload = self.encoder.compress(record.serialize())
        record = pa.record_batch([pa.array([payload], type=pa.binary())], schema=PACKED_SCHEMA)
      self.writer.write_batch(record)
    except (OSError, pa.ArrowException, zstandard.ZstdError) as exc:
      raise ShardWriteError(f'Could not write Arrow batch {self.count}') from exc
    location = Location(self.path, self.count)
    self.count += 1
    return location


@contextmanager
def write_shard(root, codec='zstd'):
  """Publish complete shards atomically, before their catalog transaction."""
  root = Path(root)
  root.mkdir(parents=True, exist_ok=True)
  name = f'{uuid4().hex}.arrow'
  if codec not in CODECS:
    raise ValueError(f'Unknown Arrow codec {codec}')
  native_compression = {'ipc-zstd': 'zstd', 'lz4': 'lz4'}.get(codec)
  options = ipc.IpcWriteOptions(compression=native_compression, use_threads=False)
  schema = PACKED_SCHEMA if codec == 'zstd' else SCHEMA
  with tempfile.NamedTemporaryFile(dir=root, suffix='.partial', delete=False) as handle:
    temporary = Path(handle.name)
    try:
      with ipc.new_file(handle, schema, options=options) as writer:
        shard = ShardWriter(name, writer, codec)
        yield shard
      if shard.count:
        handle.flush()
        os.fsync(handle.fileno())
        temporary.replace(root / name)
        fd = os.open(root, os.O_RDONLY)
        try:
          os.fsync(fd)
        finally:
          os.close(fd)
    finally:
      temporary.unlink(missing_ok=True)


_readers = local()


def _reader(path):
  """Keep a small IPC footer and mmap cache per loader thread."""
  readers = getattr(_readers, 'cache', None)
  if readers is None:
    readers = _readers.cache = OrderedDict()
  if path in readers:
    readers.move_to_end(path)
  else:
    reader = ipc.open_file(pa.memory_map(path, 'r'), options=ipc.IpcReadOptions(use_threads=False))
    packed = reader.schema.equals(PACKED_SCHEMA, check_metadata=True)
    if not packed and not reader.schema.equals(SCHEMA, check_metadata=True):
      raise ValueError(f'Unsupported frame schema in {path}')
    readers[path] = (reader, packed)
    if len(readers) > 16:
      readers.popitem(last=False)
  return readers[path]


def check_batch_address(path, batch):
  reader, _ = _reader(path)
  if not 0 <= batch < reader.num_record_batches:
    raise ValueError(f'No Arrow batch {batch} in {path}')


def read_batch(path, batch):
  reader, packed = _reader(path)
  record = reader.get_batch(batch)
  if not packed:
    return record
  decoder = getattr(_readers, 'decoder', None)
  if decoder is None:
    decoder = _readers.decoder = zstandard.ZstdDecompressor()
  data = decoder.decompress(record.column(0)[0].as_buffer())
  return ipc.read_record_batch(pa.py_buffer(data), SCHEMA)



def action_target_mask(record, port, *, start, length, delay, frame_skip=1):
  """Return the controller labels starting one row after the delayed first observation."""
  if not 0 <= port < 4 or min(start, length, delay) < 0 or frame_skip < 1:
    raise ValueError('invalid action target window')
  ports = record.column(2).to_numpy()
  first = start + delay + frame_skip
  bits = ports[first:first + length]
  valid = np.zeros(length, dtype=bool)
  valid[:len(bits)] = (bits & (1 << port)) != 0
  return valid


def read_window(path, batch, frames, port, start, length, *, unroll, delay, frame_skip=1):
  """Read an independent policy window, including delayed targets and context.

  Return None when this perspective has no supervised input in the window.
  The action bits on padded rows are clear for every port.
  """
  overlap = delay + frame_skip
  stop = start + length + overlap
  if frame_skip < 1 or delay % frame_skip or unroll % frame_skip:
    raise ValueError('delay and unroll must be multiples of positive frame_skip')
  if not 0 < length <= unroll or stop > frames:
    raise ValueError('Window exceeds its recording')
  record = read_batch(path, batch)
  if record.num_rows != frames:
    raise ValueError(f'Catalog length differs from {path} batch {batch}')
  if not action_target_mask(
      record, port, start=start, length=length, delay=delay, frame_skip=frame_skip).any():
    return None
  size = unroll + overlap
  if length == unroll:
    return record.slice(start, size)
  indices = np.minimum(np.arange(start, start + size), stop - 1)
  window = record.take(pa.array(indices))
  ports = window.column('action_ports').to_numpy().copy()
  ports[stop - start:] = 0
  return window.set_column(2, SCHEMA.field('action_ports'), pa.array(ports))
