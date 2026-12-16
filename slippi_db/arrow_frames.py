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


SCHEMA_VERSION = 4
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
LEGACY_SCHEMA = SCHEMA.set(0, pa.field('game', types.LEGACY_GAME_TYPE)).with_metadata({_VERSION_KEY: b'2'})
LEGACY_PACKED = PACKED_SCHEMA.with_metadata({
    **PACKED_SCHEMA.metadata, _VERSION_KEY: b'2',
    b'slippi_ai.record_schema': LEGACY_SCHEMA.serialize().to_pybytes(),
})
CODECS = ('zstd', 'ipc-zstd', 'lz4', 'none')
BLOCK_FRAMES = 1024
BLOCK_SCHEMA = pa.schema([
    ('blocks', pa.list_(pa.binary())),
    ('frames', pa.int32()),
    ('last_alive', pa.list_(pa.int32(), 4)),
    ('rewards', pa.binary()),
], metadata={_VERSION_KEY: b'5'})


def block_schema(reward_key, *, legacy=False):
  return BLOCK_SCHEMA.with_metadata({
      _VERSION_KEY: b'3' if legacy else b'5', b'slippi_ai.reward_key': reward_key})


def is_legacy(schema):
  return (schema.metadata or {}).get(_VERSION_KEY) in (b'2', b'3')


def is_blocked(schema):
  return (schema == BLOCK_SCHEMA
          and (schema.metadata or {}).get(_VERSION_KEY) in (b'3', b'5'))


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
    schema = reader.schema
    if is_blocked(schema):
      codec = 'blocked'
    elif schema.equals(LEGACY_PACKED, check_metadata=True):
      codec = 'packed'
    elif schema.equals(LEGACY_SCHEMA, check_metadata=True):
      codec = 'ipc'
    elif schema.equals(PACKED_SCHEMA, check_metadata=True):
      codec = 'packed'
    elif schema.equals(SCHEMA, check_metadata=True):
      codec = 'ipc'
    else:
      raise ValueError(f'Unsupported frame schema in {path}')
    readers[path] = (reader, codec)
    if len(readers) > 16:
      readers.popitem(last=False)
  return readers[path]


def check_batch_address(path, batch):
  reader, _ = _reader(path)
  if not 0 <= batch < reader.num_record_batches:
    raise ValueError(f'No Arrow batch {batch} in {path}')


def _decompress(payload):
  decoder = getattr(_readers, 'decoder', None)
  if decoder is None:
    decoder = _readers.decoder = zstandard.ZstdDecompressor()
  return decoder.decompress(payload)


def _decode_batch(payload, schema):
  return ipc.read_record_batch(pa.py_buffer(_decompress(payload)), schema)


class Recording:
  def __init__(self, record, reward_key=None, schema=SCHEMA):
    self.schema = schema
    self.record = record
    self.reward_key = reward_key
    self.num_rows = record.num_rows if reward_key is None else record.column('frames')[0].as_py()

  def slice(self, start, length):
    if self.reward_key is None:
      return self.record.slice(start, length)
    if not 0 <= start < start + length <= self.num_rows:
      raise ValueError((start, length, self.num_rows))
    first = start // BLOCK_FRAMES
    final = (start + length - 1) // BLOCK_FRAMES
    blocks = self.record.column('blocks')[0].values
    start %= BLOCK_FRAMES
    parts = []
    for i in range(first, final + 1):
      block = _decode_batch(blocks[i].as_buffer(), self.schema)
      part = block.slice(start, length)
      parts.append(part)
      length -= part.num_rows
      start = 0
    if length:
      raise ValueError('Incomplete Arrow blocks')
    if len(parts) == 1:
      return parts[0]
    return pa.RecordBatch.from_arrays(
        [pa.concat_arrays([part.column(i) for part in parts]) for i in range(len(SCHEMA))],
        schema=self.schema)

  def last_alive(self, losers):
    if self.reward_key is not None:
      ends = self.record.column('last_alive')[0].values
      return max((ends[port].as_py() for port in losers), default=-1)
    game = self.record.column('game')
    alive = np.flatnonzero(np.logical_or.reduce([
        game.field(f'p{p}').field('stocks_left').to_numpy() > 0 for p in losers]))
    return int(alive[-1]) if alive.size else -1

  def rewards(self, key, port, flip, start, finish):
    if self.reward_key != key:
      return None
    payload = self.record.column('rewards')[0]
    if not payload.is_valid:
      return None
    dense = np.frombuffer(_decompress(payload.as_buffer()), dtype='<f4')
    return dense.reshape(8, self.num_rows - 1)[2 * port + int(flip), start:finish]


def open_recording(path, batch):
  reader, codec = _reader(path)
  record = reader.get_batch(batch)
  schema = LEGACY_SCHEMA if is_legacy(reader.schema) else SCHEMA
  if codec == 'blocked':
    return Recording(record, reader.schema.metadata.get(b'slippi_ai.reward_key', b''), schema)
  if codec == 'packed':
    record = _decode_batch(record.column(0)[0].as_buffer(), schema)
  return Recording(record)


def read_batch(path, batch):
  rec = open_recording(path, batch)
  return rec.slice(0, rec.num_rows)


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
  recording = open_recording(path, batch)
  if recording.num_rows != frames:
    raise ValueError(f'Catalog length differs from {path} batch {batch}')
  record = recording.slice(start, stop - start)
  if not action_target_mask(
      record, port, start=0, length=length, delay=delay, frame_skip=frame_skip).any():
    return None
  size = unroll + overlap
  if length == unroll:
    return record
  indices = np.minimum(np.arange(size), stop - start - 1)
  window = record.take(pa.array(indices))
  ports = window.column('action_ports').to_numpy().copy()
  ports[stop - start:] = 0
  return window.set_column(2, SCHEMA.field('action_ports'), pa.array(ports))
