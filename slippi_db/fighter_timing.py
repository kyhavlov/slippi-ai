"""Indexed fighter and item additions for existing recordings, keyed by catalog ID and recording key."""

from functools import lru_cache
from pathlib import Path
import os
import tempfile

import numpy as np
import pyarrow as pa
from pyarrow import ipc
import zstandard

from slippi_ai import types
from slippi_db.arrow_frames import BLOCK_FRAMES

# Keep original shard batch addresses, metadata, rewards and split assignments intact.
PER_FILE = 512
DTYPE = np.dtype(
  [
    ('animation', '<f4'),
    ('hitlag', '<u2'),
    ('hitstun', '<u2'),
    ('available', '?'),
    ('flags', '<u4'),
    ('flags5', 'u1'),
    ('ground_id', '<u2'),
    ('hurtbox', 'u1'),
    ('port', 'u1'),
  ]
)
ITEM_DTYPE = np.dtype(
  [('vx', '<f4'), ('vy', '<f4'), ('spawn_id', '<u4'), ('owner', 'u1'), ('face', 'u1')]
)
# uint16 keys are block-local frame * 15 + original Arrow slot.
assert BLOCK_FRAMES * types.MAX_ITEMS <= 65536
SCHEMA = pa.schema(
  [('key', pa.string()), ('frames', pa.int32()), ('blocks', pa.list_(pa.binary()))],
  metadata={b'slippi_ai.fighter_timing': b'2'},
)


def _path(root, index):
  return Path(root) / f'{index // 256:03x}' / f'{index:06x}.arrow'


def empty(frames):
  # Physical ports first, then the four follower slots.
  return np.zeros((8, frames), DTYPE)


def item_rows(items):
  """Store only occupied slots. Preserve the exact slot of the matching legacy columns."""
  frames, slots = np.nonzero(np.stack([it.exists for it in items], axis=1))
  motion = np.empty(len(frames), ITEM_DTYPE)
  for name in motion.dtype.names:
    columns = np.stack([getattr(it.motion, name) for it in items], axis=1)
    motion[name] = columns[frames, slots]
  if (
    not np.isfinite(motion['vx']).all()
    or not np.isfinite(motion['vy']).all()
    or (motion['face'] > 7).any()
    or (motion['owner'] > 4).any()
  ):
    raise ValueError('Invalid item motion')
  return frames * types.MAX_ITEMS + slots, motion


def encode(array, encoder, items=None):
  if array.dtype != DTYPE or array.ndim != 2 or array.shape[0] != 8:
    raise ValueError('Expected four leader and four follower timing tracks')
  if not np.all(np.isfinite(array['animation'])):
    raise ValueError('Nonfinite animation counter')
  # Keep each field contiguous within the block for compression.
  if items is not None:
    offsets, motion = item_rows(items)
  result = []
  for start in range(0, array.shape[1], BLOCK_FRAMES):
    block = array[:, start : start + BLOCK_FRAMES]
    parts = [block[name].tobytes() for name in DTYPE.names]
    if items is not None:
      base = start * types.MAX_ITEMS
      a, b = offsets.searchsorted([base, base + BLOCK_FRAMES * types.MAX_ITEMS])
      parts.append((offsets[a:b] - base).astype('<u2').tobytes())
      parts.extend(motion[name][a:b].tobytes() for name in ITEM_DTYPE.names)
    result.append(encoder.compress(b''.join(parts)))
  return result


def write_group(root, index, records):
  """Atomically publish one complete group. Refuse to replace previously indexed data."""
  path = _path(root, index)
  path.parent.mkdir(parents=True, exist_ok=True)
  rows = [None] * PER_FILE
  for recording, key, count, blocks in records:
    group, slot = divmod(recording, PER_FILE)
    if group != index or rows[slot] or len(blocks) != (count + BLOCK_FRAMES - 1) // BLOCK_FRAMES:
      raise ValueError(f'Invalid timing index for {recording}')
    rows[slot] = (key, count, blocks)
  batch = pa.record_batch(list(zip(*(row or (None, 0, None) for row in rows))), schema=SCHEMA)
  with tempfile.NamedTemporaryFile(dir=path.parent) as file:
    with ipc.new_file(file, SCHEMA) as writer:
      writer.write_batch(batch)
    file.flush()
    os.fsync(file.fileno())
    with pa.memory_map(file.name) as mm:
      if not ipc.open_file(mm).get_batch(0).equals(batch):
        raise ValueError('Timing index readback mismatch')
    os.link(file.name, path)
  return path


class Reader:
  def __init__(self, root):
    self.root = root
    self.decoder = zstandard.ZstdDecompressor()
    self.group = lru_cache(16)(self._open)

  def _open(self, index):
    path = _path(self.root, index)
    with pa.memory_map(str(path)) as mm:
      reader = ipc.open_file(mm)
      if not reader.schema.equals(SCHEMA, check_metadata=True):
        raise ValueError(f'Unknown timing format at {path}')
      return reader.get_batch(0)

  def read(self, recording, key, count, start, size, *, include_items=False):
    index, slot = divmod(recording, PER_FILE)
    batch = self.group(index)
    if (
      batch.column(0)[slot].as_py() != key
      or batch.column(1)[slot].as_py() != count
      or not 0 <= start < start + size <= count
    ):
      raise ValueError(f'Timing data missing or mismatched for recording {recording}')
    blocks = batch.column(2)[slot].values
    out = empty(size)
    if include_items:
      motion = np.zeros((types.MAX_ITEMS, size), ITEM_DTYPE)
      occupied = np.zeros((types.MAX_ITEMS, size), bool)
    for i in range(start // BLOCK_FRAMES, (start + size - 1) // BLOCK_FRAMES + 1):
      origin = i * BLOCK_FRAMES
      length = min(count - origin, BLOCK_FRAMES)
      payload = self.decoder.decompress(blocks[i].as_buffer())
      boundary = 8 * length * DTYPE.itemsize
      entries, remainder = divmod(len(payload) - boundary, ITEM_DTYPE.itemsize + 2)
      if remainder or not 0 <= entries <= types.MAX_ITEMS * length:
        raise ValueError(f'Invalid timing length at {recording}/{i}')
      a, b = max(start, origin), min(start + size, origin + length)
      for name in DTYPE.names:
        dtype, offset = DTYPE.fields[name]
        values = np.frombuffer(payload, dtype, 8 * length, 8 * length * offset).reshape(8, length)
        out[name][:, a - start : b - start] = values[:, a - origin : b - origin]
      if include_items and entries:
        indices = np.frombuffer(payload, '<u2', entries, boundary)
        x, y = indices.searchsorted(
          [(a - origin) * types.MAX_ITEMS, (b - origin) * types.MAX_ITEMS]
        )
        frames, slots = np.divmod(indices[x:y].astype(np.intp), types.MAX_ITEMS)
        frames += origin - start
        occupied[slots, frames] = True
        for name in ITEM_DTYPE.names:
          dtype, offset = ITEM_DTYPE.fields[name]
          values = np.frombuffer(payload, dtype, entries, boundary + entries * (2 + offset))
          motion[name][slots, frames] = values[x:y]
    return (out, motion, occupied) if include_items else out

  def attach(self, game, recording, key, count, start):
    timing, motion, occupied = self.read(
      recording, key, count, start, len(game.stage), include_items=True
    )
    if not np.array_equal(occupied, np.stack([it.exists for it in game.items])):
      raise ValueError(f'Item slots differ at recording {recording}, start {start}')

    def track(index):
      return dict(
        timing=types.FighterTiming(*(timing[name][index] for name in types.FighterTiming._fields)),
        status=types.FighterStatus(*(timing[name][index] for name in types.FighterStatus._fields)),
      )

    players = {}
    for port in range(4):
      p = getattr(game, f'p{port}')
      players[f'p{port}'] = p._replace(**track(port), nana=p.nana._replace(**track(port + 4)))
    items = types.Items(
      *(
        it._replace(motion=types.ItemMotion(*(motion[name][i] for name in ITEM_DTYPE.names)))
        for i, it in enumerate(game.items)
      )
    )
    return game._replace(**players, items=items)
