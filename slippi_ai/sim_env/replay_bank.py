"""Compressed, source-verified human starts for replay-based practice."""

import hashlib
import json
from functools import lru_cache
from zipfile import ZipFile

from slippi_ai.msl import _native, dtypes, replay
import numpy as np
import zstandard

# Save the frame before live control plus this many frames of history. Include
# a spare chunk so each lane can align to the next six-frame policy decision.
HISTORY = 60


@lru_cache(maxsize=1)
def library_sha256():
  """Serialized callbacks use offsets within this exact binary."""
  with open(_native.library()._name, 'rb') as lib:
    return hashlib.file_digest(lib, 'sha256').hexdigest()


def validate_library(manifest):
  if manifest.get('library_sha256') != library_sha256():
    raise ValueError(
      'Replay practice requires the original simulator binary. '
      'Rebuild unsigned or mismatched saves from their source replays.'
    )


class Bank:
  def __init__(self, path):
    self.archive = ZipFile(path)
    self.decoder = zstandard.ZstdDecompressor()
    try:
      self.starts = self._starts(self.archive)
    except Exception:
      self.archive.close()
      raise

  @classmethod
  def list_starts(cls, path):
    with ZipFile(path) as archive:
      return cls._starts(archive)

  @staticmethod
  def _starts(archive):
    manifest = json.loads(archive.read('manifest.json'))
    if manifest['version'] != 1:
      raise ValueError('Unknown replay practice version')
    validate_library(manifest)
    return manifest['starts']

  def close(self):
    self.archive.close()

  def read(self, row, key, dtype=None):
    data = self.decoder.decompress(self.archive.read(f'{row["id"]}/{key}'))
    return np.frombuffer(data, dtype) if dtype is not None else data

  def history(self, row):
    return self.read(row, 'history', dtypes.gamestate_dtype())

  def controls(self, row, field='pads'):
    wire = self.read(row, field, np.uint8).reshape(-1, replay.FRAME_BYTES)
    inputs = replay.pads(wire)[:, row['order']].copy()
    raw = inputs[:, :, :8].copy().view(dtypes.input_player_dtype()).reshape(inputs.shape[:2])
    out = np.zeros(raw.shape, dtypes.controller_player_dtype())
    for key, bit in zip(('A', 'B', 'X', 'Y', 'Z', 'L', 'R', 'D_UP'), (8, 9, 10, 11, 4, 6, 5, 3)):
      out['buttons'][key] = (raw['buttons'] >> bit) & 1
    # The controller API accepts normalized (already clamped) axes. Physical
    # stick values can exceed 80 and clipping each axis changes the angle.
    scale = 140.0 if field == 'suffix' else 255.0
    out['shoulder'] = np.minimum(1.0, np.maximum(raw['l'], raw['r']) / scale)
    for col, key in enumerate(('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y')):
      out[key] = 0.5 + inputs[:, :, 8 + col].view(np.int8) / 160.0
    return out


def contacts(env, order):
  """MSL contact source and combo count in scenario role order."""
  src, combo = replay.contacts(env)
  owner = np.take_along_axis(src, order, axis=1)
  resolved = np.full_like(owner, 255)
  for i in range(order.shape[1]):
    resolved[owner == order[:, i, None]] = i
  return resolved, np.take_along_axis(combo, order, axis=1)


class RecordedBlock:
  """Supply the previous six recorded actions at each warm-up decision.

  The observation at t predicts inputs for t+18 through t+23. The preceding
  block ends at t+17. Include it on the first live decision too. This ring
  survives a rollout boundary. A lane reset invalidates only its own history.
  """

  def __init__(self, n):
    from slippi_ai.sim_env.endgames import REPLAY_DTYPE

    self.history = np.zeros((6, n), REPLAY_DTYPE)
    self.cursor = 0

  def step(self, frame, reset, agent):
    from slippi_ai.sim_env.endgames import encode_selected, replay_inputs

    if reset.any():
      self.history['forced'][:, reset] = False
    block = None
    if self.cursor == 0:
      mask = self.history['forced']
      if mask.any():
        block = (
          encode_selected(agent.embed_controller, replay_inputs(self.history).future, mask),
          mask.copy(),
        )
    # Copy records in bulk. Structured assignment walks every nested field.
    dst = self.history[self.cursor]
    if frame.dtype == dst.dtype and frame.flags.c_contiguous:
      np.copyto(dst.view(np.uint8), frame.view(np.uint8))
    else:
      dst[:] = frame
    self.cursor = (self.cursor + 1) % 6
    return block
