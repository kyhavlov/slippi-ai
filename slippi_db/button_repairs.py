"""Restore missing physical button tracks without rewriting archived recordings."""

from contextlib import closing
import json
import sqlite3
import zlib

import numpy as np

from slippi_ai import types
from slippi_db import corpus, parse_peppi


def recover(pre):
  """Use the processed digital bits only for an entirely blank physical track."""
  mask = sum(parse_peppi.BUTTON_MASKS[b] for b in types.LIBMELEE_BUTTONS.values())
  physical = pre.buttons_physical.fill_null(0).to_numpy()
  if (physical & mask).any():
    raise ValueError('Refusing to replace a nonempty physical button track')
  bits = (pre.buttons.fill_null(0).to_numpy() & mask).astype('<u2')
  # Processed Z also sets A. A physical A+Z chord is indistinguishable from Z.
  bits[(bits & 0x10) != 0] &= 0xfeff
  return bits


def _open(path):
  db = sqlite3.connect(corpus.read_only(path), uri=True)
  if db.execute('PRAGMA user_version').fetchone() != (1,):
    db.close()
    raise ValueError(f'Unsupported button repair index {path}')
  return db


def exclusions(catalog, path):
  """Check the index against this catalog and drop only unrecoverable ports."""
  expected = {}
  missing = set()
  with closing(_open(path)) as db:
    for rid, port, key, frames, blank in db.execute(
        'SELECT recording, port, key, frames, buttons IS NULL FROM repairs'):
      expected[rid] = (key, frames)
      if blank:
        missing.add((rid, port))
  actual = {rid: (key, frames) for rid, key, frames in catalog.execute(
      "SELECT id, key, frames FROM recordings WHERE origin='human' "
      "AND id IN (SELECT value FROM json_each(?))", (json.dumps(list(expected)),))}
  if expected != actual:
    raise ValueError('Button repairs do not match the recording catalog')
  return missing


class Reader:
  def __init__(self, path):
    self.db = _open(path)
    self.recordings = {r for r, in self.db.execute('SELECT DISTINCT recording FROM repairs')}

  def repaired_buttons(self, recording, key, start, stop):
    if recording not in self.recordings:
      return
    for port, stored_key, frames, payload in self.db.execute(
        'SELECT port, key, frames, buttons FROM repairs WHERE recording=?', (recording,)):
      if payload is None:
        continue
      bits = np.frombuffer(zlib.decompress(payload), dtype='<u2')
      if key != stored_key or len(bits) != frames or not 0 <= start < stop <= frames:
        raise ValueError(f'Invalid button repair for recording {recording} port {port}')
      yield port, parse_peppi.buttons_from_bits(bits[start:stop])

  def attach(self, game, recording, key, start):
    if recording not in self.recordings:
      return game
    players = {}
    for port, buttons in self.repaired_buttons(recording, key, start, start + len(game.stage)):
      player = getattr(game, f'p{port}')
      if any(b.any() for b in player.controller.buttons):
        raise ValueError(f'Unexpected physical buttons at recording {recording} port {port}')
      ctrl = player.controller._replace(buttons=buttons)
      players[f'p{port}'] = player._replace(controller=ctrl)
    return game._replace(**players)
