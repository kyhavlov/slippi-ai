"""Integrity and alignment checks for optional human controller repairs."""

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import zlib
from collections import namedtuple
from contextlib import closing
from types import SimpleNamespace

import melee
import numpy as np
import pyarrow as pa

from slippi_ai import types
from slippi_db import button_repairs, corpus, corpus_epoch


class ButtonRepairsTest(unittest.TestCase):
  def test_blank_physical_track_only(self):
    logical = pa.array([0x80000110, 0x300, None, 0xfffe0c68], type=pa.uint32())
    pre = SimpleNamespace(buttons=logical, buttons_physical=pa.array([0, 0, None, 0], type=pa.uint16()))
    np.testing.assert_array_equal(button_repairs.recover(pre), [0x10, 0x300, 0, 0xc68])
    pre.buttons_physical = pa.array([0, 0, None, 0x200], type=pa.uint16())
    with self.assertRaisesRegex(ValueError, 'nonempty'):
      button_repairs.recover(pre)

  def setUp(self):
    self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'buttons.sqlite'
    bits = np.zeros(130, dtype='<u2')
    bits[33] = 0x200
    bits[34] = 0x10
    with closing(sqlite3.connect(self.path)) as db, db:
      db.executescript('''
        PRAGMA user_version=1;
        CREATE TABLE repairs(recording, port, key, frames, buttons);
        INSERT INTO repairs VALUES (1,0,'same',130,NULL);
      ''')
      db.execute("INSERT INTO repairs VALUES (1,2,'same',130,?)", (zlib.compress(bits),))

  def test_window_attachment_uses_original_port_and_prefix(self):
    reader = button_repairs.Reader(self.path)
    self.addCleanup(reader.db.close)
    Player = namedtuple('Player', 'controller')
    Game = namedtuple('Game', 'stage p0 p2')
    blank = types.Buttons(*(np.zeros(12, bool) for _ in types.Buttons._fields))
    player = Player(types.Controller((), (), (), blank))
    game = Game(np.ones(12), player, player)
    self.assertIs(reader.attach(game, 9, 'unused', 3), game)
    restored = reader.attach(game, 1, 'same', 29)
    self.assertIs(game.p0, restored.p0)
    self.assertEqual(np.flatnonzero(restored.p2.controller.buttons.B).tolist(), [4])
    self.assertEqual(np.flatnonzero(restored.p2.controller.buttons.Z).tolist(), [5])
    self.assertFalse(restored.p2.controller.buttons.A.any())
    with self.assertRaisesRegex(ValueError, 'Unexpected physical'):
      reader.attach(restored, 1, 'same', 29)
    with self.assertRaisesRegex(ValueError, 'Invalid button'):
      reader.attach(game, 1, 'wrong key', 29)

  def test_exclude_unrecoverable_port_from_game_and_clips(self):
    with closing(sqlite3.connect(':memory:')) as db:
      db.executescript(corpus.SCHEMA + corpus.IDENTITY_SCHEMA + corpus.DEDUP_SCHEMA + corpus.INDEXES)
      players = [dict(port=p, character=melee.Character.FOX.value, name_tag='', netplay=None)
                 for p in (0, 2)]
      db.execute("""INSERT INTO recordings VALUES
        (1,'same',1,'human','singles',32,130,-123,'test',0,?,NULL,NULL)""", (json.dumps(players),))
      db.execute("INSERT INTO events VALUES (1,1,'ko',108,0)")
      db.execute("""INSERT INTO labels(event_id,category,source_id,start,stop,anchor,ports,evidence)
                    VALUES (1,'armada_shine',1,0,130,90,'[0,2]','{}')""")
      ds = dict(allowed_characters=['fox'], seed=1, test_ratio=0, button_repairs=str(self.path))
      cfg = corpus_epoch.SamplingConfig(windows_per_character=10, shares={'human_singles': 100},
                                        hand_picked_scenarios={'armada_shine': {'repeats': 4}})
      _, pools, _ = corpus_epoch.index_pools(db, ds, cfg, 84, 18, False, 6)
      self.assertEqual(len(pools), 2)
      for pool in pools.values():
        self.assertEqual(list(pool[()][3::corpus_epoch.WIDTH]), [2])
      db.execute("UPDATE recordings SET key='wrong'")
      with self.assertRaisesRegex(ValueError, 'catalog'):
        corpus_epoch.index_pools(db, ds, cfg, 84, 18, False, 6)
