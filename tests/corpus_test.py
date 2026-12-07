"""Regression tests for linked situations and the training mix preview."""

from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3
import tempfile
import unittest

import pyarrow as pa

from slippi_db import arrow_frames, corpus, corpus_epoch, metadata_db


def write_test_shard(directory, frames, batches):
  with arrow_frames.write_shard(directory) as writer:
    for _ in range(batches):
      game = pa.nulls(frames, type=arrow_frames.SCHEMA.field('game').type)
      loc = writer.add(arrow_frames.frame_batch(game, range(-123, frames - 123), [0] * frames))
  return directory / loc.shard


class CorpusTest(unittest.TestCase):
  def setUp(self):
    self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
    self.db.executescript(corpus.SCHEMA + corpus.IDENTITY_SCHEMA + corpus.DEDUP_SCHEMA + corpus.INDEXES)
    self.db.execute(f'PRAGMA user_version={corpus.SCHEMA_VERSION}')
    players = corpus.encode([dict(port=0, character=1), dict(port=2, character=18)])
    self.db.execute('INSERT INTO sources VALUES (1, ?, ?, ?)', ('human', 'meta.sqlite', '{}'))
    self.db.executemany('INSERT INTO categories VALUES (?, ?, ?, ?)', (
        (name, *fields) for name, fields in corpus.CATEGORIES.items()))
    for i in (1, 2):
      self.db.execute('INSERT INTO recordings VALUES (?, ?, 1, ?, ?, 32, 100, -123, ?, 0, ?, ?, ?)',
                      (i, f'match-{i}', 'human', 'singles', f'{i}.arrow', players, 'a.zip', 'a.slp'))
    self.db.execute("INSERT INTO events VALUES (1, 1, 'ko', 0, 2)")
    self.db.executemany('''
      INSERT INTO labels(event_id, category, source_id, start, stop, anchor, ports, evidence)
      VALUES (1, ?, 1, ?, 55, 40, '[0,2]', '{}')
    ''', [('edgeguard', 10), ('fox_shine_gimp', 20)])

  def test_multiple_labels_share_an_event_and_keep_their_own_windows(self):
    rows = self.db.execute('SELECT category, start FROM examples WHERE event_id=1 ORDER BY start').fetchall()
    self.assertEqual(rows, [('edgeguard', 10), ('fox_shine_gimp', 20)])

  def test_epoch_accepts_the_standard_catalog_view(self):
    run = dict(
        dataset=dict(allowed_characters=['fox'], seed=0, test_ratio=0,
                     singles_blacklist=None, doubles_whitelist=None),
        data=dict(unroll_length=80), policy=dict(delay=0),
        sampling=dict(windows_per_character=2, shares=dict(human_singles=100),
                      hand_picked_scenarios=dict(edgeguard=dict(repeats=1))))
    windows = list(corpus_epoch.Epoch(self.db, run).windows())
    self.assertEqual(len(windows), 3)
    self.assertEqual({row[2] for row in windows}, {1, 2})
    self.assertEqual([row[2:4] for row in windows if row[1] == 'edgeguard'], [(1, 1)])

  def test_scenarios_select_the_intended_training_ports(self):
    directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
    sources = {
        4: {
            'teammate_save_candidate': ([0], 2, [0, 2]),
            'sheik_peach_needle_float': ([0, 2], 1, [0, 2]),
        },
        6: {
            'hit_through_team_shield': ([0, 2], 1, [0, 2]),
            'teammate_wake': ([0], 2, [0, 2]),
            'marth_finisher_ko': ([0, 2], 1, [0]),
            'throw_body_candidate': ([0], 1, [0]),
            'throw_invincibility_candidate': ([0], 1, [0]),
            'peach_low_float': ([0], 1, [0]),
            'sheik_diagonal_needle_ko': ([0], 1, [0]),
        },
        8: {'luigi_platform_warp_nair': ([0], 0, [0])},
        9: {'grab_break_ko': ([0, 2], 1, [0, 2])},
    }
    for version, cases in sources.items():
      path = directory / f'bank-{version}.sqlite'
      with closing(sqlite3.connect(path)) as bank, bank:
        bank.executescript("""
          CREATE TABLE detector(version INTEGER, situations TEXT);
          CREATE TABLE events(replay_key TEXT, kind TEXT, defender_port INTEGER,
                              event_frame INTEGER, labels TEXT);
        """)
        bank.execute('INSERT INTO detector VALUES (?, ?)', (version, corpus.encode(list(cases))))
        for category, (actors, subject, _) in cases.items():
          label = dict(first_frame=-110, last_frame=-30, anchor_frame=-80,
                       attacker_ports=actors, defender_character=1, evidence={})
          bank.execute('INSERT INTO events VALUES (?, ?, ?, ?, ?)',
                       ('match-2', category, subject, -80, corpus.encode({category: label})))
      self.db.commit()
      spec = dict(hand_picked_scenarios=[dict(path=str(path), categories=list(cases))])
      self.assertEqual(corpus.add_arrow(self.db, spec)[str(path)], len(cases))
      self.assertEqual(corpus.add_arrow(self.db, spec)[str(path)], 0)
      for category, (_, _, expected) in cases.items():
        with self.subTest(category=category):
          rows = self.db.execute(
              'SELECT p.value, e.start, e.stop FROM examples e CROSS JOIN json_each(e.ports) p '
              'WHERE e.category=? ORDER BY p.value', (category,)).fetchall()
          self.assertEqual(rows, [(port, 13, 94) for port in expected])

  def test_append_deduplicates_and_keeps_the_existing_game_and_label_split(self):
    directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
    metadata = directory / 'metadata.arrow.sqlite'
    output = directory / 'corpus.sqlite'
    shard = write_test_shard(directory, 5000, 4)
    identity = dict(stage=32, seed=42, teams=0, lineup='01000400ffffffff12000400ffffffff',
                    match_id='mode.test', game_number=1, tiebreaker=0)
    players = [dict(port=0, character=1), dict(port=2, character=18)]

    def add_replay(key, batch, seed, *, frames=5000):
      row = dict(name=f'{key}.slp', slp_md5=key, valid=True, is_training=True, is_teams=False,
                 frames=frames, lastFrame=frames - 124, stage=32, players=players,
                 arrow_shard=shard.name, arrow_batch=batch, ports=[0, 2],
                 game_identity=dict(identity, seed=seed))
      with metadata_db.MetadataDB(metadata) as db:
        db.write_results('local', f'{key}.zip', [row])

    spec = dict(human=dict(catalog=str(metadata), arrow=str(directory)))
    add_replay('first', 0, 42)
    self.assertEqual(corpus.add_to_corpus(output, spec)['full_game'], 1)
    add_replay('duplicate', 1, 42)
    add_replay('collision', 2, 43)
    self.assertEqual(corpus.add_to_corpus(output, spec)['full_game'], 2)
    self.assertEqual(corpus.add_to_corpus(output, spec)['full_game'], 0)
    path = directory / 'detector.sqlite'
    with closing(sqlite3.connect(path)) as detector, detector:
      detector.executescript("""
        CREATE TABLE detector(version INTEGER, situations TEXT);
        INSERT INTO detector VALUES (5, '["edgeguard"]');
        CREATE TABLE events(replay_key TEXT, kind TEXT, defender_port INTEGER, event_frame INTEGER, labels TEXT);
      """)
      for key, stop in [('first', 80), ('duplicate', 90), ('collision', 80)]:
        label = dict(first_frame=0, last_frame=stop, anchor_frame=40,
                     attacker_ports=[0], defender_character=18, evidence={})
        detector.execute("INSERT INTO events VALUES (?, 'ko', 2, 50, ?)",
                         (key, corpus.encode(dict(edgeguard=label))))
    scenarios = dict(hand_picked_scenarios=[dict(path=str(path), categories=['edgeguard'])])
    self.assertEqual(corpus.add_to_corpus(output, scenarios)[str(path)], 3)
    with closing(sqlite3.connect(output)) as db:
      self.assertEqual(db.execute(
          "SELECT key,game_id FROM examples WHERE category='full_game' ORDER BY game_id"
      ).fetchall(), [('first', 1), ('collision', 2)])
      self.assertEqual(db.execute(
          "SELECT key,game_id,stop FROM examples WHERE category='edgeguard' ORDER BY game_id"
      ).fetchall(), [('duplicate', 1, 214), ('collision', 2, 204)])
      before = db.execute('SELECT count(*) FROM recordings').fetchone()
    # The repaired location can be picked up by a normal retry,
    # with the labels and canonical split unchanged.
    previous_shard = shard
    shard = write_test_shard(directory, 5000, 1)
    add_replay('first', 0, 42)
    refreshed = dict(human=dict(spec['human'], refresh=True))
    self.assertEqual(corpus.add_to_corpus(output, refreshed),
                     dict(full_game=0, refreshed_recordings=1))
    self.assertEqual(corpus.add_to_corpus(output, refreshed)['refreshed_recordings'], 0)
    with closing(sqlite3.connect(output)) as db:
      first = db.execute("SELECT id,shard FROM recordings WHERE key='first'").fetchone()
      self.assertEqual(first, (1, os.path.relpath(shard)))
      self.assertEqual(db.execute(
          "SELECT DISTINCT game_id FROM examples WHERE key='duplicate'").fetchall(), [(1,)])
    repaired_shard = shard
    shard = write_test_shard(directory, 5001, 1)
    add_replay('first', 0, 42, frames=5001)
    with self.assertRaisesRegex(ValueError, 'Reprocessed frame or port layout differs'):
      corpus.add_to_corpus(output, refreshed)
    with closing(sqlite3.connect(output)) as db:
      self.assertEqual(db.execute("SELECT shard FROM recordings WHERE id=1").fetchone(),
                       (os.path.relpath(repaired_shard),))
    shard = repaired_shard
    add_replay('first', 0, 42)
    shard = previous_shard
    add_replay('rollback', 3, 44)
    with self.assertRaises(FileNotFoundError):
      corpus.add_to_corpus(output, dict(spec, combos=[str(directory / 'missing.jsonl')]))
    with closing(sqlite3.connect(output)) as db:
      self.assertEqual(db.execute('SELECT count(*) FROM recordings').fetchone(), before)
      self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(), [])
    self.assertEqual(corpus.add_to_corpus(output, spec)['full_game'], 1)
    add_replay('bad-address', 4, 45)
    with self.assertRaisesRegex(ValueError, 'No Arrow batch'):
      corpus.add_to_corpus(output, spec)

  def test_native_manifest_counts_transitions_and_preserves_the_ko_observation(self):
    directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
    manifest = directory / 'clips.jsonl'
    manifest.write_text(corpus.encode(dict(
        outcome='ko', ko=True, num_players=3, supervised_actions=120, clip_frames=80,
        arrow=dict(shard='demo.arrow', batch=0), cohort='round', case_id=1, stage=32,
        start='grab', mode='combo_practice', defender=22, attackers=[1, 18],
        grabber=2, grabber_character=18, teammate_character=1, names=['D', 'A', 'B'],
        start_percent=20, added_damage=45, defender_policy='rl', phase_split_frame=80)) + '\n')
    write_test_shard(directory, 81, 1).rename(directory / 'demo.arrow')
    self.db.commit()
    spec = dict(combos=[str(manifest)])
    self.assertEqual(corpus.add_arrow(self.db, spec)[str(manifest)], 1)
    current, = self.db.execute("SELECT players FROM recordings WHERE origin='generated'").fetchone()
    document = json.loads(current)
    for player in document:
      player['name'] = player.pop('generator_conditioning_name')
    legacy = corpus.encode(document)
    with self.db:
      self.db.execute("UPDATE recordings SET players=? WHERE origin='generated'", (legacy,))
      self.db.execute('PRAGMA user_version=2')

    with self.assertRaises(FileNotFoundError):
      corpus.add_arrow(self.db, dict(combos=[str(manifest), str(directory / 'missing.jsonl')]))
    self.assertEqual(self.db.execute('PRAGMA user_version').fetchone(), (2,))
    self.assertEqual(self.db.execute(
        "SELECT players FROM recordings WHERE origin='generated'").fetchone(), (legacy,))

    for _ in range(2):
      self.assertEqual(corpus.add_arrow(self.db, spec)[str(manifest)], 0)
    self.assertEqual(self.db.execute('PRAGMA user_version').fetchone(), (corpus.SCHEMA_VERSION,))
    self.assertEqual(self.db.execute(
        "SELECT players FROM recordings WHERE origin='generated'").fetchone(), (current,))
    self.assertEqual(self.db.execute(
        "SELECT count(*) FROM examples WHERE category='team_combo_ko'").fetchone()[0], 1)
    row = self.db.execute('''
      SELECT start, stop, anchor, grabber, partner FROM examples WHERE category='team_combo_ko'
    ''').fetchone()
    self.assertEqual(row, (0, 81, 80, 18, 1))


if __name__ == '__main__':
  unittest.main()
