"""Transactional replay catalog for preprocessed frame data."""

import argparse
import collections
import json
import os
import pickle
from pathlib import Path
import sqlite3

FILENAME = 'metadata.sqlite'


class MetadataDB:
  def __init__(self, path):
    self.connection = sqlite3.connect(os.fspath(path), timeout=60)
    self.connection.execute('PRAGMA journal_mode=WAL')
    self.connection.execute('PRAGMA foreign_keys=ON')
    self.connection.executescript('''
      CREATE TABLE IF NOT EXISTS archives (
        location TEXT NOT NULL,
        name TEXT NOT NULL,
        processed INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (location, name)
      );
      CREATE TABLE IF NOT EXISTS replays (
        replay_key TEXT PRIMARY KEY,
        metadata TEXT NOT NULL CHECK (json_valid(metadata)),
        slp_md5 TEXT GENERATED ALWAYS AS (json_extract(metadata, '$.slp_md5')) VIRTUAL,
        valid INTEGER GENERATED ALWAYS AS (json_extract(metadata, '$.valid')) VIRTUAL,
        is_training INTEGER GENERATED ALWAYS AS (json_extract(metadata, '$.is_training')) VIRTUAL,
        is_teams INTEGER GENERATED ALWAYS AS (json_extract(metadata, '$.is_teams')) VIRTUAL,
        winner INTEGER GENERATED ALWAYS AS (json_extract(metadata, '$.winner')) VIRTUAL,
        last_frame INTEGER GENERATED ALWAYS AS (json_extract(metadata, '$.lastFrame')) VIRTUAL,
        stage INTEGER GENERATED ALWAYS AS (json_extract(metadata, '$.stage')) VIRTUAL
      );
      CREATE UNIQUE INDEX IF NOT EXISTS replays_md5 ON replays(slp_md5);
      CREATE INDEX IF NOT EXISTS replays_training ON replays(is_training, is_teams, winner);
      CREATE TABLE IF NOT EXISTS archive_members (
        location TEXT NOT NULL,
        archive TEXT NOT NULL,
        name TEXT NOT NULL,
        replay_key TEXT NOT NULL REFERENCES replays(replay_key),
        PRIMARY KEY (location, archive, name),
        FOREIGN KEY (location, archive) REFERENCES archives(location, name)
      );
      CREATE TABLE IF NOT EXISTS dataset (
        replay_key TEXT PRIMARY KEY REFERENCES replays(replay_key),
        allowed_main_player_indices TEXT
      );
      CREATE VIEW IF NOT EXISTS players AS
        SELECT r.slp_md5, CAST(p.key AS INTEGER) AS player_index,
          json_extract(p.value, '$.character') AS character,
          json_extract(p.value, '$.team') AS team,
          json_extract(p.value, '$.port') AS port,
          json_extract(p.value, '$.type') AS type,
          json_extract(p.value, '$.name_tag') AS name_tag,
          json_extract(p.value, '$.netplay.code') AS connect_code,
          json_extract(p.value, '$.netplay.name') AS netplay_name,
          CASE WHEN r.winner IS NULL THEN NULL
               WHEN r.is_teams THEN json_extract(p.value, '$.team') = r.winner
               ELSE CAST(p.key AS INTEGER) = r.winner END AS won
        FROM replays r, json_each(r.metadata, '$.players') p;
    ''')

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.connection.close()

  def register_archive(self, location, name):
    with self.connection:
      self.connection.execute(
          'INSERT OR IGNORE INTO archives(location, name) VALUES (?, ?)',
          (location, name))
    return bool(self.connection.execute(
        'SELECT processed FROM archives WHERE location=? AND name=?',
        (location, name)).fetchone()[0])

  def completed_members(self, location, archive):
    return {row[0] for row in self.connection.execute(
        'SELECT name FROM archive_members WHERE location=? AND archive=?',
        (location, archive))}

  def write_results(self, location, archive, rows, *, complete=False):
    """Commit replay metadata and resume progress together, including failures."""
    with self.connection:
      self.connection.execute(
          'INSERT OR IGNORE INTO archives(location, name) VALUES (?, ?)',
          (location, archive))
      for row in rows:
        row = dict(row, raw=archive)
        key = row.get('slp_md5') or json.dumps([location, archive, row['name']])
        self.connection.execute('''
            INSERT INTO replays(replay_key, metadata) VALUES (?, ?)
            ON CONFLICT(replay_key) DO UPDATE SET metadata=
              CASE WHEN replays.valid=1 AND json_extract(replays.metadata, '$.arrow_shard') IS NOT NULL
                  THEN json_set(excluded.metadata,
                         '$.raw',json_extract(replays.metadata, '$.raw'),
                         '$.name',json_extract(replays.metadata, '$.name'))
                   ELSE excluded.metadata END
              WHERE excluded.valid=1 OR replays.valid IS NOT 1
            ''', (key, json.dumps(row)))
        self.connection.execute('''
            INSERT INTO archive_members VALUES (?, ?, ?, ?)
            ON CONFLICT(location, archive, name) DO UPDATE SET replay_key=excluded.replay_key
            ''', (location, archive, row['name'], key))
      if complete:
        self.connection.execute(
            'UPDATE archives SET processed=1 WHERE location=? AND name=?',
            (location, archive))

  def rows(self, *, training_only=False):
    query = 'SELECT metadata FROM replays'
    if training_only:
      query += ' WHERE is_training=1'
    for (metadata,) in self.connection.execute(query + ' ORDER BY replay_key'):
      yield json.loads(metadata)

  def select_dataset(self, rows):
    with self.connection:
      self.connection.execute('DELETE FROM dataset')
      self.connection.executemany('INSERT INTO dataset VALUES (?, ?)', (
          (row['slp_md5'], json.dumps(row['allowed_main_player_indices'])
           if 'allowed_main_player_indices' in row else None)
          for row in rows))

def is_supported_replay_layout(row: dict) -> bool:
  players = row['players']
  if not row.get('is_teams'):
    return len(players) == 2
  teams = collections.Counter(player.get('team') for player in players)
  return len(players) == 4 and None not in teams and sorted(teams.values()) == [2, 2]


def read_training_metadata(path):
  """Read the full eligible catalog for IL, ignoring legacy dataset selection."""
  path = os.fspath(path)
  if path.endswith('.json'):
    yield from read_dataset(path)
    return
  connection = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
  try:
    for (metadata,) in connection.execute(
        'SELECT metadata FROM replays WHERE is_training=1 ORDER BY replay_key'):
      yield json.loads(metadata)
  finally:
    connection.close()


def read_dataset(path):
  """Read a selected catalog or an existing JSON dataset without writing either."""
  path = os.fspath(path)
  if path.endswith('.json'):
    with open(path) as f:
      yield from json.load(f)
    return
  connection = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
  try:
    for metadata, allowed in connection.execute('''
        SELECT r.metadata, d.allowed_main_player_indices
        FROM dataset d JOIN replays r USING (replay_key) ORDER BY replay_key
        '''):
      row = json.loads(metadata)
      row.pop('allowed_main_player_indices', None)
      if allowed is not None:
        row['allowed_main_player_indices'] = json.loads(allowed)
      yield row
  finally:
    connection.close()


def migrate(root):
  """Import trusted local legacy files once; retain originals for review."""
  path = os.path.join(root, FILENAME)
  if os.path.exists(path):
    raise FileExistsError(f'Catalog already exists: {path}')
  # Build separately so interrupted imports never look like a finished catalog.
  pending = path + '.importing'
  if os.path.exists(pending):
    os.remove(pending)
  with MetadataDB(pending) as db:
    raw = os.path.join(root, 'raw.json')
    raw_rows = []
    if os.path.exists(raw):
      with open(raw) as f:
        raw_rows = json.load(f)
    locations = collections.defaultdict(set)
    for row in raw_rows:
      locations[row['name']].add(row.get('location', 'local'))
    parsed = os.path.join(root, 'parsed.pkl')
    if os.path.exists(parsed):
      with open(parsed, 'rb') as f:
        rows = pickle.load(f)
      by_archive = collections.defaultdict(list)
      for row in rows:
        by_archive[row.get('raw', '')].append(row)
      for archive, archive_rows in by_archive.items():
        sources = locations[archive]
        location = next(iter(sources)) if len(sources) == 1 else 'local'
        for start in range(0, len(archive_rows), 1000):
          db.write_results(location, archive, archive_rows[start:start + 1000])
    for row in raw_rows:
      db.write_results(row.get('location', 'local'), row['name'], [],
                       complete=row['processed'])
    meta = os.path.join(root, 'meta.json')
    if os.path.exists(meta):
      with open(meta) as f:
        db.select_dataset(json.load(f))
  os.replace(pending, path)
  return path


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--root', required=True)
  args = parser.parse_args()
  print(migrate(args.root))
