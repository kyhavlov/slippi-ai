"""Scan finalized Slippi replays and index labeled windows by event."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from itertools import islice
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile
import time

import peppi_py

from slippi_db.replay_situations import EDGE_BOUNDS, SITUATIONS, Replay, detect
from slippi_db import utils


DETECTOR_VERSION = 9
REVISED_SITUATIONS = frozenset({
    'peach_low_float', 'marth_finisher_ko',
    'sheik_diagonal_needle_ko',
})
KO_SITUATIONS = frozenset({
    'armada_shine', 'fox_shine_gimp', 'marth_gimp', 'edgeguard', 'grab_break_ko',
    'marth_finisher_ko', 'sheik_diagonal_needle_ko',
})
REPLAY_FIELDS = ('raw', 'name', 'stage', 'is_teams', 'frames', 'lastFrame',
                 'arrow_shard', 'arrow_batch')
JOB_SIZE = 192


def games(connection, team, limit, archive, only_needle):
  query = '''
    SELECT replay_key, metadata
    FROM replays
    WHERE is_training=1 AND is_teams=? AND json_extract(metadata,'$.num_players')=?
      AND NOT EXISTS (
        SELECT 1 FROM json_each(metadata, '$.players') AS player
        WHERE json_extract(player.value,'$.type') != 0
          OR upper(json_extract(player.value,'$.netplay.code')) LIKE 'BOT#%'
          OR upper(json_extract(player.value,'$.netplay.code')) LIKE 'BOT＃%'
      )
  '''
  params = [int(team), 4 if team else 2]
  if archive:
    query += " AND json_extract(metadata,'$.raw')=?"
    params.append(archive)
  if only_needle:
    query += '''
      AND EXISTS (
        SELECT 1 FROM json_each(metadata, '$.players') s, json_each(metadata, '$.players') p
        WHERE json_extract(s.value,'$.character')=7 AND json_extract(p.value,'$.character')=9
          AND json_extract(s.value,'$.team')=json_extract(p.value,'$.team')
      )
    '''
  query += ' LIMIT ?'
  params.append(limit if limit is not None else -1)
  for key, raw in connection.execute(query, params):
    metadata = json.loads(raw)
    if metadata['stage'] in EDGE_BOUNDS:
      yield key, metadata


def selected_games(catalog, keys):
  with keys.open() as file:
    while batch := tuple(islice((line.strip() for line in file if line.strip()), 500)):
      placeholders = ','.join('?' for _ in batch)
      rows = dict(catalog.execute(
          f'SELECT replay_key, metadata FROM replays WHERE replay_key IN ({placeholders})', batch))
      for key in batch:
        if key not in rows:
          raise ValueError(f'Replay key missing from catalog: {key}')
        yield key, json.loads(rows[key])


def open_bank(path, situations):
  connection = sqlite3.connect(path)
  try:
    connection.execute('PRAGMA journal_mode=WAL')
    connection.execute('PRAGMA synchronous=NORMAL')
    connection.execute('PRAGMA foreign_keys=ON')
    connection.executescript("""
      CREATE TABLE IF NOT EXISTS detector (
        version INTEGER PRIMARY KEY,
        situations TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS scans (
        replay_key TEXT PRIMARY KEY,
        archive TEXT NOT NULL,
        stage INTEGER NOT NULL,
        is_teams INTEGER NOT NULL,
        frames INTEGER NOT NULL,
        arrow_shard TEXT NOT NULL,
        arrow_batch INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS events (
        replay_key TEXT NOT NULL REFERENCES scans(replay_key),
        kind TEXT NOT NULL,
        defender_port INTEGER NOT NULL,
        event_frame INTEGER NOT NULL,
        labels TEXT NOT NULL,
        PRIMARY KEY (replay_key, kind, defender_port, event_frame)
      ) WITHOUT ROWID;
    """)
    version = 6 if REVISED_SITUATIONS.intersection(situations) else 5
    if 'grab_break_ko' in situations:
      version = DETECTOR_VERSION
    elif 'luigi_platform_warp_nair' in situations:
      version = 8
    settings = version, json.dumps(sorted(situations))
    with connection:
      connection.execute('INSERT INTO detector SELECT ?, ? WHERE NOT EXISTS (SELECT 1 FROM detector)',
                         settings)
      if connection.execute('SELECT version, situations FROM detector').fetchall() != [settings]:
        raise ValueError('Detector version or enabled situations differ. Use a new bank.')
  except Exception:
    connection.close()
    raise
  return connection


def collect_events(replay, windows):
  events = {}
  for situation, clip in windows:
    first, anchor, last = (int(replay.ids[i]) for i in (clip.start, clip.anchor, clip.end))
    identity = (('ko', clip.defender_port, last) if situation in KO_SITUATIONS
                else (situation, clip.defender_port, anchor))
    labels = events.setdefault(identity, {})
    if situation in labels:
      raise ValueError(f'Duplicate label {situation} for {identity}')
    labels[situation] = dict(
        first_frame=first, anchor_frame=anchor, last_frame=last,
        attacker_ports=clip.attacker_ports,
        attacker_characters=[int(replay.players[p].character[clip.anchor])
                             for p in clip.attacker_ports],
        defender_character=int(replay.players[clip.defender_port].character[clip.anchor]),
        evidence=clip.evidence)
  return [(kind, port, frame, json.dumps(labels, separators=(',', ':'), allow_nan=False))
          for (kind, port, frame), labels in events.items()]


def scan_job(raw_dir, archive, entries, situations):
  rows, errors = [], []
  source = raw_dir / archive
  with NamedTemporaryFile(suffix='.slp') as scratch:
    for key, meta in entries:
      try:
        member = meta['name']
        if source.suffix == '.zip':
          try:
            data = utils.ZipFile(str(source), member).read()
          except utils.FileReadException as exc:
            # Older ledgers stored a name without the outer gzip suffix.
            if not isinstance(exc.__cause__, KeyError) or member.endswith('.gz'):
              raise
            data = utils.ZipFile(str(source), member + '.gz').read()
        elif source.suffix == '.7z':
          data = utils.SevenZipFile(str(source), member).read()
        else:
          data = utils.local_file(str(source.parent), source.name).read()
        if meta['recovered_from_notes_metadata']:
          # The catalog already recovered these frames from a replay with unreadable notes.
          if not data.startswith(b'{U\x03raw[$U#l'):
            raise ValueError('Unexpected Slippi raw event header')
          raw_end = 15 + int.from_bytes(data[11:15], 'big')
          data = data[:raw_end] + b'}'
        scratch.seek(0)
        scratch.write(data)
        scratch.truncate()
        scratch.flush()
        game = peppi_py.read_slippi(scratch.name, rollback_mode=peppi_py.RollbackMode.LAST)
        replay = Replay(game, meta)
        if len(replay.ids) != meta['frames'] or replay.ids[-1] != meta['lastFrame']:
          raise ValueError('Final-frame alignment mismatch')
        rows.append((key, meta, collect_events(replay, detect(replay, situations))))
      except Exception as exc:
        errors.append((key, f'{type(exc).__name__}: {exc}'))
  return rows, errors


def store_job(bank, rows):
  stored = Counter()
  with bank:
    for key, meta, events in rows:
      inserted = bank.execute(
          'INSERT INTO scans VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(replay_key) DO NOTHING',
          (key, meta['raw'], meta['stage'], meta['is_teams'], meta['frames'],
           meta['arrow_shard'], meta['arrow_batch']))
      if not inserted.rowcount:
        continue
      bank.executemany('INSERT INTO events VALUES (?, ?, ?, ?, ?)',
                       ((key, *event) for event in events))
      stored['doubles' if meta['is_teams'] else 'singles'] += 1
      stored['frames'] += meta['frames']
      stored['events'] += len(events)
  return stored


def scan(args):
  started = time.monotonic()
  situations = tuple(sorted(set(args.situation or SITUATIONS)))
  catalog_path = args.root / 'metadata.arrow.sqlite'
  with (closing(sqlite3.connect(catalog_path.resolve().as_uri() + '?mode=ro', uri=True)) as catalog,
        closing(open_bank(args.output, situations)) as bank):
    if args.replay_keys:
      entries = selected_games(catalog, args.replay_keys)
    else:
      only_needle = situations == ('sheik_peach_needle_float',)
      only_edgeguard = situations == ('edgeguard',)
      entries = (entry for team, limit in ((False, args.singles), (True, args.doubles))
                 if limit != 0 and not (only_needle and not team) and not (only_edgeguard and team)
                 for entry in games(catalog, team, limit, args.archive, only_needle))

    completed = {key for (key,) in bank.execute('SELECT replay_key FROM scans')}
    archives = defaultdict(list)
    skipped = 0
    queued = set()
    for key, meta in entries:
      if key in completed:
        skipped += 1
        continue
      if key not in queued:
        queued.add(key)
        fields = {field: meta[field] for field in REPLAY_FIELDS}
        fields['recovered_from_notes_metadata'] = meta.get('recovered_from_notes_metadata', False)
        archives[meta['raw']].append((key, fields))

    totals = Counter()
    if queued:
      jobs = []
      for archive, group in archives.items():
        group.sort(key=lambda entry: entry[1]['name'])
        jobs.extend((archive, group[i:i+JOB_SIZE]) for i in range(0, len(group), JOB_SIZE))
      jobs.sort(key=lambda job: len(job[1]), reverse=True)
      report_at = args.progress
      with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(scan_job, args.root / 'Raw', name, chunk, situations)
                   for name, chunk in jobs]
        for future in as_completed(futures):
          rows, errors = future.result()
          totals.update(store_job(bank, rows))
          totals['errors'] += len(errors)
          for key, message in errors:
            print(f'{key} {message}', file=sys.stderr, flush=True)
          attempted = totals['singles'] + totals['doubles'] + totals['errors']
          if args.progress and attempted >= report_at:
            print(f'{attempted:,}/{len(queued):,} replays, {totals["events"]:,} events',
                  file=sys.stderr, flush=True)
            report_at += args.progress
  result = {name: totals[name] for name in ('singles', 'doubles', 'events', 'frames', 'errors')}
  return dict(result, skipped=skipped, seconds=round(time.monotonic() - started, 2))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--root', type=Path, required=True)
  parser.add_argument('--output', type=Path, required=True, help='SQLite bank to create or resume')
  parser.add_argument('--singles', type=int, help='Maximum eligible catalog entries, or zero to skip')
  parser.add_argument('--doubles', type=int, help='Maximum eligible catalog entries, or zero to skip')
  parser.add_argument('--archive', help='Limit scanning to one archive in the catalog')
  parser.add_argument('--replay-keys', type=Path, help='Scan replay keys from a file, one per line')
  parser.add_argument('--situation', choices=SITUATIONS, action='append')
  parser.add_argument('--workers', type=int, default=1)
  parser.add_argument('--progress', type=int, default=1000)
  args = parser.parse_args()
  if args.replay_keys and any(value is not None for value in (args.singles, args.doubles, args.archive)):
    parser.error('--replay-keys cannot be combined with catalog filters')
  if args.workers < 1:
    parser.error('--workers must be positive')
  stats = scan(args)
  print(json.dumps(stats, sort_keys=True), flush=True)
  return int(stats['errors'] > 0)


if __name__ == '__main__':
  raise SystemExit(main())
