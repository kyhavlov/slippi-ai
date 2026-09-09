"""Print replay-catalog totals and character/player coverage without modifying it."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

from melee import Character


def print_table(title, headers, rows):
  print(f'\n{title}')
  rows = [tuple(str(value) for value in row) for row in rows]
  widths = [max(len(header), *(len(row[i]) for row in rows))
            for i, header in enumerate(headers)] if rows else list(map(len, headers))
  print('  '.join(header.ljust(width) for header, width in zip(headers, widths)))
  for row in rows:
    print('  '.join(value.ljust(width) for value, width in zip(row, widths)))


def summarize(path, scope='all', top=30):
  uri = Path(path).resolve().as_uri() + '?mode=ro'
  with closing(sqlite3.connect(uri, uri=True)) as db:
    counts = db.execute('''
        SELECT count(*), count(slp_md5), coalesce(sum(valid=1), 0),
               coalesce(sum(valid=0), 0), coalesce(sum(is_training=1), 0),
               (SELECT count(*) FROM dataset)
        FROM replays
        ''').fetchone()
    print_table('Catalog totals', ('Measure', 'Count'), zip((
        'Catalog records (including failures)', 'Distinct replay hashes',
        'Successfully parsed', 'Parse failures', 'Training-eligible',
        'Selected in dataset'), counts))

    replay_filter = {
        'all': 'r.valid=1',
        'eligible': 'r.is_training=1',
        'selected': 'r.replay_key IN (SELECT replay_key FROM dataset)',
    }[scope]
    modes = db.execute(f'''
        SELECT CASE WHEN is_teams THEN 'Doubles' ELSE 'Singles' END,
               count(*), count(winner)
        FROM replays r WHERE {replay_filter}
        GROUP BY is_teams ORDER BY is_teams
        ''').fetchall()
    print_table(f'Game modes ({scope})', ('Mode', 'Replays', 'Known winner'), modes)

    player_source = f'''
        FROM players p JOIN replays r ON r.slp_md5=p.slp_md5
        WHERE {replay_filter}
        '''
    if scope == 'selected':
      player_source += '''
          AND EXISTS (
            SELECT 1 FROM dataset d WHERE d.replay_key=p.slp_md5
            AND (d.allowed_main_player_indices IS NULL OR p.player_index IN (
              SELECT CAST(value AS INTEGER) FROM json_each(d.allowed_main_player_indices))))
          '''
    limit = '' if top == 0 else ' LIMIT ?'
    parameters = () if top == 0 else (top,)
    characters = db.execute(f'''
        SELECT p.character, count(DISTINCT p.slp_md5), count(*)
        {player_source} GROUP BY p.character ORDER BY 2 DESC, 1
        ''').fetchall()
    names = {character.value: character.name for character in Character}
    print_table('By character', ('Character', 'Replays', 'Player appearances'), (
        (names.get(character, f'UNKNOWN({character})'), games, appearances)
        for character, games, appearances in characters))
    codes = db.execute(f'''
        SELECT coalesce(nullif(replace(trim(p.connect_code), '＃', '#'), ''), '(no code)') AS code,
               count(DISTINCT p.slp_md5), count(*)
        {player_source} GROUP BY code ORDER BY 2 DESC, code {limit}
        ''', parameters).fetchall()
    print_table('By player code' + (f' (top {top})' if top else ''),
                ('Code', 'Replays', 'Player appearances'), codes)
    print('\nReplays counts each game once per character/code; appearances counts player slots.')
    print('Category totals can overlap. Missing codes are grouped as (no code).')
    if scope == 'selected':
      print('Selected coverage respects allowed player indices; loader-level name bans still apply afterward.')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--db', required=True, type=Path, help='Path to metadata.sqlite')
  parser.add_argument('--scope', choices=('all', 'eligible', 'selected'), default='all',
                      help='Coverage scope: all valid parses, training-eligible games, or dataset selection')
  parser.add_argument('--top', type=int, default=30, help='Number of player codes to show; 0 shows all')
  args = parser.parse_args()
  if args.top < 0:
    parser.error('--top must be nonnegative')
  summarize(args.db, args.scope, args.top)


if __name__ == '__main__':
  main()
