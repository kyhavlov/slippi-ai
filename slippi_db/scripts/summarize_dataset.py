"""Print replay-catalog totals and character/player coverage without modifying it."""

import argparse
import collections
import json
from contextlib import closing
from pathlib import Path
import sqlite3

from melee import Character

from slippi_ai import nametags


def print_table(title, headers, rows):
  print(f'\n{title}')
  rows = [tuple(str(value) for value in row) for row in rows]
  widths = [max(len(header), *(len(row[i]) for row in rows))
            for i, header in enumerate(headers)] if rows else list(map(len, headers))
  print('  '.join(header.ljust(width) for header, width in zip(headers, widths)))
  for row in rows:
    print('  '.join(value.ljust(width) for value, width in zip(row, widths)))


def summarize(path, scope='all', top=30, top_characters=3):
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

    names = {character.value: character.name for character in Character}
    for is_teams, mode in ((False, 'Singles'), (True, 'Doubles')):
      character_games = collections.Counter()
      character_appearances = collections.Counter()
      player_games = collections.Counter()
      player_appearances = collections.Counter()
      player_characters = collections.defaultdict(collections.Counter)
      rows = db.execute(f"""
          SELECT r.metadata, d.allowed_main_player_indices
          FROM replays r LEFT JOIN dataset d USING (replay_key)
          WHERE {replay_filter} AND r.is_teams=?
          """, (is_teams,))
      for metadata, allowed in rows:
        row = json.loads(metadata)
        indices = (json.loads(allowed) if scope == 'selected' and allowed is not None
                   else range(len(row['players'])))
        game_characters, game_players = set(), set()
        for index in indices:
          player = row['players'][int(index)]
          name = nametags.normalize_name(
              nametags.name_from_metadata(player, raw=row.get('raw'))) or '(unknown)'
          character = player['character']
          game_characters.add(character)
          game_players.add(name)
          character_appearances[character] += 1
          player_appearances[name] += 1
          player_characters[name][character] += 1
        character_games.update(game_characters)
        player_games.update(game_players)

      print_table(f'{mode} — by character', ('Character', 'Replays', 'Player appearances'), (
          (names.get(character, f'UNKNOWN({character})'), games, character_appearances[character])
          for character, games in sorted(character_games.items(), key=lambda item: (-item[1], item[0]))))
      players = sorted(player_games, key=lambda name: (-player_games[name], name))
      if top:
        players = players[:top]
      player_rows = []
      for name in players:
        characters = sorted(player_characters[name].items(), key=lambda item: (-item[1], item[0]))
        top_cells = [f"{names.get(character, f'UNKNOWN({character})')} ({count})"
                     for character, count in characters[:top_characters]]
        top_cells += [''] * (top_characters - len(top_cells))
        player_rows.append((name, player_games[name], player_appearances[name], *top_cells))
      print_table(f'{mode} — by player name' + (f' (top {top})' if top else ''),
                  ('Player', 'Replays', 'Player appearances',
                   *(f'Character {i + 1}' for i in range(top_characters))), player_rows)

    print('\nReplays counts each game once per character/player; appearances counts player slots.')
    print('Top-character counts are player appearances. Aliases are combined before counting.')
    print('Category totals can overlap. Unidentified players are grouped as (unknown).')
    if scope == 'selected':
      print('Selected coverage respects allowed player indices; loader-level name bans still apply afterward.')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--db', required=True, type=Path, help='Path to metadata.sqlite')
  parser.add_argument('--scope', choices=('all', 'eligible', 'selected'), default='all',
                      help='Coverage scope: all valid parses, training-eligible games, or dataset selection')
  parser.add_argument('--top', type=int, default=30, help='Number of players to show per mode; 0 shows all')
  parser.add_argument('--top-characters', type=int, default=3,
                      help='Character columns per player, ranked by player appearances')
  args = parser.parse_args()
  if args.top < 0:
    parser.error('--top must be nonnegative')
  if args.top_characters < 0:
    parser.error('--top-characters must be nonnegative')
  summarize(args.db, args.scope, args.top, args.top_characters)


if __name__ == '__main__':
  main()
