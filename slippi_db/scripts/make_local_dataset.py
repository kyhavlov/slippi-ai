"""Publish/export all training-eligible metadata; player filtering belongs to IL."""

from __future__ import annotations

import collections
import os
import json
import tarfile
from typing import Optional

import tqdm
from slippi_ai import nametags
from melee import Character

from absl import app, flags
from slippi_db import file_layout
from slippi_db import metadata_db

DEFAULT_SUMMARY_LIMIT = 300

ROOT = flags.DEFINE_string('root', None, 'root directory', required=True)
MAKE_TAR = flags.DEFINE_boolean('tar', False, 'Create dataset tar archive')
EXPORT_JSON = flags.DEFINE_boolean('export_json', False, 'Export legacy meta.json')

SUMMARY_LIMIT = flags.DEFINE_integer(
    'summary_limit',
    DEFAULT_SUMMARY_LIMIT,
    'Maximum player/character pairings to print in metadata summaries.',
)


def _summarize(rows: list[dict], *, summary_limit: int) -> None:
  player_character_counts = collections.Counter()
  character_counts = collections.Counter()
  trajectory_count = 0

  for row in rows:
    if len(row['players']) != 4:
      continue

    raw = row.get('raw')
    for player in row['players']:
      code = nametags.name_from_metadata(player, raw=raw)
      name = nametags.normalize_name(code)

      trajectory_count += 1
      player_character_counts[(name, Character(player['character']))] += 1
      character_counts[Character(player['character'])] += 1

  print(f"Found {trajectory_count} trajectories.")
  print("Character trajectories:")
  for character, count in character_counts.most_common():
    print(f"({character}): {count}")
  print("")
  print("Player/Character Pairings:")
  for (name, character), count in player_character_counts.most_common(
      n=summary_limit):
    print(f"{name} ({character}): {count}")


def _summarize_singles(rows: list[dict], *, summary_limit: int) -> None:
  singles_player_character_counts = collections.Counter()
  singles_character_counts = collections.Counter()
  trajectory_count = 0

  for row in rows:
    if row.get('is_teams'):
      continue

    raw = row.get('raw')
    for player in row['players']:
      code = nametags.name_from_metadata(player, raw=raw)
      name = nametags.normalize_name(code)
      singles_player_character_counts[(name, Character(player['character']))] += 1
      singles_character_counts[Character(player['character'])] += 1
      trajectory_count += 1

  print(f"Found total {trajectory_count} singles trajectories.")
  print("Singles character trajectories:")
  for character, count in singles_character_counts.most_common():
    print(f"({character}): {count}")
  print("")
  print("Singles player/character pairings:")
  for (name, character), count in singles_player_character_counts.most_common(
      n=summary_limit):
    print(f"{name} ({character}): {count}")


def build_meta(
    root: str | os.PathLike[str],
    *,
    make_tar: Optional[bool] = None,
    summary_limit: Optional[int] = None,
    quiet: bool = False,
    export_json: bool = False,
) -> list[dict]:
  root_path = os.fspath(root)

  catalog_path = os.path.join(root_path, metadata_db.FILENAME)
  if not os.path.exists(catalog_path):
    raise FileNotFoundError(
        f'{catalog_path}; parse or import legacy metadata before selecting a dataset')
  with metadata_db.MetadataDB(catalog_path) as db:
    rows = list(db.rows(training_only=True))

  make_tar = MAKE_TAR.value if make_tar is None else make_tar
  if summary_limit is None:
    summary_limit = SUMMARY_LIMIT.value if flags.FLAGS.is_parsed() else DEFAULT_SUMMARY_LIMIT
  for row in rows:
    row.pop('allowed_main_player_indices', None)

  if not quiet:
    print(f"Found {len(rows)} training-eligible replays; no player filters applied.")
    doubles_games = sum(bool(row.get('is_teams')) for row in rows)
    print(f"Doubles games: {doubles_games}, Singles games: {len(rows) - doubles_games}")
    _summarize(rows, summary_limit=summary_limit)
    _summarize_singles(rows, summary_limit=summary_limit)

  tar = None
  if make_tar:
    tar = tarfile.open(os.path.join(root_path, 'training.tar'), 'w')

  missing = collections.Counter()
  iterator = rows if quiet else tqdm.tqdm(rows, smoothing=0, unit='slp')
  for row in iterator:
    md5 = row['slp_md5']
    parsed_dir = os.path.join(root_path, 'Parsed')
    parsed_path = file_layout.resolve_parquet_path(parsed_dir, md5)
    if not os.path.isfile(parsed_path):
      missing[row.get('raw', row['name'])] += 1

    if tar is not None:
      tar.add(parsed_path, arcname='games/' + md5)

  if not quiet:
    print(f"Missing: {missing}")

  if missing:
    if tar is not None:
      tar.close()
    raise FileNotFoundError(f'Missing Parquet files: {dict(missing)}')
  with metadata_db.MetadataDB(catalog_path) as db:
    db.select_dataset(rows)

  meta_path = os.path.join(root_path, 'meta.json')
  if export_json or make_tar:
    with open(meta_path, 'w') as f:
      json.dump(rows, f, indent=2)

  if tar is not None:
    tar.add(meta_path, arcname='meta.json')
    tar.close()

  return rows


def main(_):
  build_meta(ROOT.value, export_json=EXPORT_JSON.value)

if __name__ == '__main__':
  app.run(main)
