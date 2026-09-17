import json
from pathlib import Path
import pickle
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

import pyarrow as pa
from peppi_py.game import EndMethod

from slippi_ai import data
from slippi_db import file_layout, metadata_db, parse_local, preprocessing
from slippi_db.scripts import make_local_dataset


def replay(index=0, teams=False):
  return dict(
      slp_md5=f'{index:032x}', name=f'{index}.slp', raw='games.zip',
      valid=True, is_training=True, is_teams=teams, winner=0, stage=2,
      lastFrame=7200, players=[dict(character=2, team=i // 2 if teams else i,
          port=i + 1, type=0, name_tag='', netplay=dict(code=f'P{i}#1', name=''))
          for i in range(4 if teams else 2)])


class MetadataDBTest(unittest.TestCase):
  def test_duplicate_sources_queries_and_atomic_failure(self):
    with tempfile.TemporaryDirectory() as root:
      path = Path(root) / metadata_db.FILENAME
      with metadata_db.MetadataDB(path) as db:
        row = replay(1, teams=True)
        db.write_results('local', 'a.zip', [row], complete=True)
        db.write_results('remote', 'b.zip', [row])
        self.assertEqual(len(list(db.rows())), 1)
        self.assertEqual(db.connection.execute('SELECT count(*) FROM archive_members').fetchone()[0], 2)
        self.assertEqual(db.connection.execute(
            'SELECT count(*) FROM players WHERE team=0 AND character=2').fetchone()[0], 2)
        self.assertEqual(db.connection.execute(
            'SELECT won FROM players ORDER BY player_index').fetchall(), [(1,), (1,), (0,), (0,)])
        self.assertTrue(db.register_archive('local', 'a.zip'))
        self.assertFalse(db.register_archive('remote', 'b.zip'))
        with self.assertRaises(KeyError):
          db.write_results('local', 'broken.zip', [replay(2), {}], complete=True)
        self.assertEqual(len(list(db.rows())), 1)
        self.assertEqual(db.completed_members('local', 'broken.zip'), set())
      with metadata_db.MetadataDB(path) as db:
        self.assertEqual(db.completed_members('remote', 'b.zip'), {'1.slp'})
        self.assertEqual(db.connection.execute('PRAGMA integrity_check').fetchone()[0], 'ok')

  def test_migrate_preserves_metadata_selection_and_legacy_files(self):
    with tempfile.TemporaryDirectory() as root:
      root = Path(root)
      rows = [replay(0), replay(1, teams=True)]
      selected = [dict(rows[1], allowed_main_player_indices=[1, 3])]
      original = pickle.dumps(rows)
      (root / 'parsed.pkl').write_bytes(original)
      (root / 'raw.json').write_text(json.dumps([dict(name='games.zip', processed=True)]))
      (root / 'meta.json').write_text(json.dumps(selected))
      path = metadata_db.migrate(root)
      with metadata_db.MetadataDB(path) as db:
        self.assertEqual(list(db.rows()), rows)
        self.assertTrue(db.register_archive('local', 'games.zip'))
        with self.assertRaises(sqlite3.IntegrityError):
          db.select_dataset([replay(999)])
      self.assertEqual(list(metadata_db.read_dataset(path)), selected)
      self.assertEqual((root / 'parsed.pkl').read_bytes(), original)
      self.assertEqual(list(metadata_db.read_dataset(root / 'meta.json')), selected)
      with self.assertRaises(FileExistsError):
        metadata_db.migrate(root)

  def test_selection_and_split_keep_whole_games_together(self):
    with tempfile.TemporaryDirectory() as root:
      root = Path(root)
      path = root / metadata_db.FILENAME
      rows = [replay(i, teams=bool(i % 2)) for i in range(8)]
      with metadata_db.MetadataDB(path) as db:
        db.write_results('local', 'games.zip', rows, complete=True)
      for row in rows:
        Path(file_layout.ensure_parquet_directory(root / 'Parsed', row['slp_md5'])).touch()
      selected = make_local_dataset.build_meta(root, make_tar=False, quiet=True)
      self.assertEqual(len(selected), 8)
      self.assertTrue(all('allowed_main_player_indices' not in row for row in selected))
      (root / 'singles.txt').write_text('P1#1\n')
      (root / 'doubles.txt').write_text('P0#1\n')
      # Neither an old filtered table nor old per-player masks constrain IL.
      with metadata_db.MetadataDB(path) as db:
        db.select_dataset([dict(rows[0], allowed_main_player_indices=[])])
      self.assertEqual(len(list(metadata_db.read_dataset(path))), 1)
      self.assertEqual(list(metadata_db.read_training_metadata(path)), rows)
      self.assertFalse((root / 'meta.json').exists())
      config = data.DatasetConfig(data_dir=str(root / 'Parsed'), meta_path=str(path),
                                  test_ratio=.25, swap=True,
                                  singles_blacklist=str(root / 'singles.txt'),
                                  doubles_whitelist=str(root / 'doubles.txt'))
      train, test = data.train_test_split(config)
      self.assertTrue(all(info.main_player_index == 0 for info in train + test))
      train_keys = {info.meta.slp_md5 for info in train}
      test_keys = {info.meta.slp_md5 for info in test}
      self.assertFalse(train_keys & test_keys)
      self.assertEqual(len(train_keys), 6)
      self.assertEqual(len(test_keys), 2)
      self.assertEqual((train, test), data.train_test_split(config))
      (root / 'meta.json').write_text(json.dumps(selected))
      config.meta_path = str(root / 'meta.json')
      self.assertEqual((train, test), data.train_test_split(config))
      config.test_ratio = 0
      self.assertFalse(data.train_test_split(config)[1])

  def test_single_game_cannot_leak_through_perspective_split(self):
    with tempfile.TemporaryDirectory() as root:
      row = replay(0, teams=True)
      path = Path(root) / metadata_db.FILENAME
      Path(file_layout.ensure_parquet_directory(root, row['slp_md5'])).touch()
      with metadata_db.MetadataDB(path) as db:
        db.write_results('local', 'a.zip', [row])
        db.select_dataset([row])
      config = data.DatasetConfig(data_dir=root, meta_path=str(path))
      with self.assertRaisesRegex(ValueError, 'two distinct replays'):
        data.train_test_split(config)

  def test_parser_resumes_committed_zip_members(self):
    with tempfile.TemporaryDirectory() as root:
      raw = Path(root) / 'Raw'
      raw.mkdir()
      with zipfile.ZipFile(raw / 'games.zip', 'w') as archive:
        for i in range(140):
          archive.writestr(f'{i}.slp', b'fixture')
      calls = []

      def parse(file, **kwargs):
        calls.append(file.name)
        if len(calls) == 131:
          raise RuntimeError('interrupted')
        return replay(int(file.name.removesuffix('.slp')))

      with mock.patch.object(parse_local, 'parse_slp_safe', side_effect=parse):
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
          parse_local.run_parsing(root, in_memory=False)
      with metadata_db.MetadataDB(Path(root) / metadata_db.FILENAME) as db:
        self.assertEqual(len(list(db.rows())), 128)
        self.assertFalse(db.register_archive('local', 'games.zip'))
      calls.clear()
      with mock.patch.object(parse_local, 'parse_slp_safe', side_effect=parse):
        parse_local.run_parsing(root, in_memory=False)
        self.assertEqual(len(calls), 12)
        parse_local.run_parsing(root, in_memory=False)
        self.assertEqual(len(calls), 12)
      with metadata_db.MetadataDB(Path(root) / metadata_db.FILENAME) as db:
        self.assertEqual(len(list(db.rows())), 140)
        self.assertTrue(db.register_archive('local', 'games.zip'))

  def test_duplicate_content_reuses_metadata_and_parquet(self):
    with tempfile.TemporaryDirectory() as root:
      path = Path(root) / metadata_db.FILENAME
      content = b'known replay bytes'
      row = replay()
      row['slp_md5'] = parse_local.utils.md5(content)
      with metadata_db.MetadataDB(path) as db:
        db.write_results('local', 'old.zip', [row])
      output = Path(root) / 'Parsed'
      Path(file_layout.ensure_parquet_directory(output, row['slp_md5'])).write_bytes(b'parquet')
      file = mock.Mock(name='file')
      file.name = 'duplicate.slp'
      file.read.return_value = content
      with mock.patch.object(parse_local.parse_peppi, 'read_slippi') as read:
        result = parse_local.parse_slp(file, str(output), root, catalog_path=str(path))
      read.assert_not_called()
      self.assertEqual(result['slp_md5'], row['slp_md5'])
      self.assertEqual(result['name'], 'duplicate.slp')

  def test_parallel_parser_commits_every_result_once(self):
    with tempfile.TemporaryDirectory() as root:
      files = []
      for index in range(140):
        name = f'{index}.slp'
        (Path(root) / name).write_bytes(b'invalid replay fixture')
        files.append(parse_local.utils.SimplePath(root, name))
      batches = []
      result = parse_local.parse_files(
          files, root, root, num_threads=2,
          on_results=lambda rows: batches.append(list(rows)))
      self.assertEqual(result, [])
      self.assertEqual([len(batch) for batch in batches], [128, 12])
      names = [row['name'] for batch in batches for row in batch]
      self.assertEqual(len(names), len(set(names)))
      self.assertEqual(set(names), {file.name for file in files})
      self.assertTrue(all(not row['valid'] for batch in batches for row in batch))


class WinnerMetadataTest(unittest.TestCase):
  def game(self, stocks, teams=None, method=EndMethod.GAME):
    return SimpleNamespace(
        end=None if method is None else SimpleNamespace(method=method),
        start=SimpleNamespace(is_teams=teams is not None,
            players=[SimpleNamespace(team=None if teams is None else SimpleNamespace(color=teams[i]))
                     for i in range(len(stocks))]),
        frames=SimpleNamespace(ports=[SimpleNamespace(leader=SimpleNamespace(
            post=SimpleNamespace(stocks=pa.array(stock if isinstance(stock, list) else [stock]))))
            for stock in stocks]))

  def test_singles_index_and_doubles_team_color(self):
    self.assertEqual(preprocessing.compute_winner(self.game([0, 2])), 1)
    self.assertEqual(preprocessing.compute_winner(self.game([0, 2, 0, 1], [0, 2, 0, 2])), 2)

  def test_unresolved_and_missing_stocks_have_no_label(self):
    for game in [self.game([2, None]), self.game([0, 0]), self.game([1, 1]),
                 self.game([1, 0], method=None),
                 self.game([1, 0], method=EndMethod.NO_CONTEST),
                 self.game([2, 1], method=EndMethod.TIME),
                 self.game([1, 0, 0, 0], [0, 0, 0, 1])]:
      with self.subTest(game=game):
        self.assertIsNone(preprocessing.compute_winner(game))

  def test_eliminated_doubles_port_may_stop_emitting_frames(self):
    self.assertEqual(preprocessing.compute_winner(
        self.game([[0, None], [0, 0], [1, 1], [0, None]], [0, 0, 2, 2])), 2)
    self.assertIsNone(preprocessing.compute_winner(
        self.game([[1, None], [0, 0], [1, 1], [0, None]], [0, 0, 2, 2])))


if __name__ == '__main__':
  unittest.main()
