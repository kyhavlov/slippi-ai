import collections
import dataclasses
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import melee

from slippi_ai import data, dataset_report, nametags
from slippi_db import file_layout


def player(code, character, team=0, name=''):
  return dict(netplay=dict(code=code, name=name), name_tag='',
              character=character.value, team=team)


def row(index, players, allowed=None):
  result = dict(slp_md5=f'{index:032x}', raw='games.zip', stage=2,
                is_teams=len(players) == 4, players=players, winner=None)
  if allowed is not None:
    result['allowed_main_player_indices'] = allowed
  return result


class DatasetReportTest(unittest.TestCase):
  def test_four_player_non_team_game_cannot_bypass_doubles_whitelist(self):
    players = [player('UNLISTED#0', melee.Character.MARTH, i // 2) for i in range(4)]
    free_for_all = dict(row(1, players), is_teams=False)
    malformed_teams = row(2, [dict(p, team=0) for p in players])
    two_player_teams = dict(row(3, players[:2]), is_teams=True)
    with tempfile.TemporaryDirectory() as root:
      meta = Path(root) / 'meta.json'
      meta.write_text(json.dumps([free_for_all, malformed_teams, two_player_teams]))
      whitelist = Path(root) / 'doubles.txt'
      whitelist.write_text('Cody\n')
      config = data.DatasetConfig(data_dir=root, meta_path=str(meta),
                                  doubles_whitelist=str(whitelist))
      self.assertEqual(data.replays_from_meta(config), [])

  def test_inclusion_files_filter_only_matching_character_perspectives(self):
    fox, marth, peach = melee.Character.FOX, melee.Character.MARTH, melee.Character.PEACH
    rows = [
        row(1, [player('IBDW＃0', fox), player('UNLISTED#0', marth),
                player('ROWF#148', peach, 1), player('OTHER#0', fox, 1)]),
        row(2, [player('', fox, name='Platinum Player'), player('NOCK#354', marth)]),
        row(3, [player('SOME#0', fox), player('SOME#1', marth)]),
        row(4, [player('NOPE#0', fox), player('NOPE#1', marth),
                player('NOPE#2', fox, 1), player('NOPE#3', marth, 1)]),
        row(5, [player('IBDW#0', fox), player('UNLISTED#0', marth),
                player('OTHER#1', fox, 1), player('OTHER#2', marth, 1)], allowed=[1]),
        row(6, [player('BAD#1', fox), player('BOT#570', marth)]),
    ]
    with tempfile.TemporaryDirectory() as root:
      root = Path(root)
      meta = root / 'meta.json'
      original = json.dumps(rows)
      meta.write_text(original)
      whitelist = root / 'doubles.txt'
      whitelist.write_text('# players\nCody\nRalph\n')
      blacklist = root / 'singles.txt'
      blacklist.write_text('Platinum Player\nBAD＃1\nPhillip AI\n')
      for replay in rows:
        Path(file_layout.ensure_parquet_directory(root, replay['slp_md5'])).touch()
      config = data.DatasetConfig(data_dir=str(root), meta_path=str(meta),
          allowed_characters='fox,marth', singles_blacklist=str(blacklist),
          doubles_whitelist=str(whitelist), seed=17, test_ratio=.25)
      infos = data.replays_from_meta(config)
      identities = collections.Counter(nametags.normalize_name(info.main_player_name) for info in infos)
      self.assertEqual(identities, {'Cody': 4, 'Nocki': 2, 'SOME#0': 2, 'SOME#1': 2})
      # A missing file fails; an empty whitelist admits no doubles.
      with self.assertRaises(FileNotFoundError):
        data.replays_from_meta(dataclasses.replace(config, doubles_whitelist=str(root / 'missing')))
      whitelist.write_text('')
      self.assertTrue(all(info.meta.is_singles for info in data.replays_from_meta(config)))
      whitelist.write_text('Cody\nRalph\n')
      with mock.patch.object(data, 'read_table', side_effect=AssertionError('Frame data must not be read')):
        report = dataset_report.make_report(config, data.DataConfig(
            balance_characters=True, balance_singles_doubles=True), preview_selections=1000)
      self.assertEqual(report['totals'], dict(games=4, perspectives=5, views=10))
      self.assertEqual(report['train']['games'], 3)
      self.assertEqual(report['test']['games'], 1)
      self.assertEqual(report['doubles_whitelist_coverage'], {'Cody': 2, 'Ralph': 0})
      self.assertEqual(report['catalog_before_il_filters'], {'doubles_games': 3, 'singles_games': 3})
      self.assertEqual(meta.read_text(), original)
      legacy = data.replays_from_meta(dataclasses.replace(config, singles_blacklist=None))
      self.assertTrue(any(nametags.normalize_name(info.main_player_name) == 'Phillip AI' for info in legacy))

  def test_singles_blacklist_character_sections_extend_defaults(self):
    fox, peach = melee.Character.FOX, melee.Character.PEACH
    replay = row(1, [player('', fox, name='Diamond Player'),
                     player('', peach, name='Diamond Player')])
    rules = nametags.load_blacklist(
        {'default': ['Platinum Player'], 'fox': ['Diamond Player']})
    self.assertEqual(nametags.selected_main_player_indices(replay, blacklist=rules), [1])
    for p in replay['players']:
      p['netplay']['name'] = 'Platinum Player'
    self.assertEqual(nametags.selected_main_player_indices(replay, blacklist=rules), [])

  def test_shared_player_filters_extend_modes_and_preserve_character_overrides(self):
    fox, bowser = melee.Character.FOX, melee.Character.BOWSER
    replay = row(1, [player('IBDW＃0', fox), player('ROWF#148', fox),
                     player('DRNK#468', bowser, 1), player('ATMA#372', bowser, 1)])
    dataset = dict(
        whitelist={'default': ['Cody', 'Drunk'], 'bowser': ['Darkatma']},
        blacklist={'default': ['Ralph']},
        singles={'whitelist': ['Ralph'], 'blacklist': {'fox': ['IBDW#734']}},
        doubles={'whitelist': {'bowser': ['DRNK＃468']}})
    self.assertEqual(nametags.selected_main_player_indices(
        replay, **nametags.player_filters(dataset, 'singles')), [3])
    self.assertEqual(nametags.selected_main_player_indices(
        replay, **nametags.player_filters(dataset, 'doubles')), [0, 2])
    dataset['blacklist'] = {'fox': ['Cody']}
    dataset['singles']['blacklist'] = {'default': ['Darkatma']}
    self.assertEqual(nametags.selected_main_player_indices(
        replay, **nametags.player_filters(dataset, 'singles')), [1])
    self.assertEqual(nametags.selected_main_player_indices(
        replay, **nametags.player_filters({}, 'singles')), [0, 1, 2, 3])
    self.assertEqual(nametags.selected_main_player_indices(
        replay, **nametags.player_filters({'singles': {'whitelist': []}}, 'singles')), [])

  def test_jahridin_aliases_share_filter_and_conditioning_identity(self):
    luigi = melee.Character.LUIGI
    replay = row(1, [player('JAH#516', luigi), player('', luigi, name='Jah Ridin’')])
    filters = nametags.player_filters({'doubles_whitelist': {'luigi': ['Jah Ridin']}}, 'doubles')
    self.assertEqual(nametags.selected_main_player_indices(replay, **filters), [0, 1])
    names = nametags.create_name_map((), 1, 'Jah Ridin')
    encode = nametags.name_encoder(names)
    for alias in ('JahRidin', 'Jah Ridin', 'Jah Ridin’', 'JAH#516'):
      self.assertEqual(encode(alias), names['JahRidin'])

  def test_doubles_whitelist_character_sections_replace_defaults(self):
    bowser, luigi, fox = melee.Character.BOWSER, melee.Character.LUIGI, melee.Character.FOX
    roster = [
        row(1, [player('DRNK＃468', bowser), player('IBDW#0', bowser),
                player('SIDD#539', luigi, 1), player('IBDW#0', luigi, 1)]),
        row(2, [player('DRNK#468', fox), player('IBDW#0', fox),
                player('YANO#183', luigi, 1), player('CROU#224', luigi, 1)]),
        row(3, [player('SIDD#539', bowser), player('OTHER#0', fox)]),
    ]
    with tempfile.TemporaryDirectory() as root:
      root = Path(root)
      meta = root / 'meta.json'
      meta.write_text(json.dumps(roster))
      whitelist = root / 'doubles.txt'
      whitelist.write_text('Cody\n[Bowser]\nDRNK#468\n[Luigi]\nSIDD#539\nYANO#183\nDarkatma\n')
      for replay in roster:
        Path(file_layout.ensure_parquet_directory(root, replay['slp_md5'])).touch()
      config = data.DatasetConfig(data_dir=str(root), meta_path=str(meta),
                                  doubles_whitelist=str(whitelist), swap=False)
      views = data.replays_from_meta(config)
    selected = {(int(info.meta.slp_md5, 16), info.main_player_index) for info in views}
    self.assertEqual(selected, {(1, 0), (1, 2), (2, 1), (2, 2), (2, 3), (3, 0), (3, 2)})

  def test_expected_balance_matches_production_sampler(self):
    infos = []
    fox, marth = melee.Character.FOX.value, melee.Character.MARTH.value
    for mode, character, count in ((True, fox, 8), (True, marth, 2), (False, fox, 1), (False, marth, 1)):
      for _ in range(count):
        p = data.PlayerMeta(character, 'player', 0)
        meta = data.ReplayMeta(p, p, p, p, 2, f'{len(infos):032x}', mode)
        infos.append(data.ReplayInfo('', 0, 1, 'player', meta))
    for balance_modes, balance_chars, ratio in ((True, True, .5), (False, True, 1),
                                                (True, False, .5), (False, False, 0)):
      config = data.DataConfig(balance_singles_doubles=balance_modes,
          balance_characters=balance_chars, character_balance_ratio=ratio)
      report = dataset_report.summarize_split(infos, config, 12000)
      for cell in report['cells']:
        self.assertAlmostEqual(cell['expected_share'], cell['preview_share'], delta=2 / 12000)
      if balance_modes and balance_chars:
        shares = {(c['mode'], c['character']): c['expected_share'] for c in report['cells']}
        self.assertAlmostEqual(shares['singles', 'fox'], .325)
        self.assertAlmostEqual(shares['singles', 'marth'], .175)
        self.assertAlmostEqual(shares['doubles', 'fox'], .25)

  def test_dry_run_entrypoint_does_not_initialize_training_or_wandb(self):
    from slippi_ai.jax.scripts import train
    config = train.train_lib.Config(tag='test')
    with mock.patch.object(train, 'CONFIG', SimpleNamespace(value=dataclasses.asdict(config))), \
         mock.patch.object(train, 'RUN', SimpleNamespace(value=None)), \
         mock.patch.object(train, 'DRY_RUN', SimpleNamespace(value=True)), \
         mock.patch.object(train, 'DATA_REPORT', SimpleNamespace(value='report.json')), \
         mock.patch.object(dataset_report, 'run') as report, \
         mock.patch.object(train.wandb, 'init') as wandb_init, \
         mock.patch.object(train.train_lib, 'train') as start_training:
      train.main([])
      report.assert_called_once_with(config.dataset, config.data, 'report.json')
      wandb_init.assert_not_called()
      start_training.assert_not_called()


if __name__ == '__main__':
  unittest.main()
