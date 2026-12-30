from itertools import islice
import json
import multiprocessing
import sqlite3
import unittest
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import tempfile
from types import SimpleNamespace
import threading
from unittest import mock

import melee
import numpy as np

from slippi_ai import corpus_data, data, nametags, observations, types
from slippi_ai.corpus_data import CorpusSource
from slippi_db import arrow_frames, corpus_epoch


class CorpusEpochTest(unittest.TestCase):

  def test_prefetch_and_trainer_can_close_the_same_corpus(self):
    source = CorpusSource.__new__(CorpusSource)
    source.return_dropout = False
    source.executor = mock.Mock()
    source._close_lock = threading.Lock()
    source._closed = False
    with ThreadPoolExecutor(2) as threads:
      list(threads.map(lambda _: source.close(), range(2)))
    source.executor.shutdown.assert_called_once_with(wait=True, cancel_futures=True)

  def test_reward_cache_key_preserves_the_default_reward_layout(self):
    self.assertEqual(corpus_data.reward_cache_key({'damage_ratio': .01}),
                     corpus_data.reward_cache_key({'damage_ratio': .01, 'legacy_v49': False}))
    self.assertNotEqual(corpus_data.reward_cache_key({'damage_ratio': .01}),
                        corpus_data.reward_cache_key({'damage_ratio': .01, 'legacy_v49': True}))

  def test_shared_window_storage_owns_returned_parts(self):
    slots = corpus_data._WindowBuffers(multiprocessing.get_context('spawn'), 2, 3, 16)
    values = np.arange(48, dtype=np.uint16).reshape(3, 16)
    batch = data.Batch(values, np.int64(5), np.array(['é', 'A', 'B']))
    schema, metadata = slots.write(0, batch)
    self.assertEqual(metadata.frames, ())
    np.testing.assert_array_equal(metadata.meta, batch.meta)
    slots.write(1, batch._replace(frames=values[:2]))
    held = slots.gather([0, 1, 2, 3, 4])
    slots.write(0, batch._replace(frames=np.zeros_like(values)))
    np.testing.assert_array_equal(held, np.concatenate([values, values[:2]]))
    np.testing.assert_array_equal(slots.gather([3, 4]), values[:2])
    with self.assertRaisesRegex(ValueError, 'layout'):
      slots.write(1, batch._replace(frames=values.astype(np.float32)))

  def test_prefetched_parts_preserve_batch_contents_and_resume_cursor(self):
    def requests(start_epoch=0, start_offset=0):
      for i in range(start_offset, 32):
        yield (i, False), start_epoch + (i + 1) / 32

    def read(i, _flip):
      if i not in (1, 4, 10):
        return data.Batch(np.array([i]), 0, np.int32(i))

    def source():
      loader = CorpusSource.__new__(CorpusSource)
      loader.executor = self.enterContext(ThreadPoolExecutor(1))
      loader.batch_size = 6
      loader.workers = 1
      loader.chunk = 3
      loader.pending = deque()
      loader.buffers = corpus_data._WindowBuffers(multiprocessing.get_context('spawn'), 3, 3, 1)
      self.enterContext(mock.patch.object(corpus_data, '_buffers', loader.buffers))
      loader.draws = 32
      loader.count = 0
      loader._requests = requests
      loader.requests = requests()
      loader.batches = loader._batches()
      return loader

    self.enterContext(mock.patch.object(corpus_data, '_reader', mock.Mock(read=read)))
    loader = source()
    batch, cursor = next(loader)
    np.testing.assert_array_equal(batch.meta, [0, 2, 3, 5, 6, 7])
    self.assertEqual(cursor, 8 / 32)

    expected, cursor = next(loader)
    np.testing.assert_array_equal(expected.meta, [8, 9, 11, 12, 13, 14])
    self.assertEqual(cursor, 15 / 32)
    loader.resume(8 / 32, same_schedule=True)
    reread, reread_cursor = next(loader)
    np.testing.assert_array_equal(reread.frames, expected.frames)
    self.assertEqual(reread_cursor, cursor)
    loader.executor.shutdown()
    resumed = source()
    resumed.resume(8 / 32, same_schedule=True)
    actual, resumed_cursor = next(resumed)
    np.testing.assert_array_equal(actual.frames, expected.frames)
    np.testing.assert_array_equal(actual.meta, expected.meta)
    self.assertEqual(resumed_cursor, cursor)

  def test_window_names_follow_recording_origin_and_training_mask(self):
    root = Path(self.enterContext(tempfile.TemporaryDirectory()))
    frames = 32
    game = types.array_from_nt(types._zeros_for_type(types.Game, frames))
    record = arrow_frames.frame_batch(
        game, np.arange(frames), np.ones(frames, dtype=np.uint8))
    with arrow_frames.write_shard(root) as writer:
      loc = writer.add(record)
    ledger = root / 'human.sqlite'
    with closing(sqlite3.connect(ledger)) as db:
      db.execute('CREATE TABLE replays(replay_key, winner, last_frame)')
    catalog = root / 'corpus.sqlite'
    player = dict(port=0, character=melee.Character.FOX.value)
    with closing(sqlite3.connect(catalog)) as db, db:
      db.executescript("""
        CREATE TABLE sources(id, path, kind);
        CREATE TABLE recordings(id, key, origin, mode, shard, batch, frames, players, archive, source_id);
        CREATE TABLE labels(event_id, category, evidence);
      """)
      db.execute("INSERT INTO sources VALUES (1, ?, 'human')", (str(ledger),))
      db.executemany("INSERT INTO recordings VALUES (?, ?, ?, 'singles', ?, ?, ?, ?, NULL, ?)", [
          (rid, str(rid), origin, str(root / loc.shard), loc.batch, frames,
           json.dumps([dict(player, **metadata)]), 1 if origin == 'human' else rid)
          for rid, origin, metadata in (
              (1, 'human', {'name': 'Cody'}),
              (2, 'generated', {'generator_conditioning_name': 'Cody'}),
              (3, 'human', {'netplay': {'name': 'Master Player', 'code': ''}}))])
    run = dict(dataset=dict(swap=False), data=dict(unroll_length=6),
               policy=dict(frame_skip=6, delay=18), learner=dict(reward_halflife=8))
    reader = corpus_data.WindowReader(
        catalog, run, {'Master Player': 0, 'Cody': 1},
        observations.NULL_OBSERVATION_CONFIG, {'win_reward': 5})
    self.addCleanup(reader.db.close)
    self.addCleanup(reader.ledgers[1].close)
    human = ('fox', 'human_singles', 1, 1, 0, 0, 0, 6)
    generated = ('fox', 'synthetic_singles', 2, 2, 0, 0, 0, 6)
    for window, drop_name, synthetic_name, code in (
        (human, False, None, 1), (human, True, None, 2), (human, False, 0, 1),
        (generated, False, None, 2), (generated, False, 0, 0),
        (generated, False, 1, 1), (generated, True, 0, 2)):
      batch = reader.read(window, False, drop_name, synthetic_name)
      np.testing.assert_array_equal(batch.frames.state_action.name, code)
      self.assertEqual(batch.meta.info.main_player_name, 'Cody' if window == human else '')
      self.assertEqual(int(batch.frames.action_valid.sum()), 6)

    mixed_reader = corpus_data.WindowReader(
        catalog, dict(run, dataset=dict(run['dataset'], ranked_master_name='Mixed')),
        {'Cody': 0, 'Mixed': 1}, observations.NULL_OBSERVATION_CONFIG, {'win_reward': 5})
    self.addCleanup(mixed_reader.db.close)
    self.addCleanup(mixed_reader.ledgers[1].close)
    for category in ('human_singles', 'edgeguard'):
      ranked = ('fox', category, 3, 3, 0, 0, 0, 6)
      legacy = reader.read(ranked, False)
      np.testing.assert_array_equal(legacy.frames.state_action.name, 0)
      batch = mixed_reader.read(ranked, False)
      np.testing.assert_array_equal(batch.frames.state_action.name, 1)
      self.assertEqual(batch.meta.info.main_player_name, 'Master Player')
      dropped = mixed_reader.read(ranked, False, drop_name=True)
      np.testing.assert_array_equal(dropped.frames.state_action.name, 2)

  def test_name_dropout_preserves_window_order_and_resume(self):
    def windows(epoch, offset):
      return range(offset, 10000)

    source = CorpusSource.__new__(CorpusSource)
    source.return_dropout = False
    source.plan = SimpleNamespace(seed=17, windows=windows)
    source.draws = 10000
    source.name_dropout = .5
    source.synthetic_name_codes = {}
    masked = list(islice(source._requests(2), source.draws))
    resumed = list(islice(source._requests(2, 8190), source.draws - 8190))
    self.assertEqual(masked[8190:], resumed)
    self.assertGreater(sum(request[2] for request, _ in masked), 4800)
    self.assertLess(sum(request[2] for request, _ in masked), 5200)
    source.name_dropout = 0.
    baseline = list(islice(source._requests(2), source.draws))
    self.assertFalse(any(request[2] for request, _ in baseline))
    self.assertEqual([(r[:2], p) for r, p in masked], [(r[:2], p) for r, p in baseline])

  def test_synthetic_name_sampling_uses_character_eligible_tags(self):
    run = dict(
        name_whitelist={'Master Player': ['all'], 'Cody': ['fox'],
                        'Dragunov': ['fox', 'marth'], 'Drunk': ['bowser']},
        dataset=dict(allowed_characters=['fox', 'marth', 'bowser'], name_dropout=0.,
                     synthetic_game_name='Master Player', randomize_synthetic_demo_names=True))
    name_map = nametags.create_name_map((), 0, ','.join(run['name_whitelist']))
    choices = corpus_data._synthetic_name_codes(run, name_map)
    master = name_map['Master Player']
    empty = nametags.max_name_code(name_map)
    self.assertNotEqual(master, empty)
    demo_pools = ('team_combo_ko', 'team_combo_edgeguard', 'pure_edgeguard')
    for character, specialists in {
        'fox': ('Cody', 'Dragunov'), 'marth': ('Dragunov',), 'bowser': ('Drunk',),
    }.items():
      for category in demo_pools:
        self.assertCountEqual(choices[character, category],
                              [empty, master, *(name_map[name] for name in specialists)])
      for category in ('synthetic_singles', 'synthetic_doubles'):
        self.assertEqual(choices[character, category], (master,))
      self.assertNotIn((character, 'edgeguard'), choices)
      self.assertNotIn((character, 'human_singles'), choices)

    source = CorpusSource.__new__(CorpusSource)
    source.return_dropout = False
    source.draws = 10000
    source.name_dropout = run['dataset']['name_dropout']
    source.synthetic_name_codes = choices
    categories = (*demo_pools, 'synthetic_doubles', 'edgeguard', 'armada_shine')
    source.plan = SimpleNamespace(
        seed=17, windows=lambda _, offset: (
            ('fox', categories[i % len(categories)], i) for i in range(offset, source.draws)))
    draws = list(islice(source._requests(2), source.draws))
    resumed = list(islice(source._requests(2, 8190), source.draws - 8190))
    self.assertEqual(draws[8190:], resumed)
    demo_counts = Counter()
    for (window, _, drop, code), _ in draws:
      self.assertFalse(drop)
      category = window[1]
      if category in demo_pools:
        demo_counts[code] += 1
      else:
        self.assertEqual(code, master if category == 'synthetic_doubles' else None)
    self.assertEqual(set(demo_counts), set(choices['fox', demo_pools[0]]))
    expected = sum(demo_counts.values()) / len(demo_counts)
    for count in demo_counts.values():
      self.assertLess(abs(count - expected), .1 * expected)

  def test_caps_redistribute_only_to_available_pools(self):
    self.assertEqual(
        corpus_epoch.allocate(17, {'singles': 1, 'doubles': 1, 'missing': 5},
                              {'singles': 20, 'doubles': 4, 'missing': 0}),
        {'singles': 13, 'doubles': 4, 'missing': 0})

  def test_schedule_cycles_windows_before_reuse(self):
    rows = np.array([[1, 1, 9, 0, 1, 0, 240, 3], [2, 2, 10, 0, 1, 0, 80, 1]])
    for situation in (False, True):
      draw = corpus_epoch.Draws(rows, 6, situation)
      indices = list(zip(*draw.indices(np.random.default_rng(0))))
      self.assertEqual(len(set(indices[:4])), 4)
      if situation:
        self.assertEqual(len({r for r, _ in indices[:2]}), 2)
      self.assertEqual(max(indices.count(key) for key in indices), 2)

  def test_ranked_master_singles_uses_only_configured_characters_and_respects_cap(self):
    db = self.enterContext(closing(sqlite3.connect(':memory:')))
    db.executescript('''
      CREATE TABLE categories(name);
      INSERT INTO categories VALUES ('full_game');
      CREATE TABLE recordings(id, archive);
      CREATE TABLE examples(game_id, recording_id, event_id, category, mode, origin,
                            start, stop, players, ports, defender_policy, start_percent, evidence, anchor);
    ''')
    for game, mode, char, name, code, stop in (
        (1, 'singles', melee.Character.FOX, 'Selected', '', 20),
        (2, 'singles', melee.Character.FOX, 'Master Player', '', 60),
        (3, 'singles', melee.Character.MARTH, 'Master Player', '', 60),
        (4, 'singles', melee.Character.FOX, 'Master Player', 'OTHER#0', 60),
        (5, 'doubles', melee.Character.FOX, 'Master Player', '', 60),
    ):
      player = dict(port=0, character=char.value, netplay=dict(name=name, code=code))
      db.execute('INSERT INTO recordings VALUES (?,NULL)', (game,))
      db.execute("INSERT INTO examples VALUES (?, ?, NULL, 'full_game', ?, 'human', "
                 "0, ?, ?, NULL, NULL, NULL, '{}', 0)",
                 (game, game, mode, stop, json.dumps([player])))
    run = dict(dataset=dict(allowed_characters=['fox', 'marth'], seed=0, test_ratio=0,
                            whitelist=['Selected']),
               data=dict(unroll_length=10), policy=dict(delay=0),
               sampling=dict(windows_per_character=10, shares={'human_singles': 80, 'human_doubles': 20},
                             max_repeats={'human_singles': 1},
                             character_shares={'fox': {'human_singles': 60, 'human_doubles': 40}},
                             human_singles_sources={'fox': {'hand-picked': .5, 'ranked-master': .5}}))
    epoch = corpus_epoch.Epoch(db, run)
    report = epoch.report()
    fox = report['characters']['fox']['human_singles']
    self.assertEqual((fox['configured_share'], fox['target_windows']), (60, 6))
    marth = report['characters']['marth']['human_singles']
    self.assertEqual((marth['configured_share'], marth['target_windows']), (80, 8))
    self.assertEqual(fox['sources'], {
        'hand-picked': {'available_windows': 2, 'drawn_windows': 2},
        'ranked-master': {'available_windows': 6, 'drawn_windows': 2},
    })
    self.assertEqual({row[2] for row in epoch.windows()}, {1, 2})
    self.assertEqual(report['unfilled_windows'], {'fox': 6, 'marth': 10})
    self.assertIn('| fox | ranked-master | 50.0% | 6 | 2 | 50.0% | 0.33× |',
                  corpus_epoch.summarize(report, run))
    run['dataset']['singles'] = {'blacklist': ['Master Player']}
    filtered = corpus_epoch.Epoch(db, run).report()
    self.assertEqual(filtered['characters']['fox']['human_singles']['sources']['ranked-master'],
                     {'available_windows': 0, 'drawn_windows': 0})

  def test_synthetic_singles_profile_whitelist_respects_checkpoint_pair_and_supervised_ports(self):
    db = self.enterContext(closing(sqlite3.connect(':memory:')))
    db.executescript('''
      CREATE TABLE recordings(id, archive);
      CREATE TABLE examples(game_id, recording_id, event_id, category, mode, origin,
                            start, stop, players, ports, defender_policy, start_percent, evidence, anchor);
    ''')
    fox = dict(port=0, character=melee.Character.FOX.value, model='fox-checkpoint',
               generator_conditioning_name='Cody')
    marth = dict(port=1, character=melee.Character.MARTH.value, model='marth-checkpoint',
                 generator_conditioning_name='Zain')
    for game, mode, ports, player, opponent in (
        (1, 'singles', '[0, 1]', fox, marth),
        (2, 'singles', '[0]', fox, marth),
        (3, 'singles', '[0, 1]', fox, dict(marth, model='other-marth-checkpoint')),
        (4, 'doubles', '[0, 1]', fox, marth),
        (5, 'singles', '[0, 1]', dict(fox, generator_conditioning_name='Hax'), marth),
    ):
      db.execute('INSERT INTO recordings VALUES (?,NULL)', (game,))
      db.execute("INSERT INTO examples VALUES (?,?,?,?,?,'generated',0,40,?,?,NULL,NULL,'{}',0)",
                 (game, game, game, 'synthetic_' + mode, mode, json.dumps([player, opponent]), ports))
    dataset = dict(allowed_characters=['fox', 'marth'], seed=0, test_ratio=0,
                   synthetic_singles={'include_profiles': {'fox-checkpoint': {'marth-checkpoint': ['Hax']}}})
    config = corpus_epoch.SamplingConfig(
        windows_per_character=10, shares=dict(synthetic_singles=50, synthetic_doubles=50))
    _, pools, _ = corpus_epoch.index_pools(db, dataset, config, 20, 0, False)
    self.assertEqual(list(pools['fox', 'synthetic_singles'][()][::corpus_epoch.WIDTH]), [3, 5])
    self.assertEqual(list(pools['marth', 'synthetic_singles'][()][::corpus_epoch.WIDTH]), [1, 3, 5])
    self.assertEqual(list(pools['fox', 'synthetic_doubles'][()][::corpus_epoch.WIDTH]), [4])

    # Limit only singles. A Fox opponent is valid for Marth, but the Marth
    # opponent is ineligible for Fox. Doubles still uses the global setting.
    dataset['singles'] = {'allowed_opponents': ['fox']}
    _, limited, _ = corpus_epoch.index_pools(db, dataset, config, 20, 0, False)
    self.assertNotIn(('fox', 'synthetic_singles'), limited)
    self.assertEqual(limited['marth', 'synthetic_singles'], pools['marth', 'synthetic_singles'])
    self.assertEqual(limited['fox', 'synthetic_doubles'], pools['fox', 'synthetic_doubles'])

  def test_doubles_teammate_filter_uses_the_supervised_ports_team(self):
    db = self.enterContext(closing(sqlite3.connect(':memory:')))
    db.executescript('''
      CREATE TABLE recordings(id, archive);
      CREATE TABLE examples(game_id, recording_id, event_id, category, mode, origin,
                            start, stop, players, ports, defender_policy, start_percent, evidence, anchor);
    ''')
    # Fox 0 teams with Sheik 3. Fox 1 teams with Marth 2.
    players = [dict(port=i, character=c.value, team=t, netplay=None, name_tag=name)
               for i, (c, t, name) in enumerate((
                   (melee.Character.FOX, 0, 'Selected'), (melee.Character.FOX, 1, 'Selected'),
                   (melee.Character.MARTH, 1, 'Other'), (melee.Character.SHEIK, 0, 'Other')))]
    for game, category, mode, origin, roster in (
        (1, 'full_game', 'doubles', 'human', players),
        (2, 'synthetic_doubles', 'doubles', 'generated', players),
        (3, 'armada_shine', 'doubles', 'human', players),
        (4, 'team_combo_ko', '2v1', 'generated', players[:3]),
        (5, 'full_game', 'singles', 'human', players[:2]),
    ):
      db.execute('INSERT INTO recordings VALUES (?,NULL)', (game,))
      db.execute("INSERT INTO examples VALUES (?,?,?,?,?,?,0,40,?,?,NULL,NULL,'{}',0)",
                 (game, game, game, category, mode, origin, json.dumps(roster), '[0, 1]'))
    dataset = dict(allowed_characters=['fox', 'sheik'], seed=0, test_ratio=0, whitelist=['Selected'])
    config = corpus_epoch.SamplingConfig(
        windows_per_character=10, hand_picked_scenarios={'armada_shine': {'repeats': 1}},
        shares=dict(human_singles=25, human_doubles=25, synthetic_doubles=25, team_combo_ko=25))

    def ports():
      _, pools, _ = corpus_epoch.index_pools(db, dataset, config, 20, 0, False)
      return {k: list(group[()][3::corpus_epoch.WIDTH]) for k, group in pools.items()}

    original = ports()
    dataset['doubles'] = {'allowed_teammates': ['fox', 'sheik']}
    self.assertEqual(ports(), {
        ('fox', 'human_singles'): [0, 1], ('fox', 'team_combo_ko'): [0, 1],
        ('fox', 'human_doubles'): [0], ('fox', 'synthetic_doubles'): [0],
        (None, 'armada_shine'): [0],
    })
    self.assertEqual(original['fox', 'human_doubles'], [0, 1])
    dataset['doubles']['allowed_teammates'] = 'all'
    self.assertEqual(ports(), original)

  def test_anchor_lead_bounds_first_supervised_window_across_phases(self):
    db = self.enterContext(closing(sqlite3.connect(':memory:')))
    db.executescript('''
      CREATE TABLE categories(name);
      INSERT INTO categories VALUES ('full_game'), ('armada_shine');
      CREATE TABLE recordings(id, archive);
      CREATE TABLE examples(game_id, recording_id, event_id, category, mode, origin,
                            start, stop, players, ports, defender_policy, start_percent, evidence, anchor);
    ''')
    players = json.dumps([dict(port=0, character=melee.Character.FOX.value)])
    # Long charge, shorter lead-in already in range, and a short tail after contact.
    for game, start, stop in [(1, 10, 220), (2, 75, 220), (3, 30, 155)]:
      db.execute('INSERT INTO recordings VALUES (?,NULL)', (game,))
      db.execute("INSERT INTO examples VALUES (?,?,?,'armada_shine','singles','human',"
                 "?,?,?,'[0]',NULL,NULL,'{}',150)", (game, game, game, start, stop, players))
    spec = dict(repeats=1, max_draws=3)
    run = dict(dataset=dict(allowed_characters=['fox'], seed=1, test_ratio=0),
               data=dict(unroll_length=84), policy=dict(delay=18, frame_skip=6),
               sampling=dict(windows_per_character=10, shares=dict(human_singles=100),
                             hand_picked_scenarios=dict(armada_shine=spec)))
    original = {w[2]: w[6] for w in corpus_epoch.Epoch(db, run).windows()}
    self.assertLess(original[1] + 24 + 84, 150)
    spec['max_lead_frames'] = 90
    plan = corpus_epoch.Epoch(db, run)
    phases = set()
    for epoch in range(32):
      windows = list(plan.windows(epoch))
      self.assertEqual({w[2] for w in windows}, {1, 2, 3})
      self.assertEqual(windows[1:], list(plan.windows(epoch, offset=1)))
      for _, _, game, _, _, _, start, length in windows:
        phase = start - (75 if game == 2 else 60)
        self.assertIn(phase, range(6))
        phases.add(phase)
        self.assertIn(150, range(start + 24, start + 24 + length))
        self.assertLessEqual(start + 24 + length, 155 if game == 3 else 220)
    self.assertEqual(phases, set(range(6)))
    for bad in (28, 108):
      spec['max_lead_frames'] = bad
      with self.assertRaisesRegex(ValueError, 'max_lead_frames'):
        corpus_epoch.Epoch(db, run)

  def test_situations_share_a_global_pool_outside_character_budgets(self):
    db = self.enterContext(closing(sqlite3.connect(':memory:')))
    db.executescript('''
      CREATE TABLE categories(name);
      INSERT INTO categories VALUES ('full_game'), ('grab_break_ko');
      CREATE TABLE recordings(id, archive);
      CREATE TABLE examples(game_id, recording_id, event_id, category, mode, origin,
                            start, stop, players, ports, defender_policy, start_percent, evidence, anchor);
    ''')
    train, test = ([i for i in range(1, 30) if corpus_epoch.game_split(i, 7, .25) == holdout]
                   for holdout in (False, True))
    fox, luigi = [dict(character=c.value, port=i, netplay=None, name_tag='')
                  for i, c in enumerate((melee.Character.FOX, melee.Character.LUIGI))]
    for i in range(1, 5):
      db.execute('INSERT INTO recordings VALUES (?,?)', (i, 'test.zip'))
    for game, rid, mode, category, event, stop, ports in (
        (train[0], 1, 'singles', 'full_game', None, 640, None),
        (train[1], 2, 'doubles', 'full_game', None, 80, None),
        (train[0], 3, 'doubles', 'grab_break_ko', 3, 80, '[0, 1]'),
        (test[0], 4, 'doubles', 'grab_break_ko', 4, 80, '[0]'),
    ):
      db.execute("INSERT INTO examples VALUES (?,?,?,?,?,'human',0,?,?,?,NULL,NULL,'{}',0)",
                 (game, rid, event, category, mode, stop, json.dumps([fox, luigi]), ports))
    run = dict(
        dataset=dict(allowed_characters=['fox', 'luigi'], seed=7, test_ratio=.25,
                     singles_blacklist=None, doubles_whitelist=None),
        data=dict(unroll_length=80), policy=dict(delay=0),
        sampling=dict(windows_per_character=7,
                      shares=dict(human_singles=50, human_doubles=50),
                      max_repeats=dict(human_doubles=1),
                      hand_picked_scenarios=dict(grab_break_ko=dict(repeats=3, max_draws=1))))
    epoch = corpus_epoch.Epoch(db, run)
    preview = epoch.report()
    report = preview['characters']
    situation = preview['hand_picked_scenarios']['grab_break_ko']
    self.assertEqual(situation['available_examples'], 1)
    self.assertEqual(situation['available_windows'], 2)
    self.assertEqual(situation['target_windows'], 6)
    self.assertEqual(situation['drawn_windows'], 1)
    self.assertEqual(situation['distinct_windows'], 1)
    self.assertEqual(report['fox']['human_doubles']['drawn_windows'], 1)
    self.assertEqual(report['fox']['human_singles']['drawn_windows'], 6)
    self.assertEqual(report['luigi']['human_singles']['drawn_windows'], 6)
    baseline = dict(run, sampling=dict(run['sampling'], hand_picked_scenarios={}))
    base_report = corpus_epoch.Epoch(db, baseline).report()
    self.assertEqual(report, base_report['characters'])
    self.assertEqual(epoch.shortfalls, base_report['unfilled_windows'])
    phase_run = dict(run, data=dict(unroll_length=84), policy=dict(delay=18, frame_skip=6))
    phase_epoch = corpus_epoch.Epoch(db, phase_run)
    seen = set()
    for e in range(40):
      wins = [row for row in phase_epoch.windows(e) if row[3] == 1 and row[5] == 0]
      offsets = {start % 84 for *_, start, _ in wins}
      self.assertEqual(len(offsets), 1)
      seen.update(offsets)
      self.assertTrue(all(length > 0 and start + length + 24 <= 640
                          for *_, start, length in wins))
    self.assertEqual(seen, set(range(6)))

    windows = list(epoch.windows())
    self.assertEqual(len(windows), 15)
    self.assertEqual(list(epoch.windows(offset=7)), windows[7:])
    self.assertNotIn(test[0], {window[2] for window in windows})
    self.assertEqual(len(set(windows)), len(windows))
    selected = {row[0] for i in range(10) for row in epoch.windows(i) if row[1] == 'grab_break_ko'}
    self.assertEqual(selected, {'fox', 'luigi'})
    holdout = corpus_epoch.Epoch(db, run, test=True)
    self.assertEqual(holdout.config.windows_per_character, 2)
    self.assertEqual({row[2] for row in holdout.windows()}, {test[0]})

    run['sampling']['hand_picked_scenarios']['grab_break_ko'].pop('max_draws')
    repeated = corpus_epoch.Epoch(db, run)
    draws = Counter(row[0] for row in repeated.windows() if row[1] == 'grab_break_ko')
    self.assertEqual(draws, {'fox': 3, 'luigi': 3})
    situation = repeated.report()['hand_picked_scenarios']['grab_break_ko']
    self.assertEqual(situation['distinct_windows'], 2)

    run['sampling']['hand_picked_scenarios']['grab_break_ko']['repeats'] = 0
    situation = corpus_epoch.Epoch(db, run).report()['hand_picked_scenarios']['grab_break_ko']
    self.assertEqual(situation['drawn_windows'], 0)
    self.assertEqual(situation['available_windows'], 2)

    run['sampling']['hand_picked_scenarios']['grab_break_ko']['repeats'] = 1
    run['dataset']['singles'] = {'whitelist': ['Unlisted']}
    filtered = corpus_epoch.Epoch(db, run).report()
    for pools in filtered['characters'].values():
      self.assertEqual(pools['human_singles']['available_windows'], 0)
      self.assertEqual(pools['human_doubles']['available_windows'], 1)
    self.assertEqual(
        filtered['hand_picked_scenarios']['grab_break_ko']['available_windows'], 2)


if __name__ == '__main__':
  unittest.main()
