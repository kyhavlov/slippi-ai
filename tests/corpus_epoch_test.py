import json
import sqlite3
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import threading
from unittest import mock

import melee
import numpy as np

from slippi_ai import corpus_data, data
from slippi_ai.corpus_data import CorpusSource
from slippi_db import corpus_epoch


class CorpusEpochTest(unittest.TestCase):

  def test_prefetch_and_trainer_can_close_the_same_corpus(self):
    source = CorpusSource.__new__(CorpusSource)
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
    resumed = source()
    resumed.resume(8 / 32, same_schedule=True)
    actual, resumed_cursor = next(resumed)
    np.testing.assert_array_equal(actual.frames, expected.frames)
    np.testing.assert_array_equal(actual.meta, expected.meta)
    self.assertEqual(resumed_cursor, cursor)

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

  def test_situations_share_a_global_pool_outside_character_budgets(self):
    db = self.enterContext(closing(sqlite3.connect(':memory:')))
    db.executescript('''
      CREATE TABLE categories(name);
      INSERT INTO categories VALUES ('full_game'), ('grab_break_ko');
      CREATE TABLE recordings(id, archive);
      CREATE TABLE examples(game_id, recording_id, event_id, category, mode, origin,
                            start, stop, players, ports, defender_policy, start_percent, evidence);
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
      db.execute("INSERT INTO examples VALUES (?,?,?,?,?,'human',0,?,?,?,NULL,NULL,'{}')",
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


if __name__ == '__main__':
  unittest.main()
