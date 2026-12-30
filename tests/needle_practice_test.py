"""Positive and negative controls for the two opt-in needle openings."""

import unittest

from melee_sim import dtypes
import numpy as np

from scripts.experimental.needle_openings import edge_opening, float_opening
from slippi_ai.sim_env.experimental import needles
from slippi_ai.sim_env.replay_scores import Scores


def situation(count, size):
  f = np.zeros(count, dtypes.gamestate_dtype())
  f['frame_id'] = np.arange(count)
  p = f['slots'][:, :size]
  p['action_id'] = 14
  p['stocks'] = 2
  p['source_player'] = np.arange(size)[::-1]
  p['char_id'] = [1, 7, 9, 18][:size]
  p['on_ground'] = 1
  if size == 2:
    p[:, 0]['pos_x'] = 95
    p[:, 0]['on_ground'] = 0
  return f, p


def spawn(it, owner, x, y, down=True):
  it['exists'] = 1
  it['type'] = 79
  it['owner'] = owner
  it['spawn_id'] = 91
  it['pos_x'], it['pos_y'] = x, y
  it['vel_x'], it['vel_y'] = (2.8, -2.8) if down else (4, 0)


class HandoffTest(unittest.TestCase):
  def test_first_volley_and_all_six_phases(self):
    frames, p = situation(180, 2)
    s = p[:, 1]
    s['on_ground'][103:125] = 0
    s['action_id'][100:103] = 24
    s['action_id'][118:123] = 348
    s['action_id'][142:145] = 24
    s['on_ground'][145:] = 0
    s['action_id'][159:163] = 348
    spawn(frames[120]['items'][0], 0, 80, 12)
    spawn(frames[160]['items'][0], 0, 80, 12)
    frames[160]['items'][0]['spawn_id'] = 92
    row = dict(stage=31, evidence=dict(needle_release_frame=160))
    for offset in range(6):
      row['offset'] = offset
      why, fork, ref = edge_opening(row, frames, p, 168)
      self.assertIsNone(why)
      self.assertEqual(fork, 100 - 7 - offset)
      self.assertEqual(ref['human_release'], 120 - fork)
      self.assertEqual(ref['human_ko_release'], 160 - fork)
    p[75, 0]['on_ground'] = 1
    self.assertEqual(edge_opening(row, frames, p, 168)[0], 'late_opening')

  def test_float_precedes_throw_and_includes_jump(self):
    frames, p = situation(130, 4)
    p[90:93, 2]['action_id'] = 24
    p[93:105, 2]['action_id'] = 25
    p[105:, 2]['action_id'] = 341
    p[102:, 1]['action_id'] = 344
    why, fork, ref = float_opening(dict(offset=2), frames, p, 110)
    self.assertIsNone(why)
    self.assertEqual(fork, 81)
    self.assertEqual(ref['human_float'], 24)
    self.assertEqual(ref['human_throw'], 21)


class FloatVariantsTest(unittest.TestCase):
  def test_draw_by_source_and_then_by_type(self):
    rows = [dict(parent=0, variant='human', stage=8), dict(parent=1, variant='human', stage=31)]
    rows.extend(dict(parent=1, variant='roster', stage=31) for _ in range(15))
    v = needles.FloatVariants(rows, 1)
    rng = np.random.default_rng(731)
    counts = np.zeros(4, int)
    for _ in range(4000):
      r = v.draw(0, rng)
      counts[0] += r['parent']
      counts[1] += r['variant'] == 'roster'
      counts[2 + r['parent']] += int(v.mirror[0])
    np.testing.assert_allclose(counts / 4000, (.5, .25, 0., .25), atol=.025)

  def test_reflection_is_per_lane_and_invertible(self):
    v = needles.FloatVariants([], 2)
    v.mirror[1] = True
    frames, p = situation(2, 4)
    p['present'] = 1
    p['facing'] = 1
    p['pos_x'] = 11
    p['speed_x_attack'] = -4
    p['action_id'][:, 3] = 1
    frames['items']['exists'][:, 0] = 1
    frames['items']['vel_x'][:, 0] = 9
    pads = np.zeros((2, 4), dtypes.controller_player_dtype())
    pads['main_stick_x'] = .125
    pads['c_stick_x'] = .75
    old, inputs = frames.copy(), pads.copy()
    v.reflect_view(frames)
    v.reflect_inputs(pads, v.mirror)
    np.testing.assert_array_equal(frames[0], old[0])
    np.testing.assert_array_equal(pads[0], inputs[0])
    self.assertTrue((p[1]['pos_x'] == -11).all())
    self.assertTrue((p[1]['speed_x_attack'] == 4).all())
    self.assertEqual(p[1, 3]['action_id'], 2)
    self.assertEqual(frames['items']['vel_x'][1, 0], -9)
    self.assertEqual(pads['main_stick_x'][1, 0], .875)
    self.assertEqual(pads['c_stick_x'][1, 0], .25)
    v.reflect_view(frames)
    v.reflect_inputs(pads, v.mirror)
    np.testing.assert_array_equal(frames, old)
    np.testing.assert_array_equal(pads, inputs)


class ScoreTest(unittest.TestCase):
  def begin(self, task):
    n = 2 if task == needles.EDGE else 4
    self.frame, self.p = situation(1, n)
    self.source = np.full((1, n), 255, np.uint8)
    self.combo = np.zeros((1, n), np.uint8)
    self.scores = Scores(1, n)
    self.entry = [dict(name=task, stage=31, human_cover=80)]
    self.reset()
    self.it = self.frame['items'][0]

  def reset(self):
    self.scores.reset(np.array([0]), self.entry, self.p, self.combo)

  def step(self):
    return bool(
      self.scores.advance(self.p, self.source, self.combo, np.array([True]), self.frame['items'])[0]
    )

  def hit(self):
    self.p[0, 1]['last_attack_landed'] = 18
    self.p[0, 0]['percent'] += 3
    self.p[0, 0]['hitlag'] = 4
    self.source[0, 0] = 1
    self.step()

  def shoot(self):
    self.p[0, 1]['action_id'] = 348
    self.p[0, 1]['on_ground'] = 0
    spawn(self.it[0], 0, 90, 13)
    self.step()

  def test_trace_disappears_on_hit_after_slot_move(self):
    self.begin(needles.EDGE)
    self.shoot()
    self.it[2] = self.it[0]
    self.it[0]['exists'] = 0
    self.step()
    self.it[2]['exists'] = 0
    self.hit()
    self.assertEqual(self.scores.result(0)['needle_hit'], 3)
    self.p[0, 0]['stocks'] = 1
    self.assertTrue(self.step())
    self.assertTrue(self.scores.result(0)['needle_ko'])

  def test_followup_hit_over_stage_during_hitlag(self):
    self.begin(needles.EDGE)
    self.shoot()
    spawn(self.it[1], 0, 90, 10)
    self.it[1]['spawn_id'] = 92
    self.it[0]['exists'] = 0
    self.p[0, 0]['pos_x'] = 68
    self.hit()
    self.it[1]['vel_y'] = 2
    self.hit()
    self.assertEqual(self.scores.result(0)['last_needle'], 3)
    self.hit()
    self.assertFalse(self.scores.result(0)['last_needle'])

  def test_bounce_wrong_owner_and_reset(self):
    self.begin(needles.EDGE)
    spawn(self.it[0], 0, 88, 6, False)
    self.step()
    self.shoot()  # The same horizontal shot is now falling.
    self.assertEqual(self.scores.result(0)['needle_release'], 0)
    self.it[0]['exists'] = 0
    self.step()
    self.it[0]['exists'] = 1
    self.it[0]['owner'] = 1
    self.step()
    self.assertEqual(self.scores.result(0)['needle_release'], 0)
    self.reset()
    self.shoot()
    self.reset()
    self.it[0]['exists'] = 0
    self.hit()
    self.assertFalse(self.scores.result(0)['needle_hit'])

  def pair(self):
    self.begin(needles.FLOAT)
    self.p[0, 1]['action_id'] = 344
    self.p[0, 2]['action_id'] = 341
    self.p[0, 2]['pos_y'] = 20
    self.p[0, 2]['on_ground'] = 0
    self.p[0, 3]['pos_x'] = 45
    spawn(self.it[0], 2, 5, 7, False)

  def test_joint_tracks_same_projectile_and_keeps_playing(self):
    self.pair()
    self.step()
    self.it[0]['pos_x'] = 32
    self.step()
    self.assertEqual(self.scores.result(0)['cover'], 2)
    self.assertFalse(self.scores.result(0)['success'])
    self.p[0, 2]['pos_x'] = 12
    self.assertFalse(self.step())
    self.assertEqual(self.scores.result(0)['joint'], 3)
    for _ in range(needles.FLOAT_FRAMES - 4):
      self.assertFalse(self.step())
    self.assertTrue(self.step())
    self.assertTrue(self.scores.result(0)['success'])
    self.assertFalse(self.scores.result(0)['escaped'])

  def test_float_cut_uses_recorded_timing_even_when_both_players_do_nothing(self):
    self.begin(needles.FLOAT)
    for opening, expected in [(40, 59), (59, 59), (60, 120), (119, 120)]:
      self.entry[0]['human_opening'] = opening
      self.reset()
      for _ in range(expected - 1):
        self.assertFalse(self.step())
      self.assertTrue(self.step())
      self.assertFalse(self.scores.result(0)['success'])

  def test_stock_loss_does_not_move_the_next_float_decision(self):
    self.begin(needles.FLOAT)
    self.p[0, 0]['action_id'] = 0
    self.p[0, 0]['stocks'] -= 1
    self.assertFalse(self.step())

  def test_float_first_decision_and_reset_cadence(self):
    tick = 0
    for live in (120, 59, 59, 120, 120, 59):
      prefix = needles.float_prefix(tick, 60, 18, 6)
      decision = tick + prefix - 18
      self.assertEqual(decision % 84, 6 if tick == 0 else 0)
      self.assertEqual((decision + 18 + live - 1) // 84 - decision // 84, int(live == 120))
      tick += prefix + live + 1
    # An actual match ending can reset a lane at any phase.
    for tick in range(84):
      prefix = needles.float_prefix(tick, 60, 18, 6)
      self.assertTrue(24 <= prefix <= 60)
      self.assertEqual((tick + prefix) % 6, 0)

  def test_looped_float_handoffs(self):
    for tick in range(84):
      prefix = needles.float_prefix(tick, 60, 19, 4)
      self.assertTrue(23 <= prefix <= 60)
      decision = tick + prefix - 19
      self.assertEqual(decision % 4, 0)
      if 4 <= 84 - tick <= 41:
        self.assertEqual(decision, 84)
    tick = 0
    for live in (120, 59, 59, 120, 120, 59):
      decision = tick + needles.float_prefix(tick, 60, 19, 4) - 19
      self.assertEqual(decision % 84, 4 if tick == 0 else 0)
      tick = decision + 19 + live + 1

  def test_unrelated_projectile_does_not_complete_approach(self):
    self.pair()
    self.step()
    self.p[0, 2]['pos_x'] = 13
    self.p[0, 1]['action_id'] = 14
    self.it[0]['pos_x'] = 38
    self.it[0]['spawn_id'] = 92
    self.step()
    self.assertEqual(self.scores.result(0)['joint'], 0)
    self.reset()
    self.assertFalse(self.scores.needles.pending[0])
