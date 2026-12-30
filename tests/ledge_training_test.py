"""Ledge-save openings, independent handoffs, reset alignment and outcomes."""

import unittest
from dataclasses import replace

import melee
from slippi_ai import msl
from slippi_ai.msl import reward
import numpy as np

from slippi_ai import controller_nerfs, dolphin
from slippi_ai.sim_env.endgames import REPLAY_DTYPE, replay_inputs
from slippi_ai.sim_env.env import SimBatchedEnvironment, neutral_controllers
from slippi_ai.sim_env.experimental import ledge_openings as script
from slippi_ai.sim_env.experimental.ledge_training import LIMIT
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.observations import OUTCOME_DTYPE
from slippi_ai.sim_env.scenarios import LedgeOpening, Scenario, from_dict, parse, serialize


class LedgeTrainingTest(unittest.TestCase):
  def world(self, n, opening='shine', max_percent=0, *, entries=None, delay=18):
    if entries is None:
      entries = ((LedgeOpening('occupied', .5), LedgeOpening('shine', .5))
                 if opening == 'mixed' else (LedgeOpening(opening, 1.),))
    spec = Scenario(type='ledge_save', ledge_openings=entries, ledge_max_percent=max_percent)
    self.assertEqual(parse(serialize([spec])), (spec,))
    self.assertEqual(spec.reward, {})
    self.assertEqual(spec.policies, ('main',) * 3)
    sdi = controller_nerfs.Config(enabled=True, shared_delay_probability=0,
        independent_delay_probability=0, placement_units=0, sdi_repeat_frames=6)
    w = SimBatchedEnvironment(n, scenario=spec, frame_buffer_length=16, action_delay=delay,
        players={i: dolphin.AI(melee.Character.FOX) for i in (1, 2, 3)},
        controller_nerfs={i: sdi for i in (1, 2, 3)})
    self.addCleanup(w.stop)
    return w

  def test_eight_save_slots_without_replay_banks(self):
    groups = Layout.allocate([
        Scenario(type='combo', weight=232, policies=('main',) * 3),
        Scenario(type='ledge_save', weight=8)], num_envs=240, worker_size=64)
    self.assertEqual([g.num_envs for g in groups.groups], [232, 8])
    self.assertEqual(len(groups.agent_indices['main']), 720)

  def test_matches_reference_on_all_reset_phases(self):
    self._check_phases('shine')

  def test_occupied_ledge_on_all_reset_phases(self):
    self._check_phases('occupied')

  def test_mixed_openings(self):
    self._check_phases('mixed', max_percent=150)

  def test_draw_per_reset_and_separate_rosters(self):
    w = self.world(8, 'mixed', max_percent=150)
    rt = w._scenario
    seen = {name: [] for name in ('shine', 'occupied')}
    # The first eight draws happen during environment construction.
    for batch in range(256):
      if batch:
        rt.prepare_reset(rt.lanes)
      for i, r in enumerate(rt.rows):
        name = 'shine' if r.occupied_by is None else 'occupied'
        seen[name].append((i, r))
    for name, rows in seen.items():
      self.assertEqual(set(i for i, _ in rows), set(range(8)))
      self.assertLess(abs(len(rows) - 1024), 100)
      size = len(script.sample(42, 1, opening=name))
      for j in range(0, len(rows) - size + 1, size):
        self.assertEqual(len({(r.ally, r.guard, r.stage, r.side)
                              for _, r in rows[j:j + size]}), size)
    w.reset()
    previous = rt.rows.copy()
    w.reset([1, 4])
    for i in (0, 2, 3, 5, 6, 7):
      self.assertIs(rt.rows[i], previous[i])

  def test_weighted_openings(self):
    spec = from_dict(dict(type='ledge_save', ledge_openings=[
        dict(type='shine', probability=.8), dict(type='occupied', probability=.2)]))
    w = self.world(8, entries=spec.ledge_openings)
    runtime = w._scenario
    occupied = 0
    for _ in range(256):
      runtime.prepare_reset(runtime.lanes)
      for label, row in zip(runtime.kind_by_lane, runtime.rows, strict=True):
        self.assertEqual(label == 'occupied', row.occupied_by is not None)
        occupied += label == 'occupied'
    self.assertAlmostEqual(occupied / 2048, .2, delta=.04)

  def test_opening_metrics(self):
    entries = (LedgeOpening('shine', .7), LedgeOpening('occupied', .3))
    metrics = Scenario(type='ledge_save', ledge_openings=entries).make_metrics(None)
    batch = metrics.record([dict(opening='shine', success=True, frames=150),
                            dict(opening='occupied', success=False, frames=100)])
    self.assertEqual(batch['all']['attempts'], 2)
    self.assertEqual(metrics.flush()['occupied']['attempts'], 1)
    self.assertEqual(metrics.flush()['occupied']['attempts'], 0)
    summary = metrics.summary()
    self.assertEqual(summary['all']['success_rate'], .5)
    self.assertEqual(summary['shine']['success_rate'], 1.)
    self.assertEqual(summary['occupied']['success_rate'], 0.)

  def test_occupied_is_opt_in(self):
    self.assertEqual(Scenario(type='ledge_save').ledge_openings, (LedgeOpening('shine', 1.),))
    for p in (-.01, 1.01, None, True, 'other', float('nan')):
      with self.assertRaises(ValueError):
        LedgeOpening('shine', p)
    for entries in ([], {'shine': 1}, [{}], [dict(type='unknown', probability=1)],
                    [dict(type='shine', probability=.5)] * 2,
                    [dict(type='shine', probability=.7), dict(type='occupied', probability=.4)]):
      with self.assertRaises(ValueError):
        from_dict(dict(type='ledge_save', ledge_openings=entries))
    with self.assertRaises(ValueError):
      Scenario(type='2v2', ledge_openings=(LedgeOpening('occupied', 1.),))
    rows = script.sample(33, 1, opening='occupied')
    self.assertEqual(len(rows), len(set((r.ally, r.guard, r.stage, r.side) for r in rows)))
    for ally, spec in script.OCCUPIED.items():
      for guard in spec.guards:
        group = [r for r in rows if r.ally == ally and r.guard == guard]
        self.assertEqual({r.saver for r in group}, set(script.TAGS))
        self.assertEqual({(r.stage, r.side) for r in group},
                         {(s, d) for s in script.STAGES for d in (-1, 1)})
        self.assertTrue(all(r.tags[0] in script.TAGS[guard] for r in group))

  def test_percent_range(self):
    for bad in (-1, True, 3, 151, 120.5):
      with self.assertRaises(ValueError):
        Scenario(type='ledge_save', ledge_max_percent=bad)
    with self.assertRaises(ValueError):
      Scenario(type='2v2', ledge_max_percent=150)
    for name, first in [('occupied', 0), ('shine', 5)]:
      rows = script.sample(744, 3, opening=name)
      varied = script.sample(744, 3, opening=name, max_percent=150)
      self.assertEqual(rows, [replace(r, ally_start_percent=0) for r in varied])
      self.assertTrue(all(r.ally_percent == first for r in rows))
      self.assertTrue(all(first <= r.ally_percent <= 150 for r in varied))
      self.assertTrue(any(r.ally_percent >= 120 for r in varied))
      self.assertTrue(any(r.ally_percent < 40 for r in varied))
      self.assertEqual(varied, script.sample(744, 3, opening=name, max_percent=150))
      self._check_phases(name, max_percent=150)

  def test_success_locked_at_first_safe_return(self):
    # The ally lands in recovery lag, then regains control. Later damage
    # or death during the reward tail must not undo that saved stock.
    w = self.world(4, 'occupied')
    rt = w._scenario
    w.reset()
    actors = w._env.current_frame['slots'][:, :3]
    rt.release.fill(0)
    rt.touch[:] = [22, 22, -1, 22]
    ally = actors[:, script.ALLY]
    ally['hitlag'] = 0
    ally['state_flags'] = 0
    ally['on_ground'] = 1
    ally['action_id'] = 43
    terminal = w._last_step_info.terminal.copy()
    terminal['done'] = False
    def observe(age):
      rt.pos[:] = script.ANCHOR + age
      rt.prev[:] = actors
      rt.finish_step(np.zeros(4, bool), terminal)
    for t in range(40, 47):
      observe(t)
    np.testing.assert_array_equal(rt.back, -1)
    ally['action_id'] = 14
    actors['stocks'][1, script.SAVER] = 0
    for t in range(47, 50):
      observe(t)
    np.testing.assert_array_equal(rt.back, -1)
    observe(50)
    np.testing.assert_array_equal(rt.back, 50)
    actors['stocks'][0, script.SAVER] = 0
    actors['stocks'][3, script.ALLY] = 0
    terminal['done'] = True
    observe(52)
    events = w.pop_completed_games()
    self.assertEqual([x['success'] for x in events], [True, False, False, True])
    self.assertEqual([x['survived'] for x in events], [False, False, True, False])
    w.reset()
    np.testing.assert_array_equal(rt.saver_alive_at_return, False)
    np.testing.assert_array_equal(rt.ground, 0)
    np.testing.assert_array_equal(rt.back, -1)

  def test_ko_precedes_stock_debit(self):
    w = self.world(3, 'occupied')
    w.reset()
    rt = w._scenario
    slots = w._env.current_frame['slots'][:, :3]
    rt.release.fill(0)
    rt.touch[:] = 22
    terminal = w._last_step_info.terminal.copy()
    terminal['done'] = False
    for age in (46, 47, 48):
      rt.pos[:] = script.ANCHOR + age
      slots['action_id'][:, script.ALLY:] = 29
      if age == 46:
        slots['action_id'][0, script.ALLY] = 4
        slots['action_id'][1, script.SAVER] = 4
      elif age == 47:
        # Even an apparent subsequent catch cannot revive a lost stock.
        slots['action_id'][:, script.ALLY] = 252
      else:
        terminal['done'] = True
      rt.prev[:] = slots
      np.testing.assert_array_equal(slots['stocks'][:, script.ALLY:], 1)
      rt.finish_step(np.zeros(3, bool), terminal)
    events = w.pop_completed_games()
    self.assertEqual([x['success'] for x in events], [False, False, True])
    self.assertEqual([x['back'] for x in events], [-1, 47, 47])
    w.reset()
    np.testing.assert_array_equal(rt.ko, False)

  def test_looped_handoffs_match_physical_reference(self):
    self._check_phases('mixed', max_percent=150, delay=19, skip=4)

  def _check_phases(self, opening, max_percent=0, *, delay=18, skip=6):
    n = 12
    w = self.world(n, opening, max_percent, delay=delay)
    rt = w._scenario
    neutral = {i: neutral_controllers(n) for i in (1, 2, 3)}
    for offset in range(skip):
      while rt.clock % skip != offset:
        w.advance(neutral)
      w.reset()
      np.testing.assert_array_equal(rt.characters, [(r.guard, r.ally, r.saver) for r in rt.rows])
      extra = delay - script.PRE + (-offset % skip)
      start = script.ANCHOR - script.PRE - extra
      release = script.ANCHOR + np.array([
          [r.opening.roll, r.ally_live, r.saver_live] for r in rt.rows])
      for r in rt.rows:
        aerial = r.action in ('bair', 'nair')
        self.assertEqual(r.saver_live, (6 if aerial else 12) if r.occupied_by is not None
                         else (18 if aerial else 30))
      with msl.EnvBatch(n, length=160, num_players=3, action_format='raw') as reference:
        script.prepare(reference, rt.rows, ['live'] * n, extra_lead=extra)
        resets = np.ones(n, bool)
        for t in range(start, script.ANCHOR + 93):
          if opening == 'occupied' and t == start:
            states = w._observation_frame['slots']
            self.assertTrue(np.isin(states['action_id'][:, script.GUARD], [252, 253]).all())
            np.testing.assert_array_equal(states['jumps_left'][:, script.ALLY], 1)
            self.assertIn(script.JUMP - start, range(5, 11))
          if opening == 'occupied' and t == script.JUMP + 1:
            ally = w._observation_frame['slots'][:, script.ALLY]
            np.testing.assert_array_equal(ally['jumps_left'], 0)
            np.testing.assert_array_equal(ally['percent'], [r.ally_percent for r in rt.rows])
          if opening == 'shine' and t == script.SHINE:
            ally = w._observation_frame['slots'][:, script.ALLY]
            np.testing.assert_array_equal(ally['hitlag'], 6)
            np.testing.assert_array_equal(ally['percent'], [r.ally_percent for r in rt.rows])
          np.testing.assert_array_equal(w._observation_frame['slots'], reference.current_frame['slots'])
          packed = np.zeros(3*n, REPLAY_DTYPE)
          w.write_replay_inputs(replay_inputs(packed))
          np.testing.assert_array_equal(packed['warmup'], (t < release.T).ravel())
          np.testing.assert_array_equal(packed['previous_forced'], (t <= release.T).ravel())
          np.testing.assert_array_equal(packed['forced'], (t + delay < release.T).ravel())
          np.testing.assert_array_equal(rt.remaining_script(), np.maximum(0, release.T - t))
          if np.any(t + delay == release):
            self.assertEqual(rt.clock % skip, (t + delay - script.ANCHOR) % skip)
          reward_frame = np.zeros(3*n, reward.FRAME_DTYPE)
          w.write_reward_data(reward_frame, resets)
          np.testing.assert_array_equal(reward_frame['practice_forced'],
                                        ((t <= release.T) & (t > start)).ravel())
          reference.step()
          resets = w.advance(neutral)
          self.assertFalse(resets.any())

  def test_bootstrap_and_reset(self):
    self._check_bootstrap('shine')

  def test_occupied_bootstrap_and_reset(self):
    self._check_bootstrap('occupied')

  def _check_bootstrap(self, opening):
    n = 8
    w = self.world(n, opening)
    rt = w._scenario
    inputs = {i: neutral_controllers(n) for i in (1, 2, 3)}
    count = 0
    last = np.zeros(n, bool)
    phases = set()
    for _ in range(1200):
      if opening == 'occupied':
        # Vary the live recovery input. Passive falls alone have a fixed
        # duration per character and stage and miss a reset phase.
        delay = rt.pos - rt.release[:, script.ALLY]
        up = (delay == np.arange(n))
        inputs[2].buttons.B[:] = up
        inputs[2].main_stick.y[:] = np.where(up, 1., .5)
      reset = w.advance(inputs)
      np.testing.assert_array_equal(reset, last)
      phases.update([rt.clock % 6] if reset.any() else [])
      last = w._last_step_info.terminal['done'].astype(bool).copy()
      events = w.pop_completed_games()
      self.assertEqual(len(events), last.sum())
      if not events:
        continue
      outcomes = np.zeros(3*n, OUTCOME_DTYPE)
      w.write_outcomes(outcomes, reset)
      np.testing.assert_array_equal(outcomes['truncated'], np.tile(last, 3))
      self.assertFalse(outcomes['terminal'].any())
      for event in events:
        self.assertFalse(event['success'])
        self.assertEqual(event['opening'], opening)
        if opening == 'occupied':
          self.assertIn(event['guard'], script.GUARDS)
          self.assertNotIn('fox_hit', event)
        if event['death'] >= 0:
          self.assertEqual(event['frames'], min(LIMIT, event['death'] + 60))
          count += 1
      if count > 16 and len(phases) == 6:
        break
    self.assertGreater(count, 16)
    self.assertEqual(phases, set(range(6)))


if __name__ == '__main__':
  unittest.main()
