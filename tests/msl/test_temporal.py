"""Sparse native refills, ordered practice resets and replay handoffs."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import melee
import numpy as np

from slippi_ai import controller_nerfs, dolphin, msl
from slippi_ai.msl import punish, replay, scenarios
from slippi_ai.msl.env_batch import WindowTrace
from slippi_ai.sim_env.env import SimBatchedEnvironment, neutral_controllers
from slippi_ai.sim_env.replay_follow import FollowThrough
from slippi_ai.sim_env.scenarios import Scenario
from slippi_ai.sim_env.temporal import TemporalSteps
from tests.target_switch_test import make_fixture_bank


class WindowLaneTest(unittest.TestCase):
  def test_sparse_pending_reset_and_held_frames(self):
    for selected in (None, [True]*4, [False]*4, [True, True, False, False]):
      with self.subTest(selected=selected):
        self.check_lanes(selected)

  def check_lanes(self, selected):
    n, frames = 4, 3
    with msl.EnvBatch(n, length=4, num_players=2) as batch:
      configs = [msl.MatchConfig(
          seed=37+i, stage=msl.Stage.BATTLEFIELD, max_frame=28800, stocks=4,
          players=(msl.PlayerConfig(character=1, team_id=0),
                   msl.PlayerConfig(character=7, team_id=1))) for i in range(n)]
      batch.configure_matches(configs)
      scenarios.configure(batch)
      batch.reset_all()
      batch.step()
      batch.truncate([0, 2])
      before = [batch.save(i) for i in range(n)]
      trace = WindowTrace(batch, holds=True, practice=True, contacts=True)
      trace.lanes = None if selected is None else np.array(selected)
      batch.window_trace = trace
      take = np.ones(n, bool) if selected is None else trace.lanes
      fresh = np.zeros((frames, n), bool)
      fields = [batch.gamestate_view[2:], batch.terminal_view[1:],
                batch.buffers.reward_events[1:], batch.buffers.team_passes[1:],
                trace.status[1:], trace.holders[1:], trace.contacts[1:], fresh]
      for a in fields:
        a.view(np.uint8).fill(0xa5)
      # Lane 1 is held on the middle frame, but still has a published POST.
      mask = np.ones((frames, n), np.uint8)
      mask[1, 1] = 0
      batch._write_window(1, frames, batch._inputs_for_frame(1, frames), mask, fresh)
      batch.t = 4
      batch.window_trace = None
      for a in fields:
        raw = a.view(np.uint8).reshape(frames, n, -1)
        self.assertTrue((raw[:, ~take] == 0xa5).all())
      for lane in np.flatnonzero(~take):
        self.assertEqual(before[lane], batch.save(int(lane)))
      np.testing.assert_array_equal(fresh[0, take], np.array([True, False, True, False])[take])
      self.assertFalse(fresh[1:, take].any())
      if take[1]:
        np.testing.assert_array_equal(batch.gamestate_view[2, 1], batch.gamestate_view[3, 1])
      np.testing.assert_array_equal(trace.status[-1, take], scenarios.status(batch)[take])
      np.testing.assert_array_equal(trace.holders[-1, take],
                                    punish.windows(batch)['previous_holder'][take])
      np.testing.assert_array_equal(trace.contacts[-1, take], np.stack(replay.contacts(batch), 1)[take])


class TemporalStepsTest(unittest.TestCase):

  def compare(self, spec, ticks, fixed=False, width=4):
    n, ports = 5, spec.num_players
    guard = controller_nerfs.Config(
        enabled=True, shared_delay_probability=0, independent_delay_probability=0,
        placement_units=0, sdi_repeat_frames=6)
    envs = []
    for _ in range(2):
      env = SimBatchedEnvironment(
          n, scenario=spec, stop_after_game=fixed, action_delay=18 if fixed else 19,
          stage=melee.Stage.BATTLEFIELD, frame_buffer_length=max(width, 16),
          players={i+1: dolphin.AI(melee.Character.FOX) for i in range(ports)},
          controller_nerfs={i+1: guard for i in range(ports)},
          collect_team_holds=not fixed, collect_combat_stats=True,
          max_frame_id=28800 if fixed else 39)
      self.addCleanup(env.stop)
      envs.append(env)
    ref, batched = envs
    window = TemporalSteps(batched)
    rng = np.random.default_rng(74)
    eq = np.testing.assert_array_equal
    interrupted = grouped = records = captures = tick = 0
    while tick < ticks:
      count = window.capacity(min(width, ticks-tick))
      if fixed and tick < 54:
        self.assertEqual(count, 1)
      pads = []
      for j in range(count):
        block = {p: neutral_controllers(n) for p in ref._ports}
        for c in block.values():
          # Throw stale non-neutral commands at practice startups to
          # exercise the executor's history on the first live action.
          live = (np.ones(n, bool) if fixed or window.practice else
                  ref._episode_frames + j >= 19)
          c.main_stick.x[live] = rng.choice([.1, .5, .9], live.sum())
          c.buttons.A[live] = rng.random(live.sum()) < .3
        pads.append(block)
      if count > 1:
        window.stage(pads)
        grouped += count
      for j, controls in enumerate(pads):
        if not fixed and not window.practice:
          # The delayed worker flushes any commands queued before a reset.
          cold = ref._episode_frames < 19
          for c in controls.values():
            c.main_stick.x[cold] = .5
            c.buttons.A[cold] = False
        reset = ref.advance(controls)
        eq(reset, window.advance(controls))
        interrupted += int(j > 0 and reset.any())
        a, b = ref._env, batched._env
        i, k = a.t - 1, b.t - 1
        eq(a.current_frame, b.current_frame)
        eq(a.action_view[i], b.action_view[k])
        eq(a.buffers.reward_events[i], b.buffers.reward_events[k])
        eq(a.buffers.team_passes[i], b.buffers.team_passes[k])
        eq(ref.last_step_info.terminal, batched.last_step_info.terminal)
        eq(ref._observation_frame, batched._observation_frame)
        eq(ref.team_hold_counts, batched.team_hold_counts)
        eq(ref._episode_frames, batched._episode_frames)
        for port in ref._ports:
          eq(ref._execution.states[port], batched._execution.states[port])
        if ref._team_holds is not None:
          holders = punish.windows(a)['previous_holder']
          captures += (holders >= 0).sum()
          eq(holders, window.trace.holders[k] if count > 1 else punish.windows(b)['previous_holder'])
          for key, value in vars(ref._team_holds).items():
            eq(value, getattr(batched._team_holds, key))
        if window.practice:
          eq(scenarios.status(a), scenarios.status(b))
          eq(ref._scenario.practice.status, batched._scenario.practice.status)
        if fixed:
          eq(replay.contacts(a), replay.contacts(b))
          eq(ref._evaluation_active, batched._evaluation_active)
        done = ref.pop_completed_games()
        self.assertEqual(done, batched.pop_completed_games())
        records += len(done)
        tick += 1
    self.assertGreater(grouped, ticks // 2)
    self.assertGreaterEqual(records, n)
    if fixed:
      self.assertEqual(records, n)
    else:
      self.assertGreater(interrupted, 0)
      if window.practice:
        self.assertGreater(captures, 0)

  def test_terminal_inside_block(self):
    self.compare(Scenario(type='2v2'), 188)

  def test_combo_resets(self):
    for width in (4, 8, 12, 18):
      with self.subTest(width=width):
        self.compare(Scenario(type='combo'), 192, width=width)

  def test_target_switch_history_and_contact_ownership(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'switch.zip'
      make_fixture_bank(path)
      self.compare(Scenario(type='target_switch', bank=str(path)), 54 + 360, True)

  def test_replay_window_stops_at_first_possible_cut(self):
    follow = FollowThrough(SimpleNamespace(n=3, kind=np.array(['rest', 'rest', 'other'])))
    follow.frames[:] = 100
    follow.safe[0] = 43
    follow.death[1] = 42
    self.assertEqual(follow.safe_steps(np.array([True, True, False])), 2)
    self.assertEqual(follow.safe_steps(np.array([True, False, False])), 3)
    self.assertEqual(follow.safe_steps(np.ones(3, bool)), 1)
