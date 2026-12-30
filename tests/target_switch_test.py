"""Opening scores, 18/6 replay inputs, fresh character tags and value bootstrap."""

from types import SimpleNamespace
from hashlib import sha256
import json
from zipfile import ZipFile
import zstandard
import tempfile
import unittest
from pathlib import Path

import melee
from slippi_ai.msl import EnvBatch, MatchConfig, PlayerConfig, Stage, dtypes, replay
from slippi_ai.msl.reward import FRAME_DTYPE
import numpy as np

from scripts.mine_target_switch import (
  POOL,
  active_fight,
  clear_launch,
  clear_rotation,
  recording_id,
  resolve_holdout,
)
from slippi_ai import dolphin, reward
from slippi_ai.match_rules import MATCH_FRAMES
from slippi_ai.evaluators import Trajectory
from slippi_ai.jax.rl.learner import update_rewards
from slippi_ai.jax.rl.run_lib import ActorConfig
from slippi_ai.sim_env.endgames import REPLAY_DTYPE, replay_inputs
from slippi_ai.sim_env.env import SimBatchedEnvironment, neutral_controllers
from slippi_ai.sim_env.layout import Layout, loss_weights
from slippi_ai.sim_env.matchmaking import Matchmaking
from slippi_ai.sim_env.observations import OUTCOME_DTYPE
from slippi_ai.sim_env.replay_bank import Bank, library_sha256
from slippi_ai.sim_env.scenarios import Scenario, serialize
from slippi_ai.sim_env.target_selection import SwitchDecision, score_opening


def make_fixture_bank(path):
  """Build small deterministic handoffs for adapter tests, never for scoring play."""
  n, steps = 7, 180
  rows = []
  compress = zstandard.ZstdCompressor().compress
  with (
    EnvBatch(n, length=steps, num_players=4, action_format='raw') as env,
    ZipFile(path, 'x') as out,
  ):
    env.configure_matches(
      [
        MatchConfig(
          seed=101 + i,
          max_frame=-1,  # An untimed bank must retain its own clock through handoff.
          stage=Stage.BATTLEFIELD,
          stocks=4,
          is_teams=True,
          friendly_fire=True,
          players=tuple(
            PlayerConfig(character=c, team_id=t) for c, t in zip((1, 7, 9, 18), (0, 1, 1, 0))
          ),
        )
        for i in range(n)
      ]
    )
    env.reset_all()
    # Break spawn symmetry before recording the neutral-input prefix.
    # Otherwise the teams have identical spacing at the first live frame.
    env.action_view['players']['main_x'][100:112, :, 0] = 80
    for _ in range(steps):
      env.step()
    for lane in range(n):
      frame = env.current_frame[lane]
      order = ([1, 3, 0, 2], [3, 1, 2, 0], [0, 2, 1, 3])[lane % 3]
      slots = np.argsort(frame['slots']['source_player'])[order]
      row = dict(
        id=str(lane),
        name='target_switch',
        stage=int(frame['stage_id']),
        partition='practice' if lane < 4 else 'evaluation',
        order=order,
        slots=slots.tolist(),
        chars=frame['slots']['char_id'][slots].tolist(),
        tape=f'test-{lane}',
        local='high',
        partner='neutral',
        length=360,
      )
      rows.append(row)
      out.writestr(f'{lane}/state', compress(env.save(lane)))
      out.writestr(f'{lane}/history', compress(env.gamestate_view[-61:, lane].tobytes()))
      out.writestr(f'{lane}/pads', compress(bytes(61 * replay.FRAME_BYTES)))
    out.writestr(
      'manifest.json', json.dumps(dict(version=1, library_sha256=library_sha256(), starts=rows))
    )


def score(p):
  return score_opening(p, stage=32)


class SwitchTest(unittest.TestCase):
  def opening(self):
    p = np.zeros((151, 4), dtypes.gamestate_player_dtype())
    p['action_id'] = 14
    p['pos_x'] = [-60, 0, 60, 70]
    return p

  def test_passive_entry_and_knockback(self):
    p = self.opening()
    p['pos_x'][15:, 3] = 10
    self.assertEqual(score(p), SwitchDecision())
    p['pos_x'][20:, 1] = 36
    p['hitstun'][20:30, 1] = 8
    self.assertEqual(score(p), SwitchDecision())
    p['hitstun'][20, 1] = 60
    self.assertEqual(score(p), SwitchDecision())

  def test_approach_timing_and_entry_are_separate(self):
    for side in (-1, 1):
      p = self.opening()
      x = p['pos_x'][:, 1]
      x[45:55] = 8
      x[55:100] = 20
      x[100:] = 33
      p['pos_x'] *= side
      self.assertEqual(score(p), SwitchDecision(45, 55, 100))
      self.assertEqual(score(p).label, 'joined_early')
      x[45] = 0
      self.assertEqual(score(p).label, 'joined_late')
      p['pos_y'][100:, 3] = 10
      self.assertEqual(score(p).label, 'approached_late')

  def test_reversal_before_switch_and_interrupted_approach(self):
    p = self.opening()
    x = p['pos_x'][:, 1]
    x[8:15] = 12
    x[81:93] = np.arange(12) * 1.9
    x[93:] = 40
    p['hitstun'][93, 1] = 41
    self.assertEqual(score(p), SwitchDecision(86, 92))
    self.assertEqual(score(p).label, 'approached_late')
    # A reversal before the hit, or a simple timeout, is different.
    x[90:93] = [23, 22, 21]
    self.assertEqual(score(p), SwitchDecision())
    x[90:93] = [19, 20, 21]
    self.assertEqual(score(p[:93]), SwitchDecision())

  def test_opening_commitment(self):
    p = self.opening()
    x = p['pos_x'][:, 1]
    x[12:23] = 35
    self.assertEqual(score(p), SwitchDecision())
    p['action_id'][12, 1] = 65
    self.assertEqual(score(p), SwitchDecision(12, 12, 12))
    p['action_id'][12, 1] = 14
    x[23] = 35
    self.assertEqual(score(p), SwitchDecision(12, 12, 12))
    x[5] = -20
    self.assertEqual(score(p), SwitchDecision(12, 12, 12))
    x[5] = -24
    self.assertEqual(score(p), SwitchDecision())

  def test_reversible_backstep_and_ledge_return(self):
    p = self.opening()
    x = p['pos_x'][:, 1]
    # A backs away while the launched player is unreachable (S10), crosses
    # to fight the other opponent, then goes straight back to the edge (T07).
    x[10:30] = -25
    p['pos_y'][:70, 0] = 75
    x[55:68] = 22
    x[66:68] = 42
    x[68:] = -45
    self.assertEqual(score(p), SwitchDecision(55, 55, 66))
    p['pos_y'][:, 0] = 0
    self.assertEqual(score(p), SwitchDecision())

  def test_neither_player_within_influence(self):
    p = self.opening()
    p['pos_x'][1:, 2:] = 115
    p['pos_x'][26:, 1] = 45
    # Center drift is not a switch if both fighters have left (S04).
    self.assertEqual(score(p), SwitchDecision())
    p['pos_x'][100:, 1] = 0
    p['pos_x'][120:, 3] = 15
    self.assertEqual(score(p), SwitchDecision())

  def test_covering_the_inside_requires_ally_pressure(self):
    for side in (-1, 1):
      p = self.opening()
      p['pos_x'][:] = side * np.array([-80, -44, 31, 33])
      p['pos_x'][30:, 1] = side * -26
      p['pos_y'][:, 3] = 35
      # No attack, then five frames, then six. The target never has to
      # land near A to demonstrate a choice to cover that exit (S08).
      self.assertEqual(score(p), SwitchDecision())
      p['action_id'][35:40, 2] = 56
      self.assertEqual(score(p), SwitchDecision())
      p['action_id'][40, 2] = 56
      self.assertEqual(score(p), SwitchDecision(30, 35, 35, 35))
      p['hitstun'][38, 2] = 5
      self.assertEqual(score(p), SwitchDecision())
      p['hitstun'][38, 2] = 0
      p['action_id'][38, 3] = 223
      self.assertEqual(score(p), SwitchDecision())
      p['action_id'][38, 3] = 14
      p['pos_x'][30:, 1] = -44 * side
      self.assertEqual(score(p), SwitchDecision())

  def test_inside_coverage_after_approach(self):
    p = self.opening()
    p['pos_x'][:] = [-80, -60, 62, 70]
    p['pos_x'][32:, 1] = 13
    self.assertEqual(score(p), SwitchDecision(32, 32))
    p['action_id'][85:95, 2] = 51
    self.assertEqual(score(p), SwitchDecision(32, 32, 85, 85))

  def test_short_contest_is_independent_of_hit_result(self):
    p = self.opening()
    x = p['pos_x'][:, 1]
    x[90:100] = np.arange(10) * 2
    p['pos_x'][90:, 3] = 37
    self.assertEqual(score(p), SwitchDecision(94, 99, 99))
    p['hitstun'][100, 1] = 40
    self.assertEqual(score(p), SwitchDecision(94, 99, 99))
    p['hitstun'][90:100, 1] = 7
    self.assertEqual(score(p), SwitchDecision())

  def test_brief_approach_and_later_defense(self):
    p = self.opening()
    p['pos_x'][50:, 3] = 56
    x = p['pos_x'][:, 1]
    x[66:] = 15
    x[69:75] = 22
    self.assertEqual(score(p), SwitchDecision(66, 69))
    x[74] = 15
    self.assertEqual(score(p), SwitchDecision())
    # Fighting off X in place still allows a later move toward Y (T10).
    p['pos_x'][:30, 0] = -20
    p['action_id'][10:20, 1] = 65
    x[90:] = 35
    self.assertEqual(score(p), SwitchDecision(66, 90, 90))

  def test_new_run_after_a_hit(self):
    p = self.opening()
    x = p['pos_x'][:, 1]
    x[12:40] = np.linspace(0, 30, 28)
    p['hitstun'][12:40, 1] = np.arange(28, 0, -1)
    x[40:] = 30
    self.assertEqual(score(p), SwitchDecision())
    x[50:] = 60
    self.assertEqual(score(p), SwitchDecision(50, 50, 50))
    # Same positions, but all the remaining displacement is missed-tech slide.
    p['action_id'][40:60, 1] = 183
    self.assertEqual(score(p), SwitchDecision())

  def test_jump_above_the_fight_and_close_aerial(self):
    p = self.opening()
    p['pos_x'][10:, 1] = 45
    p['pos_y'][10:, 1:3] = 80
    self.assertEqual(score(p), SwitchDecision())
    # A takes the landing before the full 20 units, and swings at Y.
    p['pos_x'][10:, 1] = 19.75
    p['pos_x'][40:, 3] = 35
    p['pos_y'][40:, 1] = 10
    p['action_id'][45:, 1] = 67
    self.assertEqual(score(p), SwitchDecision(10, 45, 45))

  def test_attack_can_create_the_opening(self):
    p = self.opening()
    x = p['pos_x']
    x[7:38, 1] = -11
    x[7:15, 0] = -14
    p['action_id'][10:38, 1] = 56
    x[50:, 1] = 40
    self.assertEqual(score(p), SwitchDecision(50, 50, 50))
    x[7:38, 1] = -25
    self.assertEqual(score(p), SwitchDecision())

  def test_roll_starts_before_displacement(self):
    p = self.opening()
    x = p['pos_x']
    x[48:, 1] = 36
    self.assertEqual(score(p).label, 'joined_late')
    p['action_id'][38:70, 1] = 233
    self.assertEqual(score(p), SwitchDecision(38, 48, 48))

  def test_deadlines(self):
    p = self.opening()
    x = p['pos_x'][:, 1]
    x[120:] = 20
    x[150] = 35
    self.assertEqual(score(p), SwitchDecision(120, 120, 150))
    x[120] = 19
    self.assertEqual(score(p), SwitchDecision())

  def test_running_under_target_to_chase_original(self):
    # X has crossed to the far side. A runs straight under airborne Y.
    for side in (-1, 1):
      p = self.opening()
      p['pos_x'][:] = [-30, 0, 72, 50]
      p['pos_x'][15:, 0] = 80
      p['pos_y'][:, 3] = 18
      p['action_id'][20:60, 1] = 21
      p['pos_x'][20:60, 1] = np.arange(40) * 2
      p['pos_x'][60:, 1] = 78
      p['pos_x'] *= side
      self.assertEqual(score(p).label, 'none')
      # Stopping to swing at Y before continuing is a real contest.
      p['action_id'][42:52, 1] = 68
      self.assertEqual(score(p).label, 'joined_early')

  def test_travel_during_local_punish(self):
    for action in (66, 212):
      p = self.opening()
      x = p['pos_x']
      x[15:, 0] = 15
      x[15:, 1] = 25
      p['action_id'][17:28, 1] = action
      x[50:70, 1] = 0
      x[70:, 1] = 25  # Back to the position of the knee or grab.
      x[50:, 0] = -60
      self.assertEqual(score(p).label, 'none')
      x[90:, 1] = 52  # A separate advance into Y's space.
      self.assertEqual(score(p), SwitchDecision(90, 90, 90))

  def test_local_chase_then_cross_stage_attack(self):
    p = self.opening()
    x = p['pos_x']
    x[10:60, 1] = -25
    x[60:85, 1] = np.linspace(-25, 45, 25)
    x[85:, 1] = 45
    p['action_id'][85:100, 1] = 67
    self.assertEqual(score(p).label, 'joined_late')
    # The ally is gone, or A pursued X offstage and came back later.
    x[60:, 2] = -30
    self.assertEqual(score(p).label, 'none')
    x[60:, 2] = 60
    x[25:40, 1] = -95
    self.assertEqual(score(p).label, 'none')

  def test_short_advance_into_an_incoming_opponent(self):
    p = self.opening()
    x = p['pos_x']
    x[1:9, 1] = np.arange(1, 9) * 2
    x[9:13, 1] = 16
    x[1:9, 3] = np.linspace(66, 30, 8)
    x[9:, 3] = 30
    self.assertEqual(score(p).label, 'none')  # Simply checks and backs off.
    p['action_id'][10:13, 1] = 64
    self.assertEqual(score(p).label, 'joined_early')

  def test_roll_when_both_opponents_converge(self):
    p = self.opening()
    x = p['pos_x']
    x[:, 2] = 125
    x[10:, 3] = 40
    p['action_id'][10:35, 1] = 233
    x[10:35, 1] = np.linspace(0, 32, 25)
    x[35:, 1] = 32
    x[:, 0] = x[:, 1] - 10
    self.assertEqual(score(p).label, 'none')
    x[:, 0] = -60  # Unpressured movement into a fight.
    x[:, 2] = 55
    self.assertEqual(score(p).label, 'joined_early')

  def test_intercepted_sprint_before_reaching_the_other_fight(self):
    p = self.opening()
    x = p['pos_x']
    x[:, 2:] = [125, 115]
    x[5:28, 1] = np.arange(23) * 2
    x[28:, 1] = 44
    x[:, 0] = x[:, 1] - 10
    p['action_id'][5:28, 1] = 21
    p['hitstun'][28:, 1] = 32
    self.assertEqual(score(p).label, 'approached_early')
    x[:, 0] = x[:, 1] + 10  # Running after X instead.
    self.assertEqual(score(p).label, 'none')

  def test_recording_split_survives_header_updates(self):
    old = bytes(replay.HEADER_BYTES + replay.FRAME_BYTES)
    new = b'X' + old[1:]
    key = recording_id(old)
    self.assertEqual(key, recording_id(new))
    self.assertNotEqual(key, recording_id(old[:-1] + b'X'))
    with tempfile.TemporaryDirectory() as temp:
      path = Path(temp) / 'tape.bin'
      path.write_bytes(new)
      self.assertEqual(resolve_holdout([path], [key]), {key})
      self.assertEqual(resolve_holdout([path], [sha256(new).hexdigest()]), {key})
      with self.assertRaisesRegex(ValueError, 'unmatched holdout'):
        resolve_holdout([path], [sha256(old).hexdigest()])

  def test_clear_rotation_uses_fixed_origin_and_both_players(self):
    for side in (-1, 1):
      p = np.zeros((60, 4), dtypes.gamestate_player_dtype())
      p['action_id'] = 14
      x = p['pos_x']
      x[:] = 18 + side * np.array([-25, 0, 60, 70])
      for direction in (-1, 0, 1):
        # Changing the human continuation alone cannot earn eligibility.
        x[7:, 1] = 18 + direction * 60
        self.assertTrue(clear_rotation(p, 6, 1, 2, 3))
      for player in (2, 3):
        for offset, gap in ((0, 59), (12, 44), (48, -50)):
          x[6 + offset, player] = 18 + side * gap
          self.assertFalse(clear_rotation(p, 6, 1, 2, 3))
          x[6 + offset, player] = x[5, player]
        x[54, player] = 18 + side * 45
        x[55, player] = 18
        self.assertTrue(clear_rotation(p, 6, 1, 2, 3))

  def test_clear_launch_checks_after_hitstun(self):
    p = np.zeros((60, 4), dtypes.gamestate_player_dtype())
    p['action_id'] = 38
    p['pos_y'] = 40
    gap = np.full(len(p), 65.)
    for side in (-1, 1):
      p['pos_x'] = side * 180
      self.assertTrue(clear_launch(p, 0, 15, 0, 80, gap))
      p['pos_x'][15, 0] = side * 181
      self.assertFalse(clear_launch(p, 0, 15, 0, 80, gap))
    p['pos_x'] = 130
    p['pos_y'][15, 0] = 39
    self.assertFalse(clear_launch(p, 0, 15, 0, 80, gap))
    p['pos_y'][15, 0] = 60
    p['pos_y'][45, 0] = 29
    self.assertFalse(clear_launch(p, 0, 15, 0, 80, gap))
    p['pos_y'][45, 0] = 30
    gap[35] = 66
    self.assertFalse(clear_launch(p, 0, 15, 0, 80, gap))
    gap[35] = 65
    p['action_id'][22, 0] = 1
    self.assertFalse(clear_launch(p, 0, 15, 0, 80, gap))
    self.assertTrue(clear_launch(p, 0, 15, 1, 80, gap))

  def test_clear_rotation_needs_a_choice(self):
    p = np.zeros((60, 4), dtypes.gamestate_player_dtype())
    p['pos_x'][:] = [-25, 0, 60, 70]
    p['action_id'] = 14
    self.assertFalse(clear_rotation(p[:54], 6, 1, 2, 3))
    self.assertFalse(clear_rotation(p, 5, 1, 2, 3))
    p['pos_x'][0, 1] = -7
    self.assertFalse(clear_rotation(p, 6, 1, 2, 3))
    p['pos_x'][0, 1] = 0
    p['pos_x'][5, 1] = 3
    self.assertFalse(clear_rotation(p, 6, 1, 2, 3))
    p['pos_x'][5, 1] = 0
    for action in (20, 21, 43):
      p['action_id'][6, 1] = action
      self.assertFalse(clear_rotation(p, 6, 1, 2, 3))
    p['action_id'][6:25, 1] = 60
    self.assertFalse(clear_rotation(p, 6, 1, 2, 3))
    p['action_id'][24, 1] = 14
    self.assertTrue(clear_rotation(p, 6, 1, 2, 3))

  def test_activity_before_handoff(self):
    a = np.full((61, 2), 14)
    a[-8:-3] = (20, 178)
    a[-3:] = (24, 179)
    self.assertFalse(active_fight(a))
    a[:53] = (20, 178)
    a[12:28] = (24, 179)
    self.assertTrue(active_fight(a))
    a[28:40, 1] = 14
    self.assertFalse(active_fight(a))

  def test_config(self):
    with self.assertRaises(ValueError):
      Scenario(type='target_switch')
    spec = Scenario(type='target_switch', bank='example.zip')
    self.assertEqual(spec.policies, ('main',) * 4)
    layout = Layout.allocate([spec], num_envs=3)
    self.assertEqual(set(layout.agent_indices), {'main'})
    np.testing.assert_array_equal(layout.agent_indices['main'], np.arange(12))
    self.assertEqual(spec.reward, {})
    self.assertTrue(spec.replay_inputs)

  def test_training_layout_keeps_live_horizon(self):
    spec = [
      Scenario(type='2v2', weight=9, policies=('main',) * 4),
      Scenario(type='target_switch', bank='example.zip', weight=1),
    ]
    actor = ActorConfig(num_envs=10, scenarios=serialize(spec))
    for _ in range(2):  # Launch and restored config
      layout = actor.build_layout()
      full, drill = layout.groups
      self.assertEqual(full.scenario.max_frames, actor.sim_max_game_frames)
      self.assertIsNone(drill.scenario.max_frames)
      self.assertEqual(drill.num_envs, 1)
      self.assertEqual(len(layout.agent_indices['main']), 40)
      actor.scenarios = serialize(g.scenario for g in layout.groups)

  def test_bank(self):
    with tempfile.TemporaryDirectory() as temp:
      path = Path(temp) / 'starts.zip'
      make_fixture_bank(path)
      bank = Bank(path)
      self.assertEqual(bank.starts, Bank.list_starts(path))
      self.addCleanup(bank.close)
      self.assertEqual(len(bank.starts), 7)
      self.assertEqual(len(set(r['tape'] for r in bank.starts)), 7)
      for evaluation in [True, False]:
        self.check_lanes(path, evaluation)

  def test_explicit_replay_clock_does_not_cut_short_live_play(self):
    with tempfile.TemporaryDirectory() as temp:
      path = Path(temp) / 'starts.zip'
      make_fixture_bank(path)
      controls = {i + 1: neutral_controllers(1) for i in range(4)}
      for limit in (-1, 0, 60):
        with self.subTest(limit=limit):
          e = SimBatchedEnvironment(
            1, players={i: dolphin.AI(melee.Character.FOX) for i in controls},
            scenario=Scenario(type='target_switch', bank=str(path)),
            action_delay=18, max_frame_id=limit, stop_after_game=True,
          )
          try:
            for t in range(68):
              obs = e._observation_frame
              expected = np.clip(obs['frame_id'] / limit, 0, 1) if limit > 0 else (
                -1 if limit < 0 else 1)
              np.testing.assert_allclose(obs['match_time'], expected)
              e.advance(controls)
            self.assertFalse(e.pop_completed_games())
            self.assertGreater(e._observation_frame['frame_id'][0], 60)
          finally:
            e.stop()

  def check_lanes(self, path, evaluation):
    n = 3
    spec = Scenario(type='target_switch', bank=str(path))
    pool = sorted(POOL)
    names = ','.join(f'{melee.Character(c).name}:profile{c}' for c in pool)
    match = Matchmaking.build(pool, [names] * 2, [['Mixed']] * 2)
    e = SimBatchedEnvironment(
      n,
      players={i + 1: dolphin.AI(melee.Character.FOX) for i in range(4)},
      scenario=spec,
      action_delay=18,
      frame_buffer_length=8,
      stop_after_game=evaluation,
      seed_offset=0,
      matchmaking=match,
    )
    try:
      rt = e._scenario
      raw = np.zeros(n * 4, REPLAY_DTYPE)
      controls = {i + 1: neutral_controllers(n) for i in range(4)}
      warmup = np.empty((68, n * 4), bool)
      events = np.empty((68, n * 4), FRAME_DTYPE)
      stock = np.empty((68, n * 4))
      episodes = 0
      start = []
      for t in range(414 if evaluation else 834):
        if rt.pos[0] == 60:
          self.assertEqual(t % 6, 0)
          start.append(t)
          np.testing.assert_array_equal(e._env.current_frame['slots'], rt.history[-1]['slots'])
          np.testing.assert_array_equal(e._assignments['character'], rt.characters)
          for lane, row in enumerate(rt.rows):
            self.assertEqual(row['partition'], 'evaluation' if evaluation else 'practice')
            for port, c in enumerate(row['chars']):
              self.assertEqual(match.names[e._assignments['name'][lane, port]], f'profile{c}')
        e.write_replay_inputs(replay_inputs(raw), None)
        np.testing.assert_array_equal(raw['forced'], np.tile(rt.pos < 42, 4))
        if t < len(warmup):
          resetting = np.full(n, t == 0)
          e.write_current_game(e.game_batch_buffers, resetting)
          # All four policy perspectives see the same uninterrupted clock.
          ids = rt.history[-1]['frame_id'] + t - 54
          expected = np.clip(ids.astype(np.float32) / MATCH_FRAMES, 0, 1)
          np.testing.assert_array_equal(e.game_batch_buffers.game.match_time, np.tile(expected, 4))
          np.testing.assert_array_equal(rt.history[-1]['match_time'], -1)
          np.testing.assert_array_equal(e._env.current_frame['match_time'], -1)
          stock[t] = e.game_batch_buffers.game.p0.stocks_left
          warmup[t] = raw['warmup']
          e.write_reward_data(events[t], resetting)
        e.advance(controls)
        results = e.pop_completed_games()
        if not results:
          continue
        episodes += 1
        self.assertEqual(len(results), n)
        self.assertTrue(all(r['frames'] == 360 for r in results))
        for result in results:
          lane = result['env_id']
          d = score_opening(rt.openings[lane], stage=rt.rows[lane]['stage'])
          self.assertEqual(result['decision'], d.label)
          self.assertEqual(result['motion'], d.approach)
          self.assertEqual(result['access'], d.joined)
          self.assertEqual(result['coverage'], d.coverage)
          self.assertEqual(result['success'], bool(d.joined))
        outcome = np.empty(n * 4, OUTCOME_DTYPE)
        rt.write_outcomes(outcome, np.zeros(n, bool), slice(0, n))
        self.assertTrue(outcome['truncated'].all())
        self.assertFalse(outcome['terminal'].any())
      resets = np.zeros_like(warmup)
      resets[0] = True
      fighter = SimpleNamespace(stocks_left=stock)
      data = SimpleNamespace(
        is_resetting=resets,
        reward_data=events,
        states=SimpleNamespace(p0=fighter, p1=fighter, is_teams=True),
      )
      masks = loss_weights(data, 18, warmup)
      for weights in masks:
        self.assertFalse(weights[:54].any())
        self.assertTrue((weights[54:-1] > 0).all())
      # Use the real actor packets for all four seats. A replay prefix cannot
      # earn coordination, even with the stall grace clock disabled.
      tr = Trajectory(
        data.states,
        (),
        (),
        (),
        resets,
        (),
        [],
        loss_weights=masks,
        reward_data=events,
        scenario_id=np.zeros_like(resets, dtype=np.uint32),
      )
      base = reward.RewardConfig(damage_ratio=0, stock_scale=0)
      cfg = reward.RewardConfig(damage_ratio=0, stock_scale=0, coordination_per_second=0.1)
      shaped = update_rewards(tr, cfg).rewards
      np.testing.assert_array_equal(shaped[:54], 0)
      self.assertTrue(np.any(shaped[54]))
      seats = shaped.reshape(len(shaped), 4, n)
      np.testing.assert_array_equal(seats[:, 0], seats[:, 3])
      np.testing.assert_array_equal(seats[:, 1], seats[:, 2])
      np.testing.assert_array_equal(seats[:, 0], -seats[:, 1])
      override = update_rewards(tr, base, [dict(coordination_per_second=0.1)]).rewards
      np.testing.assert_array_equal(override, shaped)
      np.testing.assert_array_equal(
        update_rewards(tr, cfg, [dict(coordination_per_second=0)]).rewards, 0
      )
      self.assertEqual(episodes, 1 if evaluation else 2)
      self.assertEqual(start, [54] if evaluation else [54, 474])
    finally:
      e.stop()
      self.assertIsNone(e._scenario.bank.archive.fp)
