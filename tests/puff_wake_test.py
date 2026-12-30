"""Generated Puff practice: live inputs for four, credit for the helper only."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from slippi_ai import reward
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env.experimental import puff_wake as wake
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.replay_runtime import ReplayPractice
from slippi_ai.sim_env.scenarios import Scenario, parse, serialize
from tests.practice_rewards_test import _frames, _trajectory


class PuffWakeTest(unittest.TestCase):
  def test_opening_motion_and_opposite_ledge(self):
    # A template must be judged by actual transitions, including what the
    # helper observed 18 frames before the handoff.
    from scripts.experimental import generate_puff_wake as gen
    from melee_sim import dtypes

    p = np.zeros((gen.LENGTH + 1, 4), dtypes.gamestate_dtype()['slots'].base)
    victim, helper, puff, opponent = p.T
    p['action_id'] = 20
    helper['pos_x'] = np.linspace(-20, 28, len(p))
    victim['action_id'][:10] = 85
    victim['action_id'][10:] = 4
    victim['hitstun'][:10] = 10
    victim['pos_y'][:10] = np.arange(10, 0, -1)
    victim['percent'][10:] = 28
    victim['hitlag'][10] = 7
    puff['hitlag'][10] = 7
    puff['action_id'][10:] = next(iter(wake.PUFF_REST))
    puff['on_ground'] = 1
    puff['pos_x'] = 50
    opponent['action_id'] = 27
    opponent['pos_x'] = np.linspace(-145, -100, len(p))
    opponent['pos_y'] = 10

    def check():
      return gen.valid(p, [0] * 4, 0, 32, 10, True)

    self.assertIsNone(check())
    victim['hitstun'][9] = 0
    self.assertEqual(check(), 'not_falling')
    victim['hitstun'][9] = 1
    helper['action_id'][20:26] = 14
    self.assertEqual(check(), 'idle')
    helper['action_id'][20:26] = 20
    helper['pos_x'][-19] = -30
    self.assertEqual(check(), 'edgeguard')
    helper['pos_x'][-19] = 10
    opponent['pos_x'][-1] = -120
    self.assertEqual(check(), 'bad_return')
    opponent['pos_x'][-1] = -100
    self.assertIsNone(check())

  def follow_fixture(self, n=1, evaluation=False):
    from melee_sim import dtypes

    slots = np.zeros(n, dtypes.gamestate_dtype())['slots']
    slots['action_id'] = 14
    slots['char_id'] = [1, 18, 15, 22]
    slots['stocks'] = 4
    slots['pos_x'] = [-65, -10, 10, 65]
    slots['on_ground'] = 1
    env = object.__new__(wake.PuffWake)
    env.owner = SimpleNamespace(_stop_after_game=evaluation)
    env.n, env.players = n, 4
    env.configure_scores()
    ids = np.arange(n)
    env.scores.reset(ids, [dict(name='rest', stage=32)] * n, slots, np.zeros((n, 4), np.uint8))
    env.follow.reset(ids, slots)
    return env.follow, slots

  def test_four_distances_and_role_order(self):
    follow, slots = self.follow_fixture(6)
    # Equality qualifies. Each of the four distances can independently veto a cut.
    slots['pos_x'][1:5] = [
      [-64, -10, 10, 65], [64, -10, 10, 65],
      [-65, -10, 10, -64], [-65, -10, 10, 64],
    ]
    slots['pos_x'][5, 0] = -43
    slots['pos_y'][5, 0] = 44  # 33, 44, 55
    for _ in range(3):
      self.assertFalse(follow.advance(slots, np.ones(6, bool)).any())
    np.testing.assert_array_equal(
      follow.advance(slots, np.ones(6, bool)), [True, False, False, False, False, True]
    )
    self.assertTrue(follow.result(0)['safe_cut'])
    follow.reset(np.array([0]), slots)
    self.assertFalse(follow.result(0)['safe_cut'])
    self.assertEqual(follow.helper_ground[0], 0)
    self.assertEqual(follow.helper_ground[1], 4)

  def test_same_frame_after_waking(self):
    follow, slots = self.follow_fixture()
    step = lambda: follow.advance(slots, np.ones(1, bool))[0]
    slots['action_id'][0, 2] = next(iter(wake.PUFF_REST))
    for _ in range(5):
      self.assertFalse(step())
    slots['action_id'][0, 2] = 14
    slots['state_flags'][0, 1, 3] = 2  # Helper in hitstun.
    self.assertFalse(step())
    self.assertGreater(follow.safe[0], 0)
    slots['state_flags'][0, 1, 3] = 0
    slots['hitlag'][0, 2] = 1  # Old Puff safety no longer qualifies.
    for _ in range(5):
      self.assertFalse(step())
    slots['hitlag'][0, 2] = 0
    for _ in range(3):
      self.assertFalse(step())
    self.assertTrue(step())

  def test_no_cut_after_stock_loss_or_during_another_rest(self):
    follow, slots = self.follow_fixture(3)
    slots['stocks'][0, 1] -= 1
    slots['action_id'][1, 2] = 4
    slots['char_id'][2, 1] = 15
    slots['action_id'][2, 1] = next(iter(wake.PUFF_REST))
    for _ in range(60):
      self.assertFalse(follow.advance(slots, np.ones(3, bool)).any())
    np.testing.assert_array_equal(follow.advance(slots, np.ones(3, bool)), [False, True, False])
    self.assertFalse(follow.safe_cut.any())

  def test_early_training_diagnostic_and_unchanged_evaluation(self):
    from slippi_ai.sim_env.replay_runtime import wake_at_cut

    follow, slots = self.follow_fixture()
    for _ in range(4):
      end = follow.advance(slots, np.ones(1, bool))
    self.assertTrue(end[0])
    event = dict(follow.result(0), contact=1, recovered=4, lost=0, escaped=0)
    self.assertTrue(wake_at_cut(event))
    for override in (dict(contact=0), dict(lost=3), dict(safe_cut=False)):
      self.assertFalse(wake_at_cut({**event, **override}))
    evaluation, slots = self.follow_fixture(evaluation=True)
    for _ in range(63):
      self.assertFalse(evaluation.advance(slots, np.ones(1, bool))[0])
    self.assertTrue(evaluation.advance(slots, np.ones(1, bool))[0])
    self.assertNotIn('safe_cut', evaluation.result(0))


  def test_actor_layout_keeps_drill_deadline(self):
    from slippi_ai.jax.rl.run_lib import ActorConfig

    specs = (Scenario(type='2v2'), Scenario(type='puff_wake', bank='practice.zip'))
    config = ActorConfig(num_envs=2, scenarios=serialize(specs))
    normal, puff = config.build_layout().groups
    self.assertEqual(normal.scenario.max_frames, 28800)
    self.assertIsNone(puff.scenario.max_frames)
    self.assertEqual(puff.scenario.wake_bonus, 0.1)
    self.assertEqual(puff.scenario.learning_players, 1)
    self.assertEqual(normal.scenario.learning_players, normal.scenario.policies.count('main'))

  def test_roles_and_config(self):
    spec = Scenario(type='puff_wake', bank='openings.zip')
    self.assertEqual(spec.policies, ('main',) * 4)
    self.assertEqual(parse(serialize((spec,))), (spec,))
    roles, bonus = wake.training_roles(Layout([Scenario(), spec], [1, 2]))
    np.testing.assert_array_equal(roles, [1, 1, 0, 0, 1, 1, 0, 0, 0, 0])
    np.testing.assert_allclose(bonus, [0, 0, 0, 0, 0.1, 0.1, 0, 0, 0, 0])
    for kw in ({'wake_bonus': -1}, {'policies': ('teacher', 'main', 'main', 'teacher')}):
      with self.assertRaises(ValueError):
        Scenario(type='puff_wake', bank='openings.zip', **kw)
    for kind in ('1v1', 'combo', 'target_switch'):
      with self.assertRaisesRegex(ValueError, 'wake_bonus'):
        Scenario(type=kind, wake_bonus=0.05)
    for value in (-1, np.inf, np.nan):
      with self.assertRaisesRegex(ValueError, 'Wake bonus'):
        Scenario(type='2v2', wake_bonus=value)

  def test_normal_matches_keep_all_losses_and_credit_only_learning_helpers(self):
    specs = (Scenario(type='2v2', name='old'),
             Scenario(type='2v2', name='pool', wake_bonus=.1),
             Scenario(type='2v2', policies=('main',)*4, wake_bonus=.05),
             Scenario(type='puff_wake', bank='practice.zip', wake_bonus=0))
    layout = Layout(parse(serialize(specs)), [1, 2, 1, 1])
    learn, credit = wake.training_roles(layout)
    np.testing.assert_array_equal(learn, [True]*16 + [False, True, False, False])
    np.testing.assert_allclose(credit, [0]*4 + [.1, .1, 0, 0, 0, 0, .1, .1] + [.05]*4 + [0]*4)
    np.testing.assert_array_equal(credit[layout.agent_indices['opponent']], 0)

  def test_real_doubles_wakes_all_ports_reach_learner_without_damage_reward(self):
    from slippi_ai import msl
    from slippi_ai.msl import scenarios
    from slippi_ai.sim_env.observations import TEAM_IDS, write_reward_frames

    # Four ordinary FD games. Each Fox dashes in to hit a resting teammate.
    spec = Scenario(type='2v2', policies=('main',)*4, wake_bonus=.1)
    _, maximum = wake.training_roles(Layout([spec], [4]))
    with msl.EnvBatch(4, length=252, num_players=4) as batch:
      batch.configure_matches([msl.MatchConfig(
          seed=44, stage=32, stocks=4, is_teams=True, friendly_fire=True,
          players=tuple(msl.PlayerConfig(character=15 if port == 3-helper else 1, team_id=team)
                        for port, team in enumerate(TEAM_IDS[4]))) for helper in range(4)])
      scenarios.configure(batch)
      batch.reset_all()
      for port in range(4):
        msl.write_controller(batch.action_view, msl.neutral_controller(), port)
      pads = batch.action_view['players']
      for helper in range(4):
        pads['buttons']['B'][161, helper, 3-helper] = 1
        pads['main_stick_y'][158:163, helper, 3-helper] = 0.
        pads['main_stick_x'][190:200, helper, helper] = float(helper in (0, 2))
        pads['buttons']['A'][200, helper, helper] = 1
      for _ in range(63):
        batch.step_window(4)
      frames = _frames(85, 16)
      events = batch.buffers.reward_events
      np.testing.assert_array_equal(events['rest_wakes'].sum(axis=0), np.eye(4))
      for i in range(85):
        write_reward_frames(batch.gamestate_view[168+i], events[167+i], False, frames[i],
                            4, slice(0, 4))
      expected = np.zeros((84, 16), np.float32)
      t, game, helper = np.nonzero(events['rest_wakes'])
      expected[t-168, helper*4 + game] = .05
    tr = _trajectory(frames, np.zeros(frames.shape, bool))
    bonus = wake.credit_frames(frames, maximum, np.ones_like(expected))
    for ratio in (0, .01):
      cfg = reward.RewardConfig(damage_ratio=ratio)
      old = learner.update_rewards(tr, cfg)
      new = learner.update_rewards(tr._replace(practice_credit=bonus), cfg)
      np.testing.assert_allclose(new.rewards - old.rewards, expected, atol=1e-7)
    # Two consecutive learner buffers overlap by one observation. A hit
    # at the boundary must pay exactly once.
    cut = int(t[0]-168)+1
    first = wake.credit_frames(frames[:cut+1], maximum, np.ones_like(expected[:cut]))
    second = wake.credit_frames(frames[cut:], maximum, np.ones_like(expected[cut:]))
    np.testing.assert_array_equal(np.concatenate([first, second]), bonus)

  def test_wake_damage_scaling(self):
    peak = Scenario(type='puff_wake', bank='openings.zip').wake_bonus
    damage = np.array([2, 10, 11, 12.5, 14, 15, 30])
    np.testing.assert_allclose(
      wake.wake_credit(damage, peak), [0.1, 0.1, 0.09, 0.075, 0.06, 0.05, 0.05]
    )
    self.assertEqual(wake.wake_credit(5, 0), 0)

  def test_late_wake_pays_like_early_wake(self):
    frames = _frames(211, 3)
    helper, puff = frames['players'][:, :, 0], frames['players'][:, :, 1]
    puff['character'] = 15
    # Two identical hits at different times and a natural wake with no hit.
    for col, end in enumerate((10, 210, 210)):
      puff['action'][:end, col] = next(iter(wake.PUFF_REST))
      if col != 2:
        helper['rest_wakes'][end, col] = 1
        puff['rest_wake_damage'][end, col] = 5
    result = wake.credit_frames(frames, np.full(3, 0.1), np.ones((210, 3)))
    expected = np.zeros_like(result)
    expected[9, 0] = expected[209, 1] = 0.1
    np.testing.assert_allclose(result, expected)

  def test_first_exit_only(self):
    env = object.__new__(wake.PuffWake)
    env.follow = SimpleNamespace(trigger=np.array([0, 10, 12]), frames=np.array([0, 10, 100]))
    events = np.ones((3, 4), [('rest_wakes', np.uint32)])
    with patch.object(ReplayPractice, 'reward_events', return_value=events):
      np.testing.assert_array_equal(env.reward_events()['rest_wakes'][:, 1], [0, 1, 0])

  def test_simultaneous_and_subsequent_hits(self):
    env = object.__new__(wake.PuffWake)
    env.follow = SimpleNamespace(trigger=np.array([0, 0, 12]))
    prev = np.zeros((3, 4), [('action_id', np.uint16)])
    prev['action_id'][:, 2] = next(iter(wake.PUFF_REST))
    env.scores = SimpleNamespace(prev=prev)
    events = np.ones((3, 4), [('rest_wakes', np.uint32)])
    events['rest_wakes'][0, 1] = 0
    sources = np.ones((3, 4), np.uint8)
    with (
      patch.object(ReplayPractice, 'reward_events', return_value=events),
      patch.object(ReplayPractice, 'scoring_contacts', return_value=(sources, None)),
    ):
      np.testing.assert_array_equal(env.scoring_contacts()[0][:, 2], [255, 1, 255])

  def test_reward_alignment(self):
    frames = _frames(2, 9)
    ply = frames['players']
    ply['character'][:, :, 1] = 15
    ply['action'][0, :, 1] = next(iter(wake.PUFF_REST))
    ply['rest_wakes'][1, :, 0] = 1
    ply['rest_wake_damage'][1, :, 1] = [3, 15, 30, 3, 3, 3, 3, 3, 3]
    ply['rest_wakes'][1, 4, 0] = 0
    frames['is_resetting'][1, 5] = 1
    ply['action'][0, 6, 1] = 14
    live = np.ones((1, 9))
    live[0, 7] = 0
    maximum = np.full(9, 0.1)
    maximum[8] = 0
    result = wake.credit_frames(frames, maximum, live)
    np.testing.assert_allclose(result, [[0.1, 0.05, 0.05, 0.1, 0, 0, 0, 0, 0]])

  def test_stocks_and_scenario_overrides(self):
    frames = _frames(2, 3)
    tr = _trajectory(frames, np.zeros(frames.shape, bool), np.array([[0, 1, 2]] * 2, np.uint32))
    tr = tr._replace(practice_credit=np.array([[0.05, 0.02, 0]], np.float32))
    out = learner.update_rewards(
      tr,
      reward.RewardConfig(stock_scale=1.5),
      scenario_rewards=({}, {'doubles_scale': 0.25, 'stock_scale': 2}, {}),
      combo_scenarios=(False, False, True),
    )
    np.testing.assert_allclose(out.rewards, [[0.0375, 0.005, 0]])
    np.testing.assert_array_equal(out.combo_rewards, 0)
    self.assertEqual(out.practice_credit, ())
