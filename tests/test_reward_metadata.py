import unittest
from types import SimpleNamespace

import numpy as np
from slippi_ai.msl import dtypes, reward as native_reward

from slippi_ai import reward, utils
from slippi_ai.evaluators import Trajectory
from slippi_ai.jax.rl.learner import update_rewards
from slippi_ai.sim_env.observations import (
    TEAM_IDS, build_trajectory_buffer, perspective_sources, write_reward_frames,
)
from slippi_ai.sim_env.env import SimBatchedEnvironment
from slippi_ai.types import Game


class RewardMetadataTest(unittest.TestCase):
  def test_needle_support_reaches_both_allies_from_each_port(self):
    frames = np.zeros((5, 4), native_reward.FRAME_DTYPE)
    frame = np.zeros(1, dtypes.gamestate_dtype())
    frame['stage_id'] = 32
    frame['is_teams'] = 1
    slots = frame['slots']
    slots['source_player'] = np.arange(4)
    slots['team_id'] = TEAM_IDS[4]
    slots['stocks'] = 4
    slots['present'] = 1
    slots['action_id'] = 14
    events = np.zeros((1, 4), native_reward.EVENT_DTYPE)
    write_reward_frames(frame, events, False, frames[0], 4, slice(0, 1))
    for source in range(4):
      events.fill(0)
      events['needle_support'][0, source] = 1
      write_reward_frames(frame, events, False, frames[source + 1], 4, slice(0, 1))
    t = Trajectory(states=(), name=(), actions=(), rewards=(), is_resetting=np.zeros((5, 4), bool),
        initial_state=(), delayed_actions=[], reward_data=frames)
    teams = np.array(TEAM_IDS[4])
    actual = update_rewards(t, reward.RewardConfig(needle_support_bonus=.02))
    np.testing.assert_allclose(actual.rewards, .01 * (teams[:, None] == teams[None, :]))

  def test_smash_costs_by_fighter_perspective_and_scenario(self):
    frames = np.zeros((4, 4), native_reward.FRAME_DTYPE)
    events = np.zeros((1, 4), native_reward.EVENT_DTYPE)
    frame = np.zeros(1, dtypes.gamestate_dtype())
    frame['stage_id'] = 32
    frame['is_teams'] = 1
    slots = frame['slots']
    slots['source_player'] = np.arange(4)
    slots['team_id'] = TEAM_IDS[4]
    slots['stocks'] = 4
    slots['present'] = 1
    slots['char_id'] = [9, 18, 7, 1]
    for i, actions in enumerate([[14]*4, [64, 60, 64, 60], [64, 60, 14, 14], [237, 80, 14, 14]]):
      slots['action_id'] = actions
      write_reward_frames(frame, events, False, frames[i], 4, slice(0, 1))
    markers = np.zeros(frames.shape, bool)
    t = Trajectory(states=(), name=(), actions=(), rewards=(), is_resetting=markers,
        initial_state=(), delayed_actions=[], reward_data=frames,
        scenario_id=np.ones(frames.shape, np.uint32))
    stats = native_reward.SmashCounters()
    settings = [{}, dict(peach_downsmash_penalty=.025, marth_fsmash_penalty=.015)]
    actual = update_rewards(t, reward.RewardConfig(), settings, smash_stats=stats)
    np.testing.assert_allclose(actual.rewards, np.outer([-.005, 0, .0125], [1, -1, -1, 1]),
                               atol=1e-8)
    self.assertEqual([(c.frames, c.entries, c.refunds) for c in stats], [(3, 1, 1), (3, 1, 0)])
    self.assertAlmostEqual(stats[0].cost, 0)
    self.assertAlmostEqual(stats[1].cost, .0075)
    np.testing.assert_array_equal(update_rewards(t, reward.RewardConfig(), settings[::-1]).rewards, 0)

  def test_native_perspectives_preserve_fractional_damage_and_events(self):
    for count in (2, 3, 4):
      with self.subTest(players=count):
        frame = np.zeros(2, dtypes.gamestate_dtype())
        frame['slots']['source_player'] = 255
        frame['stage_id'] = [32, 8]
        frame['is_teams'] = count != 2
        slots = frame['slots'][:, :count]
        slots['source_player'] = np.arange(count)
        slots['present'] = 1
        slots['stocks'] = 4
        slots['action_id'] = 14
        slots['percent'] = np.arange(count) + .75
        slots['team_id'] = TEAM_IDS[count]
        events = np.zeros((2, 4), native_reward.EVENT_DTYPE)
        events['handoff_damage'] = np.arange(4) + .25
        events['offstage_teammate_damage'] = np.arange(4) + .5
        events['offstage_teammate_hits'] = np.arange(4) + 1
        events['rest_wake_damage'] = np.arange(4) + .75
        events['teammate_help_hits'] = np.arange(4) + 2
        events['rest_wakes'] = np.arange(4)
        out = np.empty(2 * count, native_reward.FRAME_DTYPE)
        write_reward_frames(frame, events, [False, True], out, count, slice(0, 2))
        for source in range(count):
          rows = out[source * 2:source * 2 + 2]
          np.testing.assert_array_equal(rows['is_resetting'], [0, 1])
          self.assertAlmostEqual(float(rows['edge_x'][0]), 88.47355, places=4)
          self.assertAlmostEqual(float(rows['edge_x'][1]), 58.907848, places=4)
          for slot, identity in enumerate(perspective_sources(source, count)):
            player = rows['players'][:, slot]
            if identity is None:
              np.testing.assert_array_equal(player['stocks'], 0)
            else:
              np.testing.assert_array_equal(player['percent'], identity + .75)
              np.testing.assert_array_equal(player['handoff_damage'], identity + .25)
              np.testing.assert_array_equal(player['offstage_teammate_damage'], identity + .5)
              np.testing.assert_array_equal(player['offstage_teammate_hits'], identity + 1)
              for field in ('rest_wake_damage', 'rest_wakes', 'teammate_help_hits'):
                np.testing.assert_array_equal(player[field], events[field][:, identity])
              np.testing.assert_array_equal(player['team'], slot // 2)

  def test_worker_shard_does_not_touch_other_lanes(self):
    frame = np.zeros(2, dtypes.gamestate_dtype())
    frame['stage_id'] = 32
    frame['is_teams'] = 1
    frame['slots']['source_player'] = np.arange(4)
    frame['slots']['present'] = 1
    frame['slots']['stocks'] = 4
    frame['slots']['action_id'] = 14
    out = np.zeros(24, native_reward.FRAME_DTYPE)
    out['edge_x'] = -123
    write_reward_frames(frame, np.zeros((2, 4), native_reward.EVENT_DTYPE),
                        np.zeros(2, bool), out, 4, slice(2, 4))
    edges = out['edge_x'].reshape(4, 6)
    np.testing.assert_array_equal(edges[:, [0, 1, 4, 5]], -123)
    np.testing.assert_allclose(edges[:, 2:4], 88.47355)

  def test_learner_uses_native_precision_and_discards_host_packet(self):
    game = build_trajectory_buffer(Game, 1, 2).time_major
    utils.map_nt(lambda x: x.fill(0), game)
    for player in (game.p0, game.p2):
      player.stocks_left[:] = 4
      player.action[:] = 14
    game.p2.percent[1] = 1
    packet = reward.reward_frames(game)
    packet['players']['percent'][1, :, 2] = 1.75
    packet['players']['handoff_damage'][1, :, 2] = 1.75
    trajectory = Trajectory(
        states=game, name=np.zeros((2, 1), np.int32), actions=(),
        rewards=np.zeros((1, 1), np.float32), is_resetting=np.zeros((2, 1), bool),
        initial_state=(), delayed_actions=[], reward_data=packet)
    updated = update_rewards(trajectory, reward.RewardConfig())
    np.testing.assert_allclose(updated.rewards, [[.035]])
    self.assertEqual(updated.reward_data, ())
    np.testing.assert_array_equal(game.p2.percent, [[0], [1]])

  def test_native_and_recorded_inputs_share_kernel(self):
    game = build_trajectory_buffer(Game, 2, 3).time_major
    utils.map_nt(lambda x: x.fill(0), game)
    for player in (game.p0, game.p1, game.p2, game.p3):
      player.stocks_left[:] = 4
      player.action[:] = 14
    game.stage[:] = 25
    game.is_teams[:] = True
    game.p2.percent[:, 0] = [0, 20, 30]
    game.p0.percent[:, 1] = [0, 10, 20]
    packet = reward.reward_frames(game)
    np.testing.assert_array_equal(native_reward.compute(packet), reward.compute_rewards(game))
    game.p0.stocks_left[:, 1] = [2, 2, 1]
    game.p1.stocks_left[:, 1] = 0
    game.p0.percent[:, 1] = 200
    game.p0.action[-1, 1] = 0
    packet = reward.reward_frames(game)
    native = native_reward.compute(packet)
    np.testing.assert_array_equal(native, reward.compute_rewards(game))
    self.assertEqual(native[-1, 1], -.5)

  def test_learner_applies_offstage_teammate_bonus_from_host_events(self):
    game = build_trajectory_buffer(Game, 1, 2).time_major
    utils.map_nt(lambda x: x.fill(0), game)
    game.is_teams[:] = True
    for player in (game.p0, game.p1, game.p2, game.p3):
      player.stocks_left[:] = 4
      player.action[:] = 14
    packet = reward.reward_frames(game)
    packet['players']['percent'][1, :, 1] = 6
    packet['players']['offstage_teammate_damage'][1, :, 1] = 6
    packet['players']['offstage_teammate_hits'][1, :, 0] = 2
    packet['players']['teammate_help_hits'][1, :, 0] = 2
    trajectory = Trajectory(
        states=game, name=np.zeros((2, 1), np.int32), actions=(),
        rewards=np.zeros((1, 1), np.float32), is_resetting=np.zeros((2, 1), bool),
        initial_state=(), delayed_actions=[], reward_data=packet)
    updated = update_rewards(trajectory, reward.RewardConfig(teammate_hit_discount=10))
    np.testing.assert_allclose(updated.rewards, [[.07]], atol=1e-8)
    self.assertEqual(updated.reward_data, ())
    np.testing.assert_array_equal(game.p1.percent, 0)

  def test_restored_2v1_remaps_events_and_clears_warmup(self):
    frame = np.zeros(2, dtypes.gamestate_dtype())
    frame['stage_id'] = 32
    frame['is_teams'] = 1
    frame['slots']['source_player'] = np.arange(4)
    frame['slots']['present'][:, :3] = 1
    frame['slots']['stocks'][:, :3] = 1
    frame['slots']['action_id'] = 14
    events = np.zeros((1, 2, 4), native_reward.EVENT_DTYPE)
    events['handoff_damage'] = np.arange(4) + .25
    events['offstage_teammate_damage'] = np.arange(4) + .5
    events['offstage_teammate_hits'] = np.arange(4) + 1
    events['rest_wake_damage'] = np.arange(4) + .75
    events['teammate_help_hits'] = np.arange(4) + 2
    events['rest_wakes'] = np.arange(4)
    sources = np.array([[2, 0, 3, 1], [1, 3, 0, 2]])
    env = object.__new__(SimBatchedEnvironment)
    env._num_envs, env._num_players = 2, 3
    env._observation_frame = frame
    env._env = SimpleNamespace(t=1, buffers=SimpleNamespace(reward_events=events))
    from slippi_ai.sim_env.scenario_runtime import Endgame
    env._scenario = object.__new__(Endgame)
    env._scenario.owner = env
    env._scenario.bank = SimpleNamespace(prefix=128)
    env._scenario.receiver = SimpleNamespace(sources=sources, age=np.array([128, 129]),
                                     bank=SimpleNamespace(prefix=128))
    output = np.empty(6, native_reward.FRAME_DTYPE)
    env.write_reward_data(output, np.zeros(2, bool))
    rows = output.reshape(3, 2)
    for source in range(3):
      for index, observed in enumerate(perspective_sources(source, 3)):
        observed = 3 if observed is None else observed
        for field in native_reward.EVENT_DTYPE.names:
          self.assertEqual(rows['players'][field][source, 0, index], 0)
          self.assertEqual(rows['players'][field][source, 1, index],
                           events[field][0, 1, sources[1, observed]])
    # Remapping/masking must not overwrite the native producer's frame.
    np.testing.assert_array_equal(events['offstage_teammate_hits'][0], [[1, 2, 3, 4]] * 2)

  def test_learner_rest_wake_credit_is_viewpoint_specific(self):
    game = build_trajectory_buffer(Game, 2, 2).time_major
    utils.map_nt(lambda x: x.fill(0), game)
    game.is_teams[:] = True
    for player in (game.p0, game.p1, game.p2, game.p3):
      player.stocks_left[:] = 1
      player.action[:] = 14
    packet = reward.reward_frames(game)
    # Same two teammates, viewed first by the waker and then by Puff.
    packet['players']['percent'][1, 0, 1] = 2
    packet['players']['rest_wake_damage'][1, 0, 1] = 2
    packet['players']['teammate_help_hits'][1, 0, 0] = 1
    packet['players'][..., 1, :] = packet['players'][..., 0, [1, 0, 2, 3]]
    trajectory = Trajectory(states=game, name=np.zeros((2, 2), np.int32), actions=(),
        rewards=np.zeros((1, 2), np.float32), is_resetting=np.zeros((2, 2), bool),
        initial_state=(), delayed_actions=[], reward_data=packet)
    updated = update_rewards(trajectory, reward.RewardConfig(teammate_hit_discount=10))
    np.testing.assert_allclose(updated.rewards, [[.04, -.01]])
    self.assertEqual(updated.reward_data, ())


if __name__ == '__main__':
  unittest.main()
