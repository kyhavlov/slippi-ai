import multiprocessing as mp
from types import SimpleNamespace
import unittest

import melee
import numpy as np

from slippi_ai import dolphin, embed, reward, sim_env, utils
from slippi_ai.sim_env.layout import Layout, mix_counts, loss_weights
from slippi_ai.sim_env.endgames import EndgameBank, REPLAY_DTYPE, ReplayInputs, copy_controller, encode_selected, replay_inputs
from slippi_ai.sim_env.observations import build_trajectory_buffer
from slippi_ai.sim_env.matchmaking import Matchmaking
from slippi_ai.types import Game


class MixedLayoutTest(unittest.TestCase):
  def test_selected_controller_encoding_preserves_unselected_strided_values(self):
    rng = np.random.default_rng(17)
    raw = np.zeros((6, 8), REPLAY_DTYPE)[::2, ::2]
    source = replay_inputs(raw).future
    def fill(value):
      value[:] = rng.random(value.shape) if value.dtype.kind == 'f' else rng.integers(0, 2, value.shape)
    utils.map_nt(fill, source)
    embedding = embed.get_controller_embedding()
    full = embedding.from_state(source)
    for selected in (np.zeros(raw.shape, bool), np.ones(raw.shape, bool), rng.random(raw.shape) < .5):
      out = embedding.dummy(raw.shape)
      utils.map_nt(lambda value: value.fill(1), out)
      expected = utils.map_nt(lambda value: np.where(selected, value, 1), full)
      actual = encode_selected(embedding, source, selected, out)
      utils.map_nt(np.testing.assert_array_equal, actual, expected)

  def test_packed_metadata_has_writable_controller_views(self):
    raw = np.zeros((4, 3), REPLAY_DTYPE)
    views = replay_inputs(raw)
    views.warmup[0, 0] = True
    views.future.buttons.A[1, 1] = True
    self.assertTrue(raw['warmup'][0, 0])
    self.assertEqual(raw['future']['buttons']['A'][1, 1], 1)
    utils.map_nt(lambda x: self.assertTrue(np.shares_memory(raw, x)), views)

  def test_mode_weights_exclude_warmup_and_keep_stock_sharing_actions(self):
    layout = Layout([{p: dolphin.AI() for p in range(1, n + 1)}
                     for n in (2, 2, 3, 3, 4, 4)])
    game = build_trajectory_buffer(Game, layout.num_players, 6).time_major
    utils.map_nt(lambda x: x.fill(0), game)
    game.p0.stocks_left[:] = 1
    game.is_teams[:, 4:] = True
    game.p0.stocks_left[:, 10:12] = 0
    game.p1.stocks_left[:, 10] = 2  # Eligible to borrow; the next lane cannot.
    warmup = np.zeros((6, 18), bool)
    warmup[:3, 4:10] = True
    trajectory = SimpleNamespace(states=game, is_resetting=np.zeros((6, 18), bool))
    weights = loss_weights(trajectory, layout, slice(None), 2, warmup)
    self.assertTrue(np.all(weights.policy[:, 11] == 0))
    self.assertTrue(np.all(weights.policy[2:-1, 10] > 0))
    self.assertTrue(np.all(weights.value[warmup] == 0))
    self.assertTrue(np.all(weights.policy[warmup] == 0))
    for group in layout.groups:
      self.assertAlmostEqual(float(weights.policy[:, group.player_slice].sum()) / (3 * 18), 1/3)
      self.assertAlmostEqual(float(weights.value[:, group.player_slice].sum()) / (5 * 18), 1/3)

    order = np.random.default_rng(3).permutation(18)
    shuffled = SimpleNamespace(states=utils.map_nt(lambda x: x[:, order], game),
                               is_resetting=trajectory.is_resetting[:, order])
    shuffled_weights = loss_weights(shuffled, layout, order, 2, warmup[:, order])
    np.testing.assert_array_equal(shuffled_weights.policy, weights.policy[:, order])
    np.testing.assert_array_equal(shuffled_weights.value, weights.value[:, order])

  def test_worker_allocation_and_player_layout(self):
    self.assertEqual(mix_counts('1v1:2,2v1:1,2v2:2', 1280, 64, 2),
                     [(2, 512), (3, 256), (4, 512)])
    for mix in ('1v1:nan', '1v1:-1', '1v1:0', '1v1:1,1v1:2', '3v1:1'):
      with self.assertRaises(ValueError):
        mix_counts(mix, 1280, 64, 2)
    players = [{p: dolphin.AI() for p in range(1, n + 1)} for n in (2, 2, 3, 3, 4, 4)]
    layout = Layout(players)
    self.assertEqual(layout.num_players, 18)
    np.testing.assert_array_equal(layout.env_indices,
        [0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5])
    np.testing.assert_array_equal(layout.teams,
        [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0])

  def test_rewards_do_not_depend_on_other_modes_or_chunk_boundaries(self):
    game = build_trajectory_buffer(Game, 3, 6).time_major
    utils.map_nt(lambda x: x.fill(0), game)
    game.stage[:] = melee.Stage.BATTLEFIELD.value
    game.is_teams[:, 1:] = True
    for player in (game.p0, game.p1, game.p2, game.p3):
      player.action[:] = melee.Action.STANDING.value
    game.p0.stocks_left[:] = game.p2.stocks_left[:] = 1
    game.p1.stocks_left[:3, 2] = 1  # Teammate is eliminated midway.
    game.p3.stocks_left[:, 1:] = 1
    game.p0.percent[:] = np.arange(6)[:, None] * 10
    together = reward.compute_rewards(game)
    for lane in range(3):
      alone = reward.compute_rewards(utils.map_nt(lambda x: x[:, lane], game))
      np.testing.assert_allclose(together[:, lane], alone)
    chunks = [reward.compute_rewards(utils.map_nt(lambda x: x[s], game))
              for s in (slice(0, 4), slice(3, 6))]
    np.testing.assert_allclose(together, np.concatenate(chunks))


class MixedEnvironmentTest(unittest.TestCase):
  def test_endgame_restores_survivors_names_with_their_characters(self):
    config = Matchmaking.build((melee.Character.FOX,),
        ('ALL:Master Player,Cody',) * 2, ((), ()))
    bank = EndgameBank(mp.get_context('spawn'), 1, 32)
    source = sim_env.SimBatchedEnvironment(num_envs=1,
        players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)},
        stocks=1, matchmaking=config, endgame_bank=bank, frame_buffer_length=16)
    receiver = None
    try:
      controls = {p: sim_env.neutral_controllers(1) for p in range(1, 5)}
      controls[4].main_stick.x[:] = 1
      for _ in range(3000):
        source.advance(controls)
        if bank.stats()['admitted']:
          break
      self.assertEqual(bank.stats()['admitted'], 1)
      entry = bank.sample(np.random.default_rng(0))
      receiver = sim_env.SimBatchedEnvironment(num_envs=1,
          players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 4)},
          stocks=1, matchmaking=config, endgame_bank=bank, action_delay=21,
          frame_buffer_length=16)
      expected = entry.assignments[entry.sources[:3]]
      live = {p: sim_env.neutral_controllers(1) for p in range(1, 4)}
      for _ in range(40):
        np.testing.assert_array_equal(receiver._assignments[0], expected)
        self.assertFalse(receiver.advance(live).any())
      np.testing.assert_array_equal(receiver._matchmaker.live_names.sum(axis=(1, 2)), 1)
    finally:
      if receiver is not None:
        receiver.stop()
      source.stop()

  def test_fresh_three_player_percents_change_only_when_each_lane_resets(self):
    env = sim_env.SimBatchedEnvironment(num_envs=2,
        players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 4)},
        stocks=1, seed_offset=71, max_frame_id=0, frame_buffer_length=16)
    rngs = [np.random.default_rng(71 + i) for i in range(2)]
    def percents():
      return np.stack([env.current_state().gamestates[p].p0.percent
                       for p in range(1, 4)], axis=1)
    try:
      expected = np.stack([rng.integers(0, 101, 3) for rng in rngs])
      np.testing.assert_array_equal(percents(), expected)
      np.testing.assert_array_equal(env._env.current_frame['slots']['stocks'][:, :3], 1)
      for lane in (1, 1, 0):
        env.reset([lane])
        expected[lane] = rngs[lane].integers(0, 101, 3)
        np.testing.assert_array_equal(percents(), expected)
      controls = {p: sim_env.neutral_controllers(2) for p in range(1, 4)}
      for _ in range(123):
        self.assertFalse(env.advance(controls).any())
      np.testing.assert_array_equal(percents(), expected)
      self.assertTrue(env.advance(controls).all())
      expected = np.stack([rng.integers(0, 101, 3) for rng in rngs])
      np.testing.assert_array_equal(percents(), expected)
    finally:
      env.stop()

  def test_natural_endgame_restores_original_state_and_warms_without_stepping(self):
    for eliminated in (2, 4):
      with self.subTest(eliminated=eliminated):
        bank = EndgameBank(mp.get_context('spawn'), 1, 32)
        source = sim_env.SimBatchedEnvironment(
            num_envs=1, players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)},
            stocks=1, endgame_bank=bank, frame_buffer_length=16)
        receiver = None
        try:
          controls = {p: sim_env.neutral_controllers(1) for p in range(1, 5)}
          controls[eliminated].main_stick.x[:] = 1
          for _ in range(3000):
            source.advance(controls)
            if bank.stats()['admitted']:
              break
          self.assertEqual(bank.stats()['admitted'], 1)
          _, frames, recorded, sources, assignments, _ = bank.sample(np.random.default_rng(0))
          receiver = sim_env.SimBatchedEnvironment(
              num_envs=1, players={p: dolphin.AI(melee.Character.MARTH) for p in range(1, 4)},
              stocks=1, endgame_bank=bank, action_delay=3, frame_buffer_length=16)
          snapshot = source._env.current_frame.copy()
          np.testing.assert_array_equal(snapshot, receiver._env.current_frame)
          replay = build_trajectory_buffer(ReplayInputs, 3, 1).slots[0]
          live = {p: sim_env.neutral_controllers(1) for p in range(1, 4)}
          for age in range(bank.prefix):
            receiver.write_replay_inputs(replay)
            self.assertTrue(replay.warmup.all())
            np.testing.assert_array_equal(replay.forced, age + 3 < bank.prefix)
            self.assertEqual(receiver.current_state().gamestates[1].p0.character[0],
                             int(snapshot[0]['slots'][snapshot[0]['slots']['source_player'] == sources[0]][0]['char_id']))
            if age + 3 < bank.prefix:
              expected = sim_env.neutral_controllers(3)
              copy_controller(expected, recorded[age + 4]['players'][sources[:3]])
              utils.map_nt(np.testing.assert_array_equal, expected, replay.future)
            receiver.advance(live)
            np.testing.assert_array_equal(snapshot, receiver._env.current_frame)
          self.assertFalse(receiver._receiver.warmup.any())
          for _ in range(20):
            original_controls = {p: sim_env.neutral_controllers(1) for p in range(1, 5)}
            for logical, native in enumerate(sources[:3], 1):
              original_controls[int(native) + 1] = live[logical]
            source.advance(original_controls)
            receiver.advance(live)
            np.testing.assert_array_equal(source._env.current_frame, receiver._env.current_frame)
          np.testing.assert_array_equal(receiver._assignments['character'], melee.Character.FOX.value)
          # An empty bank sends the next reset back to this lane's fresh roster.
          bank.counts[0] = 0
          receiver.reset()
          np.testing.assert_array_equal(receiver._assignments['character'], melee.Character.MARTH.value)
          self.assertEqual(receiver.current_state().gamestates[1].p0.character[0],
                           melee.Character.MARTH.value)
        finally:
          if receiver is not None:
            receiver.stop()
          source.stop()

  def test_mixed_workers_match_separate_games_across_resets(self):
    players = [{p: dolphin.AI(melee.Character.FOX) for p in range(1, n + 1)}
               for n in (2, 2, 3, 3, 4, 4)]
    stages = [melee.Stage.BATTLEFIELD] * 6
    refs = []
    mixed = None
    try:
      for i in range(3):
        refs.append(sim_env.AsyncSimBatchedEnvironment(
            num_envs=2, players=players[2*i:2*i+2], stage=stages[2*i:2*i+2],
            stocks=1 if i == 1 else 4, seed_offset=17 + 2*i,
            frame_buffer_length=16, runahead=2, max_frame_id=1))
      mixed = sim_env.MultiprocessSimEnvironment(
          num_envs=6, inner_batch_size=2, players=players, stage=stages,
          stocks=[4, 4, 1, 1, 4, 4], seed_offset=17,
          frame_buffer_length=16, runahead=2, max_frame_id=1)
      controllers = sim_env.neutral_controllers(18)
      for _ in range(260):
        expected = utils.map_nt(lambda *xs: np.concatenate(xs), *[env.pop() for env in refs])
        actual = mixed.pop()
        utils.map_nt(np.testing.assert_array_equal, expected, actual)
        np.testing.assert_array_equal(mixed.team_pass_data,
                                      np.concatenate([env.team_pass_data for env in refs]))
        for group, env in zip(mixed.layout.groups, refs):
          env.push(utils.map_nt(lambda x: x[group.player_slice], controllers))
        mixed.push(controllers)
    finally:
      if mixed is not None:
        mixed.stop()
      for env in refs:
        env.stop()


if __name__ == '__main__':
  unittest.main()
