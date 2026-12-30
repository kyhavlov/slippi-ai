import multiprocessing as mp
from types import SimpleNamespace
import unittest
from unittest import mock

import melee
import numpy as np

from slippi_ai.sim_env.scenarios import Scenario, Capture

from slippi_ai import dolphin, embed, reward, sim_env, utils
from slippi_ai.sim_env.layout import Layout, loss_weights
from slippi_ai.sim_env.endgames import EndgameBank, REPLAY_DTYPE, ReplayInputs, copy_controller, encode_selected, replay_inputs
from slippi_ai.sim_env.observations import GameBatch, GameBatchBuffer, build_trajectory_buffer
from slippi_ai.sim_env.matchmaking import Matchmaking
from slippi_ai.types import Game


class MixedLayoutTest(unittest.TestCase):
  def test_checkpoint_requires_stored_observations(self):
    from slippi_ai.sim_env.observations import validate_checkpoint_observations

    config = {'embed': {'player': {'with_stored_fighter_state': True}}}
    with mock.patch('melee_sim.dtypes.gamestate_player_dtype') as dtype:
      dtype.return_value = np.dtype([('present', 'u1')])
      validate_checkpoint_observations({})
      with self.assertRaisesRegex(ValueError, 'stored fighter state'):
        validate_checkpoint_observations(config)
      dtype.return_value = np.dtype([('stored', 'V8')])
      validate_checkpoint_observations(config)

  def test_native_practice_outcomes_once_per_lane(self):
    from slippi_ai.msl.reward import FRAME_DTYPE
    from slippi_ai.sim_env.observations import OUTCOME_DTYPE, TEAM_IDS
    from slippi_ai.sim_env.scenarios import NATIVE_OBJECTIVE_TEAMS

    n = 12
    for kind, team in NATIVE_OBJECTIVE_TEAMS.items():
      spec = Scenario(type=kind)
      p = spec.num_players
      with self.subTest(kind=kind):
        env = sim_env.SimBatchedEnvironment(
            n, scenario=spec, frame_buffer_length=8,
            stage=melee.Stage.BATTLEFIELD, seed_offset=413, action_delay=18,
            stop_after_game=True, collect_combat_stats=True,
            players={i + 1: dolphin.AI(melee.Character.FOX) for i in range(p)})
        self.addCleanup(env.stop)
        controls = {i + 1: sim_env.neutral_controllers(n) for i in range(p)}
        outcomes = np.empty(n * p, OUTCOME_DTYPE)
        events = np.empty(n * p, FRAME_DTYPE)
        seen = set()
        for t in range(360):
          reset = env.advance(controls)
          env.write_outcomes(outcomes, reset)
          env.write_reward_data(events, reset)
          if t < 18:
            self.assertTrue(events['practice_forced'].all())
          for row in env.pop_completed_games():
            lane = row['env_id']
            self.assertNotIn(lane, seen)
            seen.add(lane)
            self.assertFalse(row['success'])
            self.assertTrue(outcomes['terminal'][lane::n].all())
            np.testing.assert_array_equal(outcomes['result'][lane::n],
                                          np.asarray(TEAM_IDS[p]) != team)
          if len(seen) == n:
            break
        self.assertEqual(len(seen), n)

  def test_late_worker_preserves_published_player_rows(self):
    for ports in (2, 3, 4):
      batch = build_trajectory_buffer(GameBatch, 4 * ports, 1).slots[0]
      GameBatchBuffer(batch, ports, env_slice=slice(0, 2))
      first = np.tile([True, True, False, False], ports)
      players = (batch.game.p0, batch.game.p1, batch.game.p2, batch.game.p3)
      for player in players:
        player.stocks_left[first] = 4
        player.shield_strength[first] = 23
      GameBatchBuffer(batch, ports, env_slice=slice(2, 4))
      for player in players:
        np.testing.assert_array_equal(player.stocks_left, np.where(first, 4, 0))
        np.testing.assert_array_equal(player.shield_strength, np.where(first, 23, 60))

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

  def test_sample_weights_exclude_warmup_and_keep_stock_sharing_actions(self):
    layout = Layout.from_players([{p: dolphin.AI() for p in range(1, n + 1)}
                     for n in (2, 2, 3, 3, 4, 4)])
    game = build_trajectory_buffer(Game, layout.num_players, 6).time_major
    utils.map_nt(lambda x: x.fill(0), game)
    game.p0.stocks_left[:] = 1
    game.is_teams[:, 4:] = True
    game.p0.stocks_left[:, 10:12] = 0
    game.p1.stocks_left[:, 10] = 2  # Eligible to borrow; the next lane cannot.
    warmup = np.zeros((6, 18), bool)
    warmup[:3, 4:10] = True
    trajectory = SimpleNamespace(reward_data=(), states=game, is_resetting=np.zeros((6, 18), bool))
    weights = loss_weights(trajectory, 2, warmup)
    self.assertTrue(np.all(weights.policy[:, 11] == 0))
    self.assertTrue(np.all(weights.policy[2:-1, 10] > 0))
    self.assertTrue(np.all(weights.value[warmup] == 0))
    self.assertTrue(np.all(weights.policy[warmup] == 0))
    for weight, length in ((weights.policy, 3), (weights.value, 5)):
      self.assertEqual(len(np.unique(weight[weight > 0])), 1)
      self.assertAlmostEqual(float(weight.sum()) / (length * 18), 1, places=6)

    order = np.random.default_rng(3).permutation(18)
    shuffled = SimpleNamespace(reward_data=(), states=utils.map_nt(lambda x: x[:, order], game),
                               is_resetting=trajectory.is_resetting[:, order])
    shuffled_weights = loss_weights(shuffled, 2, warmup[:, order])
    np.testing.assert_array_equal(shuffled_weights.policy, weights.policy[:, order])
    np.testing.assert_array_equal(shuffled_weights.value, weights.value[:, order])

  def test_equal_environment_counts_give_doubles_twice_the_learning_weight(self):
    game = build_trajectory_buffer(Game, 6, 6).time_major
    utils.map_nt(lambda x: x.fill(0), game)
    game.p0.stocks_left[:] = 1
    trajectory = SimpleNamespace(reward_data=(), states=game, is_resetting=np.zeros((6, 6), bool))
    weights = loss_weights(trajectory, 2)
    for weight in weights:
      self.assertEqual(weight[:, 2:].sum(), 2 * weight[:, :2].sum())

    # Uneven validity across microbatches must not rebalance scenarios.
    warmup = np.zeros((6, 6), bool)
    warmup[2:4, :2] = True
    weights = loss_weights(trajectory, 2, warmup)
    losses = np.arange(18, dtype=np.float32).reshape(3, 6)
    valid = weights.policy[2:-1] > 0
    weighted = losses * weights.policy[2:-1]
    expected = losses[valid].mean()
    for microbatch in (2, 3, 6):
      means = [weighted[:, i:i+microbatch].mean() for i in range(0, 6, microbatch)]
      self.assertAlmostEqual(float(np.mean(means)), float(expected), places=5)

  def test_no_eligible_samples_have_zero_weight(self):
    game = build_trajectory_buffer(Game, 6, 6).time_major
    utils.map_nt(lambda x: x.fill(0), game)
    trajectory = SimpleNamespace(reward_data=(), states=game, is_resetting=np.zeros((6, 6), bool))
    weights = loss_weights(trajectory, 2, np.ones((6, 6), bool))
    for weight in weights:
      self.assertTrue(np.isfinite(weight).all())
      self.assertFalse(weight.any())

  def test_rare_replay_scenario_uses_fractional_worker(self):
    layout = Layout.allocate([Scenario(type='2v2', weight=999),
                              Scenario(type='replay_2v2', bank='bank.zip',
                                       tasks=('grab_break_ko',), weight=1)], 2880, 72)
    self.assertEqual([g.num_envs for g in layout.groups], [2877, 3])
    self.assertEqual(layout.groups[1].scenario.policies,
                     ('opponent', 'main', 'main', 'opponent'))
    with self.assertRaises(ValueError):
      Scenario(type='replay_1v1', bank='bank.zip', tasks=('rest',))

  def test_worker_allocation_and_player_layout(self):
    layout = Layout.allocate([Scenario(type=t, weight=w) for t,w in
                              [('1v1',2), ('2v1',1), ('2v2',2)]], 1280, 64)
    self.assertEqual([(g.num_players, g.num_envs) for g in layout.groups],
                     [(2, 512), (3, 256), (4, 512)])
    for entries in ([dict(weight=float('nan'))], [dict(weight=-1)], [dict(weight=0)],
                    [dict(type='1v1'), dict(type='1v1')], [dict(type='3v1')]):
      with self.subTest(entries=entries), self.assertRaises(ValueError):
        Layout.allocate([Scenario(**entry) for entry in entries], 1280, 64)
    players = [{p: dolphin.AI() for p in range(1, n + 1)} for n in (2, 2, 3, 3, 4, 4)]
    layout = Layout.from_players(players)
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
        scenario=Scenario(type='2v2', name='source', stocks=1, capture=Capture(bank.capacity, bank.prefix)), matchmaking=config, endgame_bank=bank, frame_buffer_length=16)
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
          scenario=Scenario(type='2v1', source='source'), matchmaking=config, endgame_bank=bank, action_delay=21,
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
    references = [sim_env.SimBatchedEnvironment(num_envs=1,
        players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 4)},
        stocks=1, seed_offset=71+i, max_frame_id=0) for i in range(2)]
    for reference in references:
      self.addCleanup(reference.stop)
    def expected_percents():
      return np.stack([ref._env.current_frame[0]['slots'][:3]['percent'] for ref in references])
    def percents():
      return np.stack([env.current_state().gamestates[p].p0.percent
                       for p in range(1, 4)], axis=1)
    try:
      expected = expected_percents()
      np.testing.assert_array_equal(percents(), expected)
      np.testing.assert_array_equal(env._env.current_frame['slots']['stocks'][:, :3], 1)
      for lane in (1, 1, 0):
        env.reset([lane])
        references[lane].reset()
        expected = expected_percents()
        np.testing.assert_array_equal(percents(), expected)
      controls = {p: sim_env.neutral_controllers(2) for p in range(1, 4)}
      for _ in range(123):
        self.assertFalse(env.advance(controls).any())
      np.testing.assert_array_equal(percents(), expected)
      self.assertTrue(env.advance(controls).all())
      for reference in references:
        reference.reset()
      expected = expected_percents()
      np.testing.assert_array_equal(percents(), expected)
    finally:
      env.stop()

  def test_natural_endgame_restores_original_state_and_warms_without_stepping(self):
    for eliminated in (2, 4):
      with self.subTest(eliminated=eliminated):
        bank = EndgameBank(mp.get_context('spawn'), 1, 32)
        source = sim_env.SimBatchedEnvironment(
            num_envs=1, players={p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)},
            scenario=Scenario(type='2v2', name='source', stocks=1, capture=Capture(bank.capacity, bank.prefix)), endgame_bank=bank, frame_buffer_length=16)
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
              scenario=Scenario(type='2v1', source='source'), endgame_bank=bank, action_delay=3, frame_buffer_length=16)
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
          self.assertFalse(receiver._scenario.receiver.warmup.any())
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
