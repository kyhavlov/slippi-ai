from types import SimpleNamespace
import unittest

import jax
import melee
from melee_sim import dtypes, Stage
import numpy as np

from slippi_ai import dolphin, observations, sim_env, utils
from slippi_ai.msl import packing
from slippi_ai.match_rules import MATCH_FRAMES
from slippi_ai.sim_env.observations import GameBatch, GameBatchBuffer
from slippi_ai.types import FoDPlatforms, reify_tuple_type
from slippi_db import parse_libmelee


class WatcherPlayer(melee.PlayerState):
  # Permit the post-frame extension in fixtures even with an older watcher.
  raw_action_frame = None
  in_hitstun = False


def observation_fixture(num_players, restored_teammate=False):
  frames = np.zeros(2, dtypes.gamestate_dtype())
  frames['frame_id'] = 500
  frames['match_time'] = np.float32(500 / MATCH_FRAMES)
  frames['stage_id'] = Stage.YOSHIS_STORY
  frames['is_teams'] = num_players != 2
  frames['stage']['fod_platforms']['left'] = 12.5
  frames['stage']['fod_platforms']['right'] = 27.25
  frames['slots']['source_player'] = 255
  state = melee.GameState()
  state.frame = 500
  state.stage = melee.Stage.YOSHIS_STORY
  controllers = {}
  characters = (melee.Character.FOX, melee.Character.SHEIK,
                melee.Character.MARTH, melee.Character.FALCO)
  for slot_index, source in enumerate((1, 0, 3, 2)):
    if source >= num_players and not restored_teammate:
      continue
    slot = frames['slots'][:, slot_index]
    for name, value in dict(
        source_player=source, present=1, stocks=4-source,
        action_frame=source-1, hitlag=source, hitstun=12 if source == 2 else 0,
        char_id=characters[source].value, action_id=melee.Action.STANDING.value,
        percent=19.75+source, pos_x=-20+source, pos_y=5+source,
        facing=source % 2, invulnerable=source == 1, jumps_left=2,
        shield_hp=47.5-source, on_ground=source % 2 == 0).items():
      slot[name] = value
    player = WatcherPlayer()
    player.raw_action_frame = source-1
    player.state_flags = bytes([128, 8, 128, 32, 66])
    player.ground_id = source
    player.hurtbox_state = 2 if source == 1 else 0
    slot['state_flags'] = [128, 8, 128, 32, 66]
    slot['ground_id'] = source
    slot['hurtbox_state'] = player.hurtbox_state
    player.hitlag_left = source
    player.in_hitstun = source == 2
    player.hitstun_frames_left = 12
    player.character = characters[source]
    player.action = melee.Action.STANDING
    player.percent = 19.75 + source
    player.position.x, player.position.y = -20 + source, 5 + source
    player.stock = 4 - source
    player.facing, player.invulnerable = bool(source % 2), source == 1
    player.jumps_left = 1 if source % 2 else 2
    player.shield_strength, player.on_ground = 47.5 - source, source % 2 == 0
    controller = sim_env.neutral_controllers(2)
    controller.main_stick.x[:] = .125 * source
    controller.buttons.A[:] = source % 2 == 0
    player.controller_state.main_stick = (.125 * source, .5)
    player.controller_state.button[melee.Button.BUTTON_A] = source % 2 == 0
    controllers[source + 1] = controller
    state.players[source + 1] = player
  for slot_index, item_type, x in ((2, 1, 10), (5, 2, 20), (7, 1, 30)):
    item = frames['items'][:, slot_index]
    for name, value in dict(exists=1, type=item_type, state=2, pos_x=x, pos_y=-5).items():
      item[name] = value
    item['owner'] = 1
    item['spawn_id'] = slot_index
    item['vel_x'] = 3.25
    state.projectiles.append(SimpleNamespace(
        owner=2, spawn_id=slot_index, speed=SimpleNamespace(x=3.25, y=0.),
        type=SimpleNamespace(value=item_type), subtype=2,
        position=SimpleNamespace(x=x, y=-5)))
  return frames, controllers, state


def shared_player(player):
  # Stored state has a separate replay/native oracle. The live watcher
  # cannot provide a reference for it.
  return player._replace(stored=(), nana=player.nana._replace(stored=()))


def shared_game(game):
  return game._replace(**{key: shared_player(getattr(game, key))
                          for key in ('p0', 'p1', 'p2', 'p3')})


class ObservationParityTest(unittest.TestCase):
  def test_worker_mask_matches_stream_through_reset_and_ledge_transition(self):
    # Only the second match belongs to this worker. Include all views,
    # teammate/follower visibility and the raw self action.
    batch = utils.map_single_structure(lambda t: np.zeros(8, t), reify_tuple_type(GameBatch))
    buffer = GameBatchBuffer(batch, num_players=4)
    config = observations.ObservationConfig()
    native = packing.StartupFilter((config.animation, True, True), 4, slice(1, 2))
    reference = observations.ObservationFilter(config, require_timing=True, require_status=True)
    actions = [200]*6 + [14] + [186]*5 + [262]*2 + [263]*5 + [65535]
    for tick, action in enumerate(actions):
      batch.needs_reset.fill(tick in (0, 3))
      for p in batch.game[:4]:
        p.stocks_left.fill(3)
        p.is_dead.fill(False)
        p.timing.available.fill(True)
        p.status.port.fill(1)
        p.action.fill(action)
        p.nana.action.fill(action)
        p.nana.exists.fill(tick != 9)
        p.nana.timing.available.fill(True)
      expected = jax.tree.map(np.copy, reference.filter(batch.game, batch.needs_reset))
      native.apply(buffer.writer)
      for actual, want in zip(batch.game[:4], expected[:4]):
        for a, b in ((actual, want), (actual.nana, want.nana)):
          np.testing.assert_array_equal(a.action[1::2], b.action[1::2])
          np.testing.assert_array_equal(a.timing.available[1::2], b.timing.available[1::2])
          np.testing.assert_array_equal(a.action[::2], action)
          self.assertTrue(a.timing.available[::2].all())

  def test_every_perspective_matches_independent_watcher_observations(self):
    perspectives = {
        2: ((1, 2), (2, 1)),
        3: ((1, 4, 2, 3), (2, 3, 1, 4), (3, 2, 1, 4)),
        4: ((1, 4, 2, 3), (2, 3, 1, 4), (3, 2, 1, 4), (4, 1, 2, 3)),
    }
    for count, restored in ((2, False), (3, False), (3, True), (4, False)):
      with self.subTest(players=count, restored_teammate=restored):
        frames, controllers, state = observation_fixture(count, restored)
        buffer = GameBatchBuffer.from_frame(frames, np.array([False, True]), controllers, count)
        np.testing.assert_array_equal(buffer.needs_reset, [False, True] * count)
        for port, ports in enumerate(perspectives[count], 1):
          expected = parse_libmelee.get_game(
              state, ports=ports, legacy_observation_compat=False)._replace(
                  fod_platforms=FoDPlatforms(np.float32(12.5), np.float32(27.25)))
          actual = utils.map_nt(lambda x: x[(port - 1) * 2:port * 2], buffer.game)
          for lane in range(2):
            utils.map_nt(np.testing.assert_array_equal,
                         utils.map_nt(lambda x: x[lane], shared_game(actual)),
                         shared_game(expected))
          for key in ('p0', 'p1', 'p2', 'p3'):
            player = getattr(actual, key)
            np.testing.assert_array_equal(player.stored.available, ~player.is_dead)
            self.assertFalse(getattr(expected, key).stored.available)

  def test_randall_matches_watcher_across_the_full_cycle(self):
    frames = np.zeros(2400, dtypes.gamestate_dtype())
    frames['frame_id'] = np.arange(-123, 2277)
    frames['stage_id'] = Stage.YOSHIS_STORY
    frames['slots']['source_player'] = 255
    frames['slots']['present'][:, :2] = 1
    frames['slots']['source_player'][:, :2] = [0, 1]
    frames['stage']['randall']['x'] = -999
    frames['stage']['randall']['y'] = -999
    # Curriculum starts can seek the live stage animation independently.
    offsets = frames['stage']['randall']['phase_offset']
    offsets[1200:] = 317
    buffer = GameBatchBuffer(utils.map_single_structure(
        lambda dtype: np.empty(4800, dtype), reify_tuple_type(GameBatch)), 2)
    buffer.fill(frames, np.zeros(2400, bool))
    state = melee.GameState()
    state.stage = melee.Stage.YOSHIS_STORY
    expected = []
    shifted_frames = frames['frame_id'] + offsets
    np.testing.assert_array_equal(buffer.game.randall_phase[:2400], shifted_frames % 1200)
    for frame in shifted_frames:
      state.frame = int(frame)
      expected.append(parse_libmelee.get_randall(state))
    for field in ('x', 'y'):
      values = np.array([getattr(r, field) for r in expected])
      np.testing.assert_array_equal(getattr(buffer.game.randall, field)[:2400], values)

  def test_absent_fighters_use_the_watchers_missing_player(self):
    env = sim_env.SimBatchedEnvironment(2, players={
        p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)})
    try:
      slots = env._env.current_frame['slots']
      player = slots[:, 0]
      self.assertTrue((player['source_player'] == 0).all())
      player['stocks'] = 0
      player['present'] = [0, 1]
      player['action_id'] = 0
      player['percent'] = 43
      player['pos_x'] = 100
      env.write_current_game(env.game_batch_buffers)
      slow = env.current_state().gamestates[1]
      fast = env.game_batch_buffers.game
      state = melee.GameState()
      state.stage = melee.Stage.FINAL_DESTINATION
      state.players = {2: melee.PlayerState()}
      expected = parse_libmelee.get_game(state, ports=(1, 2, 3, 4),
                                        legacy_observation_compat=False).p0
      for game in (slow, fast):
        utils.map_nt(np.testing.assert_array_equal,
                     utils.map_nt(lambda x: x[0], game.p0), expected)
        np.testing.assert_array_equal(game.p0.stored.available[:2], [False, True])
        self.assertEqual(game.p0.percent[1], 43)
        self.assertEqual(game.p0.x[1], 100)
    finally:
      env.stop()

  def test_readonly_inputs_and_missing_controllers(self):
    frames, controllers, state = observation_fixture(3)
    source_zero = frames['slots'][:, 1]
    source_zero['present'][0] = 0
    source_zero['stocks'] = 0
    # The restored fourth fighter may exist without a controlled fourth port.
    frames['slots'][:, 2] = frames['slots'][:, 0]
    frames['slots']['source_player'][:, 2] = 3
    del controllers[2]
    frame_before = frames.copy()
    controls_before = {p: utils.map_nt(np.copy, c) for p, c in controllers.items()}
    frames.flags.writeable = False
    for controller in controllers.values():
      utils.map_nt(lambda x: x.setflags(write=False), controller)
    needs_reset = np.array([True, False])
    needs_reset.flags.writeable = False
    buffer = GameBatchBuffer.from_frame(frames, needs_reset, controllers, 3)
    game = buffer.game
    missing = parse_libmelee.get_game(
        state, ports=(0, 1), legacy_observation_compat=False).p0
    utils.map_nt(np.testing.assert_array_equal,
                 utils.map_nt(lambda x: x[0], game.p0), missing)
    self.assertEqual(game.p0.percent[1], 19)
    self.assertEqual(game.p0.controller.main_stick.x[1], 0)
    self.assertTrue(game.p0.controller.buttons.A[1])
    for player in (game.p1, game.p2):
      utils.map_nt(np.testing.assert_array_equal,
                   utils.map_nt(lambda x: x[:2], player.controller),
                   sim_env.neutral_controllers(2))
    np.testing.assert_array_equal(frames, frame_before)
    for port in controllers:
      utils.map_nt(np.testing.assert_array_equal, controllers[port], controls_before[port])
    for leaf in jax.tree.leaves(game):
      self.assertFalse(np.shares_memory(leaf, frames))
      for controller in controllers.values():
        for control_leaf in jax.tree.leaves(controller):
          self.assertFalse(np.shares_memory(leaf, control_leaf))

  def test_current_state_snapshots_survive_later_calls_and_steps(self):
    env = sim_env.SimBatchedEnvironment(2, players={
        p: dolphin.AI(melee.Character.FOX) for p in range(1, 5)})
    try:
      needs_reset = np.array([False, True])
      first = env.current_state(needs_reset)
      saved = utils.map_nt(np.copy, first)
      needs_reset[:] = False
      controllers = {p: sim_env.neutral_controllers(2) for p in range(1, 5)}
      controllers[1].main_stick.x[:] = 1
      env.advance(controllers)
      second = env.current_state()
      self.assertTrue((second.gamestates[1].p0.controller.main_stick.x == 1).all())
      for port, game in second.gamestates.items():
        utils.map_nt(lambda a, b: self.assertFalse(np.shares_memory(a, b)),
                     game, first.gamestates[port])
      # A port's observation owns even the controller fields duplicated in
      # another perspective, and remains independent of the rollout buffer.
      second.gamestates[1].p0.controller.main_stick.x[:] = .25
      np.testing.assert_array_equal(second.gamestates[4].p1.controller.main_stick.x, 1)
      np.testing.assert_array_equal(env._last_controllers[1].main_stick.x, 1)
      env.write_current_game(env.game_batch_buffers)
      env.reset()
    finally:
      env.stop()
    utils.map_nt(np.testing.assert_array_equal, first, saved)

  def test_fill_slice_preserves_untouched_lanes_and_snapshot_storage(self):
    frames, controllers, _ = observation_fixture(4)
    snapshot = GameBatchBuffer.from_frame(frames, np.zeros(2, bool), controllers, 4).game
    saved_snapshot = utils.map_nt(np.copy, snapshot)
    buffer = GameBatchBuffer.from_frame(frames, np.array([False, True]), controllers, 4)
    before = utils.map_nt(np.copy, buffer.game_batch)
    frames['slots']['percent'][0] = 91
    controllers[1].main_stick.x[:] = 1
    buffer.fill_slice(frames[:1], np.array([True]), slice(1, 2),
                      {p: utils.map_nt(lambda x: x[:1], c) for p, c in controllers.items()})
    utils.map_nt(lambda a, b: np.testing.assert_array_equal(a[::2], b[::2]),
                 buffer.game_batch, before)
    np.testing.assert_array_equal(buffer.game.p0.percent[1::2], 91)
    np.testing.assert_array_equal(buffer.game.p0.controller.main_stick.x[:2], [0, 1])
    utils.map_nt(np.testing.assert_array_equal, snapshot, saved_snapshot)


if __name__ == '__main__':
  unittest.main()
