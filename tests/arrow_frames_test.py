from hashlib import blake2b
from pathlib import Path
import tempfile
import unittest

from flax import nnx
import melee
from slippi_ai import msl as melee_sim
import numpy as np
import pyarrow as pa
import peppi_py
import zstandard

from slippi_ai import data, types, utils
from slippi_ai.jax import embed, policy_learner
from slippi_db import arrow_frames, demo_clips, parse_peppi, repack_corpus
from tests.imitation_jax_test import make_policy, tiny_config


class ArrowFramesTest(unittest.TestCase):
  def test_repacked_window_crosses_a_block_boundary(self):
    boundary = arrow_frames.BLOCK_FRAMES
    size = boundary + 9
    game = types.array_from_nt(types._zeros_for_type(types.Game, size))
    record = arrow_frames.frame_batch(game, np.arange(size), np.ones(size, dtype=np.uint8))
    schema = arrow_frames.block_schema(b'test')
    columns = repack_corpus._encode(record, None, {}, zstandard.ZstdCompressor(), blake2b())

    with tempfile.TemporaryDirectory() as tmp:
      blocked = str(Path(tmp) / 'blocks.arrow')
      with pa.ipc.new_file(blocked, schema) as writer:
        writer.write_batch(pa.record_batch(columns, schema=schema))
      with arrow_frames.write_shard(tmp) as writer:
        original = str(Path(tmp) / writer.add(record).shard)

      self.assertTrue(arrow_frames.read_batch(blocked, 0).equals(record))
      args = (0, size, 0, boundary - 8, 9)
      options = dict(unroll=16, delay=6, frame_skip=2)
      expected = arrow_frames.read_window(original, *args, **options)
      actual = arrow_frames.read_window(blocked, *args, **options)
      self.assertTrue(actual.equals(expected))
      np.testing.assert_array_equal(actual.column('frame_id')[-7:].to_numpy(),
                                    np.full(7, boundary + 8))

  def test_arrow_schema_covers_jax_observations(self):
    def check_fields(embedding, schema):
      if isinstance(embedding, embed.MLPWrapper):
        check_fields(embedding._embed, schema)
      elif isinstance(embedding, embed.StructEmbedding):
        for name, child in embedding.embedding:
          check_fields(child, schema.field(name).type)
      else:
        self.assertFalse(pa.types.is_struct(schema), embedding.name)

    config = embed.EmbedConfig(
        player=embed.PlayerConfig(with_speeds=True, with_controller=True,
                                  with_nana=True, with_ledge_limit=True, with_timing=True,
                                  with_stored_fighter_state=True),
        with_randall_phase=True, with_randall_xy=True, with_fod=True,
        with_match_time=True)
    schema = arrow_frames.SCHEMA.field('game').type
    for items_type in embed.ItemsType:
      with self.subTest(items_type=items_type):
        config.items.type = items_type
        check_fields(config.make_game_embedding(nnx.Rngs(0)), schema)
    partial_game = pa.StructArray.from_arrays([pa.array([1], type=pa.uint8())], names=['stage'])
    with self.assertRaisesRegex(arrow_frames.ShardWriteError, 'complete Game schema'):
      arrow_frames.frame_batch(partial_game, [0], [0])

  def test_stored_features_interpret_union_by_character(self):
    floats = np.asarray([0, 180, 75, 0, 0], dtype=np.float32).view(np.uint32)
    floats[3] = 46
    stored = types.StoredFighterState(
        np.array([True, True, True, True, False]),
        np.array([3, 0, 0, 2, 10], dtype=np.uint8),
        np.array([0, 0, 8, 0, 63], dtype=np.uint8),
        np.array([0, 1, 0, 0, 3], dtype=np.uint8),
        np.array([7, 5, 0, 0x72, 10], dtype=np.uint8),
        floats,
    )
    values = np.asarray(embed.StoredFighterEmbedding()(
        stored, character=np.array([4, 4, 9, 24, 3], dtype=np.uint8)))
    np.testing.assert_allclose(values[:, 1], [0.5, 0, 0, 2 / 3, 0])
    np.testing.assert_allclose(values[:, 3:6], [
        [0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, .46], [0, 0, 0]])
    self.assertEqual(values[2, 9], 1)
    np.testing.assert_array_equal(values[3, -8:], [0, 1, 0, 0, 1, 1, 1, 0])
    np.testing.assert_array_equal(values[-1], 0)

  def test_replay_clock_ledge_entries_and_platform_changes(self):
    heights = peppi_py.frame.FodPlatformMove(
        platform=pa.array([[], [0, 1], [], [0, 0], []], type=pa.list_(pa.uint8())),
        height=pa.array([[], [26., 18.], [], [-2., -.5], []], type=pa.list_(pa.float32())),
    )
    result = parse_peppi._parse_fod(melee.Stage.FOUNTAIN_OF_DREAMS, 5, heights)
    np.testing.assert_array_equal(result.left, [20, 18, 18, 18, 18])
    np.testing.assert_array_equal(result.right, [28, 26, 26, -.5, -.5])
    ticks = np.array([-123, 0, 300, 480 * 60, 480 * 60 + 10], dtype=np.int32)
    np.testing.assert_allclose(parse_peppi._match_time(ticks, 480), [0, 0, 300/28800, 1, 1])
    np.testing.assert_array_equal(parse_peppi._match_time(ticks, 0), -1)
    actions = np.tile([14, 252, 252, 253], 61)
    remaining, exceeded = parse_peppi._ledge_features(actions)
    self.assertAlmostEqual(float(remaining[1]), 59 / 60)
    np.testing.assert_array_equal(remaining[1:4], remaining[1])
    np.testing.assert_array_equal(np.flatnonzero(exceeded), [241, 242, 243])

  def test_native_three_player_clip_through_jax_loss(self):
    observed, executed = [], []
    with melee_sim.EnvBatch(1, num_players=3, length=16) as env:
      env.configure_match(players=tuple(melee_sim.PlayerConfig(character=char, team_id=team)
          for char, team in zip((1, 10, 9), (0, 1, 1))), is_teams=True)
      env.reset_all()
      observed.append(env.current_frame[0].copy())
      for t in range(5):
        controls = env.current_action_frame
        for port in range(3):
          sticks = melee_sim.neutral_controller()
          melee_sim.write_controller(controls, sticks, port)
        controls['players'][:, 1]['main_stick_x'] = (t + 1) / 10
        executed.append(controls[0].copy())
        env.step()
        observed.append(env.current_frame[0].copy())

    observed = np.asarray(observed)
    executed = np.asarray(executed)
    with tempfile.TemporaryDirectory() as tmp:
      with arrow_frames.write_shard(tmp) as shard:
        loc = demo_clips.add_native_clip(shard, observed, executed, np.array([0, 0, 2, 2, 2]))
      record = arrow_frames.read_batch(str(Path(tmp) / loc.shard), loc.batch)
      window = arrow_frames.read_window(
          str(Path(tmp) / loc.shard), loc.batch, 6, 1, 0, 3, unroll=6, delay=2)
      np.testing.assert_array_equal(window.column('frame_id').to_numpy(),
                                    record.column('frame_id').to_numpy()[[0, 1, 2, 3, 4, 5, 5, 5, 5]])
      np.testing.assert_array_equal(
          arrow_frames.action_target_mask(window, 1, start=0, length=6, delay=2),
          [True, True, True, False, False, False])
      self.assertIsNone(arrow_frames.read_window(
          str(Path(tmp) / loc.shard), loc.batch, 6, 0, 0, 3, unroll=6, delay=2))
      info = data.ReplayInfo(str(Path(tmp) / loc.shard), 1, 2, '',
                             opponent_order=(0, 3), arrow_batch=loc.batch)
    game = data.swap_players(data.game_array_to_nt(window.column('game')), info)
    valid = (window.column('action_ports').to_numpy() & (1 << info.main_player_index)) != 0
    for controller_type in embed.ControllerType:
      with self.subTest(controller_type=controller_type):
        controller = embed.ControllerConfig(type=controller_type.value).make_embedding()
        self.assertTrue(np.isfinite(controller(controller.from_state(game.p0.controller))).all())
    self.assertTrue(game.p0.stored.available.all())
    self.assertTrue(game.p1.stored.available.all())
    self.assertFalse(game.p3.stored.available.any())
    follower_slot, = np.flatnonzero(observed['slots'][0]['source_player'] == 1)
    follower = observed['followers'][:, follower_slot]
    present = follower['present'] != 0
    self.assertTrue(present.any())
    nana = game.p0.nana
    np.testing.assert_array_equal(nana.exists[:len(observed)], present)
    np.testing.assert_array_equal(nana.stored.available[:len(observed)], present)
    for name in nana.stored._fields[1:]:
      np.testing.assert_array_equal(
          getattr(nana.stored, name)[:len(observed)][present], follower['stored'][name][present])
    np.testing.assert_array_equal(record.column(1).to_numpy(), observed['frame_id'])
    np.testing.assert_array_equal(valid, [False, False, False, True, True, True, False, False, False])
    np.testing.assert_allclose(game.p0.controller.main_stick.x, [.5, .1, .2, .3, .4, .5, .5, .5, .5])
    np.testing.assert_array_equal(
        arrow_frames.action_target_mask(record, 0, start=0, length=6, delay=2),
        np.zeros(6, dtype=bool))

    config = tiny_config()
    config.embed.player.with_stored_fighter_state = True
    config.embed.player.with_nana = True
    config.embed.player.with_speeds = True
    config.embed.player.with_ledge_limit = True
    config.embed.player.with_controller = True
    config.embed.with_fod = True
    config.embed.with_match_time = True
    config.embed.with_randall_xy = True
    policy = make_policy(config)
    state_action = data.StateAction(game, game.p0.controller, np.zeros(9, dtype=np.int32))
    frames = data.Frames(
        state_action, np.arange(9) == 0, np.zeros(8, dtype=np.float32), action_valid=valid)
    embed_state = config.embed.make_state_action_embedding(2).from_state
    frames = frames._replace(state_action=embed_state(state_action))
    batch = utils.map_nt(lambda x: x[None, ...], frames)
    _, metrics, _ = policy_learner._policy_loss_fn(policy, batch, policy.initial_state(1))
    np.testing.assert_array_equal(metrics['action_valid'][0], [1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(metrics['loss'][0, 3:], 0)
    self.assertTrue(np.all(np.asarray(metrics['loss'][0, :3]) > 0))


if __name__ == '__main__':
  unittest.main()
