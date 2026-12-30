import tempfile
import unittest

from flax import nnx
import jax
import melee
import numpy as np
import zstandard

from slippi_ai import observations, types
from slippi_ai.jax import embed
from slippi_db import fighter_timing as ft, parse_libmelee


def sample(n):
  game = types._zeros_for_type(types.Game, n)
  # Noncanonical physical port order, two opponent slots.
  for p, port in zip(game[:4], (4, 2, 1, 3)):
    p.status.port[:] = port
    p.stocks_left[:] = 4
    p.timing.available[:] = True
    p.x[:] = 10 * port
    p.y[:] = -port
  for slot, spawn, kind, state, owner in (
    (11, 4, 99, 4, 3),
    (2, 1, 99, 2, 2),
    (6, 2, 6, 8, 4),
    (4, 3, 55, 0, 0),
  ):
    it = game.items[slot]
    it.exists[:] = True
    it.type[:] = kind
    it.state[:] = state
    it.motion.spawn_id[:] = spawn
    it.motion.owner[:] = owner
    it.motion.vx[:] = -6
    it.motion.vy[:] = 4
    it.motion.face[:] = 7 if kind == 99 else 0
    it.x[:] = 111
    it.y[:] = 123
  return game


class ContextTest(unittest.TestCase):
  def test_stable_item_order(self):
    rng = np.random.default_rng(72)
    order = jax.jit(embed._item_order)
    for shape in ((15,), (256, 15), (3, 6, 32, 15)):
      keys = rng.integers(0, 2**32, shape, dtype=np.uint32)
      for case in ('random', 'ties', 'empty'):
        if case == 'ties':
          keys[..., 1::2] = 0xffffffff
          keys[..., 2::4] = keys[..., :1]
        if case == 'empty':
          keys.fill(0xffffffff)
        with self.subTest(shape=shape, case=case):
          np.testing.assert_array_equal(order(keys), np.argsort(keys, axis=-1, kind='stable'))

  def test_project_items(self):
    g = sample(3)
    view, carried = embed.project_items(g)
    it = view.item
    np.testing.assert_array_equal(it.motion.spawn_id[0, :4], [1, 2, 3, 4])
    np.testing.assert_array_equal(view.relation[0, :4], [2, 1, 0, 3])
    np.testing.assert_array_equal(view.held[0, :4], [False, True, False, True])
    np.testing.assert_array_equal(it.x[0, :4], [111, 40, 111, 30])
    np.testing.assert_array_equal(it.y[0, :4], [123, -4, 123, -3])
    np.testing.assert_array_equal([c[0] for c in carried.values()], [2, 0, 0, 1])
    op = embed.make_item_embedding(0.05, with_motion=True)
    features = op(view)
    self.assertEqual(features.shape, (3, 15, op.size))
    np.testing.assert_array_equal(features[0, :4, -15:-13], [[-3, 2], [0, 0], [-3, 2], [0, 0]])
    np.testing.assert_array_equal(features[0, :4, -9], [0, 1, 0, 1])
    np.testing.assert_array_equal(features[0, :4, -1], [1, 0, 0, 1])
    self.assertEqual(g.items[11].x[0], 111)
    self.assertEqual(g.items[11].motion.vx[0], -6)
    swapped, carried = embed.project_items(g._replace(p2=g.p3, p3=g.p2))
    np.testing.assert_array_equal(swapped.relation, view.relation)
    np.testing.assert_array_equal(carried['p2'], 1)
    np.testing.assert_array_equal(carried['p3'], 0)

  def test_full_embedding_ignores_physical_numbering_and_source_order(self):
    g = sample(4)
    config = embed.EmbedConfig(
      player=embed.PlayerConfig(with_timing=True, with_status=True),
      items=embed.ItemsConfig(type='mlp', with_motion=True),
      with_fod=True,
    )
    op = config.make_game_embedding(nnx.Rngs(8))
    encode = jax.jit(op)
    original = encode(op.from_state(g))
    self.assertEqual(original.shape, (4, op.size))
    g = g._replace(items=types.Items(*reversed(g.items)))
    for p in g[:4]:
      p.status.port[:] = 5 - p.status.port
      p.status.ground_id[:] = 999
      p.status.flags5[:] = 255
    for it in g.items:
      it.motion.spawn_id[:] += 23
      if it.motion.owner[0]:
        it.motion.owner[:] = 5 - it.motion.owner
    np.testing.assert_array_equal(original, encode(op.from_state(g)))
    g.fod_platforms.left[:] = 10
    self.assertFalse(np.array_equal(original, encode(op.from_state(g))))

  def test_shield_bits_and_ledge_mask(self):
    g = sample(7)
    p = g.p1
    p.status.hurtbox[:] = 2
    p.status.flags[:] = 0x20800880
    p.action[:] = observations.LEDGE_ACTIONS[0]
    op = embed.FighterStatusEmbedding(with_items=False)
    config = observations.ObservationConfig()
    filtered = observations.ObservationFilter(
      config, require_timing=True, require_status=True
    ).filter_time(g)
    values = op(p.status, visible=filtered.p1.timing.available)
    np.testing.assert_array_equal(values[:4], 0)
    np.testing.assert_array_equal(values[4], [1, 1, 1, 1, 0, 0, 1])
    p.status.port[:] = 0
    with self.assertRaisesRegex(ValueError, 'status'):
      observations.ObservationFilter(config, require_timing=True, require_status=True).filter_time(
        g
      )

  def test_block_edges_and_missing_slot(self):
    g = sample(2129)
    a = ft.empty(len(g.stage))
    for i, p in enumerate(g[:4]):
      for nt in (p.timing, p.status):
        for field in nt._fields:
          a[field][i] = getattr(nt, field)
    g.items[2].motion.spawn_id[:] = np.arange(len(g.stage)) + 99
    blocks = ft.encode(a, zstandard.ZstdCompressor(write_checksum=True), g.items)
    with tempfile.TemporaryDirectory() as directory:
      ft.write_group(directory, 0, [(1, 'test', 2129, blocks)])
      r = ft.Reader(directory)
      short = sample(108)
      for start in (0, 1000, 1024, 2021):
        u = r.attach(short, 1, 'test', 2129, start)
        np.testing.assert_array_equal(u.p0.status.port, 4)
        np.testing.assert_array_equal(
          u.items[2].motion.spawn_id, np.arange(start, start + 108) + 99
        )
        np.testing.assert_array_equal(u.items[11].motion.face, 7)
      short.items[11].exists[42] = False
      with self.assertRaisesRegex(ValueError, 'slots'):
        r.attach(short, 1, 'test', 2129, 1000)

  def test_live_fountain_and_turnip(self):
    s = melee.GameState()
    s.stage = melee.Stage.FOUNTAIN_OF_DREAMS
    s.fod_platforms = melee.gamestate.FoDPlatforms(13.0, 27.0)
    s.players[3] = melee.PlayerState()
    s.players[3].state_flags = bytes([128, 8, 128, 32, 64])
    s.players[3].ground_id = 42
    s.players[3].hurtbox_state = 1
    it = melee.gamestate.Projectile()
    it.owner, it.spawn_id, it.turnip_face = 3, 72, 5
    it.type = melee.enums.ProjectileType.TURNIP
    s.projectiles.append(it)
    g = parse_libmelee.get_game(s, [3, 2], legacy_observation_compat=False)
    s.fod_platforms.left = 0.0
    self.assertEqual(g.fod_platforms, (13.0, 27.0))
    self.assertEqual(g.p0.status, (0x20800880, 64, 42, 1, 3))
    self.assertEqual(g.items[0].motion, (0.0, 0.0, 72, 3, 5))
