import tempfile
import unittest
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import zstandard

from slippi_ai import corpus_data, nametags, observations, types
from slippi_ai.jax import embed
from slippi_db import fighter_timing as ft, parse_peppi


class TimingTest(unittest.TestCase):
  def test_masking_and_interpolation(self):
    encoding = embed.TimingEmbedding()
    times = types.FighterTiming(
      jnp.array([-0.3, 0.0, 1.0, 2.0, 13.9, 20.0]),
      jnp.array([0, 1, 2, 3, 0, 0], jnp.uint16),
      jnp.array([0, 0, 18, 19, 20, 21], jnp.uint16),
      jnp.array([True] * 5 + [False]),
    )
    features = np.asarray(encoding(times))
    self.assertEqual(features.shape, (6, encoding.size))
    np.testing.assert_array_equal(features[:4, 1:5], np.eye(4))
    np.testing.assert_allclose(features[4, 14:16], [2 / 3, 1 / 3], atol=1e-6)
    np.testing.assert_array_equal(features[-1], 0.0)
    lag = 1 + len(encoding.ANIMATION)
    stun = lag + 1 + len(encoding.HITLAG)
    np.testing.assert_array_equal(features[:4, lag + 1], [0, 1, 1, 1])
    np.testing.assert_array_equal(features[:4, stun + 1], [0, 0, 1, 1])
    self.assertFalse(np.array_equal(features[2, stun + 2 :], features[3, stun + 2 :]))

  def test_damage_flag_and_absence(self):
    post = SimpleNamespace(
      state_age=pa.array([1.25, -0.5, None]),
      hitlag=pa.array([3.0, 1.0, None]),
      state_flags=(None, None, None, pa.array([0, 2, None])),
      misc_as=pa.array([89.0, 23.0, None]),
    )
    result = parse_peppi.timing_from_post(post, np.array([1, 1, 0], bool), required=True)
    np.testing.assert_array_equal(result.animation, [1.25, -0.5, 0])
    np.testing.assert_array_equal(result.hitlag, [3, 1, 0])
    np.testing.assert_array_equal(result.hitstun, [0, 23, 0])
    with self.assertRaises(ValueError):
      parse_peppi.timing_from_post(post, np.ones(3, bool), required=True)

  def test_visibility(self):
    g = types._zeros_for_type(types.Game, 6)
    for player in [g.p0, g.p1, g.p2, g.p3]:
      player.stocks_left[:] = 4
      player.timing.available[:] = True
    g.p1.action[:] = observations.LEDGE_ACTIONS[0]
    g.p2.action[:] = observations.TECH_ACTIONS[2]
    g.p3.action[:] = observations.GETUP_ACTIONS[3]
    config = observations.ObservationConfig(
      animation=observations.AnimationConfig(mask_tech_chase=False)
    )
    f = observations.ObservationFilter(config, require_timing=True)
    masked = f.filter_time(g)
    np.testing.assert_array_equal(masked.p1.timing.available, [0, 0, 0, 0, 1, 1])
    for p in (masked.p0, masked.p2, masked.p3):
      self.assertTrue(p.timing.available.all())
    self.assertTrue(g.p1.timing.available.all())
    g.p3.timing.available[:] = False
    with self.assertRaisesRegex(ValueError, 'timing'):
      f.filter_time(g)

  def test_companion_blocks(self):
    arr = ft.empty(2027)
    arr['available'][:] = True
    arr['animation'][:] = np.arange(arr.shape[1]) + np.arange(8)[:, None] * 0.25
    arr['hitlag'][:] = 12
    arr['hitstun'][:] = 25
    blocks = ft.encode(arr, zstandard.ZstdCompressor(write_checksum=True))
    with tempfile.TemporaryDirectory() as directory:
      ft.write_group(directory, 1, [(514, 'test', 2027, blocks)])
      reader = ft.Reader(directory)
      out = reader.read(514, 'test', 2027, 1003, 108)
      np.testing.assert_array_equal(out, arr[:, 1003:1111])
      sample = reader.attach(types._zeros_for_type(types.Game, 108), 514, 'test', 2027, 1003)
      np.testing.assert_array_equal(sample.p2.nana.timing.animation, out['animation'][6])
      for address in [(515, 'test', 2027), (514, 'bad', 2027), (514, 'test', 2026)]:
        with self.assertRaises(ValueError):
          reader.read(*address, 1003, 108)
      with self.assertRaises(FileExistsError):
        ft.write_group(directory, 1, [(514, 'test', 2027, blocks)])

  def test_demo_conditioning(self):
    run = dict(
      name_whitelist={'Mixed': ['all'], 'Cody': ['fox'], 'Drunk': ['bowser']},
      dataset=dict(
        allowed_characters=['fox', 'bowser'], synthetic_game_name='Mixed', randomize_demo_names=True
      ),
      sampling=dict(hand_picked_scenarios={'armada_shine': {'repeats': 4}}),
    )
    mapping = nametags.create_name_map((), 0, ','.join(run['name_whitelist']))
    codes = corpus_data._synthetic_name_codes(run, mapping)
    for category in (
      'armada_shine',
      'edgeguard',
      'team_combo_ko',
      'team_combo_edgeguard',
      'pure_edgeguard',
    ):
      self.assertEqual(codes['fox', category], (mapping['Mixed'], mapping['Cody']))
      self.assertEqual(codes['bowser', category], (mapping['Mixed'], mapping['Drunk']))
    self.assertNotIn(('fox', 'human_singles'), codes)
    self.assertEqual(codes['fox', 'synthetic_doubles'], (mapping['Mixed'],))
