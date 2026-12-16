import dataclasses
import unittest

import numpy as np
from melee.enums import Action

from slippi_ai import observations, types, utils


def game_with_actions(actions):
  game = types._zeros_for_type(types.Game, len(actions))
  for slot in ('p0', 'p1', 'p2', 'p3'):
    player = getattr(game, slot)
    player.stocks_left[:] = 4
    player.action[:] = actions
    player.nana.exists[:] = True
    player.nana.action[:] = actions
  return game


class ObservationsTest(unittest.TestCase):
  def test_every_option_masks_exactly_four_frames_and_preserves_self_and_source(self):
    for actions, canonical in ((observations.TECH_ACTIONS, Action.NEUTRAL_TECH.value),
                                (observations.GETUP_ACTIONS, Action.NEUTRAL_GETUP.value),
                                (observations.LEDGE_ACTIONS, Action.EDGE_GETUP_QUICK.value)):
      for action in actions:
        with self.subTest(action=action):
          game = game_with_actions([action] * 7)
          filtered = observations.ObservationFilter(observations.ObservationConfig()).filter_time(game)
          for slot in ('p1', 'p2', 'p3'):
            np.testing.assert_array_equal(getattr(filtered, slot).action,
                                         [canonical] * 4 + [action] * 3)
            np.testing.assert_array_equal(getattr(filtered, slot).nana.action,
                                         [canonical] * 4 + [action] * 3)
            np.testing.assert_array_equal(getattr(game, slot).action, [action] * 7)
          np.testing.assert_array_equal(filtered.p0.action, game.p0.action)
          self.assertIs(filtered.p0.controller, game.p0.controller)

  def test_rl_flag_defaults_leave_optional_mask_unspecified(self):
    from slippi_ai import flag_utils
    from slippi_ai.jax.rl import run_lib
    defaults = flag_utils.get_flags_from_default(run_lib.DEFAULT_CONFIG)
    self.assertNotIn('animation', defaults)
    self.assertIn('actor', defaults)

  def test_rl_mask_override_survives_config_roundtrip(self):
    from slippi_ai.jax.rl import run_lib
    self.assertIsNone(run_lib.config_from_dict({}).animation)
    config = run_lib.config_from_dict({'animation': {'mask_tech_chase': False}})
    expected = observations.AnimationConfig(mask_tech_chase=False, mask_ledge=True)
    self.assertEqual(config.animation, expected)
    saved = dataclasses.asdict(config)
    self.assertEqual(run_lib.config_from_dict(saved).animation, expected)

  def test_tech_and_ground_getup_share_one_switch_independent_of_ledge(self):
    legacy = {'observation': {'version': 1, 'animation': {'mask': True}}}
    old = observations.config_from_checkpoint(legacy)
    self.assertTrue(old.animation.mask_tech_chase and old.animation.mask_ledge)
    for tech in (True, False):
      config = observations.ObservationConfig(
          animation=observations.AnimationConfig(mask_tech_chase=tech, mask_ledge=not tech))
      saved = {'observation': dataclasses.asdict(config)}
      for actions, enabled, canonical in (
          (observations.TECH_ACTIONS, tech, Action.NEUTRAL_TECH.value),
          (observations.GETUP_ACTIONS, tech, Action.NEUTRAL_GETUP.value),
          (observations.LEDGE_ACTIONS, not tech, Action.EDGE_GETUP_QUICK.value)):
        for action in actions:
          game = game_with_actions([action] * 5)
          f = observations.ObservationFilter(observations.config_from_checkpoint(saved))
          filtered = f.filter_time(game)
          expected = [canonical if enabled else action] * 4 + [action]
          for player in (filtered.p1, filtered.p2, filtered.p3):
            np.testing.assert_array_equal(player.action, expected)
            np.testing.assert_array_equal(player.nana.action, expected)
          np.testing.assert_array_equal(filtered.p0.action, game.p0.action)

  def test_scalar_chunked_and_batched_reset_paths_agree(self):
    actions = [200]*8 + [20] + [191]*7 + [262]*2 + [263]*6
    game = game_with_actions(actions)
    reset = np.zeros(len(actions), bool)
    reset[5] = True
    def fresh():
      return observations.ObservationFilter(observations.ObservationConfig())
    expected = fresh().filter_time(game, reset)
    scalar = fresh()
    actual = utils.batch_nest_nt([scalar.filter(utils.map_nt(lambda x: x[i], game), reset[i])
                          for i in range(len(actions))])
    chunked = fresh()
    pieces = [chunked.filter_time(utils.map_nt(lambda x: x[a:b], game), reset[a:b])
              for a, b in ((0, 3), (3, 11), (11, len(actions)))]
    joined = utils.map_nt(lambda *xs: np.concatenate(xs), *pieces)
    utils.map_nt(np.testing.assert_array_equal, expected, actual)
    utils.map_nt(np.testing.assert_array_equal, expected, joined)
    batched = utils.map_nt(lambda x: np.stack([x, x], axis=1), game)
    resets = np.stack([reset, np.zeros_like(reset)], axis=1)
    result = fresh().filter_time(batched, resets)
    np.testing.assert_array_equal(result.p2.action[:, 0], expected.p2.action)
    np.testing.assert_array_equal(result.p2.action[:, 1], fresh().filter_time(game).p2.action)
    # Phase two continues the ledge jump instead of restarting its startup.
    np.testing.assert_array_equal(expected.p2.action[-8:], [255]*4 + [263]*4)

  def test_missing_players_and_preview_do_not_corrupt_state(self):
    game = game_with_actions([201] * 6)
    game.p1.stocks_left[:] = 0
    game.p1.nana.exists[:] = False
    filter_ = observations.ObservationFilter(observations.ObservationConfig())
    first = utils.map_nt(lambda x: x[:3], game)
    filter_.filter_time(first)
    last = utils.map_nt(lambda x: x[3:], game)
    preview = filter_.filter_time(last, advance=False)
    actual = filter_.filter_time(last)
    utils.map_nt(np.testing.assert_array_equal, preview, actual)
    np.testing.assert_array_equal(actual.p1.action, [201]*3)
    np.testing.assert_array_equal(actual.p1.nana.action, [201]*3)
    np.testing.assert_array_equal(actual.p2.action, [199, 201, 201])

  def test_getup_has_its_own_window_after_missed_tech_and_lying_down(self):
    # Explicit IDs ensure omitting an option from GETUP_ACTIONS fails the test.
    for action in (186, 187, 188, 189, 194, 195, 196, 197):
      game = game_with_actions([action]*6)
      result = observations.ObservationFilter(observations.ObservationConfig()).filter_time(game)
      np.testing.assert_array_equal(result.p2.action, [194]*4 + [action]*2)

    actions = [183]*6 + [184]*5 + [187]*7 + [191]*6 + [192]*5 + [197]*7
    game = game_with_actions(actions)
    expected = [199]*4 + [183]*2 + [184]*5 + [194]*4 + [187]*3
    expected += [199]*4 + [191]*2 + [192]*5 + [194]*4 + [197]*3
    filtered = observations.ObservationFilter(observations.ObservationConfig()).filter_time(game)
    np.testing.assert_array_equal(filtered.p2.action, expected)
    np.testing.assert_array_equal(filtered.p2.nana.action, expected)
    # Cross chunk boundaries inside both getup windows.
    filter_ = observations.ObservationFilter(observations.ObservationConfig())
    pieces = [filter_.filter_time(utils.map_nt(lambda x: x[a:b], game))
              for a, b in ((0, 13), (13, 31), (31, len(actions)))]
    joined = utils.map_nt(lambda *xs: np.concatenate(xs), *pieces)
    utils.map_nt(np.testing.assert_array_equal, filtered, joined)
    np.testing.assert_array_equal(game.p2.action, actions)

  def test_checkpoint_version_preserves_old_unfiltered_behavior(self):
    game = game_with_actions([200]*4)
    for config in ({}, {'observation': {'animation': {'mask': True}}}):
      filter_ = observations.ObservationFilter(observations.config_from_checkpoint(config))
      self.assertIs(filter_.filter_time(game), game)
    config = {'observation': dataclasses.asdict(observations.ObservationConfig())}
    filtered = observations.ObservationFilter(observations.config_from_checkpoint(config)).filter_time(game)
    np.testing.assert_array_equal(filtered.p2.action, [199]*4)
    with self.assertRaisesRegex(ValueError, 'Frameskip'):
      observations.ObservationFilter(observations.ObservationConfig(
          frame_skip=observations.FrameSkipConfig(skip=3)))


if __name__ == '__main__':
  unittest.main()
