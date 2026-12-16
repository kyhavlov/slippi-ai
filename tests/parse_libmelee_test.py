import struct
import types
import unittest

import melee
import numpy as np

from slippi_db import parse_libmelee


class ObservationCompatTest(unittest.TestCase):

  def _game_with_missing_slot_and_projectile(self) -> melee.GameState:
    game = melee.GameState()
    game.stage = melee.Stage.YOSHIS_STORY
    game.frame = 500

    player = melee.PlayerState()
    player.character = melee.Character.FOX
    player.action = melee.Action.DEAD_DOWN
    player.stock = 4
    game.players = {1: player}

    game.projectiles = [
        types.SimpleNamespace(
            type=types.SimpleNamespace(value=1),
            subtype=2, speed=types.SimpleNamespace(x=0., y=0.), owner=1, spawn_id=42,
            position=types.SimpleNamespace(x=3.0, y=4.0),
        )
    ]
    return game

  def test_get_game_defaults_to_legacy_observation_compat(self):
    game = self._game_with_missing_slot_and_projectile()

    parsed = parse_libmelee.get_game(game, ports=[1, 2])

    self.assertEqual(parsed.p1.character, np.uint8(255))
    self.assertTrue(parsed.p1.is_dead)
    self.assertEqual(parsed.randall.x, np.float32(0.0))
    self.assertEqual(parsed.randall.y, np.float32(0.0))
    self.assertFalse(parsed.items.item_0.exists)
    self.assertEqual(parsed.items.item_0.type, np.uint16(0))
    self.assertEqual(parsed.items.item_0.state, np.uint8(0))

  def test_get_game_modern_observations_are_explicit_opt_in(self):
    game = self._game_with_missing_slot_and_projectile()

    parsed = parse_libmelee.get_game(
        game,
        ports=[1, 2],
        legacy_observation_compat=False,
    )

    self.assertEqual(parsed.p1.character, np.uint8(0))
    self.assertTrue(parsed.p1.is_dead)
    self.assertNotEqual(parsed.randall.x, np.float32(0.0))
    self.assertNotEqual(parsed.randall.y, np.float32(0.0))
    self.assertTrue(parsed.items.item_0.exists)
    self.assertEqual(parsed.items.item_0.type, np.uint16(1))
    self.assertEqual(parsed.items.item_0.state, np.uint8(2))
    self.assertEqual(parsed.items.item_0.x, np.float32(3.0))
    self.assertEqual(parsed.items.item_0.y, np.float32(4.0))

  def test_randall_uses_the_recorded_frame_without_another_countdown_offset(self):
    game = self._game_with_missing_slot_and_projectile()
    game.frame = 3433
    parsed = parse_libmelee.get_game(game, ports=[1, 2], legacy_observation_compat=False)
    # A player standing on Randall at replay frame 3433 has foot Y=-18.826309.
    self.assertAlmostEqual(float(parsed.randall.y), -18.826309, places=3)
    self.assertAlmostEqual(float(parsed.randall.x), -97.65, places=3)


class StoredFighterStateTest(unittest.TestCase):

  def test_post_frame_stored_state_for_leader_and_follower(self):
    console = melee.Console(path='unused.slp', is_dolphin=False)
    console._events_this_frame = []
    console.slp_version_tuple = (3, 20, 0)
    console.eventsize[0x38] = 0x5D
    game = melee.GameState(frame=0)
    leader = bytearray(0x5D)
    leader[0] = 0x38
    struct.pack_into('>BBBBI', leader, 0x55, 7, 0x20, 2, 0x95, 0x43800000)
    follower = leader.copy()
    follower[6] = 1
    struct.pack_into('>BBBBI', follower, 0x55, 0, 4, 1, 0, 0)

    console._Console__handle_slippstream_events(leader + follower, game)
    player = parse_libmelee.get_player(game.players[1])
    self.assertEqual(player.stored, (True, 7, 0x20, 2, 0x95, 0x43800000))
    self.assertEqual(player.nana.stored, (True, 0, 4, 1, 0, 0))
    self.assertEqual(game.players[1].ecb_bottom, (0, 0))

  def test_short_post_frame_keeps_stored_state_unavailable(self):
    console = melee.Console(path='unused.slp', is_dolphin=False)
    console._events_this_frame = []
    console.slp_version_tuple = (3, 19, 0)
    console.eventsize[0x38] = 0x55
    game = melee.GameState(frame=0)
    event = bytes([0x38]) + bytes(0x54)
    console._Console__handle_slippstream_events(event * 2, game)
    self.assertEqual(parse_libmelee.get_player(game.players[1]).stored,
                     (False, 0, 0, 0, 0, 0))


if __name__ == '__main__':
  unittest.main()
