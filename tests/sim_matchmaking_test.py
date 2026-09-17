import unittest

import melee
import numpy as np

from slippi_ai import dolphin, sim_env
from slippi_ai.sim_env.matchmaking import Matchmaking, Matchmaker, allowed_names


RULES = 'ALL:Master Player,FOX:Cody,FALCO:Ralph,SHEIK:Darkatma,MARTH:Dragunov'
CHARACTERS = (melee.Character.FOX, melee.Character.FALCO,
              melee.Character.SHEIK, melee.Character.MARTH)


def rules():
  return Matchmaking.build(CHARACTERS, (RULES, RULES), ((), ()))


class MatchmakingTest(unittest.TestCase):
  def test_rules_use_character_conditional_names_and_deduplicate_aliases(self):
    chars = (melee.Character.FOX.value, melee.Character.MARTH.value)
    self.assertEqual(allowed_names('ALL:Master Player,FOX:Cody,iBDW,MARTH:Dragunov', chars, ()),
                     (('Master Player', 'Cody'), ('Master Player', 'Dragunov')))
    for spec in ('FOX:Cody', 'FOX:', 'missing', 'F0X:Cody', 'ALL:Master Player,'):
      with self.subTest(spec=spec), self.assertRaises(ValueError):
        allowed_names(spec, chars, ())

  def test_large_roster_balances_exposure_without_enumerating_rosters(self):
    chars = tuple(c.value for c in sim_env.SUPPORTED_CHARACTERS[:10])
    spec = 'ALL:Master Player,' + ','.join(
        f'{melee.Character(c).name}:specialist{i}' for i, c in enumerate(chars[:7]))
    config = Matchmaking.build(chars, (spec, spec), ((), ()))
    sampler = Matchmaker(config, 128, 4, 17)
    ids = np.arange(128)
    sampler.reset(ids, np.zeros((128, 4)), np.zeros(128))
    seen = [set() for _ in ids]
    rng = np.random.default_rng(3)
    for _ in range(32):
      for lane in ids:
        seen[lane].add(tuple(sampler.assignments[lane]['character']))
      duration = rng.integers(100, 1000, 128)
      # Make one character's games systematically longer to exercise exposure
      # balancing rather than just counting completed matches.
      duration *= np.where(sampler.assignments['character'][:, 0] == chars[0], 4, 1)
      sampler.reset(ids, np.repeat(duration[:, None], 4, axis=1), duration)
    self.assertTrue(all(len(rosters) > 10 for rosters in seen))
    for frames in sampler.character_frames:
      share = frames / frames.sum()
      np.testing.assert_allclose(share, .1, atol=.025)
    np.testing.assert_array_equal(sampler.live_characters.sum(axis=1), 128)
    np.testing.assert_array_equal(sampler.live_names.sum(axis=(1, 2)), 128)
    np.testing.assert_array_equal(sampler.live_pairs.sum(axis=(1, 2)), 128)
    self.assertTrue(np.all(sampler.live_characters >= 0))
    self.assertTrue(np.all(sampler.pair_frames > 0))
    for port, team in enumerate(sampler.teams):
      for character, name in sampler.assignments[:, port]:
        self.assertIn(int(name), config.allowed[team][chars.index(int(character))])

  def test_partial_reset_preserves_other_assignments_and_is_seeded(self):
    a, b = (Matchmaker(rules(), 8, 4, 19) for _ in range(2))
    for ids in (np.arange(8), np.array([1, 5]), np.array([2]), np.arange(8)):
      before = a.assignments.copy()
      for sampler in (a, b):
        sampler.reset(ids, np.full((len(ids), 4), 300), np.full(len(ids), 400))
      np.testing.assert_array_equal(a.assignments, b.assignments)
      untouched = np.setdiff1d(np.arange(8), ids)
      np.testing.assert_array_equal(a.assignments[untouched], before[untouched])

  def test_restored_players_use_names_allowed_by_their_new_policy_role(self):
    config = Matchmaking.build((melee.Character.FOX, melee.Character.SHEIK),
        ('FOX:Cody,SHEIK:Darkatma', 'ALL:Cody,Darkatma'), ((), ()))
    sampler = Matchmaker(config, 1, 3, 17)
    sampler.reset([0], np.zeros((1, 3)), np.zeros(1))
    restored = sampler.assignments.copy()
    restored['character'][0] = [melee.Character.SHEIK.value, melee.Character.FOX.value,
                                 melee.Character.SHEIK.value]
    restored['name'][0] = [config.names.index('Cody'), config.names.index('Cody'),
                          config.names.index('Darkatma')]
    sampler.restore([0], restored)
    self.assertEqual(sampler.assignments['name'][0, 0], config.names.index('Darkatma'))
    np.testing.assert_array_equal(sampler.assignments[0, 1:], restored[0, 1:])
    np.testing.assert_array_equal(sampler.live_characters.sum(axis=1), 1)


class DynamicEnvironmentTest(unittest.TestCase):
  def test_mixed_workers_publish_assignments_with_the_matching_observation(self):
    players = [{p: dolphin.AI() for p in range(1, n + 1)} for n in (2, 2, 3, 3, 4, 4)]
    env = sim_env.MultiprocessSimEnvironment(num_envs=6, inner_batch_size=2,
        players=players, stage=[melee.Stage.BATTLEFIELD] * 6, matchmaking=rules(),
        max_frame_id=3, seed_offset=7, frame_buffer_length=16, runahead=2)
    controls = sim_env.neutral_controllers(18)
    previous = None
    changes = 0
    try:
      for _ in range(270):
        game = env.pop()
        assignments = env.assignments.copy()
        np.testing.assert_array_equal(game.game.p0.character, assignments['character'])
        self.assertTrue(np.all(assignments['name'] >= 0))
        if previous is not None:
          changed = previous != assignments
          self.assertFalse(np.any(changed & ~game.needs_reset))
          changes += changed.sum()
        previous = assignments
        env.push(controls)
      self.assertGreater(changes, 18)
      self.assertTrue(all('names' in game for game in env.pop_completed_games()))
    finally:
      env.stop()

  def test_assignments_change_only_on_reset_and_match_the_actual_roster(self):
    env = sim_env.SimBatchedEnvironment(num_envs=2,
        players={p: dolphin.AI() for p in range(1, 5)}, matchmaking=rules(),
        character_pool=CHARACTERS, max_frame_id=1, seed_offset=7, frame_buffer_length=16)
    controls = {p: sim_env.neutral_controllers(2) for p in range(1, 5)}
    changes = 0
    try:
      previous = env._assignments.copy()
      for _ in range(750):
        reset = env.advance(controls)
        changed = np.any(previous != env._assignments, axis=1)
        self.assertFalse(np.any(changed & ~reset))
        changes += changed.sum()
        game = env.current_state()
        for port in range(4):
          np.testing.assert_array_equal(game.gamestates[port + 1].p0.character,
                                        env._assignments['character'][:, port])
        previous = env._assignments.copy()
      self.assertGreater(changes, 4)
      while not env.last_step_info.terminal['done'].all():
        env.advance(controls)
      env.reset([1])
      first = env._assignments[1].copy()
      np.testing.assert_array_equal(env.advance(controls), [True, False])
      np.testing.assert_array_equal(env._assignments[1], first)
    finally:
      env.stop()


if __name__ == '__main__':
  unittest.main()
