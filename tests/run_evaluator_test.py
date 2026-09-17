import unittest

import numpy as np
import melee

from scripts.run_evaluator import balanced_assignments, names_for_ports, side_indices
from slippi_ai.sim_env.matchmaking import checkpoint_names


class AssignmentTest(unittest.TestCase):
  def test_each_checkpoint_uses_its_own_training_pairings(self):
    names = ['Master Player', 'Cody', 'Ralph', 'Darkatma', 'Dragunov']
    actor = dict(use_sim_envs=True, sim_character_pool='fox,falco,sheik,marth')
    baseline = dict(name_map=dict(zip(names, range(5))),
                    rl_config=dict(actor=actor, agent=dict(name=names)))
    restricted = dict(name_map=baseline['name_map'], rl_config=dict(actor=actor, agent=dict(
        name=names, name_allowlist='ALL:Master Player,FOX:Cody,FALCO:Ralph,SHEIK:Darkatma,MARTH:Dragunov')))
    chars = [c.value for c in (melee.Character.FOX, melee.Character.FALCO,
                               melee.Character.SHEIK, melee.Character.MARTH)]
    rosters = balanced_assignments(np.random.default_rng(0), chars, 128, 4)
    for state, expected_pairs in ((baseline, 20), (restricted, 8)):
      assigned, rules = checkpoint_names(np.random.default_rng(1), state, rosters, None)
      self.assertEqual(len(set(zip(rosters.flat, assigned.flat))), expected_pairs)
      for port in range(4):
        for character in chars:
          chosen = assigned[rosters[:, port] == character, port]
          values, counts = np.unique(chosen, return_counts=True)
          self.assertEqual(set(values), set(rules[melee.Character(character).name.lower()]))
          self.assertLessEqual(counts.max() - counts.min(), 1)
    with self.assertRaisesRegex(ValueError, 'outside'):
      checkpoint_names(np.random.default_rng(1), restricted,
                       np.array([[melee.Character.PEACH.value] * 4]), None)

    common = restricted['rl_config']['agent']['name_allowlist']
    for state in (baseline, restricted):
      assigned, rules = checkpoint_names(np.random.default_rng(1), state, rosters, None,
                                          allowlist=common)
      self.assertEqual(len(set(zip(rosters.flat, assigned.flat))), 8)
      for character, name in zip(rosters.flat, assigned.flat):
        self.assertIn(name, rules[melee.Character(character).name.lower()])
    with self.assertRaisesRegex(ValueError, 'outside'):
      checkpoint_names(np.random.default_rng(1), restricted, rosters, None,
                       allowlist='ALL:Master Player,FOX:Ralph')

  def test_each_port_balances_names_reproducibly(self):
    names = ['Cody', 'Ralph', 'Darkatma', 'Amsa']
    assigned = balanced_assignments(np.random.default_rng(7), names, 128, 4)
    repeated = balanced_assignments(np.random.default_rng(7), names, 128, 4)
    np.testing.assert_array_equal(assigned, repeated)
    for port in range(4):
      values, counts = np.unique(assigned[:, port], return_counts=True)
      self.assertEqual(set(values), set(names))
      np.testing.assert_array_equal(counts, [32] * 4)
    self.assertFalse(np.array_equal(assigned[:, 0], assigned[:, 1]))

  def test_nondivisible_pool_is_balanced_within_one(self):
    assigned = balanced_assignments(np.random.default_rng(7), range(6), 32, 4)
    for port in range(4):
      counts = np.bincount(assigned[:, port])
      self.assertLessEqual(counts.max() - counts.min(), 1)

  def test_team_names_follow_port_major_agent_batch(self):
    assigned = np.array([['a1', 'a2', 'a3', 'a4'], ['b1', 'b2', 'b3', 'b4']])
    self.assertEqual(names_for_ports(assigned, (1, 4)), ['a1', 'b1', 'a4', 'b4'])
    self.assertEqual(names_for_ports(assigned, (2, 3)), ['a2', 'b2', 'a3', 'b3'])

  def test_parallel_side_partition_controls_the_correct_teammates(self):
    teams = (0, 1, 1, 0)
    assignments = np.array([0, 0, 1, 1])
    indices = side_indices(teams, assignments)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(16))
    for model, rows in indices.items():
      for lane in range(4):
        ports = [row // 4 for row in rows if row % 4 == lane]
        expected_team = assignments[lane] if model == 1 else 1 - assignments[lane]
        self.assertEqual(ports, [port for port, team in enumerate(teams) if team == expected_team])


if __name__ == '__main__':
  unittest.main()
