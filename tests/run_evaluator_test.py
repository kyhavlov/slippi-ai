import unittest

import numpy as np

from scripts.run_evaluator import balanced_assignments, names_for_ports, side_indices


class AssignmentTest(unittest.TestCase):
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
