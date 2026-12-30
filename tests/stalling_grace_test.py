"""Consecutive-frame stalling, including overlap between adjacent 18/6 rollouts."""

import unittest
import numpy as np
from slippi_ai.msl import reward


class StallingGraceTest(unittest.TestCase):
  def frames(self, steps=168, lanes=3):
    frames = np.zeros((steps + 1, lanes), reward.FRAME_DTYPE)
    frames['edge_x'] = 80
    p = frames['players']
    p['present'][:, :, [0, 2]] = p['stocks'][:, :, [0, 2]] = 1
    p['team'][:, :, 2:] = 1
    p['action'][:] = 14
    p['x'][:, :, 0] = 131
    return frames

  def score(self, frames, state, **kwargs):
    return reward.compute(
      frames,
      stalling_penalty=0.1,
      stalling_threshold=50,
      stalling_grace_frames=30,
      stall_streaks=state,
      **kwargs,
    )

  def test_overlap_and_both_sides(self):
    f = self.frames()
    p = f['players']
    p['x'][:70, :, 0] = 130  # equality is in bounds
    p['x'][:, :, 2] = 0
    p['x'][:, 1, 0] = 0
    p['y'][70:, 1, 2] = -51
    p['x'][70:, 2, 0] = 111
    p['y'][70:, 2, 0] = 100
    state = np.zeros((3, 4), np.uint32)
    whole = self.score(f, state.copy())
    a = self.score(f[:85], state)
    np.testing.assert_array_equal(state[:, [0, 2]], [[15, 0], [0, 15], [15, 0]])
    b = self.score(f[84:], state)
    np.testing.assert_array_equal(np.concatenate([a, b]), whole)
    np.testing.assert_array_equal(whole[:99], 0)
    np.testing.assert_allclose(
      whole[99:], np.tile([-0.1 / 60, 0.1 / 60, -0.1 / 60], (69, 1)), rtol=1e-6
    )

  def test_pause_reset_death_exit_and_shared_objective(self):
    f = self.frames()
    f['players']['x'][46, 0, 0] = 130
    f['players']['action'][46, 1, 0] = 2
    f['is_resetting'][46, 2] = True
    valid = np.ones((168, 3), np.float32)
    valid[:12] = 0
    state = np.zeros((3, 4), np.uint32)
    primary, baseline, components = self.score(
      f, state, live_weights=valid, baseline_configs=[{'stock_scale': 0.0}], components=True
    )
    stall = components['stalling']
    np.testing.assert_array_equal(stall[:42], 0)
    np.testing.assert_allclose(stall[42:45], -0.1 / 60)
    np.testing.assert_array_equal(stall[45:76], 0)
    np.testing.assert_allclose(stall[76, 0], -0.1 / 60)
    self.assertEqual(stall[76, 1], 0)
    np.testing.assert_allclose(stall[76, 2], -0.1 / 60)
    np.testing.assert_allclose(stall[77:], -0.1 / 60)
    np.testing.assert_array_equal(stall, baseline)
    self.assertEqual(primary[45, 1], -1)
    # Repeated baseline evaluation cannot advance the clock twice.
    np.testing.assert_array_equal(state[:, 0], 30)

  def test_only_out_of_bounds_players_in_a_team_pay(self):
    f = self.frames(33)
    f['is_teams'] = True
    f['players']['stocks'] = f['players']['present'] = 1
    f['players']['x'][:, 1, 1] = 140
    f['players']['x'][:, 2, 3] = -140
    y = self.score(f, np.zeros((3, 4), np.uint32))
    np.testing.assert_array_equal(y[:30], 0)
    np.testing.assert_allclose(y[30:], np.tile([-0.05 / 60, -0.1 / 60, 0], (3, 1)), rtol=1e-6)
    legacy = reward.compute(f, stalling_penalty=0.1, stalling_threshold=50)
    np.testing.assert_array_equal(legacy[:3], y[30:])

  def test_omitted_or_wrong_sized_counters_fail(self):
    for state in [None, np.zeros((2, 4), np.uint32), np.zeros((3, 4), np.uint16)]:
      with self.assertRaises(ValueError):
        self.score(self.frames(), state)


if __name__ == '__main__':
  unittest.main()
