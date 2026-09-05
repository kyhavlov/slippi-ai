import unittest
from types import SimpleNamespace

import numpy as np

from slippi_ai import reward


class ApproachTest(unittest.TestCase):
  def test_coordinate_math_matches_vector_projection_and_respawn_mask(self):
    rng = np.random.default_rng(7)
    for shape in ((81,), (81, 32)):
      player = SimpleNamespace(
          x=rng.uniform(-100, 100, shape).astype(np.float32),
          y=rng.uniform(-50, 70, shape).astype(np.float32),
          action=rng.integers(0, 30, shape, dtype=np.uint16))
      xy = np.stack([player.x, player.y], axis=-1)
      opponent = rng.uniform(-100, 100, xy.shape).astype(np.float32)
      opponent[8] = xy[8]
      delta = opponent - xy
      direction = delta / (np.sqrt(np.square(delta).sum(axis=-1, keepdims=True)) + 1e-6)
      expected = (np.diff(xy, axis=0) * direction[:-1]).sum(axis=-1)
      respawn = (player.action[:-1] <= 10) & (player.action[1:] > 10)
      expected = np.where(respawn, 0, expected)
      np.testing.assert_array_equal(reward._compute_approach_core(player, opponent), expected)


if __name__ == '__main__':
  unittest.main()
