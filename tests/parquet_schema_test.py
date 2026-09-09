import unittest

import numpy as np

from slippi_ai import types


class ParquetSchemaTest(unittest.TestCase):
  def test_omitted_optional_observation_preserves_legacy_schema(self):
    game = types._zeros_for_type(types.Game, 4)._replace(fod_platforms=())
    array = types.array_from_nt(game)
    self.assertEqual([field.name for field in array.type],
                     [name for name in types.Game._fields if name != 'fod_platforms'])
    restored = types.game_array_to_nt(array)
    for heights in restored.fod_platforms:
      np.testing.assert_array_equal(heights, np.zeros(4))
    np.testing.assert_array_equal(restored.p0.stocks_left, game.p0.stocks_left)

  def test_populated_optional_observation_is_preserved(self):
    game = types._zeros_for_type(types.Game, 4)
    game.fod_platforms[0][:] = [1, 2, 3, 4]
    array = types.array_from_nt(game)
    self.assertEqual(array.type, types.GAME_TYPE)
    restored = types.game_array_to_nt(array)
    np.testing.assert_array_equal(restored.fod_platforms[0], [1, 2, 3, 4])


if __name__ == '__main__':
  unittest.main()
