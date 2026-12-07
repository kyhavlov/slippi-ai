import dataclasses
import typing as tp
import unittest

import fancyflags as ff

from slippi_ai import flag_utils


class FlagUtilsTest(unittest.TestCase):

  def test_register_optional_float_flags(self):
    @dataclasses.dataclass
    class Config:
      legacy: tp.Optional[float] = None
      modern: float | None = None
      reversed_union: None | float = None

    flags = flag_utils.get_flags_from_dataclass(Config)
    self.assertEqual(set(flags), {'legacy', 'modern', 'reversed_union'})
    for item in flags.values():
      self.assertIsInstance(item, ff.Float)


if __name__ == '__main__':
  unittest.main()
