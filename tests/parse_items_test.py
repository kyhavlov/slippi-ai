from types import SimpleNamespace
import unittest

import numpy as np
import pyarrow as pa

from slippi_db import parse_peppi


def items(ids):
  return SimpleNamespace(
      id=pa.array(ids, type=pa.list_(pa.uint32())),
      type=pa.array(ids, type=pa.list_(pa.uint16())),
      state=pa.array([[frame for _ in row] for frame, row in enumerate(ids)],
                     type=pa.list_(pa.uint8())),
      position=SimpleNamespace(
          x=pa.array([[float(item) for item in row] for row in ids], type=pa.list_(pa.float32())),
          y=pa.array([[-float(item) for item in row] for row in ids], type=pa.list_(pa.float32()))))


class ParseItemsTest(unittest.TestCase):
  def test_empty_spans_preserve_slot_reuse_order_and_all_fields(self):
    ids = [[101, 102], [101, 102], [], [], [103], [], [104, 105]]
    parsed = parse_peppi._parse_items(len(ids), items(ids))
    for slot, expected in zip(parsed[:2],
        ([101, 101, 0, 0, 0, 0, 105], [102, 102, 0, 0, 103, 0, 104])):
      expected = np.array(expected)
      np.testing.assert_array_equal(slot.type, expected)
      np.testing.assert_array_equal(slot.exists, expected != 0)
      np.testing.assert_array_equal(slot.state, np.where(expected != 0, np.arange(len(ids)), 0))
      np.testing.assert_array_equal(slot.x, expected)
      np.testing.assert_array_equal(slot.y, -expected)
    for slot in parsed[2:]:
      self.assertFalse(slot.exists.any())
      self.assertFalse(slot.type.any())

  def test_items_can_disappear_without_an_empty_frame(self):
    parsed = parse_peppi._parse_items(3, items([[1, 2], [2, 3], [3]]))
    np.testing.assert_array_equal(parsed.item_0.type, [1, 3, 3])
    np.testing.assert_array_equal(parsed.item_1.type, [2, 2, 0])

  def test_entirely_empty_item_stream(self):
    for stream in (None, items([[], [], []])):
      parsed = parse_peppi._parse_items(3, stream)
      for slot in parsed:
        for field in slot:
          np.testing.assert_array_equal(field, np.zeros(3))


if __name__ == '__main__':
  unittest.main()
