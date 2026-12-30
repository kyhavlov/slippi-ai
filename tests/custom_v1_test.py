"""Controller tokens must survive integer transport and Melee stick processing."""
import unittest

import numpy as np

from slippi_ai import controller_lib, controller_nerfs
from slippi_ai.action_space import custom_v1
from slippi_ai.types import Stick


class PolarStickTest(unittest.TestCase):

  def test_decoded_labels_survive_game_processing(self):
    config = custom_v1.Config.default()
    raw = np.asarray(controller_lib.VALID_RAW_STICKS)
    inputs = Stick(*custom_v1.stick_from_raw(raw).T)
    for stick in (config.main_stick_config, config.c_stick_config):
      with self.subTest(stick=stick):
        bucketer = stick.create_bucketer()
        labels = bucketer.bucket(inputs)
        decoded = np.asarray(bucketer.decode(labels)).T
        sent = custom_v1.stick_to_raw(decoded)
        processed = controller_nerfs.processed_stick(sent)
        observed = Stick(*custom_v1.stick_from_raw(processed).T)
        np.testing.assert_array_equal(bucketer.bucket(observed), labels)

  def test_shallow_diagonals_preserve_training_labels_and_down_input(self):
    b = custom_v1.Config.default().main_stick_config.create_bucketer()
    # Old centers (40, -16) and (77, -23) both lose Y, the latter only
    # after the radial clamp truncates the vertical component to -22.
    raw = np.array([[-50, -30], [50, -30], [-75, -25], [75, -25]])
    labels = b.bucket(Stick(*custom_v1.stick_from_raw(raw).T))
    np.testing.assert_array_equal(labels, [6, 12, 24, 50])
    decoded = b.decode(labels.reshape(2, 2))
    np.testing.assert_array_equal(custom_v1.stick_to_raw(decoded.x), [[-40, 40], [-76, 76]])
    np.testing.assert_array_equal(custom_v1.stick_to_raw(decoded.y), np.full((2, 2), -23))
    self.assertEqual(decoded.x.dtype, np.float32)
    self.assertEqual(decoded.y.dtype, np.float32)

  def test_unchanged_centers_and_labels_without_a_valid_representative(self):
    b = custom_v1.Config.default().main_stick_config.create_bucketer()
    # 51 is close enough to horizontal that no game-valid vector maps to it.
    for label in (0, 9, 21, 45, 51):
      radius, _ = b.ragged_cartesian.from_label(label)
      angle = b.angle_table[label]
      raw = b.radius_table[radius] * np.array([np.cos(angle), np.sin(angle)])
      np.testing.assert_array_equal(b.decode(label), custom_v1.stick_from_raw(raw))
