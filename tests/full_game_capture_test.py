import unittest

import numpy as np

from slippi_db.full_game_capture import action_mask


class FullGameCaptureTest(unittest.TestCase):
  def test_action_mask_stays_clear_during_countdown_and_elimination(self):
    slot = np.dtype([('source_player', 'u1'), ('present', 'u1'), ('stocks', 'u1')])
    frames = np.zeros(7, dtype=[('frame_id', 'i4'), ('slots', slot, 4)])
    frames['frame_id'] = np.arange(-1, 6)
    frames['slots']['source_player'] = [1, 3, 0, 2]
    frames['slots']['present'] = 1
    frames['slots']['stocks'] = 1
    frames['slots']['stocks'][3:5, 2] = 0

    # Port 0 is eliminated for two frames and then steals a teammate's stock.
    # Include the transition that revives it and honor the selected team.
    np.testing.assert_array_equal(action_mask(frames, 0), [0, 9, 9, 8, 9, 9])
    np.testing.assert_array_equal(action_mask(frames, 1), [0, 6, 6, 6, 6, 6])
    np.testing.assert_array_equal(action_mask(frames, -1), [0, 15, 15, 14, 15, 15])


if __name__ == '__main__':
  unittest.main()
