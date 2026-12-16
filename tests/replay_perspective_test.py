"""Physical controller IDs and observation slots need independent remapping."""

import itertools
from types import SimpleNamespace
import unittest

from melee_sim import dtypes
import numpy as np

from slippi_ai.jax.embed import project_items
from slippi_ai.sim_env.endgames import Receiver
from slippi_ai.sim_env.observations import GameBatchBuffer
from slippi_ai.sim_env.replay_runtime import ReplayPractice


def frames_for(sources):
  n, players = sources.shape
  frame = np.zeros(n, dtypes.gamestate_dtype())
  frame['num_players'] = players
  frame['is_teams'] = players == 4
  storage = np.roll(np.arange(players), 1)
  for name in ('slots', 'followers'):
    frame[name]['source_player'] = 255
    live = frame[name][:, :players]
    live['source_player'] = storage
    live['present'] = 1
    live['stocks'] = 4
    live['pos_x'] = (100 if name == 'followers' else 10) + storage
  items = frame['items']
  items['owner'] = -1
  items[:, : players + 1]['exists'] = 1
  items[:, :players]['owner'] = np.arange(players)
  items[:, : players + 1]['type'] = 99
  items[:, :players]['state'] = 4  # held turnip
  items[:, : players + 1]['spawn_id'] = np.arange(1, players + 2)
  items[:, -1]['owner'] = 1  # An inactive slot must not be interpreted.
  return frame, np.argsort(storage)[sources]


class ReplayPerspectiveTest(unittest.TestCase):
  def test_every_role_and_item_owner_through_policy_projection(self):
    for n in (2, 4):
      with self.subTest(players=n):
        order = np.array(list(itertools.permutations(range(n))))
        frame, slots = frames_for(order)
        source = frame.copy()
        runtime = object.__new__(ReplayPractice)
        runtime.slots = slots
        runtime.order = order
        runtime.players = n
        runtime.output = np.empty_like(frame)
        actual = runtime.logical(frame)
        np.testing.assert_array_equal(actual['slots']['pos_x'][:, :n], 10 + order)
        np.testing.assert_array_equal(actual['followers']['pos_x'][:, :n], 100 + order)
        np.testing.assert_array_equal(actual['items']['owner'][:, :n], np.argsort(order, axis=1))
        np.testing.assert_array_equal(
          actual['items']['owner'][:, n:], source['items']['owner'][:, n:]
        )
        np.testing.assert_array_equal(frame, source)

        # Each native ID holds its own turnip. The order changes per lane.
        games = GameBatchBuffer.from_frame(actual, np.zeros(len(frame), bool), num_players=n).game
        view, _ = project_items(games)
        for perspective, player in enumerate(games[:4]):
          if n == 2 and perspective in (1, 3):
            continue
          expected = 1 if perspective == 0 else 2 if perspective == 1 else 3
          owner = player.x.astype(int) - 10
          np.testing.assert_array_equal(view.relation[np.arange(len(owner)), owner], expected)
        np.testing.assert_array_equal(view.relation[:, n], 0)

  def test_restored_endgame_and_fresh_lane(self):
    order = np.array([[3, 0, 2, 1], [0, 1, 2, 3]])
    frame, slots = frames_for(order)
    receiver = Receiver(
      SimpleNamespace(num_players=3, batch_size=2),
      SimpleNamespace(prefix=18, execution=False),
      delay=18,
      seed=0,
    )
    receiver.restored[:] = [True, False]
    receiver.slot_order[:] = slots
    receiver.sources[:] = order
    receiver.frames[0] = frame
    receiver.frames[0, 0]['items']['owner'][0] = 3
    receiver.age[0] = 0
    from slippi_ai.sim_env.env import neutral_controllers

    controllers = {i: neutral_controllers(2) for i in range(1, 5)}
    for age, expected in [(0, 0), (19, 1)]:
      receiver.age[0] = age
      result = receiver.observe(frame, controllers)
      self.assertEqual(result['items']['owner'][0, 0], expected)
      np.testing.assert_array_equal(result['items']['owner'][1], frame['items']['owner'][1])
      np.testing.assert_array_equal(result['followers']['pos_x'], 100 + order)
      self.assertEqual(frame['items']['owner'][0, 0], 0)
