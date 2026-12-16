"""Recorded recovery setup and reactive wall tech for human Armada shine starts."""

import numpy as np

from slippi_ai.sim_env.endgames import copy_controller
from slippi_db.replay_situations import UP_B_CHARGE


class ArmadaDefense:
  """Only operates on the nonlearning defender. Fox is always live after handoff."""

  def __init__(self, n):
    self.opening = [None] * n
    self.scripted, self.reacting, self.tech, self.started, self.charged = (
      np.zeros(n, bool) for _ in range(5)
    )

  def reset(self, i, bank, row):
    self.opening[i] = None
    if row['name'] == 'armada_shine':
      self.opening[i] = bank.controls(row, 'suffix')[: row['hit'], 0].copy()
    self.scripted[i] = self.reacting[i] = self.tech[i] = self.started[i] = False
    self.charged[i] = False

  def apply(self, rt):
    # Match the recorded approach up to the interception, then attempt the
    # earliest wall tech and a second recovery. Relinquish control on safety/KO.
    self.scripted.fill(False)
    clock = rt.follow
    for i, inputs in enumerate(self.opening):
      if inputs is None or rt.hold[i] or clock.done[i] or clock.death[i] or clock.safe[i]:
        continue
      self.scripted[i] = True
      action = rt.commands['players'][i, 0]
      prev = rt.owner._observation_frame['slots'][i, 0]
      state = prev['action_id']
      x, y = prev['pos_x'], prev['pos_y']
      edge, floor = rt.scores.edge[i], rt.scores.floor[i]
      far = abs(x) > edge or y < floor
      self.charged[i] |= state == UP_B_CHARGE and far
      frame = clock.frames[i]
      self.reacting[i] |= frame >= len(inputs) or rt.scores.events['hit'][i] > 0
      if not self.reacting[i]:
        rt.commands['players'][i, 0] = inputs[frame]
        continue
      side = -1 if x < 0 else 1
      rt.commands['players'][i, 0] = 0
      action['main_stick_x'] = 0.5 - 0.5 * side
      action['main_stick_y'] = action['c_stick_x'] = action['c_stick_y'] = 0.5
      if state == UP_B_CHARGE:
        dx, dy = (edge - 9) * side - x, floor + 15 - y
        scale = 0.5 / max(1, abs(dx), abs(dy))
        action['main_stick_x'] = 0.5 + dx * scale
        action['main_stick_y'] = 0.5 + dy * scale
      elif (
        far
        and not self.started[i]
        and not prev['hitstun']
        and not prev['hitlag']
        and state in (29, 30, 31, 32, 33, 34, 38, 87, 88, 89, 90, 91)
      ):
        action['buttons']['B'] = True
        action['main_stick_x'], action['main_stick_y'] = 0.5, 1.0
        self.started[i] = True
      if rt.scores.events['shine'][i] and not self.tech[i] and prev['hitlag'] <= 1:
        action['buttons']['L'] = True
        self.tech[i] = True
    copy_controller(rt.owner._last_controllers[1], rt.commands['players'][:, 0])
