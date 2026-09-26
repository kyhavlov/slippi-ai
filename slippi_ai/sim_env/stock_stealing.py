"""Automatic stock stealing for simulated team games."""

import melee_sim
from melee_sim import dtypes
import numpy as np


class EnvBatch(melee_sim.EnvBatch):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._dead_frames = np.zeros((self.batch_size, 4), np.int32)
    self._pressed = np.zeros((self.batch_size, 4), bool)
    self._step_mask = None

  def reset_all(self):
    super().reset_all()
    self._dead_frames.fill(0)
    self._pressed.fill(False)

  def reset_matches(self, env_ids):
    super().reset_matches(env_ids)
    self._dead_frames[env_ids] = 0
    self._pressed[env_ids] = False

  def step(self, step_mask=None):
    self._step_mask = step_mask
    super().step(step_mask)

  def _inputs_for_frame(self, frame):
    inputs = super()._inputs_for_frame(frame)
    slots = self.current_frame['slots']
    roster = slots['source_player'] != 255
    dead = roster & (slots['stocks'] == 0)
    if self._step_mask is not None:
      dead &= self._step_mask[:, None].astype(bool)
    self._dead_frames[:] = np.where(dead, np.minimum(self._dead_frames + 1, 120), 0)
    teammates = slots['team_id'][:, :, None] == slots['team_id'][:, None, :]
    donor = (teammates & (roster & (slots['stocks'] > 1))[:, None, :]).any(axis=2)
    # Match the Dolphin watcher: wait two seconds, then pulse until respawn.
    self._pressed[:] = dead & (self._dead_frames >= 120) & donor & ~self._pressed
    lanes, slot_ids = np.nonzero(self._pressed)
    if lanes.size:
      if self.buffers.action_format == 'raw':
        inputs = inputs.copy()
      buttons = dtypes.view_raw(inputs, dtypes.input_dtype())['players']['buttons']
      buttons[lanes, slots['source_player'][lanes, slot_ids]] |= 0x1000
    return inputs
