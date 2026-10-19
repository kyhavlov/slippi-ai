"""Match clock and ledge usage shared by libmelee observation consumers."""

import numpy as np


MATCH_FRAMES = 8 * 60 * 60
LEDGE_LIMIT = 60
LEDGE_CATCH = 252


class MatchRulesTracker:
  """Annotate physical ports once, retaining recent history for rollbacks."""

  def __init__(self, max_frames=MATCH_FRAMES):
    self.max_frames = max_frames
    self.reset()

  def reset(self):
    self.history = {}
    self.last_frame = None
    self.counts = np.zeros(4, np.uint32)
    self.catching = np.zeros(4, bool)

  def update(self, game):
    frame = int(game.frame)
    if self.last_frame is not None and frame < 0 <= self.last_frame:
      self.reset()
    if self.last_frame is not None and frame <= self.last_frame:
      previous = self.history.get(frame - 1)
      if previous is None:
        if frame >= 0:
          raise ValueError(f'Match-rule rollback exceeds retained history: {frame}')
        self.counts = np.zeros(4, np.uint32)
        self.catching = np.zeros(4, bool)
      else:
        self.counts, self.catching = (value.copy() for value in previous)
      for old in tuple(self.history):
        if old >= frame:
          del self.history[old]
    if self.last_frame is None:
      self.history[frame - 1] = (self.counts.copy(), self.catching.copy())
    catching = np.array([
        port in game.players and game.players[port].action.value == LEDGE_CATCH
        for port in range(1, 5)], bool)
    self.counts += catching & ~self.catching
    self.catching = catching
    self.last_frame = frame
    self.history[frame] = (self.counts.copy(), catching.copy())
    while len(self.history) > 512:
      del self.history[next(iter(self.history))]
    game.custom['ledge_grabs'] = self.counts.copy()
    game.custom['match_time'] = (-1. if self.max_frames is None else
        min(max(frame, 0) / self.max_frames, 1.) if self.max_frames else 1.)
