"""Compare local bot commands with Slippi's next physical controller sample."""
from collections import defaultdict
from dataclasses import dataclass, field
import logging
import math

from slippi_ai.controller_lib import LEGAL_BUTTONS


def _stick(xy):
  return tuple(round((float(x) - .5) * 160) for x in xy)


def _expected(action):
  # Use ControllerSender's executed action, after any deliberate input delays.
  buttons = tuple(bool(getattr(action.buttons, b.value)) for b in LEGAL_BUTTONS)
  # PRE has raw main-stick coordinates but only the processed C-stick.
  # Match Melee's radial clamp and deadzone (e.g. 57,57 becomes 56,56).
  x, y = _stick(action.c_stick)
  scale = 80 / max(80, math.hypot(x, y))
  c = tuple(v if abs(v) > 22 else 0 for v in (int(x * scale), int(y * scale)))
  # Slippi combines the triggers. Digital L/R and Z can override the analog value.
  shoulder = None if action.buttons.L or action.buttons.R or action.buttons.Z else round(
      float(action.shoulder) * 140)
  return buttons, _stick(action.main_stick), c, shoulder


def _received(state, check_shoulder):
  return (tuple(state.button[b] for b in LEGAL_BUTTONS), state.raw_main_stick,
          _stick(state.c_stick), round(float(state.l_shoulder) * 140) if check_shoulder else None)


@dataclass
class _Window:
  checked: int = 0
  changes: int = 0
  wrong: int = 0
  missed_changes: int = 0
  no_wait: int = 0
  first: int = 0
  streak: int = 0
  longest: int = 0
  fields: set = field(default_factory=set)

  def check(self, frame, expected, actual, changed, waited):
    self.checked += 1
    self.changes += changed
    if expected == actual:
      self.streak = 0
      return
    self.wrong += 1
    self.missed_changes += changed
    self.no_wait += int(not waited)
    self.first = self.first or frame
    self.streak += 1
    self.longest = max(self.longest, self.streak)
    for key, sent, seen in zip(('buttons', 'main', 'C', 'trigger'), expected, actual):
      if sent != seen:
        self.fields.add(key)

  def summary(self):
    text = (f'{self.wrong}/{self.checked} mismatches, '
            f'{self.missed_changes}/{self.changes} changes missed')
    if self.wrong:
      text += (f', {self.no_wait} without inference wait, first f{self.first}, '
               f'longest {self.longest}f, {"/".join(sorted(self.fields))}')
    return text


class InputDelivery:
  """Check the just-sent command on the next PRE in a local zero-delay game.

  Keep the pending command and change history across 300-frame reports, but
  never match across missing samples, stock transitions or game resets.
  """

  def __init__(self):
    self.pending = {}
    self.previous = {}
    self.windows = defaultdict(_Window)
    self.start = self.end = None

  def sent(self, game, port, action, waited):
    player = game.players.get(port)
    if game.frame >= 0 and player is not None and player.stock > 0:
      self.pending[port] = (int(game.frame) + 1, player.stock, _expected(action), waited)

  def observe(self, game):
    frame = int(game.frame)
    if frame <= 0:
      self.report()
      self.pending.clear()
      self.previous.clear()
      return
    for port, (due, stock, expected, waited) in self.pending.items():
      player = game.players.get(port)
      if frame != due or player is None or player.stock != stock:
        continue
      if self.start is None:
        self.start = frame
      self.end = frame
      window = self.windows[port]
      last, old = self.previous.get(port, (None, None))
      consecutive = last == frame - 1
      if not consecutive:
        window.streak = 0
      actual = _received(player.controller_state, expected[-1] is not None)
      window.check(frame, expected, actual, consecutive and old != expected, waited)
      self.previous[port] = frame, expected
    self.pending.clear()

  def report(self):
    if self.windows:
      log = logging.warning if any(w.wrong for w in self.windows.values()) else logging.info
      log('Input delivery f%d-%d | %s', self.start, self.end, ' | '.join(
          f'P{port} {window.summary()}' for port, window in sorted(self.windows.items())))
      self.windows.clear()
      self.start = self.end = None
