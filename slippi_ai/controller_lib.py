import random
import collections

import numpy as np

import melee

from slippi_ai.types import Buttons, Controller, Stick
from slippi_ai import types, controller_nerfs

# this will be the autoregressive order in embed.py
LEGAL_BUTTONS = [
    melee.Button.BUTTON_A,
    melee.Button.BUTTON_B,
    melee.Button.BUTTON_X,
    melee.Button.BUTTON_Y,
    melee.Button.BUTTON_Z,
    melee.Button.BUTTON_L,
    melee.Button.BUTTON_R,
    melee.Button.BUTTON_D_UP,
]

def send_controller(controller: melee.Controller, controller_state: Controller):
  """Raw transport; policy callers use ControllerSender to honor model behavior."""
  for b in LEGAL_BUTTONS:
    if getattr(controller_state.buttons, b.value):
      controller.press_button(b)
    else:
      controller.release_button(b)
  main_stick = controller_state.main_stick
  controller.tilt_analog(melee.Button.BUTTON_MAIN, main_stick.x, main_stick.y)
  c_stick = controller_state.c_stick
  controller.tilt_analog(melee.Button.BUTTON_C, c_stick.x, c_stick.y)
  controller.press_shoulder(melee.Button.BUTTON_L, controller_state.shoulder)


class ControllerSender:
  """Shared policy-to-Dolphin boundary, including execution and rollback reuse."""

  @classmethod
  def from_checkpoint(cls, model_config, **kwargs):
    return cls(controller_nerfs.config_from_checkpoint(model_config), **kwargs)

  def __init__(self, config, port=1, seed_offset=0):
    self.config = config
    self.port = port
    self.execution = controller_nerfs.Controllers.build({port: config}, 1, seed_offset)
    self._cache = collections.OrderedDict() if self.execution is not None else None
    self._last_frame = None

  def reset(self):
    if self.execution is not None:
      self.execution.reset([0])
      self._cache.clear()
      self._last_frame = None

  def send(self, controller, requested, frame):
    executed = requested
    if self.execution is not None:
      if frame == -123 and self._last_frame != -123:
        self.reset()
      if frame not in self._cache:
        if self._last_frame is not None and frame <= self._last_frame:
          raise ValueError('Controller rollback exceeds the retained 512-frame execution history')
        c = self.execution.apply({self.port: requested})[self.port]
        executed = Controller(Stick(*(x[0] for x in c.main_stick)),
            Stick(*(x[0] for x in c.c_stick)), c.shoulder[0],
            Buttons(*(x[0] for x in c.buttons)))
        self._cache[frame] = executed
        self._last_frame = frame
        if len(self._cache) > 512:
          self._cache.popitem(last=False)
      else:
        executed = self._cache[frame]
    send_controller(controller, executed)
    return executed


def neutral_controller(shape) -> Controller:
  shape = tuple(int(x) for x in shape)
  return Controller(
      main_stick=Stick(
          x=np.full(shape, 0.5, dtype=np.float32),
          y=np.full(shape, 0.5, dtype=np.float32),
      ),
      c_stick=Stick(
          x=np.full(shape, 0.5, dtype=np.float32),
          y=np.full(shape, 0.5, dtype=np.float32),
      ),
      shoulder=np.zeros(shape, dtype=np.float32),
      buttons=Buttons(**{
          name: np.zeros(shape, dtype=np.bool_)
          for name in Buttons._fields
      }),
  )

RawTrigger = int
TRIGGER_DEADZONE = 43

RAW_TRIGGERS = [0] + list(range(TRIGGER_DEADZONE, 141))

def from_raw_trigger(x: RawTrigger) -> float:
  return x / 140

def to_raw_trigger(x: float) -> RawTrigger:
  return np.round(x * 140).astype(np.int32)

RawAxis = int

def from_raw_axis(x: RawAxis) -> float:
  return (x + 80) / 160

def to_raw_axis(x: float) -> RawAxis:
  return np.round(x * 160 - 80).astype(np.int32)

def is_deadzone(x: RawAxis) -> bool:
  return x != 0 and abs(x) < 23

def is_valid_raw_stick(xy) -> bool:
  x, y = xy

  if x * x + y * y > 80 * 80:
    return False

  if is_deadzone(x) or is_deadzone(y):
    return False

  return True

all_raw = [(x, y) for x in range(-80, 81) for y in range(-80, 81)]
VALID_RAW_STICKS = list(filter(is_valid_raw_stick, all_raw))

def to_raw_controller(c: Controller):
  return c._replace(
      main_stick=types.Stick(*map(to_raw_axis, c.main_stick)),
      shoulder=to_raw_trigger(c.shoulder),
  )

def controllers_equivalent(c1: Controller, c2: Controller):
  return to_raw_controller(c1) == to_raw_controller(c2)

# Pressing L/R/Z messes up the trigger values.
NON_SHOULDER_BUTTONS = [
    melee.Button.BUTTON_A,
    melee.Button.BUTTON_B,
    melee.Button.BUTTON_X,
    melee.Button.BUTTON_Y,
    # melee.Button.BUTTON_Z,
    # melee.Button.BUTTON_L,
    # melee.Button.BUTTON_R,
    # melee.Button.BUTTON_D_UP,
]

def random_valid_controller() -> Controller:
  main_xy = map(from_raw_axis, random.choice(VALID_RAW_STICKS))
  main_stick = types.Stick(*main_xy)
  c_stick = types.Stick(0.5, 0.5)  # TODO: what are valid C-sticks?

  shoulder = from_raw_trigger(random.choice(RAW_TRIGGERS))

  button = random.choice(NON_SHOULDER_BUTTONS + [None])
  # button = None
  is_pressed = {b.value: (b == button) for b in LEGAL_BUTTONS}
  buttons = types.Buttons(**is_pressed)

  return types.Controller(
      main_stick=main_stick,
      c_stick=c_stick,
      shoulder=shoulder,
      buttons=buttons,
  )
