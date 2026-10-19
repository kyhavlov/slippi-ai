"""Small file-based overrides, evaluated at policy-update boundaries."""

import json
import math
from pathlib import Path

from absl import logging


REWARD_NAMES = ('damage_ratio', 'ledge_grab_penalty', 'approaching_factor',
                'stalling_penalty', 'zelda_penalty', 'teammate_hit_discount')
NAMES = ('kl_teacher_weight', 'reward_halflife') + REWARD_NAMES + (
    'learning_rate', 'value_learning_rate')


def validate(settings):
  if not isinstance(settings, dict) or settings.keys() - set(NAMES):
    raise ValueError(f'Expected an object with fields from {NAMES}')
  for name, spec in settings.items():
    values = [spec]
    if isinstance(spec, dict):
      if set(spec) != {'start_update', 'end_update', 'from', 'to'}:
        raise ValueError(f'{name}: ramp needs start_update, end_update, from, to')
      start, end = spec['start_update'], spec['end_update']
      if type(start) is not int or type(end) is not int or not 1 <= start < end:
        raise ValueError(f'{name}: ramp needs integer end_update > start_update >= 1')
      values = [spec['from'], spec['to']]
    for value in values:
      if value is None and name == 'reward_halflife' and not isinstance(spec, dict):
        continue  # Explicit undiscounted objective; finite half-lives can be ramped.
      if (type(value) not in (int, float) or not math.isfinite(value)
          or value > float.fromhex('0x1.fffffep127')
          or value < 0 or (name == 'reward_halflife' and value == 0)):
        raise ValueError(f'{name}: expected a finite nonnegative value (positive half-life)')


class Controls:
  def __init__(self, path, settings=None):
    self.path = Path(path)
    # Restore only controls still supported by this version.
    self.settings = {name: value for name, value in (settings or {}).items() if name in NAMES}
    validate(self.settings)
    self._stamp = None

  def poll(self, update):
    try:
      stat = self.path.stat()
      stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
      if stamp == self._stamp:
        return
      self._stamp = stamp
      changes = json.loads(self.path.read_text())
      validate(changes)
    except FileNotFoundError:
      return  # The checkpoint's last accepted settings remain in force.
    except (OSError, ValueError) as error:
      logging.error('Live controls rejected; keeping current settings: %s', error)
      return
    changed = {key: value for key, value in changes.items()
               if self.settings.get(key, object()) != value}
    if changed:
      self.settings.update(changed)
      logging.info('Live controls accepted before policy update %d: %s',
                   update, json.dumps(changed, sort_keys=True))

  def values(self, update):
    result = {}
    for name, spec in self.settings.items():
      if isinstance(spec, dict):
        progress = min(max((update - spec['start_update']) /
                           (spec['end_update'] - spec['start_update']), 0.), 1.)
        result[name] = spec['from'] + progress * (spec['to'] - spec['from'])
      else:
        result[name] = spec
    return result
