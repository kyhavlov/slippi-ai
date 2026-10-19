"""Pre-update value forecasts scored against completed, unbootstrapped returns."""

import collections

import numpy as np
import melee


class Calibration:
  def __init__(self, modes, ages=(0, 120, 600, 1800, 7200, 14400, 21600, 25200, 27000),
               practice_roles=None):
    self.modes = np.asarray(modes)
    self.practice_roles = (np.full(len(modes), -1) if practice_roles is None
                           else np.asarray(practice_roles))
    self.ages = ages
    shape = (len(ages), len(modes))
    self.active = np.zeros(shape, bool)
    self.prediction = np.zeros(shape)
    self.returns = np.zeros(shape)
    self.weight = np.ones(shape)
    self.batch = np.zeros(shape, np.int64)
    self.character = np.zeros(shape, np.uint8)
    self.clock = np.zeros(shape, np.float32)
    self.age = np.full(len(modes), -1, np.int64)
    self.stats = collections.defaultdict(lambda: np.zeros(6))

  def update(self, predictions, rewards, outcome, resetting, valid, discount, step, games=None):
    predictions, rewards = np.asarray(predictions), np.asarray(rewards)
    for t in range(len(rewards)):
      reset = resetting[t]
      self.active[:, reset | outcome.truncated[t] | outcome.terminal[t]] = False
      self.age[reset] = 0
      for a, age in enumerate(self.ages):
        start = ((self.age == age) & valid[t] & ~outcome.truncated[t]
                 & ~outcome.terminal[t] & ~resetting[t + 1])
        self.active[a, start] = True
        self.prediction[a, start] = predictions[t, start]
        self.returns[a, start] = 0
        self.weight[a, start] = 1
        self.batch[a, start] = step // 100
        if games is not None:
          self.character[a, start] = games.p0.character[t, start]
          self.clock[a, start] = (-1. if isinstance(games.match_time, tuple)
                                  else games.match_time[t, start])
      self.returns += self.weight * rewards[t]
      self.weight *= discount
      finished = outcome.terminal[t + 1] & ~resetting[t + 1]
      # Only two role aggregates: score the observation before a real practice
      # result, including endings at the final observation of a rollout.
      eligible = finished & valid[t] & ~reset & ~outcome.terminal[t] & ~outcome.truncated[t]
      for role, name in enumerate(('defender', 'attacker')):
        selected = eligible & (self.practice_roles == role)
        target = rewards[t, selected]
        error = predictions[t, selected] - target
        if target.size:
          self.stats[f'practice_terminal/{name}'] += [target.size,
              np.square(error).sum(), np.abs(error).sum(), error.sum(),
              np.square(target).sum(), target.sum()]
      for a, age in enumerate(self.ages):
        columns = np.flatnonzero(self.active[a] & finished)
        for column in columns:
          target = self.returns[a, column]
          error = self.prediction[a, column] - target
          key = f'{self.modes[column]}/age_{age}/batch_{self.batch[a, column] * 100:06d}'
          values = [1, error * error, abs(error), error, target * target, target]
          self.stats[key] += values
          if games is not None:
            character = melee.Character(int(self.character[a, column])).name.lower()
            clock = float(self.clock[a, column])
            clock_bucket = 'unlimited' if clock < 0 else str(min(int(clock * 4), 3))
            self.stats[f'{self.modes[column]}/character_{character}/clock_quarter_{clock_bucket}'] += values
      self.active[:, finished | outcome.truncated[t + 1] | resetting[t + 1]] = False
      self.age[self.age >= 0] += 1

  def flush(self):
    result = {}
    for key, (count, squared, absolute, error, target_squared, target) in self.stats.items():
      variance = target_squared / count - (target / count) ** 2
      result[key] = dict(count=int(count), mse=squared / count, mae=absolute / count,
          bias=error / count, zero_mse=target_squared / count,
          target_mean=target / count, target_variance=max(variance, 0))
    self.stats.clear()
    return result
