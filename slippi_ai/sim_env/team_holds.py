"""Count Fox up-smash choices during real teammate captures, once per hold."""

import numpy as np


FIELDS = ('holds', 'charged_holds', 'upsmash_holds', 'hold_frames', 'throws')
SHAPE = (2, len(FIELDS))  # All grabbers, then the Marth-only subset.
HOLD_ACTIONS = (213, 215, 216, 217)


class Tracker:
  def __init__(self, batch_size, teams):
    self.teams = np.asarray(teams)
    self.players = len(teams)
    self.rows = np.arange(batch_size)[:, None]
    self.helpers = np.array([next((j for j, other in enumerate(teams)
                                  if other == team and j != i), -1)
                             for i, team in enumerate(teams)])
    shape = (batch_size, self.players)
    self.holder = np.full(shape, -1, np.int8)
    self.eligible = np.zeros(shape, bool)
    self.marth = np.zeros(shape, bool)
    self.charged = np.zeros(shape, bool)
    self.upsmash = np.zeros(shape, bool)
    self.frames = np.zeros(shape, np.uint32)
    self.charge_frames = np.zeros(shape, np.uint32)
    self.previous_action = np.zeros(shape, np.uint16)
    self.previous_frame = np.zeros(shape, np.float32)
    self.previous_hitlag = np.zeros(shape, np.float32)

  def empty_frame(self, slots, order, holders):
    """Fast path for an unpaused batch with no continuing or new captures."""
    if (holders[:, :self.players] >= 0).any() or (self.holder >= 0).any():
      return False
    # The last holder transition has already closed and cleared each hold.
    self.previous_action[:] = slots['action_id'][:, order]
    self.previous_frame[:] = slots['action_frame'][:, order]
    self.previous_hitlag[:] = slots['hitlag'][:, order]
    return True

  def step(self, slots, holders, actions, active, resetting, terminal):
    """Read physical source-player order; returned counts belong to closed holds."""
    rows = self.rows
    holders = holders[:, :self.players].copy()
    grabbers = slots[rows, np.maximum(holders, 0)]
    alive = (slots['stocks'] > 0) & (slots['action_id'] > 11)
    held = (holders >= 0) & np.isin(grabbers['action_id'], HOLD_ACTIONS)
    held &= alive & (self.teams[np.maximum(holders, 0)] != self.teams[None, :])
    holders[~held] = -1
    advancing = active[:, None] & ~resetting[:, None]
    changed = (holders != self.holder) | resetting[:, None] | terminal[:, None]
    ended = self.eligible & changed & (advancing | resetting[:, None])
    old_grabbers = slots[rows, np.maximum(self.holder, 0)]
    thrown = np.isin(old_grabbers['action_id'], (219, 220, 221, 222))
    thrown &= ~resetting[:, None]
    values = np.stack((np.ones_like(self.frames), self.charged, self.upsmash,
                       self.frames, thrown), axis=-1)
    counts = np.stack(((values * ended[..., None]).sum(axis=1),
                      (values * (ended & self.marth)[..., None]).sum(axis=1)), axis=1)

    clear = changed & (advancing | resetting[:, None])
    for array in (self.eligible, self.marth, self.charged, self.upsmash,
                  self.frames, self.charge_frames):
      array[clear] = 0
    observing = advancing | resetting[:, None]
    self.holder[:] = np.where(observing, holders, self.holder)
    self.holder[terminal] = -1
    current = held & observing & ~terminal[:, None]
    helpers = self.helpers[np.maximum(holders, 0)]
    fox = slots[rows, np.maximum(helpers, 0)]
    eligible = current & (helpers >= 0) & (fox['char_id'] == 1)
    eligible &= alive[rows, np.maximum(helpers, 0)]
    self.eligible |= eligible
    self.marth |= eligible & (grabbers['char_id'] == 18)
    self.frames += (current & self.eligible).astype(np.uint32)
    smash = eligible & (fox['action_id'] == 63)
    self.upsmash |= smash & advancing
    previous_action = self.previous_action[rows, np.maximum(helpers, 0)]
    previous_frame = self.previous_frame[rows, np.maximum(helpers, 0)]
    previous_hitlag = self.previous_hitlag[rows, np.maximum(helpers, 0)]
    self.charge_frames[observing & (~smash | (previous_action != 63))] = 0
    # A held animation plateau outside hitlag is the actual smash-charge phase.
    charging = smash & advancing & ~changed & (previous_action == 63)
    charging &= (fox['action_frame'] == previous_frame)
    charging &= (fox['hitlag'] == 0) & (previous_hitlag == 0)
    charging &= actions['buttons']['A'][rows, np.maximum(helpers, 0)].astype(bool)
    self.charge_frames += charging.astype(np.uint32)
    self.charged |= self.charge_frames >= 2
    update = observing[:, 0]
    self.previous_action[update] = slots['action_id'][update]
    self.previous_frame[update] = slots['action_frame'][update]
    self.previous_hitlag[update] = slots['hitlag'][update]
    return counts.astype(np.uint32)


class Metrics:
  def __init__(self):
    self.counts = {}
    self.logged = {}

  def record(self, group, counts):
    for key in {'all', group.scenario.type, group.name}:
      self.counts.setdefault(key, np.zeros(SHAPE, np.uint64))[:] += counts

  @staticmethod
  def summarize(counts, rates=True):
    result = {}
    for name, values in counts.items():
      slices = []
      for row in values:
        stats = dict(zip(FIELDS, map(int, row)))
        if rates and stats['holds']:
          for numerator, label in (('charged_holds', 'charge_rate'),
                                   ('upsmash_holds', 'upsmash_rate'),
                                   ('throws', 'throw_rate'),
                                   ('hold_frames', 'mean_hold_frames')):
            stats[label] = stats[numerator] / stats['holds']
        slices.append(stats)
      result[name] = dict(slices[0], marth=slices[1])
    return result

  def counters(self):
    return self.summarize(self.counts, rates=False)

  def summary(self):
    return self.summarize(self.counts)

  def flush(self):
    delta = {key: value - self.logged.get(key, 0) for key, value in self.counts.items()}
    self.logged = {key: value.copy() for key, value in self.counts.items()}
    return self.summarize(delta)
