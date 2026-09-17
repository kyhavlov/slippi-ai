"""Frozen NumPy oracle for controller-nerf kernel equivalence tests."""

import numpy as np
from slippi_ai.controller_nerfs import Config

def processed_stick(raw):
  """Game radial clamp and axis deadzone, expressed in signed raw units."""
  radius = np.sqrt(np.sum(raw.astype(np.float64) ** 2, axis=-1))
  xy = np.trunc(raw * np.minimum(1., 80. / np.maximum(radius, 1.))[:, None])
  return np.where(np.abs(xy) <= 22, 0, xy)


def stick_zones(raw):
  return _zones(processed_stick(raw))


def _zones(xy):
  x, y = xy.T
  ax, ay = np.abs(x), np.abs(y)
  zone = np.zeros(len(xy), np.int8)
  horizontal = (ax >= 56) & (ay == 0)
  vertical = (ay >= 56) & (ax == 0)
  diagonal = (ax >= 23) & (ay >= 23) & (x*x + y*y >= 3136)
  zone[horizontal] = np.where(x[horizontal] > 0, 1, 2)
  zone[vertical] = np.where(y[vertical] > 0, 3, 4)
  zone[diagonal] = 5 + 2*(x[diagonal] < 0) + (y[diagonal] < 0)
  return zone


class SDIGuard:
  """Limit directional re-entry; never share a neutral-exit timer across directions.

  A rejected strong input retains its requested direction but is reduced below
  SDI magnitude. The latest target is reconsidered each frame. This controller
  rule is independent of hitlag; native acceptance and replay collateral must
  be measured separately from its input-pattern guarantees.
  """

  def __init__(self, batch_size: int, repeat_frames: int):
    self.repeat_frames = repeat_frames
    self.zone = np.zeros(batch_size, np.int8)
    self.entries = np.full((batch_size, 9), -1_000_000_000, np.int64)
    self.tilt = np.zeros((batch_size, 2), np.int8)
    self.armed = np.full((batch_size, 2), -1_000_000_000, np.int64)
    self.activated = self.armed.copy()
    self.raw_history = np.zeros((batch_size, 2, 2), np.int16)
    self.blocked_zone = np.zeros(batch_size, np.int8)
    self.axis_entries = np.full((batch_size, 4), -1_000_000_000, np.int64)
    self.axis_ready = np.ones((batch_size, 4), bool)
    self._indices = np.arange(batch_size)

  def reset(self, indices):
    self.zone[indices] = 0
    self.entries[indices] = -1_000_000_000
    self.tilt[indices] = 0
    self.armed[indices] = -1_000_000_000
    self.activated[indices] = -1_000_000_000
    self.raw_history[indices] = 0
    self.blocked_zone[indices] = 0
    self.axis_entries[indices] = -1_000_000_000
    self.axis_ready[indices] = True

  def step(self, raw, ticks, active):
    xy = processed_stick(raw)
    candidate = _zones(xy)
    tilt = np.sign(xy).astype(np.int8)
    activate = active[:, None] & (tilt != 0) & (tilt != self.tilt)
    recent_tilt = np.any(activate | ((tilt != 0) & (ticks[:, None] - self.armed < 4)), axis=1)
    ucf_tilt = np.any(activate | ((tilt != 0) & (ticks[:, None] - self.activated < 2)), axis=1)
    ucf = ucf_tilt & (self.zone == 0) & (np.sum((raw.astype(np.int64) - self.raw_history[:, 0]) ** 2, axis=1) > 62**2)
    entry = active & (candidate != 0) & (recent_tilt | ucf | (candidate == self.blocked_zone))
    # Returning from a diagonal to its shared cardinal does not activate a new
    # axis. Let that motion through; guard the next diagonal re-entry instead.
    previous_diagonal = self.zone >= 5
    previous_x = np.where((self.zone-5)//2 == 0, 1, 2)
    previous_y = np.where((self.zone-5)%2 == 0, 3, 4)
    to_shared_cardinal = previous_diagonal & ((candidate == previous_x) | (candidate == previous_y)) & (candidate < 5)
    entry &= ~to_shared_cardinal
    recent = ticks - self.entries[self._indices, candidate] < self.repeat_frames
    signed_axes = np.concatenate([xy, -xy], axis=1)
    strong_entry = (signed_axes >= 56) & self.axis_ready
    recent |= np.any(strong_entry & (ticks[:, None] - self.axis_entries < self.repeat_frames), axis=1)
    blocked = entry & recent
    accepted = entry & ~blocked
    self.entries[self._indices[accepted], candidate[accepted]] = ticks[accepted]
    np.copyto(self.axis_entries, ticks[:, None], where=strong_entry & accepted[:, None])
    self.axis_ready[strong_entry & (active & ~blocked)[:, None]] = False
    self.blocked_zone[active] = np.where(blocked[active], candidate[active], 0)
    if np.any(blocked):
      radius = np.sqrt(np.sum(raw[blocked].astype(np.float64) ** 2, axis=-1))
      raw[blocked] = np.trunc(raw[blocked] * (55. / radius)[:, None])
      candidate[blocked] = 0
      xy[blocked] = processed_stick(raw[blocked])
      tilt[blocked] = np.sign(xy[blocked]).astype(np.int8)
    self.axis_ready[(np.concatenate([xy, -xy], axis=1) <= 24) & active[:, None]] = True
    self.zone[active] = candidate[active]
    activate = active[:, None] & (tilt != 0) & (tilt != self.tilt)
    np.copyto(self.armed, ticks[:, None], where=activate)
    np.copyto(self.activated, ticks[:, None], where=activate)
    self.armed[active & accepted] = -1_000_000_000
    self.armed[active[:, None] & (tilt == 0)] = -1_000_000_000
    self.activated[active[:, None] & (tilt == 0)] = -1_000_000_000
    self.tilt[active] = tilt[active]
    self.raw_history[active, 0] = self.raw_history[active, 1]
    self.raw_history[active, 1] = raw[active]
    return blocked


# Packed controls: main XY, C XY, shoulder, A B X Y Z L R D_UP.
CHANNEL = np.array([0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 2, 2])
STATE_DTYPE = np.dtype([
    ('tick', np.int64), ('rng', np.uint64),
    ('requested', np.float32, (13,)), ('target', np.float32, (13,)),
    ('output', np.float32, (13,)),
    ('queue', np.float32, (3, 12)), ('pending', np.bool_, (3, 8)),
    ('due', np.int64, (8,)), ('error', np.int16, (2,)),
    ('error_tick', np.int64), ('zone', np.int8),
    ('entries', np.int64, (9,)), ('tilt', np.int8, (2,)),
    ('armed', np.int64, (2,)), ('activated', np.int64, (2,)), ('raw_history', np.int16, (2, 2)),
    ('blocked_zone', np.int8),
    ('axis_entries', np.int64, (4,)), ('axis_ready', np.bool_, (4,)),
])


class Executor:
  """One independent, resumable execution stream per batch lane.

  ``step`` accepts normalized packed controllers and returns a reusable output
  view. State copies include all pending events and private random state; copy
  selected rows to checkpoint or remap streams. Held lanes do not advance.
  Disabled models bypass construction at their environment boundary.
  """

  def __init__(self, config: Config, stream_ids, seed: int = 0):
    if not config.enabled:
      raise ValueError('Disabled controller execution must bypass the executor')
    self.config = config
    self.state = np.zeros(len(stream_ids), STATE_DTYPE)
    self.state['rng'] = np.asarray(stream_ids, np.uint64) ^ np.uint64(seed)
    self._indices = np.arange(len(self.state))
    self._guard = SDIGuard(len(self.state), config.sdi_repeat_frames)
    for name in ('zone', 'entries', 'tilt', 'armed', 'activated', 'raw_history', 'blocked_zone', 'axis_entries', 'axis_ready'):
      setattr(self._guard, name, self.state[name])
    self.reset(self._indices)

  def reset(self, indices):
    # Retain the RNG stream across fresh games; reset only game-local history.
    for field in STATE_DTYPE.names:
      if field != 'rng':
        self.state[field][indices] = 0
    for field in ('requested', 'target', 'output'):
      self.state[field][indices, :4] = .5
    self.state['due'][indices] = -1
    self.state['error_tick'][indices] = -1_000_000_000
    self._guard.reset(indices)

  def _random(self, active):
    # SplitMix64 counter streams make batching, pauses and other players'
    # resets irrelevant to a lane's random sequence. Eleven draws per frame.
    base = self.state['rng'][:, None]
    offsets = np.arange(1, 12, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    z = base + offsets
    self.state['rng'][active] = z[active, -1]
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    z ^= z >> 31
    return (z >> 11).astype(np.float64) * (1. / (1 << 53))

  def step(self, requested, active=None):
    s, cfg = self.state, self.config
    if active is None:
      active = np.ones(len(s), bool)
    random = self._random(active)
    changed_fields = requested[:, :12] != s['requested'][:, :12]
    changed = np.stack([changed_fields[:, CHANNEL == c].any(axis=1)
                        for c in range(8)], axis=1)
    changed &= active[:, None]
    event = requested.copy()
    main_changed = changed[:, 0]
    draw = main_changed & (s['tick'] - s['error_tick'] >= cfg.placement_correlation_frames)
    s['error'][draw] = ((random[draw, 9:] >= .75).astype(np.int16) -
                       (random[draw, 9:] < .25)) * cfg.placement_units
    s['error_tick'][draw] = s['tick'][draw]
    raw = np.clip(np.floor(160. * requested[:, :2] + .5) - 80., -80., 80.)
    anchors = (raw == 0) | (np.abs(raw) == 80)
    placed = np.clip(raw + np.where(anchors, 0, s['error']), -80, 80)
    event[:, :2] = (placed + 80.) / 160.
    delay = ((random[:, :1] < cfg.shared_delay_probability).astype(np.int64) +
             (random[:, 1:9] < cfg.independent_delay_probability))
    due = np.maximum(s['tick'][:, None] + delay, s['due'])
    # Same-due events overwrite their predecessor, preserving request order.
    for c in range(8):
      rows = self._indices[changed[:, c]]
      slots = due[rows, c] % 3
      fields = np.flatnonzero(CHANNEL == c)
      s['queue'][rows[:, None], slots[:, None], fields] = event[rows[:, None], fields]
      s['pending'][rows, slots, c] = True
      s['due'][rows, c] = due[rows, c]
    slot = s['tick'] % 3
    pending = s['pending'][self._indices, slot] & active[:, None]
    ready = pending[:, CHANNEL]
    np.copyto(s['target'][:, :12], s['queue'][self._indices, slot], where=ready)
    s['pending'][self._indices[active], slot[active]] = False
    s['target'][active, 12] = requested[active, 12]
    s['requested'][active] = requested[active]
    np.copyto(s['output'], s['target'], where=active[:, None])
    if cfg.sdi_repeat_frames:
      raw = np.rint(160. * s['output'][:, :2] - 80.).astype(np.int16)
      self._guard.step(raw, s['tick'], active)
      s['output'][active, :2] = (raw[active] + 80.) / 160.
    s['tick'][active] += 1
    return s['output']
