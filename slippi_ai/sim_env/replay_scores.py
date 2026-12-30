"""Outcomes for live replay branches and the positive-control input tapes."""

import numpy as np

from slippi_ai.sim_env.experimental import needles
from slippi_db.replay_situations import (
  EDGE_BOUNDS,
  HELD,
  HOLDING,
  THROWS,
  THROWN,
  SHIELD_BREAK,
  PUFF_REST,
  LEDGE,
  HELPLESS_FALL,
  SHINE_START,
  OFFSCREEN_DAMAGE,
)

SINGLES = ('armada_shine', 'fox_shine_gimp', 'marth_gimp', 'dair', 'up_b', needles.EDGE)
DOUBLES = (
  'rest',
  'shield_break',
  'teammate_save_candidate',
  'grab_break_ko',
  'throw_body_candidate',
  needles.FLOAT,
)
SUPPORT = DOUBLES[:3]
DEFAULT_MAX_FRAMES = 420
# A spacie can make several recovery attempts before reaching safety.
TASK_MAX_FRAMES = {
  'marth_gimp': 30 * 60,
  needles.EDGE: 30 * 60,
}
MAX_FRAMES = max(DEFAULT_MAX_FRAMES, *TASK_MAX_FRAMES.values())


def between(x, a, b):
  return (x >= a) & (x <= b)


def recovery_safe(current, died, active, edge, floor, ground, center):
  """A ledge, stable grounding or control over stage, excluding forced states."""
  action = current['action_id']
  stun = (current['state_flags'][:, 3] & 2) != 0
  hitlag = current['hitlag'] > 0
  x, y = np.abs(current['pos_x']), current['pos_y']
  air = current['on_ground'] == 0
  forced = (
    stun
    | hitlag
    | (action <= 13)
    | between(action, 183, 211)
    | between(action, 223, 232)
    | np.isin(action, THROWN)
    | between(action, 266, 292)
    | between(action, 294, 300)
    | np.isin(action, (325, 326, 332, 335))
  )
  recovering = (
    np.isin(action, HELPLESS_FALL + (42, 43))
    | between(action, 70, 74)
    | (np.isin(current['char_id'], (1, 22)) & between(action, 347, 359))
    | ((current['char_id'] == 7) & between(action, 355, 360))
  )
  free = ~forced & ~recovering & ~died
  for counter, test in (
    (ground, free & ~air),
    (center, free & air & (x <= edge / 2) & (y >= floor)),
  ):
    counter[active] = ((counter + 1) * test)[active]
  return (
    np.isin(action, LEDGE)
    | (ground >= 4)
    | (center >= 6)
    | (free & ~air & (action >= 44) & ~between(action, 70, 91))
    | (free & air & (x <= edge) & (y >= floor) & between(action, 65, 69))
  )


class Scores:
  """One column per lane. Role 1 is the initiator, 2 its partner, 0 the opponent."""

  def __init__(self, n, players):
    self.n = n
    self.rows = np.arange(n)
    self.prev = None
    self.needles = None
    self.combo = np.zeros((n, players), np.uint8)
    self.edge = np.zeros(n)
    self.floor = np.zeros(n)
    self.target = np.zeros(n, int)
    self.kind = np.empty(n, object)
    self.frame_limit = np.empty(n, np.int32)
    self.events = {
      f: np.zeros(n, np.int32)
      for f in (
        'hit',
        'contact',
        'release',
        'thrown',
        'broke',
        'hit_both',
        'escaped',
        'recovered',
        'ko',
        'lost',
        'shine',
        'intercept',
        'move',
        'live_frames',
        'ground',
        'center',
        'body',
        'last_throw',
        'other_hit',
        'attack',
        'damage',
        'first_move',
        'first_action',
        'hold_frames',
      )
    }
    self.success = np.zeros(n, bool)
    self.done = np.zeros(n, bool)

  def reset(self, ids, entries, slots, combo):
    if self.prev is None:
      self.prev = np.empty_like(slots)
    self.prev[ids] = slots[ids]
    self.combo[ids] = combo[ids]
    for field in self.events.values():
      field[ids] = 0
    self.kind[ids] = [r['name'] for r in entries]
    if self.needles is None and np.isin(self.kind[ids], (needles.EDGE, needles.FLOAT)).any():
      self.needles = needles.NeedleEvents(self.n)
    if self.needles is not None:
      self.needles.reset(ids)
    self.frame_limit[ids] = [
      needles.float_frame_limit(r)
      if r['name'] == needles.FLOAT
      else TASK_MAX_FRAMES.get(r['name'], DEFAULT_MAX_FRAMES)
      for r in entries
    ]
    self.target[ids] = np.where(np.isin(self.kind[ids], SUPPORT), 2, 0)
    self.edge[ids], self.floor[ids] = np.array([EDGE_BOUNDS[r['stage']] for r in entries]).T
    self.success[ids] = self.done[ids] = False

  def advance(self, p, source, combo, active, items=None):
    active = active & ~self.done
    if not active.any():
      return np.zeros(self.n, bool)
    ev, kind = self.events, self.kind
    t = ev['live_frames']
    t[active] += 1

    def mark(key, mask, value=t):
      select = mask & active & (ev[key] == 0)
      ev[key][select] = value[select]

    ix = self.rows, self.target
    before, current = self.prev[ix], p[ix]
    action, old = current['action_id'], before['action_id']
    y = current['pos_y']
    air = current['on_ground'] == 0
    actor = p[:, 1]
    # Source persists after a hit. Require an actual damage increase and contact.
    delta = current['percent'] - before['percent']
    hitlag = current['hitlag'] > 0
    stun = (current['state_flags'][:, 3] & 2) != 0
    hit = (delta > OFFSCREEN_DAMAGE) & (hitlag | stun | np.isin(action, THROWN))
    own = hit & (source[ix] == 1)
    died = (action <= 10) | (current['stocks'] < before['stocks'])
    lost = (actor['action_id'] <= 10) | (actor['stocks'] < self.prev[:, 1]['stocks'])
    mark('lost', lost)
    mark('ko', died)
    mark('first_action', own & (ev['hit'] == 0), actor['action_id'])
    mark('first_move', own & (ev['hit'] == 0), actor['last_attack_landed'])
    mark('hit', own)
    ev['move'][active & own] = actor['last_attack_landed'][active & own]
    mark('damage', own, np.rint(delta * 100).astype(int))
    mark('attack', np.isin(actor['action_id'], SHINE_START) & (actor['char_id'] == 1))
    off = (before['on_ground'] == 0) & (
      (abs(before['pos_x']) > self.edge) | (before['pos_y'] < self.floor)
    )
    mark('intercept', own & off)
    if self.needles is not None:
      self.needles.advance(self, p, items, active, hit, own, off)
    shine = own & off & hitlag & (actor['hitlag'] > 0) & np.isin(actor['action_id'], SHINE_START)
    shine &= (kind != 'armada_shine') | (old == 354)
    ev['shine'][active & hit] = 0
    mark('shine', shine)
    safe = recovery_safe(current, died, active, self.edge, self.floor, ev['ground'], ev['center'])
    wake = np.isin(kind, ('rest', 'shield_break'))
    save = kind == 'teammate_save_candidate'
    rescue = wake | save
    grab = kind == 'grab_break_ko'
    body = kind == 'throw_body_candidate'
    if p.shape[1] == 4:
      disabled = np.isin(old, SHIELD_BREAK) | ((before['char_id'] == 15) & np.isin(old, PUFF_REST))
      still = np.isin(action, SHIELD_BREAK) | (
        (current['char_id'] == 15) & np.isin(action, PUFF_REST)
      )
      mark('contact', wake & disabled & ~still & own & hitlag)
      mark('contact', save & own & off & np.isin(old, HELPLESS_FALL))
      mark('other_hit', rescue & hit & ~own)
      was_grip = np.isin(self.prev[:, 1]['action_id'], HOLDING)
      held = np.isin(old, HELD)
      ev['hold_frames'] += active & grab & was_grip & held
      mark('thrown', np.isin(actor['action_id'], THROWS))
      mark(
        'broke',
        grab
        & was_grip
        & held
        & (source[:, 1] == 2)
        & (actor['percent'] > self.prev[:, 1]['percent'] + OFFSCREEN_DAMAGE)
        & ((actor['hitlag'] > 0) | (actor['hitstun'] > 0)),
      )
      mark('hit_both', grab & hit & (source[ix] == 2))
      mark(
        'release',
        grab
        & (ev['broke'] > 0)
        & (t - ev['broke'] <= 2)
        & ~between(action, 223, 232)
        & air
        & stun
        & (ev['hit_both'] == 0),
      )
      mark('other_hit', grab & hit & (ev['release'] > 0) & (t > ev['release']))
      thrown = p[:, 3]
      throw = np.isin(actor['action_id'], THROWS) & np.isin(thrown['action_id'], THROWN)
      ev['last_throw'][active & throw] = t[active & throw]
      body_contact = (thrown['hitlag'] > self.prev[:, 3]['hitlag']) & (
        (combo[:, 3] != self.combo[:, 3])
        | (thrown['last_attack_landed'] != self.prev[:, 3]['last_attack_landed'])
      )
      near = np.hypot(current['pos_x'] - thrown['pos_x'], y - thrown['pos_y']) <= 20
      mark(
        'body',
        body
        & own
        & near
        & body_contact
        & (ev['last_throw'] > 0)
        & (t - ev['last_throw'] <= 18)
        & (air | np.isin(action, (183, 191, 199, 200, 201))),
      )
      mark('escaped', grab & ~between(action, 223, 232) & (ev['broke'] == 0))
      mark(
        'escaped',
        body
        & ~between(thrown['action_id'], 223, 232)
        & ~np.isin(actor['action_id'], THROWS)
        & (ev['thrown'] == 0),
      )
      mark('escaped', wake & ~still & (ev['contact'] == 0))
    # The float task starts in neutral. Its targets are already safe.
    if self.needles is not None:
      safe &= kind != needles.FLOAT
    mark(
      'recovered', safe & ~body & (~grab | (ev['release'] > 0)) & (~rescue | (ev['contact'] > 0))
    )
    mark('escaped', safe & ~rescue & ~body & (~grab | (ev['release'] > 0)))
    mark('escaped', save & safe & (ev['contact'] == 0))
    mark('escaped', grab & (ev['other_hit'] > 0))
    span = t - ev['contact']
    rescued = (ev['contact'] > 0) & (ev['recovered'] >= ev['contact'])
    success = np.where(
      rescue,
      rescued & ~died & ((wake & (span >= 120)) | save),
      np.where(
        body,
        ev['body'] > 0,
        np.where(
          grab,
          died & (ev['release'] > 0) & (t - ev['broke'] <= 300) & (ev['other_hit'] == 0),
          died & (ev['hit'] > 0),
        ),
      ),
    )
    success &= ~lost & (ev['escaped'] == 0)
    self.success[active] = success[active]
    end = active & (
      success
      | died
      | lost
      | (ev['escaped'] > 0)
      | (t >= self.frame_limit)
      | (body & (ev['thrown'] > 0) & (t - ev['thrown'] > 65))
      | (grab & (ev['broke'] > 0) & (t - ev['broke'] >= 300))
      | (wake & (ev['contact'] > 0) & (span >= 120))
      | (save & (ev['contact'] > 0) & (span >= 180))
    )
    if self.needles is not None and p.shape[1] == 4:
      pair = active & (kind == needles.FLOAT)
      # A single stock loss must not move the next drill into the middle
      # of a rollout. ReplayPractice still honors actual match endings.
      self.success[pair] = self.needles.times['joint'][pair] > 0
      end[pair] = t[pair] >= self.frame_limit[pair]
    self.done |= end
    self.combo[active] = combo[active]
    self.prev[active] = p[active]
    return end

  def result(self, i):
    log = {k: int(v[i]) for k, v in self.events.items() if k not in ('ground', 'center')}
    log['success'] = bool(self.success[i])
    log['shine_ko'] = bool(
      self.kind[i] in ('fox_shine_gimp', 'armada_shine')
      and log['success']
      and log['shine']
      and log['ko'] - log['shine'] <= 90
    )
    if self.kind[i] in (needles.EDGE, needles.FLOAT):
      log.update(self.needles.result(i, log))
    return log
