"""Opening decision in replay-backed 2v2 target switching. Diagnostics only."""

from dataclasses import dataclass

import numpy as np

from slippi_db.replay_situations import EDGE_BOUNDS

EARLY = 45
APPROACH_BY = 120
JOIN_BY = 150
HOLD = 12


@dataclass(frozen=True)
class SwitchDecision:
  """Frame offsets from handoff. Zero denotes a milestone that was never reached."""

  approach: int = 0  # First eight units of the confirmed approach
  commitment: int = 0  # Sustained movement or direct contest
  joined: int = 0  # First contest or confirmed coverage
  coverage: int = 0  # Inside support while the ally is attacking

  @property
  def label(self) -> str:
    if not self.approach:
      return 'none'
    action = 'joined' if self.joined else 'approached'
    timing = 'early' if self.approach <= EARLY else 'late'
    return f'{action}_{timing}'


def _attacking(action):
  return ((action >= 44) & (action <= 69)) | (action == 212) | (action == 214)


def _coverage(p, progress, side, stage):
  """First six-frame spell covering the inside while the ally has pressure."""
  edge, floor = EDGE_BOUNDS[stage]
  x, y = p['pos_x'], p['pos_y']
  ally, target = 2, 3
  participants = p['action_id'][:, 1:]
  grabbed = (participants >= 223) & (participants <= 243)
  free = (p['hitstun'][:, 1:] == 0).all(axis=1) & ~grabbed.any(axis=1)
  pressing = (
    _attacking(p['action_id'][:, ally])
    & (abs(x[:, ally]) <= edge) & (y[:, ally] >= floor - 2)
    & (np.hypot(x[:, ally] - x[:, target], y[:, ally] - y[:, target]) <= 45)
    & (side * (x[:, ally] - x[:, target]) >= -8)
  )
  gap = side * (x[:, target] - x[:, 1])
  inside = (
    (abs(x[:, 1]) <= edge) & (y[:, 1] >= floor - 2)
    & (side * x[:, target] > 0) & (gap > 0) & (gap <= 60)
    & (abs(y[:, 1] - y[:, ally]) <= 37)
  )
  valid = free & pressing & inside & (progress >= 12)
  if len(valid) < 6:
    return 0
  sustained = np.flatnonzero(np.convolve(valid, np.ones(6, int), 'valid') == 6)
  return int(sustained[0]) if sustained.size else 0


def score_opening(frames, *, stage) -> SwitchDecision:
  """Score one opening in [previous opponent, focal, teammate, target] order.

  Frame zero is the shared handoff. Measure progress toward the target's
  original side. Check range and escape coverage as that opponent moves.
  """
  if frames.ndim != 2 or frames.shape[1] != 4 or not len(frames):
    raise ValueError('Expected a handoff and four players per frame')
  p = frames[:JOIN_BY + 1]
  x = p['pos_x']
  a = p['action_id'][:, 1]
  stun = p['hitstun'][:, 1]
  direction = np.sign(x[0, 3] - x[0, 1])
  # End the opportunity on capture or death. A launch can leave a
  # second free decision. Keep the original clock when measuring it.
  grabbed = ((a >= 223) & (a <= 232)) | ((a >= 239) & (a <= 243))
  done = grabbed | (a <= 13) | (p['action_id'][:, 2:] <= 10).any(axis=1)
  end = int(np.flatnonzero(done)[0]) if done.any() else len(p)
  # Missed techs can slide after the hitstun counter has expired.
  down = ((a >= 183) & (a <= 185)) | ((a >= 191) & (a <= 193))
  blocked = down | (stun > 15)
  start = 0
  best = SwitchDecision()
  while start < min(end, APPROACH_BY):
    if blocked[start]:
      start += 1
      while start < end and (stun[start] or down[start]):
        start += 1
      continue
    next_hit = np.flatnonzero(blocked[start:end])
    stop = start + int(next_hit[0]) if next_hit.size else end
    if direction * (x[start, 3] - x[start, 1]) <= 0:
      break  # Getting carried past the other fight is not a switch.
    cut = stop < len(p) and (blocked[stop] or grabbed[stop])
    decision, chased = _segment(p[start:stop], stage, direction, start, cut)
    if decision.joined or (decision.approach and not best.approach):
      best = decision
    if best.joined or chased:
      break
    start = stop
  return best


def _local_travel(p, direction, attack, outside, target, teammate):
  """Travel still spent fighting or evading X, even if it takes A toward Y."""
  x, y = p['pos_x'], p['pos_y']
  a = p['action_id'][:, 1]
  # Following a roll into a local hit or grab (B10). Don't guess between
  # two opponents who are both close enough to be threatened.
  local = attack & (outside <= 25) & (target > 37)
  # Rolling away from pressure as Y crosses the stage to double-team A
  # (B07). A roll toward the ally with X far away can be a real switch.
  incoming = direction * (x[0, 3] - x[:, 3])
  roll = (a == 233) | (a == 234)
  local |= roll & (outside <= 37) & (teammate > 65) & (incoming >= 20)

  # Running directly under an airborne Y to chase X on the other side
  # (B02). A stop, jump or attack breaks the run. Preserve any contest
  # before this run, including a switch followed by a return to the ledge.
  run = (a == 20) | (a == 21)
  ahead = direction * (x[:, 3] - x[:, 1])
  crosses = (ahead[:-1] > 0) & (ahead[1:] <= 0)
  overhead = y[:, 3] - y[:, 1] >= 12
  pursuing = direction * (x[:, 0] - x[:, 1]) >= 20
  for t in np.flatnonzero(crosses & (run & overhead & pursuing)[1:]) + 1:
    start = end = t
    while start and run[start - 1]:
      start -= 1
    while end + 1 < len(a) and run[end + 1]:
      end += 1
    if (direction * (x[end, 1] - x[t, 1]) >= 20
        and outside[end] <= 37 and outside[end] < target[end]):
      local[start:end + 1] = True
  return local


def _segment(p, stage, direction, start, cut):
  """Evaluate one uninterrupted opportunity, keeping the handoff deadlines."""
  x, y = p['pos_x'], p['pos_y']
  a, stun = p['action_id'][:, 1], p['hitstun'][:, 1]
  end = len(p)
  limit = min(end, APPROACH_BY - start + 1)
  dx = np.diff(x[:, 1], prepend=x[0, 1])
  progress = direction * np.cumsum(np.where(stun > 0, 0., dx))
  target = np.hypot(x[:, 1] - x[:, 3], y[:, 1] - y[:, 3])
  teammate = np.hypot(x[:, 1] - x[:, 2], y[:, 1] - y[:, 2])
  near = target <= 37
  outside = np.hypot(x[:, 1] - x[:, 0], y[:, 1] - y[:, 0])
  # Ignore a move already in progress at the handoff.
  attack = _attacking(a)
  attack &= np.cumsum(a != a[0]) > 0
  # A backstep alone leaves the choice open when X is still far away.
  went_out = np.minimum.accumulate(progress) <= -20
  stay = went_out & (progress < 0) & (outside <= 37)
  contest = attack & near & (target < outside)
  # An attack on X can create the opportunity. Measure fresh progress
  # beyond the ground A covered while still occupied with X.
  local = _local_travel(p, direction, attack, outside, target, teammate)
  progress -= np.maximum.accumulate(np.where(local, progress, 0.))
  if stay.any():
    # Allow a second choice after a local chase only if the player stayed
    # onstage and crossed back to contest the same distant fight.
    edge, _ = EDGE_BOUNDS[stage]
    went_off = np.maximum.accumulate(-direction * x[:, 1] > edge)
    across = direction * (x[:, 2] - x[0, 1]) > 0
    engaged = np.hypot(x[:, 2] - x[:, 3], y[:, 2] - y[:, 3]) <= 65
    chase = int(np.flatnonzero(stay)[0])
    returned = contest & across & engaged & ~went_off & (progress >= 20)
    if not returned[chase:].any():
      end = chase
      limit = min(limit, end)
      cut = False
  coverage = _coverage(p[:limit], progress[:limit], direction, stage)

  def result(onset=0, commitment=0, joined=0):
    def offset(t):
      return t + start if t else 0
    return SwitchDecision(
      offset(onset), offset(commitment), offset(joined), offset(coverage)
    ), stay.any()

  # A fast, direct entry can be very short. Credit the player's own path
  # into point-blank range whether they hit, whiff or get interrupted.
  contact = np.zeros(len(p), bool)
  contact[6:] = (
    (progress[6:] >= 12) & (progress[6:] - progress[:-6] >= 6)
    & (progress[6:] > progress[3:-3]) & (progress[3:-3] > progress[:-6])
    & (target[6:] <= 20) & (target[6:] < outside[6:])
  )
  # If Y closes most of the gap, a short dash and immediate retreat can
  # look like a direct contest. Check for follow-through or an interruption.
  for t in np.flatnonzero(contact[:end]):
    # Compare movement over the same six frames. A dash toward an
    # opponent who has already stopped is still a deliberate entry.
    incoming = direction * (x[t - 6, 3] - x[t, 3])
    if (progress[t] < 20 and incoming > 0
        and direction * (x[0, 3] - x[t, 3]) > progress[t]):
      window = slice(t, min(t + HOLD, end))
      contact[t] = (progress[window] >= 8).all() or contest[window].any()
  # When only approaching, look for a shift in who is actually nearby.
  # High jumps over the same opponent and teammate fly-bys can be misleading.
  by_ally = (teammate <= 65) & (y[:, 1] <= y[:, 3] + 45)
  influence = (target <= 65) | by_ally
  switched = (progress >= 37) | (target < outside) | near
  if cut and end >= 6 and a[-1] in (20, 21) and progress[-1] >= 37:
    # Running away from X toward the other two players and getting
    # intercepted before reaching them is still a genuine approach.
    ahead = direction * (x[-1] - x[-1, 1])
    if ahead[0] < 0 < min(ahead[2:]) and progress[-1] > progress[-6]:
      influence[-1] = True
  partial = None
  onset = 0
  for t in range(1, limit):
    if progress[t] <= 0:
      onset = 0  # Discard any earlier movement that was completely reversed.
    if stun[t]:
      continue
    if not onset and progress[t] >= 8:
      onset = t
      # The start of a directional roll is visible before its travel.
      if a[t] in (233, 234):
        while onset > 1 and a[onset - 1] == a[t]:
          onset -= 1
    if contact[t] or t == coverage or (progress[t] >= 12 and contest[t]):
      return result(onset, t, t)
    if progress[t] < 20:
      continue

    # A brief dash back out should not qualify. If a hit or grab cuts
    # the run short, credit progress made before it, never the knockback.
    stop = min(end, t + HOLD)
    held = (progress[t:stop] >= 20).all()
    cut_short = (
      stop < t + HOLD and cut
      and progress[end - 1] > progress[end - 2]
    )
    if not (held and (stop == t + HOLD or cut_short)):
      # Six close frames can establish a brief approach. Withdrawing
      # immediately still falls short of joining. Keep looking for a join.
      if (
        not partial and stop == t + HOLD and (progress[t:stop] >= 8).all()
        and np.count_nonzero(near[t:stop] & (progress[t:stop] >= 20) & (stun[t:stop] == 0)) >= 6
      ):
        partial = result(onset, t)
      continue
    # A move toward center can still leave both participants far away.
    # Do not borrow proximity from a different trip back across the stage.
    active = ~np.maximum.accumulate(progress[t:end] <= 0)
    advanced = active & (progress[t:end] >= 20) & (stun[t:end] == 0)
    if not (advanced & influence[t:end] & switched[t:end]).any():
      continue
    direct = near[t:end] & advanced
    covered = (np.arange(t, end) == coverage) & active
    reached = np.flatnonzero(direct | covered | (contact[t:end] & active & (stun[t:end] == 0)))
    if reached.size:
      return result(onset, t, t + int(reached[0]))
    if active.all():
      return result(onset, t)
    partial = partial or result(onset, t)
  return partial or result()
