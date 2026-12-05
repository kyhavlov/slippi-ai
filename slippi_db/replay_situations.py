"""Find training clip windows in one pass over finalized Slippi frames."""

from dataclasses import dataclass
from functools import cache, cached_property
from typing import NamedTuple

import numpy as np

# Internal character IDs and Slippi action states.
FOX, FALCO, FALCON, SHEIK, MARTH, PEACH = 1, 22, 2, 7, 18, 9
SPACIES = (FOX, FALCO)
SHINE_TARGETS = (FALCON, SHEIK, MARTH, PEACH)
SHINE_START = (360, 365)
UP_B_CHARGE = 354
SHINE_ATTACK = 21
THROWN_NEEDLE = 0x4F
SHEIK_GROUND_NEEDLE_RELEASE = 344
SHEIK_AIR_NEEDLE_RELEASE = 348
SHEIK_NEEDLE_ATTACK = 18
SHEIK_GROUND_VANISH_REAPPEAR = 357
PEACH_FLOAT = (341, 344, 345, 346, 347, 348)
LEDGE = (252, 253)
HELPLESS_FALL = (35, 36, 37)
THROWN = (239, 240, 241, 242, 243)
EDGE_BOUNDS = {
    2: (63.34755, 0), 3: (87.75, 0), 8: (56, -3.5),
    28: (77.2713, 0), 31: (68.4, 0), 32: (85.5657, 0),
}

SHINE_KO_FRAMES = 90
EDGEGUARD_FRAMES = 360
OFFSCREEN_DAMAGE = 1.0001
MARTH_OPENING_PERCENT = 75
MARTH_MAX_LAUNCH_OUTSIDE = 55
MARTH_MAX_LAUNCH_BELOW = 45
SAVE_RECOVERY_FRAMES = 180


def between(column, low, high):
  return (column >= low) & (column <= high)


def streak(mask, length):
  """End frames of runs of at least length consecutive true frames."""
  return np.convolve(mask, np.ones(length, dtype=np.uint8), mode='full')[:len(mask)] == length


def column(array):
  return array.to_numpy(zero_copy_only=False)


class Hit(NamedTuple):
  frame: int
  source: int
  damage: float
  move: int | None


class Fighter:
  def __init__(self, post, port, team, edge, floor):
    self.port, self.team = port, team
    self.post = post
    for name in ('character', 'state', 'state_age', 'percent', 'stocks', 'jumps',
                 'last_attack_landed', 'last_hit_by', 'hitlag'):
      setattr(self, name, column(getattr(post, name)))
    self.airborne = column(post.airborne) == 1
    self.x, self.y = column(post.position.x), column(post.position.y)
    self.vy = column(post.velocities.self_y) + column(post.velocities.knockback_y)
    self.hitstun = (np.nan_to_num(column(post.state_flags[3])).astype(np.uint8) & 0x02) != 0
    state = self.state
    self.alive = np.isfinite(self.x) & (state > 10) & (self.stocks > 0)
    self.ledge = np.isin(state, LEDGE)
    self.held = between(state, 223, 232)
    forced = (self.held | self.hitstun | (self.hitlag > 0) | (state <= 13) |
              between(state, 183, 211) | np.isin(state, THROWN) |
              between(state, 266, 292) | between(state, 294, 300) |
              np.isin(state, (325, 326, 332, 335)))
    free = self.alive & ~forced
    recovering = (
        np.isin(state, HELPLESS_FALL) | np.isin(state, (42, 43)) | between(state, 70, 74) |
        (np.isin(self.character, SPACIES) & between(state, 347, 359)) |
        ((self.character == SHEIK) & between(state, 355, 360)))
    ground_free = free & ~self.airborne
    ground_action = (state >= 44) & ~between(state, 70, 91)
    edge_ground = ground_free & ~recovering
    edge_ground_escape = (edge_ground & ground_action) | streak(edge_ground, 4)
    over_stage = (np.abs(self.x) <= edge) & (self.y >= floor)
    central = (np.abs(self.x) <= edge / 2) & (self.y >= floor)
    edge_air = self.airborne & free & ~recovering
    self.recovered = (self.ledge |
                      edge_ground_escape |
                      (edge_air & over_stage & between(state, 65, 69)) |
                      streak(edge_air & central, 6))
    self.offstage = self.airborne & ((np.abs(self.x) > edge) | (self.y < floor))
    self.deep = self.airborne & ((np.abs(self.x) >= edge + 15) | (self.y <= floor - 5))
    self.damage = np.diff(self.percent, prepend=np.nan)
    self.deaths = np.flatnonzero((state[1:] <= 10) & (state[:-1] > 10)) + 1
    self.hits = []

  @cached_property
  def self_x(self):
    return column(self.post.velocities.self_x_air)

  @cached_property
  def direction(self):
    return column(self.post.direction)

  @cached_property
  def combo_count(self):
    return column(self.post.combo_count)

  @cached_property
  def shield(self):
    return column(self.post.shield)

  def first_death_after(self, frame):
    index = self.deaths.searchsorted(frame, side='right')
    return int(self.deaths[index]) if index < len(self.deaths) else len(self.state)


class Replay:
  def __init__(self, game, metadata):
    self.stage = metadata['stage']
    self.teams = metadata['is_teams']
    self.ids = column(game.frames.id)
    self.items = game.frames.items
    self.edge, self.floor = EDGE_BOUNDS[self.stage]
    self.players = {}
    for player, port_frames in zip(game.start.players, game.frames.ports, strict=True):
      port = player.port.value
      team = player.team.color if self.teams else port
      leader = port_frames.leader
      self.players[port] = Fighter(leader.post, port, team, self.edge, self.floor)
    for victim in self.players.values():
      for frame in np.flatnonzero(victim.damage > .01):
        source = victim.last_hit_by[frame]
        attacker = self.players.get(source)
        # A post-frame can carry stale attribution when percent grows without
        # any contact. Throws can book damage without fighter hitlag.
        if (attacker is None or attacker is victim or
            (victim.hitlag[frame] <= 0 and not victim.hitstun[frame] and
             not victim.held[frame] and victim.state[frame] not in THROWN)):
          continue
        move = attacker.last_attack_landed[frame]
        victim.hits.append(Hit(int(frame), int(source), float(victim.damage[frame]),
                               int(move) if np.isfinite(move) else None))


@dataclass(frozen=True)
class Window:
  start: int
  anchor: int
  end: int
  attacker_ports: tuple[int, ...]
  defender_port: int
  evidence: dict


def shine_after_ledgehog(replay, victim, hit):
  if hit.move != SHINE_ATTACK or not 3 <= hit.damage <= 6:
    return False
  hit_frame = hit.frame
  fox = replay.players[hit.source]
  before = hit_frame - 1
  if (fox.character[hit_frame] != FOX or fox.state[hit_frame] not in SHINE_START or
      fox.state[before] in SHINE_START or
      not (fox.hitlag[hit_frame] > 0 and victim.hitlag[hit_frame] > 0) or
      victim.state[before] not in HELPLESS_FALL or victim.jumps[before] != 0 or
      victim.vy[before] >= -.25 or victim.y[before] > replay.floor - 18):
    return False

  # Randall descends to y=-33.25, below the main ledge on Yoshi's Story.
  if replay.stage == 8 and victim.y[before] > -35:
    return False

  # Look for a drop from the same ledge after the defender has exhausted
  # recovery and is already falling well below the lip.
  start = max(0, hit_frame - 24)
  ledge = np.flatnonzero(fox.ledge[start:hit_frame])
  if not len(ledge):
    return False
  release = start + int(ledge[-1])
  return (fox.x[release] * victim.x[release] > 0 and
          abs(fox.x[release] - victim.x[release]) <= 25 and
          victim.jumps[release] == 0 and victim.y[release] <= replay.floor - 18 and
          victim.vy[release] < -.25 and
          np.isin(victim.state[release:hit_frame], HELPLESS_FALL).all())


def shine_gimps(replay, targets, *, charge):
  for victim in replay.players.values():
    for hit in victim.hits:
      t = hit.frame
      fox = replay.players[hit.source]
      if (hit.move != SHINE_ATTACK or fox.team == victim.team or fox.character[t] != FOX or
          victim.character[t] not in targets or fox.state[t] not in SHINE_START or
          fox.state[t - 1] in SHINE_START or not (3 <= hit.damage <= 6) or
          not (fox.hitlag[t] > 0 and victim.hitlag[t] > 0) or
          not victim.offstage[t - 1] or (charge and victim.state[t - 1] != UP_B_CHARGE)):
        continue
      death = victim.first_death_after(t)
      if (death - t > SHINE_KO_FRAMES or death == len(replay.ids) or
          (victim.damage[t + 1:death + 1] > .01).any() or
          victim.ledge[t:death].any() or (~victim.airborne[t:death]).any() or
          (not charge and shine_after_ledgehog(replay, victim, hit))):
        continue
      start = t
      if charge:
        while start > 0 and victim.state[start - 1] == UP_B_CHARGE:
          start -= 1
      yield Window(max(0, start - 90), t, death, (fox.port,), victim.port, {
          'damage': hit.damage, 'percent_before': float(victim.percent[t - 1]),
          'charge_age': float(victim.state_age[t - 1]) if charge else None,
          'frames_to_ko': death - t,
      })


def armada_shines(replay):
  return shine_gimps(replay, SPACIES, charge=True)


def fox_shine_gimps(replay):
  return shine_gimps(replay, SHINE_TARGETS, charge=False)


class Edgeguard(NamedTuple):
  victim: Fighter
  begin: int
  start: int
  death: int
  launch: Hit | None
  followups: tuple[Hit, ...]
  route: list[Hit]


def grounded_vanish(victim, frame):
  return (victim.character[frame] == SHEIK and not victim.airborne[frame] and
          victim.state[frame] == SHEIK_GROUND_VANISH_REAPPEAR)


def edgeguards(replay):
  for victim in replay.players.values():
    hits = victim.hits
    if not hits:
      continue
    hit_frames = np.asarray([h.frame for h in hits])
    previous_death = 0
    for death_raw in victim.deaths:
      death = int(death_raw)
      lo = max(previous_death + 1, death - EDGEGUARD_FRAMES)
      previous_death = death
      safe = np.flatnonzero(victim.recovered[lo:death])
      if len(safe):
        lo += int(safe[-1]) + 1
      outward = np.flatnonzero(victim.deep[lo:death])
      if not len(outward):
        continue
      start = lo + int(outward[0])
      # A window cropped in the middle of an offstage exchange has no start.
      if victim.deep[start - 1] or not victim.alive[start]:
        continue
      i, j = hit_frames.searchsorted([max(1, lo - 1, start - 45), death])
      route = hits[i:j]
      if not route or replay.players[route[-1].source].team == victim.team:
        continue
      launch = next((h for h in reversed(route) if h.frame <= start and
                     replay.players[h.source].team != victim.team), None)
      if launch is None and victim.vy[start] >= 0:
        continue
      # Pummels during a capture can occur past the stage bounds. Count the
      # hits after release and punish Vanish while the recovery animation is live.
      followups = tuple(h for h in route if h.frame >= start and
                       replay.players[h.source].team != victim.team and
                       not victim.held[h.frame - 1] and
                       (victim.offstage[h.frame - 1] or grounded_vanish(victim, h.frame - 1)))
      yield Edgeguard(victim, lo, start, death, launch, followups, route)


def successful_edgeguards(replay, episodes):
  if replay.teams:
    return
  for victim, begin, start, death, launch, hits, route in episodes:
    # Offscreen damage can inherit the attacker and move from an earlier hit.
    hits = tuple(h for h in hits if h.damage > OFFSCREEN_DAMAGE)
    final_hit = next((h for h in reversed(route) if h.damage > OFFSCREEN_DAMAGE), None)
    if not hits or hits[-1] != final_hit:
      continue
    if shine_after_ledgehog(replay, victim, final_hit):
      hits = hits[:-1]
      if not hits:
        continue

    if launch and launch.damage <= OFFSCREEN_DAMAGE:
      launch = next((h for h in reversed(route) if h.frame <= start and
                     h.damage > OFFSCREEN_DAMAGE), None)
      if launch is None and victim.vy[start] >= 0:
        continue
    if launch and launch.frame < hits[0].frame:
      begin = max(begin, launch.frame + 1)
    frames = slice(begin, hits[-1].frame)
    state = victim.state[frames]
    # DamageFall can accept inputs, but continued tumble alone does not show
    # that the defender started recovering. Count an observable recovery state.
    air_control = (between(state, 25, 34) | between(state, 65, 69) |
                   np.isin(state, (203, 236)) | (state >= 341))
    vanish = ((victim.character[frames] == SHEIK) & ~victim.airborne[frames] &
              (state == SHEIK_GROUND_VANISH_REAPPEAR))
    recovery = np.flatnonzero(victim.alive[frames] & ~victim.held[frames] &
                              ~victim.hitstun[frames] & (victim.hitlag[frames] <= 0) &
                              ((victim.offstage[frames] & air_control) | vanish))
    if not len(recovery):
      continue
    recovery_frame = begin + recovery[0]
    hits = tuple(h for h in hits if h.frame > recovery_frame)
    attackers = tuple(dict.fromkeys(h.source for h in hits))
    if any(not replay.players[p].alive[start:death + 1].all() for p in attackers):
      continue
    lead = min(start - 45, launch.frame - 20) if launch else start - 45
    yield Window(max(0, lead), start, death, attackers, victim.port, {
        'start': 'launch' if launch else 'fall',
        'launch_frame': int(replay.ids[launch.frame]) if launch else None,
        'first_edgeguard_hit': int(replay.ids[hits[0].frame]),
        'grounded_vanish_finish': bool(grounded_vanish(victim, hits[-1].frame - 1)),
        'damage': round(sum(h.damage for h in hits), 3), 'hits': len(hits),
    })


def marth_gimps(replay, episodes):
  for victim, _, start, death, launch, hits, route in episodes:
    final_hit = route[-1]
    if launch is None or not hits or hits[-1] != final_hit or victim.character[start] not in SPACIES:
      continue
    marth = replay.players[launch.source]
    opening_percent = victim.percent[launch.frame - 1]
    if (marth.character[launch.frame] != MARTH or opening_percent > MARTH_OPENING_PERCENT or
        victim.offstage[launch.frame - 1] or any(h.source != marth.port for h in hits) or
        not marth.alive[launch.frame:death + 1].all()):
      continue

    # A later hit onstage or a hit from another player breaks the sequence.
    if np.count_nonzero(victim.damage[launch.frame + 1:death + 1] > .01) != len(hits):
      continue

    # Check where the launch leaves the defender and where Marth first intercepts.
    first = max(start, launch.frame + 1)
    last = hits[0].frame - 1
    released = np.flatnonzero(~victim.hitstun[first:last] & (victim.hitlag[first:last] <= 0))
    check = first + int(released[0]) if len(released) else last
    outside = abs(float(victim.x[check])) - replay.edge
    below = replay.floor - float(victim.y[check])
    if (max(outside, abs(float(victim.x[last])) - replay.edge) > MARTH_MAX_LAUNCH_OUTSIDE or
        max(below, replay.floor - float(victim.y[last])) > MARTH_MAX_LAUNCH_BELOW):
      continue
    yield Window(max(0, launch.frame - 40), start, death, (marth.port,), victim.port, {
        'percent_before': float(opening_percent), 'opener_move': launch.move,
        'opener_frame': int(replay.ids[launch.frame]),
        'first_offstage_hit_frame': int(replay.ids[hits[0].frame]),
        'first_offstage_hit_move': hits[0].move,
        'finish_frame': int(replay.ids[final_hit.frame]),
        'finish_move': final_hit.move,
        'launch_check_frame': int(replay.ids[check]),
        'launch_outside': round(outside, 2), 'launch_below': round(below, 2),
    })


def needle_float_approaches(replay):
  if not replay.teams or replay.items is None or replay.items.owner is None:
    return
  pairs = [(s,p) for s in replay.players.values() for p in replay.players.values()
           if s is not p and s.team == p.team and (s.character == SHEIK).any() and
           (p.character == PEACH).any()]
  if not pairs:
    return
  items = replay.items
  offsets = column(items.id.offsets)
  indices = np.flatnonzero(column(items.type.values) == THROWN_NEEDLE)
  if not len(indices):
    return
  ids = column(items.id.values)[indices]
  order = np.argsort(ids, kind='stable')
  indices = indices[order]
  cuts = np.flatnonzero(np.diff(ids[order])) + 1
  tracks = np.split(indices, cuts)
  owner_column = column(items.owner.values)
  vx, vy = column(items.velocity.x.values), column(items.velocity.y.values)
  x, y = column(items.position.x.values), column(items.position.y.values)
  for sheik, peach in pairs:
    last = -60
    for track in sorted(tracks, key=lambda g: g[0]):
      k = track[0]
      t = int(np.searchsorted(offsets, k, side='right') - 1)
      owner, sx, sy, dx, dy = owner_column[k], x[k], y[k], vx[k], vy[k]
      if (owner != sheik.port or t <= last + 12 or sheik.character[t] != SHEIK or
          peach.character[t] != PEACH or sheik.state[t] != SHEIK_GROUND_NEEDLE_RELEASE or sheik.airborne[t] or
          abs(dx) < .5 or abs(dy) > .15 * abs(dx) or
          peach.state[t] not in PEACH_FLOAT or
          not 8 <= peach.y[t] - sy <= 60):
        continue
      direction = np.sign(dx)
      peach_offset = direction * (peach.x[t] - sx)
      if not -30 <= peach_offset <= 65:
        continue
      foes = [f for f in replay.players.values() if f.team != sheik.team and f.alive[t] and
              8 <= direction * (f.x[t] - sx) <= 110 and abs(f.y[t] - sy) <= 14 and
              direction * (f.x[t] - peach.x[t]) >= 8]
      if not foes:
        continue
      flight = np.searchsorted(offsets, track, side='right') - 1
      threatened = []
      for foe in foes:
        near = (flight <= t + 36) & (np.abs(x[track] - foe.x[flight]) <= 16) & (
            np.abs(y[track] - foe.y[flight]) <= 14)
        if np.any(near):
          threatened.append((foe, bool(between(foe.state[flight[near]], 178, 182).any())))
      if not threatened:
        continue
      target, shielded = min(threatened, key=lambda pair: abs(pair[0].x[t] - peach.x[t]))
      end = min(t + 48, len(replay.ids) - 1)
      approach = direction * (peach.x[t:end + 1] - peach.x[t])
      if np.nanmax(approach) < 12 or not peach.alive[t:end + 1].all():
        continue
      opening = next((h for h in target.hits if t < h.frame <= end and h.source == peach.port), None)
      last = t
      earliest = max(0, t - 120)
      release_start = float_start = t
      while release_start > earliest and sheik.state[release_start - 1] == SHEIK_GROUND_NEEDLE_RELEASE:
        release_start -= 1
      while float_start > earliest and peach.state[float_start - 1] in PEACH_FLOAT:
        float_start -= 1
      peach_setup = float_start
      while peach_setup > earliest and 25 <= peach.state[peach_setup - 1] <= 34:
        peach_setup -= 1
      begin = max(earliest, min(t - 60, release_start - 12, peach_setup - 12))
      # Leave time to see the follow-through without changing the approach test.
      tail = replay.ids[end:end + 73]
      gaps = np.flatnonzero(np.diff(tail) != 1)
      context_end = end + (int(gaps[0]) if len(gaps) else len(tail) - 1)
      yield Window(begin, t, context_end, (sheik.port, peach.port), target.port, {
          'peach_advance': float(np.nanmax(approach)),
          'peach_hit': None if opening is None else int(replay.ids[opening.frame]),
          'needle_velocity': [float(dx), float(dy)], 'opponent_shielded': shielded,
      })


def teammate_save_candidates(replay):
  if not replay.teams:
    return
  for victim in replay.players.values():
    last_end = -1
    for hit in victim.hits:
      t = hit.frame
      teammate = replay.players[hit.source]
      before = t - 1
      if (t <= last_end or teammate.team != victim.team or not victim.deep[before] or
          victim.jumps[before] != 0 or victim.vy[before] >= -.25 or
          not (victim.y[before] <= replay.floor - 15 or abs(victim.x[before]) >= replay.edge + 25) or
          victim.state[before] not in HELPLESS_FALL):
        continue
      limit = min(t + SAVE_RECOVERY_FRAMES + 1, victim.first_death_after(t))
      escaped = np.flatnonzero(victim.recovered[t:limit])
      if not len(escaped):
        continue
      end = t + int(escaped[0])
      if (victim.damage[t + 1:end + 1] > .01).any() or not teammate.alive[t:end + 1].all():
        continue
      last_end = end
      yield Window(max(0, t - 60), t, end, (teammate.port,), victim.port, {
          'damage': hit.damage, 'move': hit.move, 'frames_to_recovery': end - t,
          'outcome': 'ledge' if victim.ledge[end] else 'returned_to_stage',
          'x_before': float(victim.x[before]), 'y_before': float(victim.y[before]),
          'vy_before': float(victim.vy[before]), 'state_before': int(victim.state[before]),
          'counterfactual_verified': False,
      })


# These detectors use the common action IDs unless a character is checked.
LUIGI, PUFF = 17, 15
JUMP_SQUAT = 24
AERIAL_JUMPS = (27, 28)
HOLDING = (213, 215, 216, 217)
HELD = (223, 224, 225, 226, 227, 228)
THROWS = (219, 220, 221, 222)
SHIELD_UP = (178, 179, 181, 182)
PUFF_REST = (369, 370, 371, 372)
SHIELD_BREAK = (205, 206, 207, 208, 209, 210, 211)
GRAB_BREAK_INWARD_LIMIT = 18
GRAB_BREAK_LEDGE_RADIUS = 12
GRAB_BREAK_KO_FRAMES = 300
SHEIK_NEEDLE_KO_FRAMES = 120
MARTH_STRONG_UP_B_AGE = 5
LANDING, NAIR, NAIR_LANDING, PLATFORM_DROP = 42, 65, 70, 244
LUIGI_DROP_TO_NAIR_FRAMES = 6
MARTH_FINISHERS = {17: ('dair', (69,)), 20: ('up_b', (367, 368))}


def launch_hit(victim, hit):
  t = hit.frame
  return (hit.damage > OFFSCREEN_DAMAGE and
          (victim.hitstun[t] or victim.state[t] in THROWN or
           (victim.hitlag[t] > 0 and 75 <= victim.state[t] <= 91)))


def peach_low_floats(replay):
  for peach in replay.players.values():
    floats = (peach.character == PEACH) & np.isin(peach.state, PEACH_FLOAT)
    for t in np.flatnonzero(floats[1:] & ~floats[:-1]) + 1:
      before = max(0, t - 6)
      squat = np.flatnonzero(peach.state[before:t] == JUMP_SQUAT)
      if not len(squat):
        continue
      base = before + int(squat[-1])
      # Near-ground float height is relative to the takeoff surface, including platforms.
      height = peach.y[t] - peach.y[base]
      jump_states = peach.state[base + 1:t]
      second_jump = np.flatnonzero(np.isin(jump_states, AERIAL_JUMPS))
      if not (0 <= height < 1.6 and peach.jumps[t] == 0 and len(second_jump) and
              np.isin(jump_states, (25, 26, *AERIAL_JUMPS)).all()):
        continue
      foes = [f for f in replay.players.values() if f.team != peach.team and f.alive[t]]
      if not foes:
        continue
      squat_start = base
      while squat_start > 0 and peach.state[squat_start - 1] == JUMP_SQUAT:
        squat_start -= 1
      context = peach_float_context(replay, peach, foes, floats, t, squat_start)
      if context is None:
        continue
      use, target, contact = context
      double = base + 1 + int(second_jump[0])
      speed = abs(float(peach.self_x[double]))
      if not np.isfinite(speed):
        continue
      # The directional double jump sets horizontal velocity on entry.
      technique = 'hyperfloat' if speed >= .6 else 'subfloat'
      yield Window(max(0, base - 45), int(t), min(len(replay.ids) - 1, max(int(t) + 80, contact + 45)),
                   (peach.port,), target.port, {
                       'technique': technique, 'height': round(float(height), 3),
                       'double_jump_speed': round(speed, 3), 'context': use,
                       'context_frame': int(replay.ids[contact]),
                   })


def peach_float_context(replay, peach, foes, floats, start, squat):
  end = min(len(replay.ids), start + 90)
  exits = np.flatnonzero(~floats[start:end])
  if len(exits):
    end = start + int(exits[0])
  # GuardDamage can persist in hitlag. Count the actual guard contact.
  for t in range(start, end):
    if peach.state[t] not in PEACH_FLOAT[1:] or peach.hitlag[t] <= 0:
      continue
    for foe in foes:
      if (foe.state[t] == 181 and foe.shield[t] < foe.shield[t - 1] - .2 and
          abs(foe.x[t] - peach.x[t]) <= 28 and abs(foe.y[t] - peach.y[t]) <= 18):
        return 'shield_pressure', foe, t

  guard = squat
  while guard > max(0, squat - 30) and peach.state[guard - 1] in SHIELD_UP:
    guard -= 1
  for t in range(squat - 1, max(0, guard) - 1, -1):
    if t > 0 and peach.state[t] == 181 and peach.shield[t] < peach.shield[t - 1] - .2:
      target = min(foes, key=lambda f: np.hypot(f.x[t] - peach.x[t], f.y[t] - peach.y[t]))
      return 'out_of_shield', target, t

  for t in range(start, end):
    if (peach.state[t] not in PEACH_FLOAT[1:] or
        abs(abs(peach.x[t]) - replay.edge) > 14 or abs(peach.y[t] - replay.floor) > 14):
      continue
    for foe in foes:
      if (foe.offstage[t] and np.sign(foe.x[t]) == np.sign(peach.x[t]) and
          abs(foe.x[t] - peach.x[t]) <= 45 and abs(foe.y[t] - peach.y[t]) <= 45):
        return 'ledge_aerial', foe, t
  return None


def grab_break_kos(replay):
  if not replay.teams:
    return
  for grabber in replay.players.values():
    for hit in grabber.hits:
      t = hit.frame
      partner = replay.players[hit.source]
      if (t < 1 or partner.team != grabber.team or grabber.state[t - 1] not in HOLDING or
          not launch_hit(grabber, hit)):
        continue
      held = [f for f in replay.players.values() if f.team != grabber.team and
              f.state[t - 1] in HELD and
              np.hypot(f.x[t - 1] - grabber.x[t - 1], f.y[t - 1] - grabber.y[t - 1]) < 26]
      if len(held) != 1:
        continue
      victim, = held
      lip_distance = abs(victim.x[t - 1]) - replay.edge
      lip_height = victim.y[t - 1] - replay.floor
      if (victim.character[t - 1] == PUFF or
          not -GRAB_BREAK_INWARD_LIMIT <= lip_distance <= GRAB_BREAK_LEDGE_RADIUS or
          abs(lip_height) > GRAB_BREAK_LEDGE_RADIUS):
        continue
      # The forced release itself can book damage to the grabber. A hit
      # attributed to the teammate is evidence they also struck the held player.
      at = next((i for i in range(t, min(t + 3, len(replay.ids)))
                 if not victim.held[i] and victim.hitstun[i] and victim.airborne[i]), None)
      if at is None or any(t - 1 <= h.frame <= at and h.source != grabber.port
                           for h in victim.hits):
        continue
      death = victim.first_death_after(at)
      if (death >= len(replay.ids) or death - t > GRAB_BREAK_KO_FRAMES or
          victim.recovered[at:death].any() or
          any(at < h.frame <= death and launch_hit(victim, h) for h in victim.hits)):
        continue
      yield Window(max(0, t - 80), t, death, (grabber.port, partner.port), victim.port, {
          'frames_to_ko': death - t, 'release_frame': int(replay.ids[at]),
          'grabber': grabber.port, 'partner': partner.port, 'damage': hit.damage,
          'distance_outside_ledge': round(float(lip_distance), 2),
      })


def throw_body_candidates(replay):
  if not replay.teams:
    return
  for target in replay.players.values():
    for hit in target.hits:
      t = hit.frame
      thrower = replay.players[hit.source]
      if (thrower.team == target.team or not launch_hit(target, hit) or
          not (target.airborne[t] or target.state[t] in (183, 191, 199, 200, 201))):
        continue
      body = next((f for f in replay.players.values()
                   if f is not target and f.team == target.team), None)
      if body is None:
        continue
      # BODY contact credits knockback to the thrower, but the fighter
      # carrying the capsule is the one that gets attacker hitlag.
      body_hit = body.hitlag[t] > body.hitlag[t - 1] and (
          body.combo_count[t] != body.combo_count[t - 1] or
          body.last_attack_landed[t] != body.last_attack_landed[t - 1])
      if not body_hit:
        continue
      lo = max(0, t - 18)
      frames = np.flatnonzero(np.isin(thrower.state[lo:t + 1], THROWS) &
                              np.isin(body.state[lo:t + 1], THROWN))
      if not len(frames):
        continue
      thrown = lo + int(frames[-1])
      distance = float(np.hypot(body.x[t] - target.x[t], body.y[t] - target.y[t]))
      if distance > 20 or (thrown < t and not (body.hitstun[t] or body.state[t] in THROWN)):
        continue
      yield Window(max(0, thrown - 75), t, min(len(replay.ids) - 1, t + 90),
                   (thrower.port,), target.port, {
                       'throw': int(thrower.state[thrown]), 'thrown_port': body.port,
                       'damage': hit.damage, 'body_distance': round(distance, 2),
                       'contact_verified': False,
                   })


@cache
def hitbox_frames():
  from melee import FrameData

  return {(character.value, state.value): frames
          for character, states in FrameData().framedata.items()
          for state, frames in states.items()}


def throw_invincibility_candidates(replay):
  if not replay.teams:
    return
  for thrower in replay.players.values():
    throw = np.isin(thrower.state, THROWS)
    starts = np.flatnonzero(throw[1:] & ~throw[:-1]) + 1
    if not len(starts) or thrower.post.hurtbox_state is None:
      continue
    status = column(thrower.post.hurtbox_state)
    for start in starts:
      t = int(start)
      if status[t - 1] != 0:
        continue
      while t < len(throw) and throw[t] and status[t] == 1:
        threats = []
        for foe in replay.players.values():
          dx, dy = thrower.x[t] - foe.x[t], thrower.y[t] - foe.y[t]
          if (foe.team == thrower.team or not foe.alive[t] or abs(dx) > 32 or abs(dy) > 28 or
              foe.hitlag[t] <= foe.hitlag[t - 1] or foe.damage[t] > .01):
            continue
          # Invulnerability can freeze the attacker without damage. Eliminate
          # nearby events that could explain the same attacker hitlag.
          other_contact = any(
              other is not thrower and other is not foe and
              ((other.damage[t] > .01 and other.last_hit_by[t] == foe.port) or
               (other.state[t] in (181, 182) and other.shield[t] < other.shield[t - 1]))
              for other in replay.players.values())
          if other_contact:
            continue
          age = foe.state_age[t]
          if not np.isfinite(age):
            continue
          data = hitbox_frames().get((foe.character[t], foe.state[t]), {})
          row = data.get(int(age))
          if row is None:
            continue
          for i in (1, 2, 3, 4):
            if not row[f'hitbox_{i}_status']:
              continue
            hx = row[f'hitbox_{i}_x'] * foe.direction[t]
            hy = row[f'hitbox_{i}_y']
            reach = row[f'hitbox_{i}_size']
            gap = float(np.hypot(dx - hx, dy + 6 - hy) - reach)
            if gap <= 6:
              threats.append((gap, foe))
        if threats:
          gap, foe = min(threats, key=lambda pair: pair[0])
          yield Window(max(0, int(start) - 65), t, min(len(throw) - 1, t + 65),
                       (thrower.port,), foe.port, {
                           'attack_state': int(foe.state[t]), 'attack_frame': float(foe.state_age[t]),
                           'approximate_gap': round(gap, 2), 'contact_verified': False,
                       })
          break
        t += 1


def hits_through_team_shield(replay):
  if not replay.teams:
    return
  for foe in replay.players.values():
    for hit in foe.hits:
      attacker = replay.players[hit.source]
      t = hit.frame
      if (attacker.team == foe.team or attacker.hitlag[t] <= attacker.hitlag[t - 1] or
          foe.hitlag[t] <= foe.hitlag[t - 1]):
        continue
      for guard in replay.players.values():
        if (guard.team != attacker.team or guard is attacker or
            guard.state[t - 1] not in SHIELD_UP or guard.state[t] not in SHIELD_UP):
          continue
        ax = attacker.x[t - 1] - guard.x[t - 1]
        bx = foe.x[t - 1] - guard.x[t - 1]
        if ax * bx >= 0 or abs(ax) + abs(bx) > 38:
          continue
        # Evaluate the height of the line between the fighters at the guard.
        ay = attacker.y[t - 1] - guard.y[t - 1]
        by = foe.y[t - 1] - guard.y[t - 1]
        height = (ay * abs(bx) + by * abs(ax)) / (abs(ax) + abs(bx))
        if abs(height) > 6 or max(abs(ay), abs(by)) > 15:
          continue
        blocked = (guard.state[t - 1] != 181 and guard.state[t] == 181 and
                   guard.shield[t] < guard.shield[t - 1])
        yield Window(max(0, t - 65), t, min(len(replay.ids) - 1, t + 75),
                     (attacker.port, guard.port), foe.port, {
                         'move': hit.move, 'damage': hit.damage, 'shield_blocked_hit': bool(blocked),
                     })


def teammate_wakes(replay):
  if not replay.teams:
    return
  for victim in replay.players.values():
    rest = (victim.character == PUFF) & np.isin(victim.state, PUFF_REST)
    dizzy = np.isin(victim.state, SHIELD_BREAK)
    disabled = rest | dizzy
    for hit in victim.hits:
      t = hit.frame
      teammate = replay.players[hit.source]
      if (teammate.team != victim.team or not disabled[t - 1] or disabled[t] or
          victim.hitlag[t] <= 0 or not launch_hit(victim, hit)):
        continue
      horizon = t + 120
      if horizon >= len(replay.ids) or victim.first_death_after(t) <= horizon:
        continue
      free = np.flatnonzero(victim.recovered[t:horizon + 1])
      if not len(free):
        continue
      ready = t + int(free[0])
      yield Window(max(0, t - 90), t, min(horizon, max(ready + 40, t + 80)),
                   (teammate.port,), victim.port, {
                       'woke_from': 'rest' if rest[t - 1] else 'shield_break',
                       'move': hit.move, 'damage': hit.damage,
                        'frames_to_recovery': ready - t,
                   })


def marth_finisher_kos(replay):
  for victim in replay.players.values():
    hits = [h for h in victim.hits if launch_hit(victim, h)]
    for setup, final in zip(hits, hits[1:]):
      t = final.frame
      marth = replay.players[final.source]
      if (marth.team == victim.team or marth.character[t] != MARTH or
          final.move not in MARTH_FINISHERS or replay.players[setup.source].team != marth.team):
        continue
      name, states = MARTH_FINISHERS[final.move]
      if marth.state[t] not in states or t - setup.frame > 150:
        continue
      # Dolphin Slash replaces both opening hitboxes with weaker ones on
      # the following animation frame. Damage alone depends on staling.
      if name == 'up_b' and not MARTH_STRONG_UP_B_AGE <= marth.state_age[t] < MARTH_STRONG_UP_B_AGE + 1:
        continue
      between_hits = slice(setup.frame, t)
      state = victim.state[between_hits]
      forced = (victim.hitstun[between_hits] | (victim.hitlag[between_hits] > 0) |
                victim.held[between_hits] | np.isin(state, THROWN))
      if np.count_nonzero(~forced) > 5:
        continue
      if (setup.source == final.source and setup.move == final.move and
          np.isin(marth.state[setup.frame:t + 1], states).all() and
          not (np.diff(marth.state_age[setup.frame:t + 1]) < 0).any()):
        continue
      death = victim.first_death_after(t)
      if (death >= len(replay.ids) or death - t > 240 or victim.recovered[t:death].any() or
          any(t < h.frame <= death and h.damage > OFFSCREEN_DAMAGE for h in victim.hits)):
        continue
      lead = max(0, t - 90, setup.frame - 30)
      yield Window(lead, t, death, tuple(dict.fromkeys((marth.port, setup.source))), victim.port, {
          'finisher': name, 'damage': final.damage, 'setup_move': setup.move,
          'finisher_age': float(marth.state_age[t]),
          'setup_frame': int(replay.ids[setup.frame]), 'frames_to_ko': death - t,
      })


def luigi_platform_warp_nairs(replay):
  if replay.stage not in (2, 3, 8, 28, 31):
    return
  for luigi in replay.players.values():
    landings = np.flatnonzero(
        (luigi.character[1:] == LUIGI) &
        np.isin(luigi.state[1:], (LANDING, NAIR_LANDING)) &
        ~luigi.airborne[1:] & luigi.airborne[:-1] &
        (luigi.y[1:] > replay.floor + 8) &
        ((luigi.state[:-1] == NAIR) |
         ((luigi.state[:-1] == PLATFORM_DROP) & (luigi.state[1:] == NAIR_LANDING))) &
        (luigi.vy[:-1] <= 0) & (luigi.y[1:] - luigi.y[:-1] > .25)) + 1
    for t in landings:
      drop = t - 1
      while drop > 0 and luigi.state[drop] == NAIR:
        drop -= 1
      # Shield drops and ordinary drop-throughs both enter Pass.
      if luigi.state[drop] != PLATFORM_DROP:
        continue
      nair = drop + 1
      while drop > 0 and luigi.state[drop - 1] == PLATFORM_DROP:
        drop -= 1
      if drop == 0 or luigi.airborne[drop - 1] or nair - drop > LUIGI_DROP_TO_NAIR_FRAMES:
        continue
      ground = luigi.post.ground
      platform = ground[drop - 1].as_py()
      if platform in (None, 0xFFFF) or ground[t].as_py() != platform:
        continue
      yield Window(max(0, min(t - 50, drop - 20)), int(t),
                   min(len(replay.ids) - 1, int(t) + 75), (luigi.port,), luigi.port, {
                       'platform_height': round(float(luigi.y[t]), 2),
                       'height_gained': round(float(luigi.y[t] - luigi.y[t - 1]), 2),
                       'drop_frame': int(replay.ids[drop]),
                       'shield_drop': bool(luigi.state[drop - 1] in SHIELD_UP),
                       'nair_frame': int(replay.ids[nair]),
                       'hitlag': bool((luigi.hitlag[nair:t + 1] > 0).any()),
                   })


def sheik_diagonal_needle_kos(replay):
  sheiks = {f.port: f for f in replay.players.values() if (f.character == SHEIK).any()}
  items = replay.items
  if not sheiks or items is None or items.owner is None:
    return
  needle = np.flatnonzero(column(items.type.values) == THROWN_NEEDLE)
  if not len(needle):
    return
  offsets = column(items.id.offsets)
  ids = column(items.id.values)
  owners = column(items.owner.values)
  vx, vy = column(items.velocity.x.values), column(items.velocity.y.values)
  x, y = column(items.position.x.values), column(items.position.y.values)
  _, first = np.unique(ids[needle], return_index=True)
  spawns = needle[first]
  spawns = spawns[(vy[spawns] < -.5) &
                  between(-vy[spawns], .8 * np.abs(vx[spawns]), 1.25 * np.abs(vx[spawns]))]
  releases = {}
  for k in spawns:
    t = int(np.searchsorted(offsets, k, side='right') - 1)
    sheik = sheiks.get(owners[k])
    if sheik is not None and sheik.state[t] == SHEIK_AIR_NEEDLE_RELEASE and sheik.airborne[t]:
      releases[ids[k]] = (t, sheik.port)
  if not releases:
    return

  for victim in replay.players.values():
    hits = [h for h in victim.hits if h.damage > OFFSCREEN_DAMAGE]
    for hit, following in zip(hits, (*hits[1:], None)):
      t = hit.frame
      sheik = sheiks.get(hit.source)
      if (sheik is None or sheik.team == victim.team or t == 0 or
          hit.move != SHEIK_NEEDLE_ATTACK or not victim.offstage[t - 1] or
          not launch_hit(victim, hit)):
        continue
      death = victim.first_death_after(t)
      if (death >= len(replay.ids) or death - t > SHEIK_NEEDLE_KO_FRAMES or
          (following is not None and following.frame <= death) or victim.recovered[t:death].any()):
        continue
      first, stop = needle.searchsorted([offsets[t - 1], offsets[t + 1]])
      for k in needle[first:stop]:
        release = releases.get(ids[k])
        if (release is None or release[1] != sheik.port or owners[k] != sheik.port or
            vy[k] >= -.5 or not .8 * abs(vx[k]) <= -vy[k] <= 1.25 * abs(vx[k])):
          continue
        # The projectile may disappear on hit, so allow one frame of travel.
        dx = victim.x[t] - x[k]
        dy = victim.y[t] + 5 - y[k]
        advance = np.clip((dx * vx[k] + dy * vy[k]) / (vx[k] ** 2 + vy[k] ** 2), 0., 1.)
        if np.hypot(dx - advance * vx[k], dy - advance * vy[k]) > 11:
          continue
        yield Window(max(0, release[0] - 60), t, death, (sheik.port,), victim.port, {
            'frames_to_ko': death - t, 'needle_release_frame': int(replay.ids[release[0]]),
            'needle_velocity': [float(vx[k]), float(vy[k])], 'damage': hit.damage,
        })
        break


# Extend this list to add a detector. Edgeguard variants share an episode scan.
SITUATIONS = {
    'armada_shine': armada_shines,
    'fox_shine_gimp': fox_shine_gimps,
    'marth_gimp': marth_gimps,
    'edgeguard': successful_edgeguards,
    'sheik_peach_needle_float': needle_float_approaches,
    'teammate_save_candidate': teammate_save_candidates,
    'peach_low_float': peach_low_floats,
    'grab_break_ko': grab_break_kos,
    'throw_body_candidate': throw_body_candidates,
    'throw_invincibility_candidate': throw_invincibility_candidates,
    'hit_through_team_shield': hits_through_team_shield,
    'teammate_wake': teammate_wakes,
    'marth_finisher_ko': marth_finisher_kos,
    'luigi_platform_warp_nair': luigi_platform_warp_nairs,
    'sheik_diagonal_needle_ko': sheik_diagonal_needle_kos,
}
EDGEGUARD_SITUATIONS = ('marth_gimp', 'edgeguard')


def detect(replay, situations=SITUATIONS):
  episodes = tuple(edgeguards(replay)) if any(name in situations for name in EDGEGUARD_SITUATIONS) else ()
  for name in situations:
    detector = SITUATIONS[name]
    windows = detector(replay, episodes) if name in EDGEGUARD_SITUATIONS else detector(replay)
    for clip in windows:
      if replay.ids[clip.end] - replay.ids[clip.start] == clip.end - clip.start:
        yield name, clip
