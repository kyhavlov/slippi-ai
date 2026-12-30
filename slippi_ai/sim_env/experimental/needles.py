"""Replay diagnostics. MSL scores the optional needle support reward at impact."""

from dataclasses import dataclass

from melee_sim import Stage
import numpy as np

from slippi_db.replay_situations import (
  JUMP_SQUAT,
  PEACH,
  PEACH_FLOAT,
  SHEIK,
  SHEIK_AIR_NEEDLE_RELEASE,
  SHEIK_GROUND_NEEDLE_RELEASE,
  SHEIK_NEEDLE_ATTACK,
  SHEIK_NEEDLE_KO_FRAMES,
  THROWN_NEEDLE,
)

EDGE = 'sheik_diagonal_needle_ko'
FLOAT = 'sheik_peach_needle_float'
LIVE_FRAMES = 108  # 54–59 recorded frames plus 108 live fits two 84-frame rollouts.
# V72 uses 84-frame rollouts. Keep one recorded action chunk before the
# first decision, plus the 18 delayed frames and one frame to reset.
FLOAT_ROLLOUT = 84
FLOAT_PREFIX = 6 + 18
FLOAT_SHORT = FLOAT_ROLLOUT - FLOAT_PREFIX - 1
FLOAT_FRAMES = 120


class FloatVariants:
  """Uniform human positions, then a uniform variation type within each.

  Mirror the policy coordinate system, never native simulation state. This
  keeps collisions, input history, active projectiles and hit attribution
  consistent without manufacturing mirrored saves.
  """

  def __init__(self, rows, size):
    groups = {}
    for r in rows:
      group = groups.setdefault(r['parent'], {})
      group.setdefault(r['variant'], []).append(r)
    self.sources = [list(g.values()) for g in groups.values()]
    self.mirror = np.zeros(size, bool)

  def draw(self, lane, rng):
    types = self.sources[rng.integers(len(self.sources))]
    variants = types[rng.integers(len(types))]
    row = variants[rng.integers(len(variants))]
    # Randall has a fixed path tied to the clock. Avoid asymmetric stages.
    self.mirror[lane] = row['stage'] in (
      Stage.FINAL_DESTINATION, Stage.BATTLEFIELD, Stage.POKEMON_STADIUM, Stage.DREAM_LAND_N64
    ) and rng.integers(2)
    return row

  @staticmethod
  def reflect_inputs(pads, lanes=slice(None)):
    for key in ('main_stick_x', 'c_stick_x'):
      pads[key][lanes] = 1 - pads[key][lanes]

  def reflect_view(self, frame):
    for key in ('slots', 'followers'):
      p = frame[key]
      mask = self.mirror[:, None] & (p['present'] != 0)
      for field in ('pos_x', 'speed_ground_x_self', 'speed_air_x_self', 'speed_x_attack'):
        p[field][mask] *= -1
      p['facing'][mask] ^= 1
      a = p['action_id']
      dead = mask & ((a == 1) | (a == 2))
      a[dead] = 3 - a[dead]
    items = frame['items']
    present = self.mirror[:, None] & (items['exists'] != 0)
    for field in ('pos_x', 'vel_x', 'direction'):
      items[field][present] *= -1
    wind = frame['stage']['whispy']
    blowing = self.mirror & (wind != 0)
    wind[blowing] = 3 - wind[blowing]


def float_frame_limit(entry):
  # The reference opening is timed once when packing the bank. Never shorten
  # a trial because the policy missed, or extend it because it waited.
  return FLOAT_SHORT if entry.get('human_opening', FLOAT_FRAMES) <= FLOAT_SHORT else FLOAT_FRAMES


def float_prefix(step, history, delay, skip):
  # Finish recorded history in the preceding rollout so observation 0 can
  # choose the input executed at 18. On cold start or match end, keep at
  # least one full previous input block and align to the next decision.
  until_boundary = -step % FLOAT_ROLLOUT
  if skip <= until_boundary <= history - delay:
    return until_boundary + delay
  return delay + skip + (-step % skip)


@dataclass
class Cover:
  """One qualifying projectile and the enemies ahead of Peach when it spawned."""

  spawn: int
  frame: int
  x: float
  direction: int
  foes: tuple
  threatened: bool = False
  advanced: bool = False


def float_candidate(players, item, t):
  """Match the launch geometry of the human needle_float_approaches labels."""
  peach = players[2]
  x, y = item['pos_x'], item['pos_y']
  sign = 1 if item['vel_x'] > 0 else -1
  if not (8 <= peach['pos_y'] - y <= 60 and -30 <= sign * (peach['pos_x'] - x) <= 65):
    return None
  foes = tuple(
    i
    for i in (0, 3)
    if players[i]['stocks']
    and players[i]['action_id'] > 10
    and 8 <= sign * (players[i]['pos_x'] - x) <= 110
    and abs(players[i]['pos_y'] - y) <= 14
    and sign * (players[i]['pos_x'] - peach['pos_x']) >= 8
  )
  if foes:
    return Cover(int(item['spawn_id']), t, peach['pos_x'], sign, foes)
  return None


class NeedleEvents:
  """Track actual projectile IDs. A grounded needle can bounce and fall."""

  def __init__(self, n):
    self.previous = None
    self.diagonal = None
    self.pending = [[] for _ in range(n)]
    self.times = {
      k: np.zeros(n, np.int32)
      for k in (
        'jump',
        'needle_release',
        'needle_hit',
        'last_needle',
        'peach_float',
        'under_float',
        'cover',
        'joint',
      )
    }

  def reset(self, ids):
    if self.previous is not None:
      self.previous[ids] = 0
      self.diagonal[ids] = False
    for i in ids:
      self.pending[i].clear()
    for timer in self.times.values():
      timer[ids] = 0

  def advance(self, scores, players, items, active, hit, own, off):
    if items is None:
      raise ValueError('Needle scoring requires the native item stream')
    if self.previous is None:
      self.previous = np.zeros_like(items)
      self.diagonal = np.zeros(items.shape, bool)
    sheik = players[:, 1]
    edge = active & (scores.kind == EDGE)
    pair = active & (scores.kind == FLOAT)
    t = scores.events['live_frames']
    ev = self.times
    if not (edge | pair).any():
      return

    def mark(key, mask):
      take = mask & (ev[key] == 0)
      ev[key][take] = t[take]

    owned = (
      (items['exists'] != 0)
      & (items['owner'] == sheik['source_player'][:, None])
      & (items['type'] == THROWN_NEEDLE)
    )
    fresh = owned.copy()
    carry = np.zeros_like(owned)
    # The simulator can reorder item storage between frames.
    for i in np.flatnonzero(owned.any(axis=1)):
      old = self.previous[i]
      same = (items[i]['spawn_id'][:, None] == old['spawn_id']) & (old['exists'] != 0)
      fresh[i] &= ~same.any(axis=1)
      carry[i] = (same & self.diagonal[i]).any(axis=1)

    if edge.any():
      vx, down = np.abs(items['vel_x']), -items['vel_y']
      angled = owned & (down > 0.5) & (down >= 0.8 * vx) & (down <= 1.25 * vx)
      release = (
        edge
        & (sheik['char_id'] == SHEIK)
        & (sheik['on_ground'] == 0)
        & (sheik['action_id'] == SHEIK_AIR_NEEDLE_RELEASE)
      )
      born = fresh & angled & release[:, None]
      current = born | (carry & angled)
      mark('jump', edge & (sheik['action_id'] == JUMP_SQUAT))
      mark('needle_release', born.any(axis=1))
      possible = edge & own & (sheik['last_attack_landed'] == SHEIK_NEEDLE_ATTACK)
      follow_up = (ev['last_needle'] > 0) & (scores.prev[:, 0]['hitlag'] > 0)
      ev['last_needle'][edge & hit] = 0
      # On contact a thrown needle disappears or switches to a bounce.
      # Attribute the fresh, owner-confirmed hit to the projectile that just
      # stopped flying. A fighter's origin can be far from the struck hurtbox.
      # The initial hit must be offstage. The rest of the same volley can
      # connect as the opponent crosses back over the lip during hitlag.
      for i in np.flatnonzero(possible & (off | follow_up)):
        previous_ids = self.previous[i]['spawn_id'][self.diagonal[i]]
        flying_ids = items[i]['spawn_id'][current[i]]
        if any(k not in flying_ids for k in previous_ids):
          if not ev['needle_hit'][i]:
            ev['needle_hit'][i] = t[i]
          ev['last_needle'][i] = t[i]
      self.diagonal[edge] = current[edge]

    if pair.any():
      peach = players[:, 2]
      floating = pair & (peach['char_id'] == PEACH) & np.isin(peach['action_id'], PEACH_FLOAT)
      mark('peach_float', floating)
      shooting = (
        pair
        & (sheik['char_id'] == SHEIK)
        & (sheik['on_ground'] != 0)
        & (sheik['action_id'] == SHEIK_GROUND_NEEDLE_RELEASE)
      )
      vx = np.abs(items['vel_x'])
      horizontal = fresh & shooting[:, None] & (vx >= 0.5) & (abs(items['vel_y']) <= 0.15 * vx)
      mark('needle_release', horizontal.any(axis=1))
      for i, j in zip(*np.where(floating[:, None] & horizontal)):
        shot = float_candidate(players[i], items[i, j], int(t[i]))
        if shot:
          self.pending[i].append(shot)
          if not ev['under_float'][i]:
            ev['under_float'][i] = t[i]
      for i in np.flatnonzero(pair):
        if self.pending[i]:
          self.advance_cover(i, players[i], items[i][owned[i]], t[i])
    self.previous[active] = items[active]

  def advance_cover(self, i, players, items, t):
    ev = self.times
    peach = players[2]
    remain = []
    for shot in self.pending[i]:
      age = t - shot.frame
      if age > 48 or peach['action_id'] <= 10 or not peach['stocks']:
        continue
      shot.advanced |= shot.direction * (peach['pos_x'] - shot.x) >= 12
      if not shot.threatened and age <= 36:
        for item in items[items['spawn_id'] == shot.spawn]:
          if any(
            abs(item['pos_x'] - players[j]['pos_x']) <= 16
            and abs(item['pos_y'] - players[j]['pos_y']) <= 14
            and players[j]['action_id'] > 10
            for j in shot.foes
          ):
            shot.threatened = True
            if not ev['cover'][i]:
              ev['cover'][i] = t
      if shot.threatened and shot.advanced:
        if not ev['joint'][i]:
          ev['joint'][i] = t
      elif shot.threatened or age < 36:
        remain.append(shot)
    self.pending[i] = remain

  def result(self, i, log):
    times = {k: int(v[i]) for k, v in self.times.items()}
    final = times['last_needle']
    times['needle_ko'] = bool(
      log['success'] and final and 0 <= log['ko'] - final <= SHEIK_NEEDLE_KO_FRAMES
    )
    return times
