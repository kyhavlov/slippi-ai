"""Generated two-on-one ledgehog openings. Positive local X goes out over the lip."""

from dataclasses import dataclass, replace
from itertools import product
from typing import NamedTuple

import melee_sim as msl
from melee_sim import Character as C, Stage
from slippi_ai.msl import ledge_setup
import numpy as np

# Common clock origin for the per-seat handoffs. Input i produces observation i+1.
ANCHOR = 30
SHINE = ANCHOR  # Only the original opening has an attack at this frame.
PRE = 18
ALLY_LIVE = 6
MARTH_LIVE = 90  # After up-B has committed, before Marth passes the lip.
MARTH_HEIGHTS = (0, 8, 12, 16)
DEFAULT_MARTH_HEIGHT = 12
GUARD, ALLY, SAVER = range(3)
FOX = GUARD  # Original shine setup.
STAGES = (
  Stage.FINAL_DESTINATION,
  Stage.BATTLEFIELD,
  Stage.POKEMON_STADIUM,
  Stage.YOSHIS_STORY,
  Stage.DREAM_LAND_N64,
)
TAGS = {
  C.FOX: ('Mixed', 'Cody', 'Dragunov', 'Mang0', 'Ralph'),
  C.FALCO: ('Mixed', 'Dragunov', 'Mang0', 'Ralph'),
  C.SHEIK: ('Mixed', 'Darkatma', 'Tempo'),
  C.MARTH: ('Mixed', 'Dragunov', 'Zain'),
  C.FALCON: ('Mixed', 'Dragunov', 'Ralph'),
  C.JIGGLYPUFF: ('Mixed', 'Dragunov', 'Solobattle'),
  C.PEACH: ('Mixed', 'Darkatma', 'Trif', 'mayb'),
  C.YOSHI: ('Mixed', 'Amsa'),
  C.LUIGI: ('Mixed', 'JahRidin'),
  C.BOWSER: ('Mixed', 'Drunk'),
}


class Opening(NamedTuple):
  outside: float  # Ally spawn relative to the ledge before the hidden prefix.
  height: float
  hop: int  # Frames from Fox pressing jump to shine contact.
  outward: int
  inward: int
  roll: int  # First frame of Fox's roll, relative to the shine.
  full_hop: bool = False
  fastfall: int = 32
  firestall: int | None = None  # Drop input on the first idle frame at ledge.


# Baseline openings. Marth can also take a scripted recovery from a higher start.
OPENINGS = {
  C.SHEIK: Opening(35.916, 46.39, 25, 80, 42, 108, firestall=52),
  C.FALCON: Opening(34.810, 66.44, 25, 78, 36, 72),
  C.MARTH: Opening(18.265, 73.80, 29, 30, 0, 90, True),
  C.PEACH: Opening(32.577, 41.82, 25, 80, 45, 120, fastfall=33, firestall=53),
  C.BOWSER: Opening(22.970, 48.40, 19, 67, 24, 72),
  C.FOX: Opening(24.280, 64.24, 19, 80, 28, 114, fastfall=34, firestall=57),
  C.FALCO: Opening(19.300, 86.98, 17, 60, 0, 108, firestall=56),
}
ACTIONS = ('bair', 'nair', 'dash', 'wavedash')


class Occupied(NamedTuple):
  outside: float  # Spawn before the hidden prefix, relative to the lip.
  height: float
  ally_live: int  # Relative to ANCHOR, on a complete 6f boundary.
  roll: int
  guards: tuple[C, ...]
  fox_drops: tuple[int, ...] = (24,)  # Absolute inputs on the native tape.


# The two longer returns need a second refresh. Only Fox uses that script.
GUARDS = (C.FOX, C.SHEIK, C.MARTH, C.FALCON)
OCCUPIED = {
  C.MARTH: Occupied(75, -6.5, 30, 60, GUARDS),
  C.FALCON: Occupied(96.5, -1.5, 18, 60, GUARDS),
  C.BOWSER: Occupied(93, 5, 30, 60, GUARDS),
  C.SHEIK: Occupied(95, -31, 30, 90, (C.FOX,), (20, 57)),
  # Parasol can hit a nearby saver and delay the descent with hitlag.
  C.PEACH: Occupied(94, -29.2, 48, 102, (C.FOX,), (30, 67)),
}
JUMP = 17  # Five visible fall frames, up to ten with reset alignment.


@dataclass(frozen=True)
class Trial:
  stage: Stage
  side: int
  ally: C
  saver: C
  stocks: int
  gap: float
  action: str
  drift: int
  tags: tuple[str, str, str]
  marth_script_height: int | None = None
  occupied_by: C | None = None
  ally_start_percent: int = 0

  @property
  def ally_percent(self):
    """Percent after the opening hit, or at the same time in an occupied start."""
    return self.ally_start_percent + (5 if self.occupied_by is None else 0)

  @property
  def guard(self):
    return C.FOX if self.occupied_by is None else self.occupied_by

  @property
  def opening(self):
    if self.occupied_by is not None:
      spec = OCCUPIED[self.ally]
      if self.guard not in spec.guards or self.marth_script_height is not None:
        raise ValueError('Unsupported occupied ledge setup')
      return spec
    spec = OPENINGS[self.ally]
    if self.ally == C.MARTH and self.marth_script_height in (12, 16):
      # Time the catch for +59/+60. Ledge intangibility then lasts until
      # the roll starts and its protection covers Marth's first descent.
      return spec._replace(roll=96, fastfall=50)
    return spec

  @property
  def saver_live(self):
    # The occupied opening lacks the shine and its hitlag. Start the same
    # sequence earlier so the saver has time to reach the recovering ally.
    aerial = self.action in ('bair', 'nair')
    if self.occupied_by is not None:
      return 6 if aerial else 12
    return 18 if aerial else 30

  @property
  def ally_live(self):
    if self.occupied_by is not None:
      return self.opening.ally_live
    return MARTH_LIVE if self.marth_script_height is not None else ALLY_LIVE


def knocked_out(player):
  """Match the native edgeguard KO at death entry, before delayed stock loss."""
  return (player['action_id'] <= 11) | (player['stocks'] == 0)


def sample(seed, rounds, marth_script_height=DEFAULT_MARTH_HEIGHT, *, opening='shine', max_percent=0):
  """Shuffle all ten stage/side pairs and all savers for each ally and guard."""
  rng = np.random.default_rng(seed)
  rows = []
  if opening == 'occupied':
    pairs = [(ally, guard) for ally, spec in OCCUPIED.items() for guard in spec.guards]
  elif opening == 'shine':
    pairs = [(ally, None) for ally in OPENINGS]
  else:
    raise ValueError(f'Unknown ledge opening {opening!r}')
  for _ in range(rounds):
    for ally, guard in pairs:
      locations = list(product(STAGES, (-1, 1)))
      savers = list(TAGS)
      rng.shuffle(locations)
      rng.shuffle(savers)
      for (stage, side), saver in zip(locations, savers, strict=True):
        roster = (guard if guard is not None else C.FOX, ally, saver)
        names = tuple(str(rng.choice(TAGS[c])) for c in roster)
        action = str(rng.choice(ACTIONS))
        gap = rng.uniform(52, 56) if action == 'dash' else rng.uniform(63, 67)
        rows.append(
          Trial(
            stage,
            side,
            ally,
            saver,
            int(rng.integers(1, 3)),
            float(gap),
            action,
            int(rng.choice((0, 24, 40))),
            names,
            marth_script_height if guard is None and ally == C.MARTH else None,
            guard,
          )
        )
  rng.shuffle(rows)
  if type(max_percent) is not int or (max_percent and not 5 <= max_percent <= 150):
    raise ValueError('max_percent must be 0 or 5..150')
  if max_percent:
    # Draw after the shuffle so a fixed seed still selects identical starts.
    limit = max_percent - (5 if opening == 'shine' else 0)
    rows = [replace(r, ally_start_percent=int(x))
            for r, x in zip(rows, rng.integers(limit + 1, size=len(rows)), strict=True)]
  return rows


# Input frames from jump press to first airborne state.
AIRBORNE = {
  C.FOX: 4,
  C.SHEIK: 4,
  C.FALCO: 6,
  C.MARTH: 5,
  C.FALCON: 5,
  C.JIGGLYPUFF: 6,
  C.PEACH: 6,
  C.YOSHI: 6,
  C.LUIGI: 5,
  C.BOWSER: 9,
}


def saver_moves(pad, trial):
  # Index each tape relative to the first live frame. Preserve the same
  # movement and action age at handoff for both types of opening.
  release = ANCHOR + trial.saver_live
  if trial.action in ('bair', 'nair'):
    pad = pad[release - 33:]
    pad['buttons'][:6] = msl.BUTTON_X
    pad['main_x'][:12] = trial.drift
    if trial.action == 'bair':
      pad['c_x'][11] = -80
    else:
      pad['buttons'][13] = msl.BUTTON_A
  else:
    pad = pad[release - 42:]
    pad['main_x'][:6] = -80
    pad['main_x'][6:14] = 80
    pad['main_x'][14:22] = -80
    pad['main_x'][22:30] = 80
    if trial.action == 'wavedash':
      pad['buttons'][30] = msl.BUTTON_X
      t = 30 + AIRBORNE[trial.saver]
      pad['main_y'][t] = -80
      pad['buttons'][t] = msl.BUTTON_L
    else:
      pad['main_x'][30:34] = -80


def occupied_moves(guard, ally, trial, free):
  """A real double jump with no hit, no scripted recovery move and no injected invincibility."""
  spec = trial.opening
  ally['main_x'][:18] = -32
  ally['buttons'][JUMP] = msl.BUTTON_X
  ally['main_x'][18:36] = -40
  ally['main_x'][36:ANCHOR + spec.ally_live] = -80
  if free:
    # Roll early so the ledge is freed well before any ally can reach it.
    guard['buttons'][16] = msl.BUTTON_L
    return
  if trial.guard == C.FOX:
    for drop in spec.fox_drops:
      guard['main_y'][drop] = -80
      guard['main_y'][drop + 2] = 80
      guard['buttons'][drop + 2] = msl.BUTTON_B
  elif trial.guard == C.SHEIK:
    # Vanish snaps back in startup, before the explosion.
    guard['main_y'][24] = -80
    guard['main_y'][41] = 80
    guard['buttons'][41] = msl.BUTTON_B
  else:
    guard['main_y'][21] = -80
    guard['buttons'][39 if trial.guard == C.MARTH else 38] = msl.BUTTON_X
  guard['buttons'][ANCHOR + spec.roll - 1] = msl.BUTTON_L


def shine_moves(fox, ally, trial, free):
  spec = trial.opening
  t = SHINE
  fox['main_x'][t - spec.hop : t - 1] = spec.outward
  press = t - spec.hop
  fox['buttons'][press : press + (6 if spec.full_hop else 1)] = msl.BUTTON_X
  fox['buttons'][t - 1] = msl.BUTTON_B
  fox['main_y'][t - 1] = -80
  fox['main_x'][t + 8 : t + 11] = -80
  fox['buttons'][t + 11] = msl.BUTTON_X
  fox['main_x'][t + 12 : t + 40] = -80 if free else -spec.inward
  if free:
    fox['main_x'][t + 64 : t + 85] = -80
  else:
    # Fastfall to the ledge as Fox descends. Without this, a rushing saver
    # can often catch his jump before the intended save decision.
    fall = t + spec.fastfall
    fox['main_y'][fall : fall + 3] = -75
    fox['main_x'][fall : fall + 3] = -24
    if spec.firestall is not None:
      # Release, fall briefly, then regrab while charging up-B. The
      # returning ally is still far away. No invulnerability is injected.
      drop = t + spec.firestall
      fox['main_y'][drop] = -80
      fox['main_y'][drop + 2] = 80
      fox['buttons'][drop + 2] = msl.BUTTON_B
    fox['buttons'][t + spec.roll - 1] = msl.BUTTON_L
  ally['main_x'][:t] = -32
  ally['buttons'][t - 4] = msl.BUTTON_X
  ally['main_x'][t : t + ALLY_LIVE] = -40
  ally['main_y'][t : t + ALLY_LIVE] = 69
  if trial.marth_script_height is not None:
    if trial.ally != C.MARTH or trial.marth_script_height not in MARTH_HEIGHTS:
      raise ValueError('Unsupported Marth recovery')
    # First side-B lift is spent. Drift in, use side-B, then Dolphin Slash.
    # Keep holding in through the launch so subsequent inputs cannot steer
    # the approach onto stage. Local negative X always points toward stage.
    ally['main_x'][t + ALLY_LIVE : t + MARTH_LIVE] = -80
    ally['buttons'][t + 50] = msl.BUTTON_B
    ally['buttons'][t + 80] = msl.BUTTON_B
    ally['main_x'][t + 80] = -57
    ally['main_y'][t + 80] = 57


def prefix(pad, trial, free):
  moves = occupied_moves if trial.occupied_by is not None else shine_moves
  moves(pad[:, GUARD], pad[:, ALLY], trial, free)
  saver_moves(pad[:, SAVER], trial)
  pad['main_x'] *= trial.side
  pad['c_x'] *= trial.side


def prepare(env, trials, modes, *, extra_lead=0):
  env.configure_matches(
    [
      msl.MatchConfig(
        stage=r.stage,
        seed=165,
        stocks=1,
        is_teams=True,
        friendly_fire=True,
        max_frame=28800,
        players=(
          msl.PlayerConfig(r.guard, 0),
          msl.PlayerConfig(r.ally, 1, start_percent=r.ally_start_percent),
          msl.PlayerConfig(r.saver, 1),
        ),
      )
      for r in trials
    ]
  )
  env.reset_all()
  ledge_setup.start(
    env,
    [
      (
        0 if r.occupied_by is not None else 1,
        r.opening.outside,
        r.opening.height + (r.marth_script_height or 0),
        r.gap,
        r.side,
        r.stocks,
      )
      for r in trials
    ],
  )
  env.action_view.fill(0)
  for i, (r, mode) in enumerate(zip(trials, modes, strict=True)):
    prefix(env.action_view['players'][:, i], r, mode == 'free')
  for _ in range(ANCHOR - PRE - extra_lead):
    env.step()


def validate(trials, frames):
  """Verify the scripted lead-in. One evaluation batch has one opening mode."""
  side = np.array([r.side for r in trials])
  slots = frames['slots']
  occupied = trials[0].occupied_by is not None
  if any((r.occupied_by is not None) != occupied for r in trials):
    raise ValueError('Validate one opening mode at a time')
  # The guard may already have snapped to ledge at native frame zero.
  lip = (slots['pos_x'][0, :, SAVER] + side * [r.gap for r in trials]
         if occupied else slots['pos_x'][0, :, GUARD] + side)
  fall = slots[ANCHOR - PRE, :, ALLY]
  # Native spent flags are part of the observation. Check through the
  # intervening jump and damage, before any scripted recovery inputs.
  for char, mask in ((C.MARTH, 2), (C.PEACH, 8)):
    lanes = fall['char_id'] == char
    spent = slots['stored']['spent'][ANCHOR - PRE : ANCHOR + ALLY_LIVE + 1, lanes, ALLY]
    np.testing.assert_array_equal(spent & mask, mask)
  np.testing.assert_array_equal(fall['jumps_left'], 1)
  np.testing.assert_array_equal(fall['facing'], side < 0)
  np.testing.assert_array_less(fall['speed_y_self'], 0)
  np.testing.assert_array_less(side * fall['speed_air_x_self'], 0)
  np.testing.assert_array_less(0, side * (fall['pos_x'] - lip))
  if occupied:
    np.testing.assert_array_equal(slots['action_id'][ANCHOR - PRE, :, GUARD], 253)
    np.testing.assert_array_equal(slots['jumps_left'][JUMP, :, ALLY], 1)
    np.testing.assert_array_equal(slots['action_id'][JUMP + 1, :, ALLY], 27)
    np.testing.assert_array_equal(slots['jumps_left'][JUMP + 1, :, ALLY], 0)
    expected = np.array([[0, r.ally_start_percent, 0] for r in trials])
    lead = slots['percent'][:ANCHOR + 1, :, :3]
    np.testing.assert_array_equal(lead, np.broadcast_to(expected, lead.shape))
    np.testing.assert_array_equal(slots['char_id'][0, :, GUARD], [r.guard for r in trials])
  else:
    before, hit = slots[SHINE - 1, :, ALLY], slots[SHINE, :, ALLY]
    np.testing.assert_array_equal(before['jumps_left'], 0)
    np.testing.assert_array_equal(before['percent'], [r.ally_start_percent for r in trials])
    np.testing.assert_array_equal(hit['percent'], [r.ally_percent for r in trials])
    np.testing.assert_array_equal(hit['hitlag'], ALLY_LIVE)
    np.testing.assert_array_equal(slots['action_id'][SHINE, :, FOX], 365)
  np.testing.assert_array_equal(slots['stocks'][ANCHOR, :, GUARD], [r.stocks for r in trials])
  np.testing.assert_array_equal(slots['stocks'][ANCHOR, :, 1:3], 1)
  last = np.array([ANCHOR + r.saver_live for r in trials])
  gap = side * (lip - slots['pos_x'][: last.max() + 1, :, SAVER])
  np.testing.assert_array_less(48, gap[np.arange(len(gap))[:, None] <= last])
  return gap[last, np.arange(len(trials))]
