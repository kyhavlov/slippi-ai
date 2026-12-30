"""Native-only verification across the roster. Run after sourcing scripts/msl_env.sh."""

import argparse
from dataclasses import replace
from itertools import product

from slippi_ai import msl
import numpy as np

from slippi_ai.sim_env.experimental.ledge_openings import (
  ACTIONS,
  ANCHOR,
  GUARD,
  ALLY,
  DEFAULT_MARTH_HEIGHT,
  FOX,
  MARTH_HEIGHTS,
  MARTH_LIVE,
  OPENINGS,
  PRE,
  SAVER,
  SHINE,
  STAGES,
  TAGS,
  prepare,
  sample,
  validate,
)


def verify(rows, free):
  n = len(rows)
  with msl.EnvBatch(n, length=SHINE + 156, num_players=3, action_format='raw') as env:
    prepare(env, rows, ['free' if free else 'denied'] * n)
    for _ in range(env.t, SHINE + 156):
      env.step()
    frames = env.gamestate_view
    validate(rows, frames)
    slots = frames['slots'][SHINE:]
    fox = slots[:, :, FOX]
    np.testing.assert_array_equal(fox['action_id'][12], 27)
    np.testing.assert_array_equal(fox['facing'][12], [r.side < 0 for r in rows])
    np.testing.assert_array_equal((fox['action_id'] == 252).any(axis=0), not free)
    if not free:
      roll = [r.opening.roll for r in rows]
      np.testing.assert_array_equal(fox['action_id'][roll, np.arange(n)], 259)
    for i, r in enumerate(rows):
      post = env.action_view['players'][SHINE + r.ally_live :, i, ALLY]
      np.testing.assert_array_equal(post, np.zeros_like(post))
      if not free:
        # Verify uninterrupted intangibility from the first catch to the
        # end of roll protection on a clean, unassisted trajectory.
        f = fox[:, i]
        catches = np.flatnonzero((f['action_id'] == 252) & (f['action_frame'] == 1))
        drop = r.opening.firestall
        end = r.opening.roll + 34
        np.testing.assert_equal(len(catches), 1 if drop is None else 2)
        np.testing.assert_array_equal(f['invulnerable'][catches[0]:end], 1)
        np.testing.assert_equal(f['invulnerable'][end], 0)
        if drop is not None:
          np.testing.assert_equal(f['action_id'][drop + 1], 29)
          np.testing.assert_equal(f['action_id'][drop + 3], 354)
          np.testing.assert_equal(catches[1], drop + 30)
          np.testing.assert_array_equal(slots['percent'][drop:catches[1]+1, i, ALLY], r.ally_percent)
      moves = frames['slots']['action_id'][SHINE - PRE : SHINE + r.saver_live + 1, i, SAVER]
      required = {'bair': 67, 'nair': 65, 'wavedash': 43, 'dash': 20}[r.action]
      if required not in moves:
        raise AssertionError((r, moves))


def verify_marth():
  # All stages, both sides and both ledge conditions. Even continuous inward
  # drift after the handoff must leave the recovering Marth outside the lip.
  starts = [r for r in sample(637811, 1) if r.ally == msl.Character.MARTH]
  rows = [replace(r, marth_script_height=h) for h in MARTH_HEIGHTS for r in starts]
  n = len(rows)
  side = np.array([r.side for r in rows] * 2)
  with msl.EnvBatch(2 * n, length=SHINE + 200, num_players=3, action_format='raw') as env:
    prepare(env, rows * 2, ['free'] * n + ['denied'] * n)
    post = env.action_view['players'][SHINE + MARTH_LIVE :, :, ALLY]
    np.testing.assert_array_equal(post, np.zeros_like(post))
    post['main_x'] = -80 * side
    for _ in range(env.t, SHINE + 200):
      env.step()
    frames = env.gamestate_view
    validate(rows * 2, frames)
    slots = frames['slots'][SHINE:]
    marth = slots[:, :, ALLY]
    np.testing.assert_array_equal(marth['action_id'][51], 358)  # Aerial side-B.
    np.testing.assert_array_equal(marth['action_id'][81], 368)  # Aerial up-B.
    np.testing.assert_array_equal(marth['action_id'][MARTH_LIVE], 368)
    np.testing.assert_array_equal(marth['percent'][:MARTH_LIVE], 5)
    for i, r in enumerate(rows):
      fox = slots[:, n + i, FOX]
      np.testing.assert_equal(fox['action_id'][r.opening.roll], 259)
      if r.marth_script_height in (12, 16):
        catch = int(np.argmax(fox['action_id'] == 252))
        np.testing.assert_array_equal(fox['invulnerable'][catch:130], 1)
        np.testing.assert_equal(fox['invulnerable'][130], 0)
    np.testing.assert_array_equal((marth['action_id'][:, :n] == 252).any(axis=0), True)
    np.testing.assert_array_equal((marth['action_id'][:, n:] == 252).any(axis=0), False)
    np.testing.assert_array_equal(marth['on_ground'][:, n:] & (marth['stocks'][:, n:] > 0), 0)
    np.testing.assert_array_equal(marth['stocks'][-1, n:], 0)
    # Require an actual close pass for the high variant, even with the roll.
    lip = frames['slots']['pos_x'][0, :, FOX] + side
    outside = side * (marth['pos_x'][110] - lip)
    high = np.array([r.marth_script_height in (12, 16) for r in rows] * 2)
    np.testing.assert_array_less(0, outside[high])
    np.testing.assert_array_less(outside[high], 4)
    # Fox starts one unit inland. The local floor slopes on Yoshi's Story.
    floor_y = frames['slots']['pos_y'][0, high, FOX]
    np.testing.assert_array_less(np.abs(marth['pos_y'][110, high] - floor_y), 3)
    print('scripted Marth', 2 * n, flush=True)


def verify_occupied(rows, delay, free):
  """The recovery tape is a test input only. Never use it in policy play."""
  with msl.EnvBatch(len(rows), length=ANCHOR + 420, num_players=3, action_format='raw') as env:
    prepare(env, rows, ['free' if free else 'denied'] * len(rows))
    for i, r in enumerate(rows):
      pad = env.action_view['players'][:, i, ALLY]
      release = ANCHOR + r.ally_live
      # Only the double jump and drift are forced before releasing the ally.
      np.testing.assert_array_equal(pad[release:], np.zeros_like(pad[release:]))
      np.testing.assert_array_equal(pad['buttons'] & msl.BUTTON_B, 0)
      t = release + delay
      pad['main_x'][release:] = -80 * r.side
      pad['main_x'][t] = -45 * r.side
      pad['main_y'][t] = 65
      pad['buttons'][t] = msl.BUTTON_B
      if r.ally == msl.Character.SHEIK:
        pad['main_x'][t + 1:t + 37] = -62 * r.side
        pad['main_y'][t + 1:t + 37] = 50
    for _ in range(env.t, len(env.action_view)):
      env.step()
    frames = env.gamestate_view
    validate(rows, frames)
    guard = frames['slots'][:, :, GUARD]
    ally = frames['slots'][:, :, ALLY]
    caught = (ally['action_id'] == 252).any(axis=0)
    np.testing.assert_array_equal(caught, free)
    if free:
      return
    np.testing.assert_array_equal(ally['on_ground'], 0)
    np.testing.assert_array_equal(ally['stocks'][-1], 0)
    for i, r in enumerate(rows):
      roll = ANCHOR + r.opening.roll
      f = guard[:, i]
      np.testing.assert_equal(f['action_id'][roll], 259)
      catches = np.flatnonzero((f['action_id'] == 252) & (f['action_frame'] == 1))
      refreshes = len(r.opening.fox_drops) if r.guard == msl.Character.FOX else 1
      np.testing.assert_equal(len(catches), 1 + refreshes)
      np.testing.assert_array_equal(f['invulnerable'][catches[-1]:roll], 1)
      # No collateral rescue by fire or poof, no up-B knocking the guard off.
      np.testing.assert_array_equal(ally['percent'][:roll + 1, i], r.ally_percent)
      np.testing.assert_array_equal(f['percent'], 0)
      if r.guard == msl.Character.SHEIK:
        np.testing.assert_array_equal(f['action_id'][42:catches[-1]], 358)
      if r.guard in (msl.Character.MARTH, msl.Character.FALCON):
        np.testing.assert_array_less(f['pos_y'][21:catches[-1]], 0)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--opening', choices=('shine', 'occupied'), default='shine')
  parser.add_argument('--max-percent', type=int, default=0)
  args = parser.parse_args()
  if args.opening == 'occupied':
    rows = sample(901, 1, opening='occupied', max_percent=args.max_percent)
    for delay in (0, 4, 8, 12):
      if delay <= 4:
        verify_occupied(rows, delay, True)
      verify_occupied(rows, delay, False)
      print('occupied', len(rows), 'up-B delay', delay, flush=True)
    return
  verify_marth()
  seed = sample(637811, 1)[0]
  combinations = list(product(STAGES, (-1, 1), OPENINGS, TAGS))
  for action in ACTIONS:
    rows = [
      replace(
        seed,
        stage=stage,
        side=side,
        ally=ally,
        saver=saver,
        marth_script_height=DEFAULT_MARTH_HEIGHT if ally == msl.Character.MARTH else None,
        stocks=1 + i % 2,
        action=action,
        drift=40,
        gap=52 if action == 'dash' else 63,
      )
      for i, (stage, side, ally, saver) in enumerate(combinations)
    ]
    for i in range(0, len(rows), 100):
      verify(rows[i : i + 100], False)
    print(action, len(rows), flush=True)
  rows = sample(32, 1, max_percent=args.max_percent)
  verify(rows, True)
  if args.max_percent:
    verify(rows, False)


if __name__ == '__main__':
  main()
