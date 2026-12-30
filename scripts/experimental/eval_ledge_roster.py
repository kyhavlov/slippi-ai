"""Matched free, denied and live variants of each ledge save.

From slippi-ai, source scripts/msl_env.sh and run
.linuxvenv/bin/python scripts/experimental/eval_ledge_roster.py OUTPUT MODEL.pkl
after running bash scripts/build_msl.sh.

Marth starts 12 units higher by default. He uses scripted side-B and up-B
until +90, or earlier if interrupted. For other recoveries the policy
takes over after shine hitlag. Fox uses a single firestall against Sheik,
Peach, Fox and Falco. Use --ally MARTH to test just Marth recoveries.

Use --opening occupied for the opt-in double-jump opening, optionally
with --guard MARTH (or FOX, SHEIK, FALCON). No shine or scripted up-B.
Each round covers every (recovering teammate, guard, stage, side). The three policies
share weights, with random character-appropriate tags. Independent sampling can
produce different recoveries. replay_reached checks the same ally inputs with
the opposite ledge condition (or with help removed in live games). An assisted
return records intervention before recovery and does not prove causality.
"""

import argparse
import csv
from pathlib import Path
from collections import Counter

from slippi_ai import msl
import numpy as np
from slippi_ai import jax_cache
from scripts.eval_replay_practice import load
from slippi_ai.sim_env.replay_scores import EDGE_BOUNDS, recovery_safe
from slippi_ai.sim_env.experimental import ledge_openings as case
from slippi_ai.sim_env.experimental.ledge_openings import GUARD, ALLY, SAVER, ANCHOR, PRE
from eval_ledge_handoff import END, SKIP, DELAY, play

MODES = ('free', 'denied', 'live')


def compare_lead_in(actual, reference, occupied):
  if occupied:
    # Rolling on early changes which fighters are in the camera. Check every
    # field except the offscreen bit on copies, never the actual policy inputs.
    actual, reference = actual.copy(), reference.copy()
    for states in (actual, reference):
      states['state_flags'][..., 4] &= 0x7f
  np.testing.assert_array_equal(actual, reference)


def run(model, rows, seed):
  occupied = rows[0].occupied_by is not None
  modes = np.repeat(MODES, len(rows))
  assert PRE == DELAY and case.ALLY_LIVE == SKIP
  trials = rows * len(MODES)
  tags = np.array([r.tags for r in trials]).T
  schedule = np.full((len(trials), 3), END)
  schedule[:, ALLY] = [r.ally_live for r in trials]
  live = modes == 'live'
  schedule[live, SAVER] = [r.saver_live for r in rows]
  schedule[live, GUARD] = [r.opening.roll for r in rows]
  with msl.EnvBatch(len(trials), length=ANCHOR + END, num_players=3, action_format='raw') as env:
    case.prepare(env, trials, modes)
    result = play(model, env, tags, seed, schedule)
    gap = case.validate(trials, env.gamestate_view)
    first_input = env.action_view[ANCHOR - PRE - 1].copy()
    frames = result['frames']
    for states in np.split(frames[: PRE + case.ALLY_LIVE + 1], 3, axis=1)[1:]:
      reference = frames[: len(states), : len(rows)]
      if occupied:
        compare_lead_in(states['slots'][:, :, ALLY:SAVER+1],
                        reference['slots'][:, :, ALLY:SAVER+1], occupied=True)
      else:
        np.testing.assert_array_equal(states, reference)
    if occupied:
      np.testing.assert_array_equal(result['owners'][PRE, :, ALLY], 255)
    else:
      np.testing.assert_array_equal(result['owners'][PRE, :, ALLY], GUARD)
    # No early release during the opening hit. Later contact can only
    # shorten a scripted recovery, never extend it beyond the planned block.
    release = result['schedule'][:, ALLY]
    np.testing.assert_array_equal(release % SKIP, 0)
    np.testing.assert_array_equal(release >= case.ALLY_LIVE, True)
    np.testing.assert_array_equal(release <= [r.ally_live for r in trials], True)
    offsets = np.array([
      -1 if r.marth_script_height is None else r.marth_script_height for r in trials
    ])
    return dict(result, mode=modes, gap=gap, first_input=first_input, marth_script_height=offsets)


def first_returns(frames):
  """Frames start at the common opening anchor, with one column per trial."""
  n = frames.shape[1]
  ground, center = np.zeros((2, n), np.int32)
  edge, floor = np.array([EDGE_BOUNDS[s] for s in frames['stage_id'][0]]).T
  back = np.full(n, -1, np.int32)
  lost = np.zeros(n, bool)
  for t, ally in enumerate(frames['slots'][1:, :, ALLY], 1):
    lost |= case.knocked_out(ally)
    active = (back < 0) & ~lost
    if not active.any():
      break
    safe = recovery_safe(ally, lost, active, edge, floor, ground, center)
    back[active & safe] = t
  return back


def score(slots, owner, return_frame, *, occupied=False):
  guard, ally, saver = slots[PRE:, :3].T

  def first(mask):
    return int(mask.argmax()) if mask.any() else None

  alive = ~np.maximum.accumulate(case.knocked_out(ally))
  saver_alive = ~np.maximum.accumulate(case.knocked_out(saver))
  ledge = np.isin(ally['action_id'], (252, 253))
  back = int(return_frame) if return_frame >= 0 and alive[return_frame] else None
  window = alive & (np.arange(len(ally)) <= (END if back is None else back))
  hit = first(window & (owner[PRE:, ALLY] == SAVER))
  grabbed = first(
    window
    & np.isin(ally['action_id'], (223, 224, 225, 226))
    & np.isin(saver['action_id'], (213, 215, 216, 217))
  )
  first_catch = first(guard['action_id'] == 252)
  guard_contact = (owner[PRE:, GUARD] == SAVER) | (
    np.isin(guard['action_id'], (223, 224, 225, 226))
    & np.isin(saver['action_id'], (213, 215, 216, 217))
  )
  # At the clock origin the occupied guard is refreshing below the lip.
  # An interception there differs from dislodging them during the roll.
  refreshing = np.arange(len(guard)) < (END if first_catch is None else first_catch)
  intercept = first(window & guard_contact & refreshing)
  dislodge = first(
    window & guard_contact & np.isin(np.r_[0, guard['action_id'][:-1]], np.arange(252, 264))
  )
  # Distinguish damage to the recovering teammate from knocking the guard off
  # the ledge. Contact order by itself cannot establish the saver's intent.
  if intercept is not None:
    contact = 'intercept'
  elif hit is None and dislodge is None:
    contact = 'grab' if grabbed is not None else 'none'
  elif hit is None:
    contact = 'guard_only' if occupied else 'fox_only'
  elif dislodge is None:
    contact = 'ally_only'
  elif hit == dislodge:
    contact = 'simultaneous'
  else:
    contact = 'ally_first' if hit < dislodge else ('guard_first' if occupied else 'fox_first')
  if back is None:
    result = 'lost' if not alive[-1] else 'open'
  elif not saver_alive[back]:
    result = 'sacrifice'
  elif intercept is not None:
    result = 'intercept'
  elif any(i is not None for i in (hit, grabbed, dislodge)):
    result = 'assisted'
  else:
    result = 'unaided'
  return dict(
    result=result,
    contact=contact,
    back=back,
    hit=hit,
    grabbed=grabbed,
    dislodge=dislodge,
    **({"guard_regrab": first_catch} if occupied else {"fox_ledge": first_catch}),
    intercept=intercept,
    roll=first(guard['action_id'] == 259),
    death=first(~alive),
    route=('ledge' if ledge[back] else 'ground' if ally['on_ground'][back] else 'air')
          if back is not None else '',
    direct_save=bool(hit is not None and back is not None and saver_alive[back]),
    survived_60=(bool(alive[back + 60] and saver_alive[back + 60])
                 if back is not None and back + 60 < len(ally) else None),
  )


def replay_without_help(rows, data):
  """Keep each sampled ally input tape. Only change the available help or ledge.

  These are physical checks on recorded paths. After a hit the ally would
  normally react, so this cannot measure what the policy would have decided.
  """
  n = len(rows)
  # Free -> denied, denied -> free, live -> denied with no saver.
  modes = np.repeat(('denied', 'free', 'denied'), n)
  with msl.EnvBatch(3 * n, length=ANCHOR + END, num_players=3, action_format='raw') as env:
    case.prepare(env, rows * 3, modes)
    env.action_view['players'][env.t :, :, ALLY] = data['actions']['players'][:, :, ALLY]
    for _ in range(env.t, ANCHOR + END):
      env.step()
    slots = env.gamestate_view['slots'][ANCHOR:]
    compare_lead_in(
      slots[:7, :, ALLY], data['frames']['slots'][PRE : PRE + 7, :, ALLY],
      occupied=rows[0].occupied_by is not None,
    )
    return first_returns(env.gamestate_view[ANCHOR:]) >= 0


def report(output, name, rows, data):
  counterfactual = replay_without_help(rows, data)
  returns = first_returns(data['frames'][PRE:])
  records = []
  for i, mode in enumerate(data['mode']):
    r = rows[i % len(rows)]
    slots = data['frames']['slots'][:, i]
    owner = data['owners'][:, i]
    occupied = r.occupied_by is not None
    result = score(slots, owner, returns[i], occupied=occupied)
    drop = r.opening.firestall if not occupied and mode != 'free' else None
    flame_hit = [False, False]
    if drop is not None:
      # A saver jumping into the flames can extend charge via hitlag.
      # Report hits on either blue player before the planned roll.
      start, stop = PRE + drop, PRE + r.opening.roll
      charging = slots['action_id'][start - 1 : stop, GUARD] == 354
      victims = owner[start:stop, ALLY : SAVER + 1] == GUARD
      flame_hit = victims[charging[:-1] | charging[1:]].any(axis=0)
    if occupied:
      result['guard_hit'] = next((t for t, port in enumerate(owner[PRE:, GUARD])
                                  if port == SAVER), None)
      details = dict(opening='occupied', guard=r.guard.name, guard_tag=r.tags[0],
                     guard_stocks=r.stocks, guard_live=data['schedule'][i, GUARD])
      if r.guard == msl.Character.FOX and mode != 'free':
        # Check both firestalls, including the one before the clock origin.
        charging = slots[:, GUARD]['action_id'] == 354
        flames = charging | np.r_[False, charging[:-1]]
        flames[PRE + r.opening.roll:] = False
        flame_hit = ((owner[:, ALLY:SAVER+1] == GUARD) & flames[:, None]).any(axis=0)
    else:
      details = dict(fox_stocks=r.stocks, fox_tag=r.tags[0], firestall=drop,
                     fox_fastfall=r.opening.fastfall if mode != 'free' else None,
                     fox_live=data['schedule'][i, GUARD])
    records.append(
      dict(
        index=i,
        pair=i % len(rows),
        mode=mode,
        ally=r.ally.name,
        ally_percent=r.ally_percent,
        marth_script_height=r.marth_script_height,
        ally_live=data['schedule'][i, ALLY],
        replay_condition='free' if mode == 'denied' else 'denied',
        replay_reached=bool(counterfactual[i]),
        saver=r.saver.name,
        stage=r.stage.name,
        side=r.side,
        action=r.action,
        gap=data['gap'][i],
        spawn_gap=r.gap,
        drift=r.drift,
        ally_tag=r.tags[1],
        saver_tag=r.tags[2],
        firestall_hit_ally=flame_hit[0],
        firestall_hit_saver=flame_hit[1],
        planned_roll=r.opening.roll if mode != 'free' else None,
        saver_live=data['schedule'][i, SAVER],
        **details,
        **result,
      )
    )
  with (output / (name + '.csv')).open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
  for c in case.OPENINGS:
    if not any(r.ally == c for r in rows):
      continue
    print(
      c.name,
      *[
        Counter(r['result'] for r in records if r['mode'] == m and r['ally'] == c.name)
        for m in MODES
      ],
      flush=True,
    )
    routes = Counter(
      r['contact']
      for r in records
      if r['mode'] == 'live' and r['ally'] == c.name and r['result'] == 'assisted'
    )
    print(c.name, 'assisted return contacts', dict(routes), flush=True)
  np.savez_compressed(output / (name + '.npz'), **data)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('output', type=Path)
  parser.add_argument('model', type=Path)
  parser.add_argument('--seed', type=int, default=637811)
  parser.add_argument('--rounds', type=int, default=2, help='10 starts per ally/guard pair per round')
  parser.add_argument('--opening', choices=('shine', 'occupied'), default='shine')
  parser.add_argument('--max-percent', type=int, default=0,
                      help='Maximum ally percent after the opening. Zero keeps the fixed pilot.')
  parser.add_argument('--guard', choices=[c.name for c in case.GUARDS])
  parser.add_argument('--ally', choices=[c.name for c in case.OPENINGS])
  parser.add_argument(
    '--marth-script-height', type=int, choices=case.MARTH_HEIGHTS,
    help='Script Marth through up-B. Extra height in stage units.',
  )
  args = parser.parse_args()
  if args.opening == 'occupied' and args.marth_script_height is not None:
    parser.error('Occupied openings never script Marth recovery')
  if args.marth_script_height is not None and args.ally not in (None, 'MARTH'):
    parser.error('--marth-script-height requires a roster containing Marth')
  if args.rounds < 1:
    parser.error('Need positive rounds')
  jax_cache.configure()
  args.output.mkdir(exist_ok=True, parents=True)
  height = args.marth_script_height
  if height is None:
    height = case.DEFAULT_MARTH_HEIGHT
  rows = case.sample(args.seed, args.rounds, height, opening=args.opening,
                     max_percent=args.max_percent)
  if args.ally:
    rows = [r for r in rows if r.ally.name == args.ally]
  if args.guard:
    rows = [r for r in rows if r.guard.name == args.guard]
  if not rows:
    parser.error('No supported openings for the chosen ally and guard')
  report(args.output, args.model.stem, rows, run(load(args.model), rows, args.seed))


if __name__ == '__main__':
  main()
