"""Choose needle openings from actual game states, before the human inputs."""

import numpy as np

from slippi_db.replay_situations import (
  PEACH,
  PEACH_FLOAT,
  SHEIK_GROUND_NEEDLE_RELEASE,
  EDGE_BOUNDS,
  JUMP_SQUAT,
  LEDGE,
  SHEIK,
  SHEIK_AIR_NEEDLE_RELEASE,
  THROWN_NEEDLE,
)


def edge_opening(row, frames, players, hit):
  """Return (reason, last recorded observation, reference markers) for a 1v1."""
  target, sheik = players.T
  edge, floor = EDGE_BOUNDS[row['stage']]
  outside = (target['on_ground'] == 0) & (
    (np.abs(target['pos_x']) > edge) | (target['pos_y'] < floor)
  )
  outside &= ~np.isin(target['action_id'], LEDGE)
  if not outside[hit - 1]:
    return 'onstage', None, {}
  # Start at the first downward volley during this recovery, not necessarily
  # the projectile that was the last hit. One throw can spawn several items.
  inside = np.flatnonzero(~outside[:hit])
  begin = int(inside[-1] + 1) if inside.size else 0
  needles = frames['items']
  owned = (
    (needles['exists'] != 0)
    & (needles['type'] == THROWN_NEEDLE)
    & (needles['owner'] == sheik['source_player'][:, None])
  )
  throwing = (sheik['action_id'] == SHEIK_AIR_NEEDLE_RELEASE) & (sheik['char_id'] == SHEIK)
  vx, down = np.abs(needles['vel_x']), -needles['vel_y']
  first = np.zeros_like(owned)
  t, col = np.nonzero(owned)
  _, new = np.unique(needles['spawn_id'][t, col], return_index=True)
  first[t[new], col[new]] = True
  shots = throwing & (first & (down > 0.5) & (down >= 0.8 * vx) & (down <= 1.25 * vx)).any(axis=1)
  release = int(row['evidence']['needle_release_frame'] - int(frames[0]['frame_id']))
  if not begin <= release <= hit or not shots[release]:
    return 'unverified_release', None, {}
  shot = int(begin + np.flatnonzero(shots[begin : release + 1])[0])
  # Require a ground jump leading straight into the aerial sequence. A drop
  # from ledge, platform drop or already airborne Sheik is a different decision.
  grounded = np.flatnonzero(sheik['on_ground'][:shot])
  if not grounded.size:
    return 'no_ground_jump', None, {}
  jump = int(grounded[-1])
  if sheik['action_id'][jump] != JUMP_SQUAT:
    return 'no_ground_jump', None, {}
  while jump and sheik['action_id'][jump - 1] == JUMP_SQUAT:
    jump -= 1
  # First live input produces frame fork+1. Give 6..11 live inputs before
  # jumpsquat and require the 18f-delayed observation to show the recovery.
  fork = jump - 7 - row['offset']
  # Exclude unrelated jumps, ledge drops and long second exchanges.
  if shot - fork > 60 or np.isin(sheik['action_id'][jump:shot], LEDGE).any():
    return 'indirect_needle', None, {}
  if fork - 18 < begin:
    return 'late_opening', None, {}
  if not sheik['on_ground'][fork] or sheik['action_id'][fork] == JUMP_SQUAT:
    return 'airborne_handoff', None, {}
  if owned[fork].any() or sheik['action_id'][fork] in (
    SHEIK_GROUND_NEEDLE_RELEASE,
    SHEIK_AIR_NEEDLE_RELEASE,
  ):
    return 'pending_volley', None, {}
  return (
    None,
    fork,
    dict(human_jump=jump - fork, human_release=shot - fork, human_ko_release=release - fork),
  )


def float_opening(row, frames, players, h):
  """Rewind past both commitments, including previous needles in the volley."""
  sheik, peach = players[:, 1], players[:, 2]
  shooting = sheik['action_id'] == SHEIK_GROUND_NEEDLE_RELEASE
  floating = np.isin(peach['action_id'], PEACH_FLOAT)
  if not (shooting[h] and floating[h]):
    return 'missing_pair', None, {}
  throw = start = h
  while throw and shooting[throw - 1]:
    throw -= 1
  while start and floating[start - 1]:
    start -= 1
  jump = start
  while jump and JUMP_SQUAT <= peach['action_id'][jump - 1] <= 34:
    jump -= 1
  setup = min(jump, throw)
  fork = setup - 7 - row['offset']
  if fork < 18 or h - fork > 84:
    return 'long_setup', None, {}
  if not (
    np.all(sheik['char_id'][fork : h + 1] == SHEIK)
    and np.all(peach['char_id'][fork : h + 1] == PEACH)
  ):
    return 'transform', None, {}
  if shooting[fork:throw].any() or floating[fork:start].any():
    return 'prior_commitment', None, {}
  it = frames['items'][fork]
  if (
    (it['exists'] != 0)
    & (it['owner'] == sheik['source_player'][fork])
    & (it['type'] == THROWN_NEEDLE)
  ).any():
    return 'pending_volley', None, {}
  return (
    None,
    fork,
    dict(
      human_setup=setup - fork,
      human_float=start - fork,
      human_throw=throw - fork,
      human_cover=h - fork,
    ),
  )
