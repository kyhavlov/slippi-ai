"""Find launch-and-switch opportunities in validated MSL replay tapes and retain exact forks."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from slippi_ai.msl import EnvBatch, replay
import numpy as np
import zstandard

from slippi_ai.sim_env.replay_bank import HISTORY, library_sha256
from slippi_db.replay_situations import EDGE_BOUNDS, HELD, HOLDING

POOL = {1, 22, 2, 7, 18, 5, 14, 9, 15, 17}
LIVE = 360


def active_fight(action):
  """Both players must have been playing during the visible prefix."""
  t = np.arange(1, len(action) + 1)[:, None]
  wait = action == 14
  run = t - np.maximum.accumulate(np.where(wait, 0, t), axis=0)
  return bool(
    (run < 12).all() and not wait[-1].all() and ((action[1:] != action[:-1]).sum(axis=0) >= 2).all()
  )


def clear_rotation(p, f, i, b, v):
  """Keep a distinct second fight that the focal player must move to join.

  p is the recorded human game. The reference point stays fixed at i's
  handoff position, even if the human immediately leaves that position.
  """
  if f < 6 or f + 48 >= len(p):
    return False
  x = p['pos_x']
  origin = x[f, i]
  # A reversal can hide a dash or a landing slide in net displacement.
  if p['action_id'][f, i] in (20, 21, 43):
    return False
  if np.abs(np.diff(x[f - 6 : f + 1, i])).sum() >= 6:
    return False
  # Reject long attack commitments at the fork. A change of action is
  # a proxy for the end of the move, not a claim of frame-perfect IASA.
  actions = p['action_id'][f : f + 19, i]
  if 44 <= actions[0] <= 74 and (actions == actions[0]).all():
    return False
  side = np.sign(x[f, v] - origin)
  distances = side * (x[f : f + 49, [b, v]] - origin)
  return bool((distances[0] >= 60).all() and (distances >= 45).all())


def clear_launch(p, f, k, u, edge, gap):
  """At first control, favor high recoveries with room before the blast zone."""
  return bool(
    f + 45 < len(p)
    and k + 45 <= len(p)
    and (p['pos_y'][f : f + 46, u] >= 30).all()
    and (gap[f : f + 36] <= 65).all()
    and p['pos_y'][k, u] >= 40
    and abs(p['pos_x'][k, u]) <= edge + 100
    and (p['action_id'][k : k + 45, u] > 10).all()
  )


def scan(p, stage, teams, *, clear_rotations=False):
  """Yield frame index, and native port order X/A/B/Y. All times are physical frames."""
  edge, floor = EDGE_BOUNDS[stage]
  a, x, y, hs, lag, pc = (
    p[k] for k in ('action_id', 'pos_x', 'pos_y', 'hitstun', 'hitlag', 'percent')
  )
  alive = (a > 13) & (p['stocks'] > 0)
  held = np.isin(a, HELD)
  holding = np.isin(a, HOLDING)
  free = (hs == 0) & (lag == 0) & ~held & ~holding
  t = np.arange(len(a))
  valid = (t >= HISTORY) & (t + LIVE < len(a)) & alive.all(axis=1)
  valid &= np.roll(alive.all(axis=1), 18)
  on = (abs(x) < edge) & (y >= floor - 2) & (y < 44)
  for i in range(4):
    (b,) = [j for j in range(4) if i != j and teams[i] == teams[j]]
    for u in range(4):
      if teams[i] == teams[u]:
        continue
      v = 6 - i - b - u
      side = np.sign(x[:, v] - x[:, i])
      ally = (x[:, b] - x[:, i]) * side
      sep = (x[:, v] - x[:, i]) * side
      back = (x[:, i] - x[:, u]) * side
      gap = np.hypot(x[:, b] - x[:, v], y[:, b] - y[:, v])
      # The decision must remain open from the first causal observation through handoff.
      ok = valid & free[:, i] & on[:, i] & on[:, b] & on[:, v]
      ok &= (sep >= 31) & (sep <= 80) & (ally >= 22) & (gap < 43) & (back >= 10)
      ok &= (np.roll(x[:, v] - x[:, i], 18) * side >= 21) & (np.roll(gap, 18) < 63)
      ok &= np.roll(x[:, b] - x[:, i], 18) * side >= 12
      ok &= ((x[:, i] - np.roll(x[:, i], 18)) * side < 7) & (p['hurtbox_state'][:, v] == 0)
      # X was just launched away. Check attribution from MSL at packing.
      attack = ((a[:, i] >= 44) & (a[:, i] <= 74)) | np.isin(
        a[:, i], [14, 42, 43, 219, 220, 221, 222]
      )
      launch = attack & (hs[:, u] >= 9) & (np.roll(hs[:, u], 18) > 0)
      launch &= np.roll(pc[:, u], 18) - np.roll(pc[:, u], 54) > 1
      launch &= (gap >= 8) & (hs[:, b] <= 8) & (hs[:, v] <= 8) & ~held[:, b] & ~held[:, v]
      candidates = np.flatnonzero(ok & launch)
      for span in np.split(candidates, np.flatnonzero(np.diff(candidates) > 18) + 1):
        for f in span:
          if clear_rotations and not clear_rotation(p, f, i, b, v):
            continue
          if not active_fight(a[f - HISTORY : f + 1, [b, v]]):
            continue
          if (hs[f - 18 : f + 1, i] > 0).any() or held[f - 18 : f + 1, i].any():
            continue
          # Classify the launch up to the first free frame only. Never
          # require the human to actually turn in, deal damage or win.
          end = f + 91
          stop = int(np.argmax((a[f:end, u] <= 10) | free[f:end, u]))
          if not stop or (pc[f : f + stop, u] > pc[f, u] + 1).any():
            continue
          k = f + stop
          # A forced KO removes the choice to chase the previous opponent.
          if a[k, u] <= 10 or (clear_rotations and not clear_launch(p, f, k, u, edge, gap)):
            continue
          if (
            y[k, u] >= 25
            and abs(x[k, u]) >= edge - 10
            and (x[f, i] - x[k, u]) * side[f] > 42
            and p['jumps_left'][k, u] > 0
          ):
            yield int(f), [u, i, b, v]
            break


def prepare(env, tape, *, clear_rotations=False, frames=None):
  n = int.from_bytes(tape[:4], 'little')
  if n < HISTORY + LIVE + 1:
    return
  if frames is None:
    frames = replay.advance(env, 0, tape, 0, n, tail_count=n)
  elif len(frames) != n:
    raise ValueError('Expected the full recorded observation sequence')
  stage = int(frames[0]['stage_id'])
  if stage not in EDGE_BOUNDS or stage == 2:
    return
  first = frames[0]['slots']
  if not first['present'].all() or sorted(first['source_player']) != list(range(4)):
    return
  slots = np.argsort(first['source_player'])
  p = frames['slots'][:, slots]
  teams = p['team_id'][0]
  if sorted(Counter(teams).values()) != [2, 2]:
    return
  for f, order in scan(p, stage, teams, clear_rotations=clear_rotations):
    chars = p['char_id'][f, order].tolist()
    if not set(chars) <= POOL:
      continue
    past = frames[f - HISTORY : f + 1]
    stop = f + 1
    replay.advance(env, 0, tape, 0, stop)
    if replay.contacts(env)[0][0, order[0]] != order[1]:
      continue
    replay.branch(env, 0)
    state = env.save(0)
    env.restore(0, state, as_start=True)
    env.observe()
    for field in ('slots', 'items'):
      if not np.array_equal(env.current_frame[field][0], past[-1][field]):
        raise ValueError('Replay branch disagrees with recorded opening')
    row = dict(
      name='target_switch',
      stage=stage,
      order=order,
      slots=slots[order].tolist(),
      chars=chars,
      roles=list(range(4)),
      fork=int(frames[f]['frame_id']),
      length=LIVE,
      local='high',
      partner='neutral',
      side=int(np.sign(p['pos_x'][f, order[3]] - p['pos_x'][f, order[1]])),
    )
    yield (
      row,
      dict(
        state=state,
        history=past.tobytes(),
        pads=replay.tape_frames(tape, f - HISTORY, stop),
        reference=frames[stop : stop + LIVE].tobytes(),
      ),
    )


def recording_id(tape):
  """Hash the frame stream, including RNG and controls, independently of MSL patch flags."""
  return sha256(memoryview(tape)[replay.HEADER_BYTES :]).hexdigest()


def resolve_holdout(files, held_out):
  """Allow exact tape hashes from old manifests, but never silently lose a holdout."""
  pending = set(held_out)
  reserved = set()
  if pending:
    for path in files:
      tape = path.read_bytes()
      key = recording_id(tape)
      matches = pending.intersection((key, sha256(tape).hexdigest()))
      if matches:
        reserved.add(key)
        pending.difference_update(matches)
        if not pending:
          break
  if pending:
    raise ValueError(
      f'{len(pending)} unmatched holdout IDs. Supply recording IDs from the original tapes.'
    )
  return reserved


def build(files, output, evaluation_fraction, seed, held_out=(), *, clear_rotations=False):
  if not 0 <= evaluation_fraction <= 1:
    raise ValueError('Expected an evaluation fraction in [0, 1]')
  files = list(files)
  reserved = resolve_holdout(files, held_out)
  starts, seen = [], set()
  compress = zstandard.ZstdCompressor(level=3).compress
  with ZipFile(output, 'x') as archive, EnvBatch(1, 1, 4, action_format='raw') as env:
    for path in files:
      tape = path.read_bytes()
      digest = recording_id(tape)
      if digest in seen:
        continue
      seen.add(digest)
      draw = int(sha256(f'{seed}/{digest}'.encode()).hexdigest()[:16], 16) / 2**64
      split = 'evaluation' if digest in reserved or draw < evaluation_fraction else 'practice'
      tape_hash = sha256(tape).hexdigest()
      forks = []
      for row, blobs in prepare(env, tape, clear_rotations=clear_rotations):
        # A brief loss of eligibility can split a single launch across windows.
        if any(abs(row['fork'] - previous) < 90 for previous in forks):
          continue
        forks.append(row['fork'])
        row.update(id=f'h{len(starts):06}', partition=split, tape=tape_hash, recording=digest)
        for name, blob in blobs.items():
          if name != 'reference' or split == 'evaluation':
            archive.writestr(f'{row["id"]}/{name}', compress(blob))
        starts.append(row)
      if len(seen) % 25 == 0:
        print(len(seen), 'tapes', len(starts), 'starts', flush=True)
    if not starts:
      raise ValueError('No qualifying human starts')
    archive.writestr(
      'manifest.json',
      json.dumps(
        dict(
          version=1,
          library_sha256=library_sha256(),
          seed=seed,
          evaluation_fraction=evaluation_fraction,
          clear_rotations=clear_rotations,
          starts=starts,
        )
      ),
    )
  print(len(seen), 'unique recordings', Counter((r['partition'], r['local']) for r in starts))


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('tapes', type=Path, help='Directory of validated doubles .bin replay tapes')
  parser.add_argument('output', type=Path)
  parser.add_argument('--seed', type=int, required=True)
  parser.add_argument('--evaluation-fraction', type=float, default=0.2)
  parser.add_argument(
    '--holdout',
    type=Path,
    help='Reserve these recording IDs or exact tape SHA256s for evaluation, one per line',
  )
  parser.add_argument(
    '--clear-rotations',
    action='store_true',
    help='Require the second fight to stay well away from the original handoff position.',
  )
  args = parser.parse_args()
  held_out = set(args.holdout.read_text().split()) if args.holdout else set()
  if any(len(h) != 64 or set(h) - set('0123456789abcdef') for h in held_out):
    parser.error('Expected lowercase SHA256 hashes in --holdout')
  build(
    sorted(args.tapes.glob('*.bin')),
    args.output,
    args.evaluation_fraction,
    args.seed,
    held_out,
    clear_rotations=args.clear_rotations,
  )
