"""Build expandable practice banks from the deduplicated human scenario catalog."""

import argparse
import gzip
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from slippi_ai.msl import replay, EnvBatch
import zstandard
from peppi_py import _read_slippi
from tools.validation import admission
from tools.validation.slpz import decompress_slpz
from tools.validation.validate_replay import load_native

from scripts.experimental.needle_openings import edge_opening, float_opening
from slippi_ai.sim_env.experimental import needles
from slippi_ai.sim_env.replay_bank import HISTORY, library_sha256
from slippi_db.replay_situations import (
  UP_B_CHARGE,
  SHINE_START,
  THROWS,
  HELD,
  HOLDING,
  PUFF_REST,
  SHIELD_BREAK,
  EDGE_BOUNDS,
  HELPLESS_FALL,
)

# Each bank member stores the state immediately BEFORE the first live input.
# The history includes six previous commands for the first recurrent decision.
CHARACTERS = {1, 2, 5, 7, 9, 14, 15, 17, 18, 22}
SINGLES_CATEGORIES = (
  'fox_shine_gimp',
  'marth_gimp',
  'marth_finisher_ko',
  'armada_shine',
  needles.EDGE,
)
CATEGORIES = SINGLES_CATEGORIES + (
  'teammate_wake',
  'teammate_save_candidate',
  'grab_break_ko',
  'throw_body_candidate',
  needles.FLOAT,
)
SQL = """
SELECT r.key, r.stage, r.archive, r.member, r.first_frame, r.players, r.mode, r.frames,
       l.start,l.stop,l.anchor,l.ports,l.evidence,l.category,e.subject,l.event_id,
       coalesce(a.game_id,r.id) as game
FROM labels l JOIN events e ON e.id=l.event_id JOIN recordings r ON r.id=e.recording_id
LEFT JOIN game_aliases a ON a.recording_id=r.id
WHERE l.category=? AND r.mode=? AND r.archive IS NOT NULL AND r.stage!=2
  AND NOT EXISTS (SELECT 1 FROM duplicate_labels d WHERE d.event_id=l.event_id AND d.category=l.category)
ORDER BY l.event_id
"""


def task(row):
  ev = row['evidence']
  return ev.get('finisher') or ev.get('woke_from') or row['category']


def candidates(db, roots, seed, seen, limit, tasks=()):
  rng = random.Random(seed)
  db.row_factory = sqlite3.Row
  paths = {}
  pools = defaultdict(list)
  for category in CATEGORIES:
    # Preserve the default bank and its seeded draw order.
    if category in (needles.EDGE, needles.FLOAT) and category not in tasks:
      continue
    mode = 'singles' if category in SINGLES_CATEGORIES else 'doubles'
    for row in db.execute(SQL, (category, mode)):
      r = dict(row)
      r['evidence'] = json.loads(r['evidence'])
      name = task(r)
      if (tasks and name not in tasks) or r['game'] in seen[name]:
        continue
      players = sorted(json.loads(r['players']), key=lambda p: p['port'])
      if len(players) != (2 if mode == 'singles' else 4):
        continue
      if any(p['character'] not in CHARACTERS for p in players):
        continue
      archive = r['archive']
      if archive not in paths:
        paths[archive] = next(
          (str(root / archive) for root in roots if (root / archive).is_file()), None
        )
      if paths[archive] is None:
        raise FileNotFoundError(archive)
      r.update(
        path=paths[archive],
        players=[p['port'] for p in players],
        ports=json.loads(r['ports']),
        name=name,
      )
      pools[name].append(r)
  for name, rows in sorted(pools.items()):
    rng.shuffle(rows)
    chosen = []
    for r in rows:
      if r['game'] not in seen[name]:
        chosen.append(r)
        seen[name].add(r['game'])
        r['offset'] = (len(chosen) - 1) % 6
        if len(chosen) == limit:
          break
    print(name, len(rows), 'candidates, selected', len(chosen), flush=True)
    yield from chosen


def init_worker():
  global worlds, native, compressor, scratch, archive_handles
  native = load_native()
  compressor = zstandard.ZstdCompressor(level=3)
  scratch = NamedTemporaryFile(suffix='.slp')
  archive_handles = {}
  worlds = {n: EnvBatch(1, length=1, num_players=n, action_format='raw') for n in (2, 4)}


def read_tape(r, last):
  cache = archive_handles
  if r['path'] not in cache:
    if len(cache) >= 6:
      cache.pop(next(iter(cache))).close()
    cache[r['path']] = ZipFile(r['path'])
  data = cache[r['path']].read(r['member'])
  if r['member'].endswith('.slpz'):
    data = decompress_slpz(data)
  elif r['member'].endswith('.gz'):
    data = gzip.decompress(data)
  scratch.seek(0)
  scratch.write(data)
  scratch.truncate()
  scratch.flush()
  game = _read_slippi(scratch.name, False)
  metadata = game.metadata
  if not metadata.get('playedOn') and (
    game.start['scene']['major'] == 8 or r['archive'].startswith('ranked-anonymized-')
  ):
    metadata = dict(metadata, playedOn='dolphin')
  codes, _, _ = admission.replay_events(data)
  legacy = admission.legacy_ucf_profile(codes) is not None
  settings = dict(
    slippi_patches=admission.slippi_patches(
      codes, stage_id=r['stage'], allow_unused_legacy_wobble=True
    ),
    whispy_dead_fighter_fix=admission.whispy_patch(codes),
    legacy_screen_ko=admission.has_unfrozen_screen_ko(codes),
    stadium_transformations=r['stage'] == 3 and not admission.stadium_is_frozen(game.start, codes),
  )

  def encode(ucf):
    return native.validate_replay(
      game.frames,
      game.start,
      metadata,
      '',
      '',
      '',
      '',
      start_frame=last,
      frames_limit=1,
      return_tape=True,
      ucf_cardinals_1_0_enabled=ucf,
      ucf_shield_sdi_enabled=ucf,
      ucf_sdi_enabled=ucf,
      ucf_shield_drop_extended_enabled=ucf,
      ucf_shield_drop_084_enabled=ucf,
      **settings,
    )

  return game, encode, not legacy


def same_recording(game, r, frames):
  ids = game.frames.field('id').to_numpy(zero_copy_only=False)
  # Last published row wins when an older source contains rollbacks.
  idx = np.full(len(ids), -1, dtype=int)
  idx[ids - ids[0]] = np.arange(len(ids))
  indices = idx[frames['frame_id'] - ids[0]]
  if (indices < 0).any():
    return False
  for i, port in enumerate(r['players']):
    post = game.frames.field('ports').field(f'P{port + 1}').field('leader').field('post')
    slot = frames['slots'][:, np.flatnonzero(frames[0]['slots']['source_player'] == i)[0]]
    for field, column in (
      ('action_id', post.field('state')),
      ('stocks', post.field('stocks')),
      ('percent', post.field('percent')),
      ('pos_x', post.field('position').field('x')),
      ('pos_y', post.field('position').field('y')),
    ):
      ref = column.to_numpy(zero_copy_only=False)[indices]
      present = np.isfinite(ref)
      if not np.array_equal(slot[field][present], ref[present]):
        return False
  return True


def find_fork(r, p, h, start):
  """Select without model outputs. Return a fixed action boundary for all agents."""
  ev, name = r['evidence'], r['name']
  target, action = p[:, 0], p['action_id']
  phase = r['offset']
  if name == 'armada_shine':
    charge = h - 1
    while charge and action[charge - 1, 0] == UP_B_CHARGE:
      charge -= 1
    # Keep the original hit and its DI in the recorded lead-in, including
    # the observation delay and all six possible action chunk phases.
    hits = np.flatnonzero(
      (np.diff(target['percent'][: charge + 1]) > 1)
      & ((target['hitlag'][1 : charge + 1] > 0) | (target['hitstun'][1 : charge + 1] > 0))
    )
    edge, floor = EDGE_BOUNDS[r['stage']]
    safe = np.flatnonzero(
      (target['on_ground'] != 0) | ((abs(target['pos_x']) <= edge) & (target['pos_y'] >= floor))
    )
    safe = safe[safe <= charge]
    setup = int(hits[-1] + 1 if hits.size else safe[-1] + 1 if safe.size else HISTORY)
    return setup + 18 + phase, setup
  if name == 'fox_shine_gimp':
    hits = (
      np.flatnonzero(
        (np.diff(target['percent'][:h]) > 1)
        & ((target['hitlag'][1:h] > 0) | (target['hitstun'][1:h] > 0))
      )
      + 1
    )
    hits = hits[hits >= h - 105]
    edge, floor = EDGE_BOUNDS[r['stage']]
    off = (target['on_ground'] == 0) & ((abs(target['pos_x']) > edge) | (target['pos_y'] < floor))
    if len(hits):
      setup = int(hits[-1])
    else:
      safe = np.flatnonzero(~off[h - 85 : h])
      setup = h - 85 + (int(safe[-1]) + 1 if len(safe) else 0)
    return setup + 18 + phase, setup
  if name in ('up_b', 'dair', 'marth_gimp'):
    setup = ev.get('opener_frame', ev.get('setup_frame')) - start
    return setup + 18 + phase, setup
  if name in ('rest', 'shield_break'):
    states = PUFF_REST if name == 'rest' else SHIELD_BREAK
    setup = h
    while setup > 0 and action[setup - 1, 2] in states:
      setup -= 1
    return max(setup + 18, h - 80) + phase, setup
  if name == 'teammate_save_candidate':
    return h - 42 + phase, h - 60
  if name == 'grab_break_ko':
    grip, captive = 1, 0
  else:
    grip, captive = 1, 3
  setup = h - 1
  while setup and (
    action[setup, grip] in THROWS or action[setup, captive] in (239, 240, 241, 242, 243)
  ):
    setup -= 1
  while setup and action[setup, grip] not in HOLDING and setup > h - 36:
    setup -= 1
  while setup and action[setup - 1, grip] in HOLDING and action[setup - 1, captive] in HELD:
    setup -= 1
  # The grab is established. Leave the entire hold/throw decision to the live pair.
  return setup + phase, setup


def extract(r):
  n, name, ev = len(r['players']), r['name'], r['evidence']
  env = worlds[n]
  # Preserve setup even for finishers whose previous hit predates the clip.
  start = (
    min(
      r['start'],
      r['anchor'] - (200 if name == needles.EDGE else 110),
      ev.get('setup_frame', r['first_frame'] + r['start']) - r['first_frame'],
    )
    - HISTORY
    - 8
  )
  end = min(
    r['frames'], max(r['stop'], r['anchor'] + 122 if name in ('rest', 'shield_break') else 0)
  )
  if start < 2:
    return 'early', None
  game, encode, ucf = read_tape(r, r['first_frame'] + end - 1)
  for profile in (ucf, not ucf):
    tape = encode(profile)
    count = int.from_bytes(tape[:4], 'little')
    first = count - (end - start)
    if first < 0:
      return 'coverage', None
    pre = replay.advance(env, 0, tape, 0, first + 1, tail_count=1)
    state = env.save(0)
    frames = np.concatenate(
      (pre, replay.advance(env, 0, tape, first + 1, count, count - first - 1))
    )
    if np.array_equal(
      frames['frame_id'], np.arange(start, end) + r['first_frame']
    ) and same_recording(game, r, frames):
      break
  else:
    return 'replay_mismatch', None
  h = (
    ev['first_offstage_hit_frame'] - r['first_frame'] if name == 'marth_gimp' else r['anchor']
  ) - start
  a = r['players'].index(r['ports'][0])
  b = r['players'].index(r['subject'])
  if name in ('rest', 'shield_break', 'teammate_save_candidate'):
    # Logical 1 and 2 are the evaluated team. Source 1 is the helper.
    order = [i for i in range(n) if i not in (a, b)]
    order[1:1] = [a, b]
  else:
    order = [b, a]
    if n == 4:
      teams = frames[h]['slots']['team_id'][np.argsort(frames[h]['slots']['source_player'])]
      (partner,) = [i for i in range(n) if i != a and teams[i] == teams[a]]
      order += [partner, next(i for i in range(n) if i not in (a, b, partner))]
  slots = [int(np.flatnonzero(frames[h]['slots']['source_player'] == i)[0]) for i in order]
  p = frames['slots'][:, slots]
  if n == 4:
    teams = p[h]['team_id']
    if not (teams[0] == teams[3] != teams[1] == teams[2]):
      raise ValueError('bad team order')
    if name == 'grab_break_ko' and r['players'][order[2]] != ev['partner']:
      raise ValueError('wrong partner')
    if name == 'throw_body_candidate' and r['players'][order[3]] != ev['thrown_port']:
      raise ValueError('wrong captive')
  frame0 = r['first_frame'] + start
  markers = {}
  if name == needles.EDGE:
    reason, fork, markers = edge_opening(r, frames, p, h)
    if reason:
      return reason, None
    setup = fork + markers['human_jump']
  elif name == needles.FLOAT:
    if r['players'][order[2]] != r['ports'][1]:
      raise ValueError('wrong float partner')
    reason, fork, markers = float_opening(r, frames, p, h)
    if reason:
      return reason, None
    setup = fork + markers['human_setup']
  else:
    fork, setup = find_fork(r, p, h, frame0)
  if not HISTORY <= fork < h:
    return 'no_time', None
  if n == 2:
    attacker = {'fox_shine_gimp': 1, 'armada_shine': 1, needles.EDGE: 7}
    if p[fork, 1]['char_id'] != attacker.get(name, 18):
      return 'character', None
    if (
      name in ('up_b', 'dair', 'marth_gimp')
      and p[setup, 0]['percent'] <= p[setup - 1, 0]['percent']
    ):
      return 'setup_mismatch', None
    if name == 'marth_gimp' and ev['first_offstage_hit_frame'] <= fork + frame0:
      return 'already_hit', None
    if name == 'armada_shine':
      if p[h - 1, 0]['action_id'] != UP_B_CHARGE or p[h, 0]['char_id'] not in (1, 22):
        return 'not_charging', None
      if p[h, 1]['action_id'] not in SHINE_START or p[fork, 1]['action_id'] in SHINE_START:
        return 'wrong_move', None
    if name in ('up_b', 'dair', 'fox_shine_gimp'):
      moves = {'dair': (69,), 'up_b': (367, 368), 'fox_shine_gimp': (360, 365)}[name]
      if p[h, 1]['action_id'] not in moves:
        return 'move_mismatch', None
      if np.isin(p['action_id'][fork : h + 1, 1], moves).all():
        return 'already_committed', None
  if name in ('grab_break_ko', 'throw_body_candidate'):
    if (
      p[fork, 1]['action_id'] not in HOLDING
      or p[fork, 0 if name == 'grab_break_ko' else 3]['action_id'] not in HELD
    ):
      return 'no_grab', None
  if (p[fork]['stocks'] == 0).any() or (p[fork]['action_id'] <= 10).any():
    return 'not_live', None
  if not set(p[fork]['char_id']) <= CHARACTERS:
    return 'transform', None
  if name == 'teammate_save_candidate' and p[h - 1, 2]['action_id'] not in HELPLESS_FALL:
    return 'no_helpless', None
  env.restore(0, state)
  actual = replay.advance(env, 0, tape, first + 1, first + fork + 1, tail_count=1)
  if actual.tobytes() != frames[fork].tobytes():
    raise ValueError('handoff replay changed')
  replay.branch(env, 0)
  snapshot = env.save(0)
  history = frames[fork - HISTORY : fork + 1].tobytes()
  pads = replay.tape_frames(tape, first + fork - HISTORY, first + fork + 1)
  suffix = replay.tape_frames(tape, first + fork + 1, count)
  ref = frames[fork + 1 :].tobytes()
  meta = {
    k: r[k] for k in ('key', 'game', 'event_id', 'archive', 'member', 'stage', 'name', 'offset')
  }
  meta.update(
    ucf=profile,
    order=order,
    slots=slots,
    players=r['players'],
    chars=p[fork]['char_id'].tolist(),
    fork=frame0 + fork,
    setup=setup - fork,
    hit=h - fork,
    length=end - start - fork - 1,
    **markers,
  )
  return 'ok', (meta, [compressor.compress(buf) for buf in (snapshot, history, pads, suffix, ref)])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('catalog', type=Path)
  parser.add_argument('out', type=Path)
  parser.add_argument('roots', nargs='+', type=Path)
  parser.add_argument('--count', type=int, default=1000)
  parser.add_argument('--seed', type=int, default=20261214)
  parser.add_argument('--workers', type=int, default=10)
  parser.add_argument('--tasks', nargs='+', help='Build only these tasks, e.g. rest grab_break_ko')
  parser.add_argument('--exclude', type=Path, action='append', default=[])
  parser.add_argument('--reserve', type=int, default=2)
  args = parser.parse_args()
  seen = defaultdict(set)
  for path in args.exclude:
    with ZipFile(path) as z:
      for r in json.loads(z.read('manifest.json'))['starts']:
        seen[r['name']].add(r['game'])
  with closing(sqlite3.connect(f'file:{args.catalog}?mode=ro', uri=True)) as db:
    rows = list(candidates(db, args.roots, args.seed, seen, args.count * args.reserve, args.tasks))
  if not rows or (args.tasks and set(args.tasks) - {r['name'] for r in rows}):
    raise ValueError('No eligible recordings for one or more requested tasks')
  for i, r in enumerate(rows):
    r['priority'] = i
  counts = defaultdict(Counter)
  kept = defaultdict(list)
  rows.sort(key=lambda r: (r['archive'], r['member']))
  with (
    ProcessPoolExecutor(args.workers, initializer=init_worker) as pool,
    ZipFile(args.out, 'x') as z,
  ):
    for i, (r, (reason, entry)) in enumerate(zip(rows, pool.map(extract, rows, chunksize=6))):
      counts[r['name']][reason] += 1
      if entry:
        row, payload = entry
        row['priority'] = r['priority']
        row['id'] = f'{row["name"]}-{r["event_id"]}'
        for key, data in zip(('state', 'history', 'pads', 'suffix', 'reference'), payload):
          z.writestr(f'{row["id"]}/{key}', data)
        kept[row['name']].append(row)
      if i % 500 == 0:
        print(i, dict(counts), flush=True)
    starts = []
    for name, pool in sorted(kept.items()):
      pool.sort(key=lambda r: r['priority'])
      print(name, len(pool), counts[name])
      starts.extend(pool)
    z.writestr(
      'manifest.json',
      json.dumps(
        dict(
          version=1, starts=starts, counts=counts, seed=args.seed, library_sha256=library_sha256()
        )
      ),
    )


if __name__ == '__main__':
  main()
