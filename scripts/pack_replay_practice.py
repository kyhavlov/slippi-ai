"""Pack verified replay openings separately from raw tapes and intervention controls."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

from slippi_ai.sim_env.experimental import needles
from slippi_ai.sim_env.replay_bank import validate_library
from slippi_db.corpus_epoch import game_split


def select(rows, human, neutral, count, imitation_seed, test_ratio, existing=()):
  existing_games = {r['game'] for r in existing}
  by_task = defaultdict(list)
  stats = defaultdict(Counter)
  for r in rows:
    name, event = r['name'], r['id']
    h, b = human[event], neutral[event]
    c = stats[name]
    c['source'] += 1
    if r['game'] in existing_games:
      c['existing_game'] += 1
      continue
    if not h['reference'] or not h['success'] or (name == 'armada_shine' and not h['shine_ko']):
      c['failed_reference'] += 1
      continue
    if name == needles.EDGE:
      if not h['needle_ko'] or h['jump'] != r['human_jump'] or h['needle_release'] != r['human_release']:
        c['needle_mismatch'] += 1
        continue
      live = h['free']
      if not live['needle_ko'] or live['needle_release'] != r['human_release']:
        c['no_live_needle_ko'] += 1
        continue
      if not b['escaped'] or not b['free']['escaped'] or b['free']['ko']:
        c['no_unaided_recovery'] += 1
        continue
    if name == needles.FLOAT:
      if (b['joint'] or b['free']['joint'] or h['peach_float'] != r['human_float']
          or not h['joint'] or not h['free']['joint']):
        c['float_mismatch'] += 1
        continue
      # Preserve the slower of the recorded and free-running approaches,
      # and any later contact already annotated by the source audit.
      r['human_opening'] = max(h['joint'], h['free']['joint'], r.get('human_opening', 0))
    automatic = b['ko'] if len(r['chars']) == 2 else (b['contact'] or b['broke'] or b['body'])
    if automatic or (name == 'teammate_save_candidate' and b['recovered']):
      c['automatic'] += 1
      continue
    if r['offset'] not in range(6):
      raise ValueError(f'Expected a decision offset in [0, 5], got {r["offset"]}')
    r['test'] = game_split(r['game'], imitation_seed, test_ratio)
    r['neutral_ko'] = bool(b['ko'])
    by_task[name].append(r)
  evaluation = set()
  for name, group in sorted(by_task.items()):
    # Fixed number per timing offset when available. Keep a training reserve
    # even for rare roles. A canonical game may never cross the two sides.
    quota = min(count, int(0.85 * len(group)))
    bins = defaultdict(list)
    for r in reversed(group):
      bins[r['offset']].append(r)
    while quota:
      for phase in range(6):
        if quota and bins[phase]:
          r = bins[phase].pop()
          r['partition'] = 'evaluation'
          evaluation.add(r['game'])
          quota -= 1
  final = []
  for name, group in sorted(by_task.items()):
    c = stats[name]
    for r in group:
      if 'partition' not in r:
        if r['test'] or r['game'] in evaluation:
          c['excluded_overlap'] += 1
          continue
        r['partition'] = 'practice'
      c[r['partition']] += 1
      final.append(r)
    print(name, c, flush=True)
  return final


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('source', type=Path)
  p.add_argument('checks', type=Path)
  p.add_argument('out', type=Path)
  p.add_argument(
    '--count',
    type=int,
    default=1000,
    help='New evaluation starts per task. Use zero to expand practice only.',
  )
  p.add_argument('--extend', type=Path, help='Keep the previous bank and partitions in a new file.')
  p.add_argument('--imitation-seed', type=int, required=True)
  p.add_argument('--test-ratio', type=float, required=True)
  args = p.parse_args()
  if args.count < 0 or not 0 <= args.test_ratio < 1:
    p.error('Expected a nonnegative evaluation count and test ratio in [0,1)')
  ref, control = {}, {}
  with args.checks.open() as f:
    for row in map(json.loads, f):
      target = control if row['neutral'] else ref
      if row['id'] in target:
        raise ValueError('Duplicate control')
      target[row['id']] = row
  with ZipFile(args.source) as src, ZipFile(args.out, 'x') as out:
    manifest = json.loads(src.read('manifest.json'))
    validate_library(manifest)
    if set(ref) != set(control) or set(ref) != {r['id'] for r in manifest['starts']}:
      raise ValueError('Incomplete control coverage')
    existing = []
    if args.extend:
      with ZipFile(args.extend) as old:
        old_manifest = json.loads(old.read('manifest.json'))
        validate_library(old_manifest)
        if old_manifest['version'] != manifest['version']:
          raise ValueError('Bank formats differ')
        existing = old_manifest['starts']
        if any(
          r['test'] != game_split(r['game'], args.imitation_seed, args.test_ratio) for r in existing
        ):
          raise ValueError('Imitation partition differs from the existing bank')
        for name in old.namelist():
          if name != 'manifest.json':
            out.writestr(name, old.read(name))
    final = select(
      manifest['starts'], ref, control, args.count, args.imitation_seed, args.test_ratio, existing
    )
    for r in final:
      fields = ('state', 'history', 'pads')
      if r['name'] == 'armada_shine':
        fields += ('suffix',)
      for key in fields:
        path = f'{r["id"]}/{key}'
        out.writestr(path, src.read(path))
    out.writestr(
      'manifest.json',
      json.dumps(
        dict(version=1, starts=existing + final, library_sha256=manifest['library_sha256'])
      ),
    )


if __name__ == '__main__':
  main()
