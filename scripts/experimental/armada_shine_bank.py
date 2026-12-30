"""Make a compact bank of replay-verified singles Armada shine starts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import json
from pathlib import Path
import random
import sqlite3
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import zstandard

import numpy as np
from peppi_py import _read_slippi

from slippi_ai.msl import EnvBatch, Stage, replay
from tools.validation.slpz import decompress_slpz
from tools.validation.validate_replay import load_native

AIR_CHARGE = 354
SHINE_START = (360, 365)
HORIZON = 240
ACTION_DELAY = 18
LEDGES = {
    2: (63.34755, 0), 3: (87.75, 0), 8: (56, -3.5),
    28: (77.2713, 0), 31: (68.4, 0), 32: (85.5657, 0),
}

QUERY = """
SELECT r.key, r.stage, r.archive, r.member, r.first_frame, r.players,
       l.start, l.stop, l.anchor, l.ports, l.evidence, e.subject
FROM labels l JOIN events e ON e.id=l.event_id JOIN recordings r ON r.id=e.recording_id
WHERE l.category='armada_shine' AND r.mode='singles' AND r.archive IS NOT NULL
ORDER BY r.key, l.anchor
"""


def select(catalog, roots, count, seed):
    with closing(sqlite3.connect(f'file:{catalog}?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute(QUERY)]
    sources = {}
    for archive in dict.fromkeys(row['archive'] for row in rows):
        sources[archive] = next((root / archive for root in roots if (root / archive).is_file()), None)
    rng = random.Random(seed)
    rng.shuffle(rows)
    buckets = {int(stage): [] for stage in Stage}
    for row in rows:
        if sources[row['archive']] is None or row['stage'] not in buckets:
            continue
        row['path'] = str(sources[row['archive']])
        buckets[row['stage']].append(row)
    picked, seen, archives = [], set(), Counter()
    max_per_archive = max(24, count // 18)
    while len(picked) < count and any(buckets.values()):
        for bucket in buckets.values():
            while bucket:
                row = bucket.pop()
                if row['key'] not in seen and archives[row['archive']] < max_per_archive:
                    seen.add(row['key'])
                    archives[row['archive']] += 1
                    picked.append(row)
                    break
            if len(picked) == count:
                break
    return picked


def init_worker():
    global env, native, compressor, scratch, archive_handles
    native = load_native()
    env = EnvBatch(1, length=1, action_format='raw')
    compressor = zstandard.ZstdCompressor(level=3)
    scratch = NamedTemporaryFile(suffix='.slp')
    archive_handles = {}


def setup_handoff(frames, meta):
    """Keep both recorded players through the last hit leading into the charge."""
    charge, shine = meta['charge_frame'], meta['shine_frame']
    target = frames['slots'][:charge + 1, meta['defender']]
    hits = (np.diff(target['percent']) > 1) & (
        (target['hitlag'][1:] > 0) | (target['hitstun'][1:] > 0))
    landed = np.flatnonzero(hits)
    if landed.size:
        decision = int(landed[-1] + 1)
        kind = 'after_hit'
    else:
        x, y = LEDGES[meta['stage']]
        offstage = ~target['on_ground'].astype(bool) & (
            (np.abs(target['pos_x']) > x) | (target['pos_y'] < y))
        safe = np.flatnonzero(~offstage)
        decision = int(safe[-1] + 1) if safe.size else 0
        kind = 'already_offstage'
    if decision > charge or shine <= decision + ACTION_DELAY:
        return None
    return decision, kind



def extract(row):
    try:
        archive = archive_handles.get(row['path'])
        if archive is None:
            if len(archive_handles) >= 12:
                archive_handles.pop(next(iter(archive_handles))).close()
            archive = archive_handles[row['path']] = ZipFile(row['path'])
        data = archive.read(row['member'])
        if row['member'].endswith('.slpz'):
            data = decompress_slpz(data)
        elif row['member'].endswith('.gz'):
            data = gzip.decompress(data)
        scratch.seek(0)
        scratch.write(data)
        scratch.truncate()
        scratch.flush()
        game = _read_slippi(scratch.name, False)
        attacker_port, = json.loads(row['ports'])
        defender_port = row['subject']
        if attacker_port == defender_port:
            raise ValueError('same attacker and defender port')
        ports = [p['port'] for p in json.loads(row['players'])]
        attacker, defender = ports.index(attacker_port), ports.index(defender_port)
        a, b, hit = row['start'], row['stop'], row['anchor']
        # Keep the complete mined lead-up. Seeds and stage events are replay-owned
        # through the human reference, then the restored state can run freely.
        if a < 24 or hit - a < 24 or b - a > HORIZON:
            return 'window_length', None
        last = row['first_frame'] + b - 1
        metadata = game.metadata
        if not metadata.get('playedOn') and (
                game.start['scene']['major'] == 8 or row['archive'].startswith('ranked-anonymized-')):
            metadata = dict(metadata, playedOn='dolphin')
        tape = native.validate_replay(game.frames, game.start, metadata, '', '', '', '',
                                      start_frame=last, frames_limit=1, return_tape=True)
        count = int.from_bytes(tape[:4], 'little')
        first = count - (b - a)
        if first < 0:
            return 'frame_coverage', None
        initial = replay.advance(env, 0, tape, 0, first + 1, tail_count=1)
        state = env.save(0)
        tail = replay.advance(env, 0, tape, first + 1, count, tail_count=count - first - 1)
        frames = np.concatenate((initial, tail))
        if not np.array_equal(frames['frame_id'], row['first_frame'] + np.arange(a, b)):
            return 'replay_ended_before_clip', None
        fox, target = frames['slots'][:, attacker], frames['slots'][:, defender]
        h = hit - a
        if fox['char_id'][h] != 1 or target['char_id'][h] not in (1, 22):
            return 'character_alignment', None
        if not (target['action_id'][h - 1] == AIR_CHARGE and
                fox['action_id'][h] in SHINE_START and
                target['percent'][h] > target['percent'][h - 1] and
                fox['hitlag'][h] > 0 and target['hitlag'][h] > 0):
            return 'shine_mismatch', None
        if not (target['stocks'][-1] < target['stocks'][h] or
                target['action_id'][-1] <= 10 < target['action_id'][h]):
            return 'ko_mismatch', None
        if (np.diff(target['percent'][h:]) > .01).any():
            return 'intervening_damage', None
        charge = h - 1
        while charge > 0 and target['action_id'][charge - 1] == AIR_CHARGE:
            charge -= 1
        meta = {k: row[k] for k in ('key', 'archive', 'member', 'stage', 'first_frame', 'start', 'anchor', 'stop')}
        meta.update(attacker=attacker, defender=defender, attacker_port=attacker_port,
                    defender_port=defender_port, defender_character=int(target['char_id'][h]),
                    charge_frame=int(charge), shine_frame=int(h), evidence=json.loads(row['evidence']))
        handoff = setup_handoff(frames, meta)
        if handoff is None:
            return 'no_time_after_setup', None
        decision, meta['setup'] = handoff
        meta['decision_frame'] = decision
        if decision:
            env.restore(0, state)
            restored = replay.advance(env, 0, tape, first + 1, first + decision + 1, tail_count=1)
            if restored[0].tobytes() != frames[decision].tobytes():
                return 'handoff_mismatch', None
            state = env.save(0)
        inputs = replay.tape_frames(tape, first + decision + 1, count)
        return 'ok', (meta, compressor.compress(state), compressor.compress(inputs),
                      compressor.compress(frames.tobytes()))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        return type(exc).__name__ + ': ' + str(exc), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--candidates', type=int, default=6400)
    parser.add_argument('--seed', type=int, default=20261211)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    rows = select(args.catalog, args.roots, args.candidates, args.seed)
    if args.count < 1 or len(rows) < args.count:
        raise ValueError(f'Found {len(rows)} replay candidates for {args.count} requested starts')
    outcomes = Counter()
    accepted = []
    print(f'{len(rows)} candidate clips across {len({r["archive"] for r in rows})} archives', flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(args.output, 'x') as bank, ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        # Bounded waves avoid processing the entire candidate reserve once the bank is full.
        for offset in range(0, len(rows), 72):
            for status, data in pool.map(extract, rows[offset:offset + 72], chunksize=2):
                outcomes[status] += 1
                if data is None or len(accepted) >= args.count:
                    continue
                meta, state, pad, frames = data
                idx = str(len(accepted))
                bank.writestr(f'{idx}/state.zst', state)
                bank.writestr(f'{idx}/inputs.zst', pad)
                bank.writestr(f'{idx}/reference.zst', frames)
                accepted.append(meta)
            print(f'{len(accepted)}/{args.count} starts, {sum(outcomes.values())} checked', flush=True)
            if len(accepted) == args.count:
                break
        bank.writestr('manifest.json', json.dumps(dict(
            version=3, action_delay=ACTION_DELAY, seed=args.seed, attempted=dict(outcomes), starts=accepted)))
    print(outcomes, flush=True)
    if len(accepted) < args.count:
        raise RuntimeError(f'Only {len(accepted)} reference conversions reproduced')


if __name__ == '__main__':
    main()
