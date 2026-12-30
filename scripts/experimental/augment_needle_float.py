"""Offline variants from validated MSL input tapes, with no in-place roster edits.

The source manifests include the original handoffs and partitions. Tapes
contain the source game through at least the end of the drill. Later starts
are separate forks of those games. The runtime samples a source first.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import zstandard
from slippi_ai.msl import EnvBatch, replay
from slippi_ai import dolphin
from slippi_ai.controller_lib import neutral_controller
from slippi_ai.sim_env.endgames import copy_controller
from slippi_ai.sim_env.env import SimBatchedEnvironment
from slippi_ai.sim_env.experimental import needles
from slippi_ai.sim_env.replay_bank import Bank, HISTORY, library_sha256
from slippi_ai.sim_env.scenarios import Scenario

ROSTER = (1, 2, 5, 7, 9, 14, 15, 17, 18, 22)
# src/runtime/wire.h, MslCoreStreamJobHeader. Four 8-byte player configs.
PLAYERS = np.dtype([('character', 'u1'), ('team', 'u1'), ('port', 'u1'),
                    ('costume', 'u1'), ('remaining', 'u1', 4)])
assert replay.HEADER_BYTES == 163 and PLAYERS.itemsize == 8


def init_worker():
  global engine, compress
  engine = EnvBatch(1, length=1, num_players=4, action_format='raw')
  compress = zstandard.ZstdCompressor(level=2).compress


def candidates(job):
  r, path, end_frame = job
  original = path.read_bytes()
  count = int.from_bytes(original[:4], 'little')
  end = count - (end_frame - r['fork'])
  limit = needles.float_frame_limit(r)
  if end <= HISTORY + 1 or count - end < limit:
    raise ValueError(f'Incomplete input history for {r["id"]}')
  base = replay.advance(engine, 0, original, 0, end, HISTORY + 1)
  if base['frame_id'][-1] != r['fork']:
    raise ValueError('Wrong tape boundary')
  reference = base['slots'][:, r['slots']]
  rows = []

  def emit(label, history, tape, chars):
    slots = history['slots'][:, r['slots']]
    if slots[-1]['char_id'].tolist() != chars or slots[-1]['source_player'].tolist() != r['order']:
      raise ValueError('Unexpected player order')
    replay.branch(engine, 0)
    state = engine.save(0)
    engine.restore(0, state, as_start=True)
    engine.observe()
    for key in ('slots', 'followers', 'items'):
      np.testing.assert_array_equal(history[-1][key], engine.current_frame[0][key])
    row = dict(r, id=r['id'] + label, parent=r['id'], chars=chars,
               percent=slots[-1]['percent'].tolist(), variant=label.split('-')[1] if label else 'human')
    parts = dict(state=state, history=history.tobytes(),
                 pads=replay.tape_frames(tape, end - HISTORY - 1, end),
                 suffix=replay.tape_frames(tape, end, end + limit))
    rows.append((row, {key: compress(v) for key, v in parts.items()}))

  emit('', base, original, r['chars'])
  if r['partition'] != 'practice':
    return rows
  if r.get('test'):
    raise ValueError('Cannot augment an imitation test game')

  # Perturb all four percents before the complete recorded context. Keep
  # variations only when the altered damage did not change the lead-in.
  rng = np.random.default_rng([r['game'], r['fork'], 20261222])
  start = end - HISTORY - 1
  for i in range(2):
    before = replay.advance(engine, 0, original, 0, start, 1)
    damage = before['slots'][0]
    percent = damage['percent'][np.argsort(damage['source_player'])]
    target = np.clip(np.rint(percent + rng.integers(-35, 36, 4)), 0, 150).astype(int)
    replay.set_practice_percent(engine, 0, target)
    hist = replay.advance(engine, 0, original, start, end, HISTORY + 1)
    p = hist['slots'][:, r['slots']]
    if not all(np.array_equal(p[k], reference[k]) for k in
               ('action_id', 'action_frame', 'pos_x', 'pos_y', 'stocks', 'hitlag', 'hitstun')):
      continue
    if np.array_equal(p['percent'][-1], reference['percent'][-1]):
      continue
    emit(f'-percent-{i}', hist, original, r['chars'])

  # Only short opening tapes are plausible roster templates. Run each
  # replacement through the entire match from initialization, in its own
  # physics, with the original controller stream.
  if r['fork'] < 1300:
    for role in (0, 3):
      for new in ROSTER:
        if r['chars'][role] == new:
          continue
        data = bytearray(original)
        players = np.frombuffer(data, PLAYERS, 4, offset=45)
        if players['character'][r['order']].tolist() != r['chars']:
          continue
        port = r['order'][role]
        players['character'][port] = new
        players['costume'][port] = 0
        chars = r['chars'].copy()
        chars[role] = new
        hist = replay.advance(engine, 0, data, 0, end, HISTORY + 1)
        p = hist['slots'][:, r['slots']]
        if (p[-1]['char_id'].tolist() != chars or (p[-1]['action_id'] <= 13).any()
            or not (p[-1]['stocks'] > 0).all()
            or not np.array_equal(p[-1]['stocks'], reference[-1]['stocks'])
            or not np.array_equal(p[-1]['percent'], reference[-1]['percent'])):
          continue
        if not all(np.array_equal(p[k][:, 1:3], reference[k][:, 1:3]) for k in
                   ('action_id', 'action_frame', 'pos_x', 'pos_y', 'stored', 'hitlag',
                    'hitstun', 'speed_air_x_self', 'speed_ground_x_self', 'speed_y_self')):
          continue
        if any((p[-24:, j]['action_id'] == 14).all() for j in (0, 3)):
          continue
        emit(f'-roster-{role}-{new}', hist, data, chars)
  return rows


def manifest(z, rows):
  z.writestr('manifest.json', json.dumps(dict(version=1, library_sha256=library_sha256(),
                                            starts=rows)))


def verify(source, rows, offset, neutral):
  n = len(rows)
  env = SimBatchedEnvironment(
      n, players={i + 1: dolphin.AI() for i in range(4)},
      scenario=Scenario(type='replay_2v2', tasks=(needles.FLOAT,), bank=str(source.archive.filename)),
      frame_buffer_length=12, action_delay=18, stop_after_game=True, seed_offset=offset)
  try:
    if env._scenario.rows != rows:
      raise ValueError('Replay case ordering changed')
    pads = [source.controls(r, 'suffix') for r in rows]
    commands = neutral_controller((4 * n,))
    result = {}
    for t in range(-env._scenario.PREFIX, needles.FLOAT_FRAMES):
      if t >= 0:
        batch = np.stack([p[min(t, len(p)-1)] for p in pads], 1)
        if neutral:
          batch[list(neutral)] = 0
          for k in ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'):
            batch[k][list(neutral)] = .5
        copy_controller(commands, batch.reshape(-1))
      env.advance(commands)
      for e in env.pop_completed_games():
        result[e['case']] = e['joint']
      if len(result) == n:
        break
    if len(result) != n:
      raise ValueError('Missing or duplicate replay verdicts')
    return result
  finally:
    env.stop()


def build(root, tapes, workers):
  ends = {r['game']: r['last'] for r in map(json.loads, (tapes/'clean-events.jsonl').open())}
  groups = {k: json.loads((root/f'{k}-sources.json').read_text()) for k in ('open', 'late')}
  sets = [{r['game'] for g in groups.values() for r in g if r['partition'] == split}
          for split in ('practice', 'evaluation')]
  if sets[0] & sets[1]:
    raise ValueError('Practice and evaluation games overlap')
  for mode, source in groups.items():
    path = root/f'{mode}-variants.zip'
    if path.exists():
      raise FileExistsError(f'Use a fresh output directory. Found {path}')
    if len({r['id'] for r in source}) != len(source):
      raise ValueError(f'Duplicate source ID in {mode}')
    if not source:
      raise ValueError(f'Empty {mode} source list')
    tmp = path.with_suffix('.partial')
    jobs = [(r, tapes/'tapes'/str(r['game']), ends[r['game']]) for r in source]
    entries = []
    # Keep native replay state out of the verifier. In particular, the
    # second pass must not fork the already initialized runtime.
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'),
                             initializer=init_worker) as pool, ZipFile(tmp, 'w') as z:
      for variants in pool.map(candidates, jobs):
        for row, fields in variants:
          entries.append(dict(row, partition='evaluation', split=row['partition']))
          for key, value in fields.items():
            z.writestr(row['id']+'/'+key, value)
      manifest(z, entries)
    tmp.replace(path)
    bank = Bank(path)
    entries = bank.starts
    print(mode, 'candidates', Counter(r['variant'] for r in entries))
    outcomes = []
    for mask in ((), (1,), (2,), (1, 2)):
      out = {}
      for i in range(0, len(entries), 64):
        out.update(verify(bank, entries[i:i+64], i, mask))
      outcomes.append(out)
      print(mode, 'neutral seats', mask, 'approaches', sum(map(bool, out.values())))
    (root/f'{mode}-controls.json').write_text(json.dumps(outcomes))
    target = root/('needle-early.zip' if mode=='open' else 'needle-late.zip')
    keep = []
    with ZipFile(target.with_suffix('.partial'), 'w') as z:
      for r in entries:
        k = r['id']
        if r['variant'] == 'human':
          if not outcomes[0][k]:
            raise ValueError(f'Lost reference {k}')
        elif not outcomes[0][k] or any(check[k] for check in outcomes[1:]):
          continue
        keep.append(dict(r, partition=r['split']))
        for field in ('state', 'history', 'pads'):
          z.writestr(k+'/'+field, bank.archive.read(k+'/'+field))
      manifest(z, keep)
    bank.close()
    target.with_suffix('.partial').replace(target)
    print(mode, 'kept', Counter((r['variant'], r['partition']) for r in keep))
    if sum(r['variant'] == 'human' for r in keep) != len(source):
      raise ValueError('Lost source openings')


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('root', type=Path)
  p.add_argument('tapes', type=Path)
  p.add_argument('--workers', type=int, default=4)
  args = p.parse_args()
  build(args.root, args.tapes, args.workers)
