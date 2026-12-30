"""Check a full bank against the original tapes and no-intervention branches."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from slippi_ai.msl import dtypes, replay, EnvBatch
from slippi_ai.sim_env.replay_bank import Bank, contacts
from slippi_ai.sim_env.replay_scores import Scores
from slippi_ai.sim_env.experimental import needles


def init(path):
  global bank
  bank = Bank(path)


def trial(group):
  entries, neutral = group
  result = play(entries, neutral, replay_authority=True)
  if entries[0]['name'] in (needles.EDGE, needles.FLOAT):
    # The real fork no longer receives the human random seeds or stage events.
    # Demand a working intervention and counterfactual in that same setting.
    live = play(entries, neutral, replay_authority=False)
    for row, branch in zip(result, live):
      row['free'] = {k: branch[k] for k in (
        'jump', 'needle_release', 'needle_ko', 'peach_float', 'joint', 'escaped', 'ko'
      )}
  return result


def play(entries, neutral, replay_authority):
  n = len(entries)
  size = len(entries[0]['chars'])
  lengths = np.array([r['length'] for r in entries])
  limit = max(lengths)
  order = np.array([r['order'] for r in entries])
  lanes = np.arange(n)
  slots = np.array([r['slots'] for r in entries])
  tape = np.zeros((limit, n, replay.FRAME_BYTES), np.uint8)
  ref = np.zeros((limit, n), dtypes.gamestate_dtype())
  with EnvBatch(n, length=1, num_players=size, action_format='raw') as env:
    for i, r in enumerate(entries):
      env.restore(i, bank.read(r, 'state'))
      tape[: lengths[i], i] = bank.read(r, 'suffix', np.uint8).reshape(-1, replay.FRAME_BYTES)
      ref[: lengths[i], i] = bank.read(r, 'reference', ref.dtype)
      if neutral:
        # Neutralize the intervention only. Other players keep recorded inputs.
        actor = 2 if r['name'] == 'grab_break_ko' else 1
        k = 4 + replay.PAD_BYTES * r['order'][actor]
        tape[:, i, k : k + replay.PAD_BYTES] = 0
        # Playback may supply a second, processed input for the physical port.
        # Clear both sources. Leaving the second one would replay the human.
        if replay.FRAME_BYTES != 256:
          raise ValueError('Expected the 256-byte replay tape with fighter inputs')
        port = r['players'][r['order'][actor]]
        start = 4 + 4 * replay.PAD_BYTES + 16 + port * 29
        tape[:, i, start : start + 29] = 0
    env.observe()
    prev = np.take_along_axis(env.current_frame['slots'], slots, axis=1)
    scoreboard = Scores(n, size)
    scoreboard.reset(lanes, entries, prev, contacts(env, order)[1])
    valid = np.ones(n, bool)
    target = np.zeros(n, int)
    source = np.zeros(n, int)
    for t in range(limit):
      if env.t:
        env.reset_cursor()
      active = lengths > t
      replay.step(env, tape[t], active, replay_authority=replay_authority)
      frame = env.current_frame
      p = np.take_along_axis(frame['slots'], slots, axis=1)
      if not neutral and replay_authority:
        for f in [
          'action_id',
          'hitstun',
          'stocks',
          'hitlag',
          'pos_x',
          'pos_y',
          'percent',
          'char_id',
          'stored',
        ]:
          valid &= ~active | np.all(frame['slots'][f] == ref[t]['slots'][f], axis=1)
        if entries[0]['name'] in (needles.EDGE, needles.FLOAT):
          valid &= ~active | np.all(frame['items'] == ref[t]['items'], axis=1)
      src, combo = contacts(env, order)
      current = np.array([r['hit'] == t + 1 for r in entries])
      target[current] = src[current, 0]
      source[current] = src[current, 1]
      scoreboard.advance(p, src, combo, active, frame['items'])
    return [
      dict(
        id=r['id'],
        name=r['name'],
        reference=bool(valid[i]),
        neutral=neutral,
        at_target=int(target[i]),
        at_actor=int(source[i]),
        **scoreboard.result(i),
      )
      for i, r in enumerate(entries)
    ]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('bank', type=Path)
  parser.add_argument('out', type=Path)
  parser.add_argument('--count', type=int)
  parser.add_argument('--workers', type=int, default=10)
  args = parser.parse_args()
  tasks = defaultdict(list)
  for r in Bank.list_starts(args.bank):
    tasks[r['name']].append(r)
  jobs = []
  for name, rows in sorted(tasks.items()):
    rows = rows[: args.count]
    rows.sort(key=lambda r: r['length'])
    for i in range(0, len(rows), 64):
      jobs.extend((rows[i : i + 64], neutral) for neutral in [False, True])
  totals = defaultdict(Counter)
  with (
    args.out.open('x') as out,
    ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.bank,)) as pool,
  ):
    for group in pool.map(trial, jobs):
      for r in group:
        c = totals[r['name'], r['neutral']]
        c.update(
          {
            k: int(r[k] > 0)
            for k in (
              'reference',
              'success',
              'ko',
              'hit',
              'shine_ko',
              'escaped',
              'contact',
              'lost',
              'broke',
              'release',
              'recovered',
              'thrown',
              'body',
            )
          }
        )
        c['count'] += 1
        out.write(json.dumps(r) + '\n')
      out.flush()
  for k, v in totals.items():
    print(k, dict(v))


if __name__ == '__main__':
  main()
