"""Read-only export of 500 distinct human singles recordings. Pipe stdout to sample.tar."""

import io
import json
import random
import sqlite3
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
from slippi_db import arrow_frames, fighter_timing

root = Path('data/RegeneratedDataset')
rng = random.Random(42017)
db = sqlite3.connect(f'file:{root}/corpus.sqlite?mode=ro', uri=True)
db.execute('PRAGMA query_only=ON')
max_id = db.execute('SELECT id FROM recordings ORDER BY id DESC LIMIT 1').fetchone()[0]
roster = (1, 2, 7, 9, 18, 22)
games = []
for rid in rng.sample(range(1, max_id + 1), 9000):
  row = db.execute(
    """
    SELECT key, stage, frames, shard, batch, players FROM recordings
    WHERE id=? AND origin='human' AND mode='singles'
    AND NOT EXISTS(SELECT 1 FROM game_aliases WHERE recording_id=recordings.id)
    """,
    (rid,),
  ).fetchone()
  if not row:
    continue
  key, stage, length, shard, batch, players = row
  players = json.loads(players)
  ports = [p['port'] for p in players]
  chars = [p['character'] for p in players]
  if len(ports) == 2 and set(chars) <= set(roster) and length >= 42:
    games.append(
      dict(
        rid=rid,
        key=key,
        stage=stage,
        length=length,
        shard=shard,
        batch=batch,
        ports=ports,
        chars=chars,
      )
    )
db.close()

# Balance perspectives within each split. Ties retain randomized recording order.
selected = []
for split, size in [('test', 50), ('validation', 50), ('train', 400)]:
  counts = Counter()
  for _ in range(size):

    def cost(i):
      a, b = games[i]['chars']
      return counts[a] + counts[b] + (a == b)

    game = games.pop(min(range(len(games)), key=cost))
    game['split'] = split
    counts.update(game['chars'])
    selected.append(game)
  print(split, counts, file=sys.stderr)
timing = fighter_timing.Reader(root / 'FighterTiming')
with tarfile.open(mode='w|', fileobj=sys.stdout.buffer) as tar:

  def put(name, data):
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    tar.addfile(entry, io.BytesIO(data))

  for game in selected:
    rec = arrow_frames.open_recording(game.pop('shard'), game.pop('batch'))
    assert rec.num_rows == game['length'] and rec.reward_key is not None
    sink = pa.BufferOutputStream()
    with pa.ipc.new_file(sink, rec.record.schema) as out:
      out.write_batch(rec.record)
    put(f'{game["rid"]}.arrow', sink.getvalue())
    # Only review games need exact animation frame counters.
    if game['split'] == 'test' and rec.schema == arrow_frames.LEGACY_SCHEMA:
      group, slot = divmod(game['rid'], fighter_timing.PER_FILE)
      record = timing.group(group).slice(slot, 1)
      assert record.column(0)[0].as_py() == game['key']
      assert record.column(1)[0].as_py() == rec.num_rows
      # Rebuild from the single scalar so as not to copy other games' buffers.
      put(
        f'{game["rid"]}.timing',
        b''.join(len(x).to_bytes(4, 'little') + x for x in record.column(2)[0].as_py()),
      )
  put('index.json', json.dumps(selected).encode())
