"""Turn a local singles sample into frame rows and game-bounded start indices."""

import json
from pathlib import Path
import tarfile

import numpy as np
import pyarrow as pa

from slippi_db import arrow_frames
from slippi_db.replay_situations import EDGE_BOUNDS

NAMES = {1: 'Fox', 2: 'Falcon', 7: 'Sheik', 9: 'Peach', 18: 'Marth', 22: 'Falco', 19: 'Zelda'}
WINDOW, STRIDE = 42, 6
# Group similar common animation states. No gameplay windows are discarded.
GROUPS = {
  'KO / respawn': (0, 13),
  'idle / walk': (14, 19),
  'dash / run': (20, 23),
  'jump': (24, 26),
  'double jump': (27, 28),
  'fall': (29, 34),
  'helpless': (35, 37),
  'crouch': (39, 41),
  'land': (42, 43),
  'jab / dash attack': (44, 50),
  'tilt': (51, 57),
  'smash': (58, 64),
  'nair': (65, 65),
  'fair': (66, 66),
  'bair': (67, 67),
  'uair': (68, 68),
  'dair': (69, 69),
  'aerial landing': (70, 74),
  'damage': (75, 91),
  'item': (92, 177),
  'shield': (178, 182),
  'knockdown': (183, 198),
  'tech': (199, 204),
  'shield break': (205, 211),
  'grab / throw': (212, 222),
  'captured': (223, 232),
  'dodge / roll': (233, 236),
  'thrown': (239, 243),
  'ledge': (252, 263),
  'special / unique': (341, 511),
}
LABELS = list(GROUPS) + ['other']
CATEGORIES = np.full(512, len(GROUPS))
for i, (a, b) in enumerate(GROUPS.values()):
  CATEGORIES[a : b + 1] = i
CATEGORIES[38] = LABELS.index('damage')
CATEGORIES[244] = LABELS.index('fall')


def read_game(tar, game):
  data = tar.extractfile(f'{game["rid"]}.arrow').read()
  reader = pa.ipc.open_file(pa.BufferReader(data))
  schema = (
    arrow_frames.LEGACY_SCHEMA if arrow_frames.is_legacy(reader.schema) else arrow_frames.SCHEMA
  )
  record = arrow_frames.Recording(
    reader.get_batch(0), reader.schema.metadata[b'slippi_ai.reward_key'], schema
  )
  assert record.num_rows == game['length']
  batch = record.slice(0, record.num_rows)
  assert np.array_equal(batch.column(1).to_numpy(), np.arange(record.num_rows) - 123)
  return batch.column(0)


def col(obj, name):
  return obj.field(name).to_numpy(zero_copy_only=False)


def rows(player, other, edge, floor):
  def p(key):
    return col(player, key)

  vx = np.where(p('on_ground'), p('speed_ground_x_self'), p('speed_air_x_self'))
  return np.column_stack(
    [
      p('x'),
      p('y') - floor,
      vx,
      p('speed_y_self'),
      p('on_ground'),
      p('facing'),
      p('jumps_left'),
      CATEGORIES[p('action')],
      p('character'),
      col(other, 'x') - p('x'),
      col(other, 'y') - p('y'),
      col(other, 'character'),
      np.full(len(player), edge, np.float32),
      p('action'),
    ]
  ).astype(np.float32)


def prepare():
  table, meta = [], []
  starts = {k: [] for k in ['train', 'validation', 'test']}
  with tarfile.open('sample.tar') as tar:
    games = json.load(tar.extractfile('index.json'))
    assert len(games) == len({g['key'] for g in games}) == len({g['rid'] for g in games})
    offset = 0
    for game in games:
      data = read_game(tar, game)
      assert not col(data, 'is_teams').any()
      players = [data.field(f'p{i}') for i in game['ports']]
      for side, p in enumerate(players):
        values = rows(p, players[1 - side], *EDGE_BOUNDS[game['stage']])
        assert np.isfinite(values).all()
        assert set(values[:, 8]) <= NAMES.keys()
        table.append(values)
        start = np.arange(0, len(values) - WINDOW + 1, STRIDE, dtype=np.int32) + offset
        meta.append(dict(**game, side=side, offset=offset, count=len(start)))
        starts[game['split']].append(start)
        offset += len(values)
  Path('sequences.json').write_text(json.dumps(meta))
  np.save('rows.npy', np.concatenate(table))
  for split, arrays in starts.items():
    idx = np.concatenate(arrays)
    assert np.all(idx < offset - WINDOW + 1)
    np.save(split + '.npy', idx)
    print(split, len(arrays) // 2, 'games', len(idx), 'windows')
  print(offset, 'perspective frames')


if __name__ == '__main__':
  prepare()
