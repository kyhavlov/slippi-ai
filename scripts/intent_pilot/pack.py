"""Package a local, offline cluster review with the existing MSL/Slippi Lab viewer."""

import argparse
import base64
from collections import defaultdict
import gzip
import html
import json
from pathlib import Path
import re
import tarfile
import tempfile

import numpy as np
from slippi_db import fighter_timing
from data import read_game, col, CATEGORIES, LABELS


def encode(obj):
  text = json.dumps(obj, allow_nan=False, separators=(',', ':')).encode()
  return base64.b64encode(gzip.compress(text, compresslevel=3, mtime=0)).decode()


def timing_records(tar, games, dest):
  groups = defaultdict(list)
  for g in games:
    data = tar.extractfile(f'{g["rid"]}.timing')
    blocks = []
    while size := data.read(4):
      blocks.append(data.read(int.from_bytes(size, 'little')))
    groups[g['rid'] // fighter_timing.PER_FILE].append((g['rid'], g['key'], g['length'], blocks))
  for bank, records in groups.items():
    fighter_timing.write_group(dest, bank, records)
  return fighter_timing.Reader(dest)


def export_game(tar, timing, g):
  frame = read_game(tar, g)
  ptime, motion, occupied = timing.read(
    g['rid'], g['key'], g['length'], 0, g['length'], include_items=True
  )

  def player(port):
    p = frame.field(f'p{port}')

    def c(name):
      return col(p, name)

    t = ptime[port]
    assert np.all(t['available'])
    # First 14 fields are the standard trace player columns.
    fields = [
      c('character'),
      c('action'),
      t['animation'],
      c('x'),
      c('y'),
      np.where(c('facing'), 1, -1),
      c('on_ground'),
      c('percent'),
      c('shield_strength'),
      c('stocks_left'),
      c('jumps_left'),
      t['hitlag'],
      t['hitstun'],
      t['hurtbox'],
      c('speed_air_x_self'),
      c('speed_ground_x_self'),
      c('speed_y_self'),
      c('speed_x_attack'),
      c('speed_y_attack'),
    ]
    return [
      np.round(f.astype(float), 4).tolist() if f.dtype.kind == 'f' else f.astype(int).tolist()
      for f in fields
    ]

  items = []
  for slot in range(len(occupied)):
    item = frame.field('items').field(f'item_{slot}')
    assert np.array_equal(col(item, 'exists'), occupied[slot])
    for i in np.flatnonzero(occupied[slot]):
      m = motion[slot, i]
      owner_port = int(m['owner']) - 1
      owner = g['ports'].index(owner_port) if owner_port in g['ports'] else -1
      items.append(
        [
          int(i),
          slot,
          int(col(item, 'type')[i]),
          int(col(item, 'state')[i]),
          float(col(item, 'x')[i]),
          float(col(item, 'y')[i]),
          float(m['vx']),
          float(m['vy']),
          int(m['face']),
          owner,
        ]
      )
  platforms = []
  if g['stage'] == 2:
    platforms = [col(frame.field('fod_platforms'), f).tolist() for f in ['left', 'right']]
  if g['stage'] == 8:
    platforms = [col(frame.field('randall'), f).tolist() for f in ['x', 'y']]
  return dict(players=list(map(player, g['ports'])), items=items, platforms=platforms)


def package(msl):
  src = msl / 'tools/viewer'
  dist = src / 'slippi-viewer'
  assets = msl / 'build/viewer/tools/viewer/slippi-viewer/public/zips'
  bundle = (dist / 'dist/index.js').read_text()
  bundle = re.sub(
    r"^    element\.innerHTML = '[^\n]*fonts\.googleapis\.com[^\n]*';\n", '', bundle, flags=re.M
  )
  bundle = re.sub(r'@font-face\{[^}]*fonts\.gstatic\.com[^}]*\}', '', bundle)
  assert bundle.count('const response = await fetch(url);') == 1
  bundle = bundle.replace('const response = await fetch(url);', 'const response = offline(url);')
  bundle = bundle.replace('    void fetchAnimations(0);', '')
  bundle = bundle.replace(
    'access("settings").timerStart * 60', 'Math.round(access("settings").timerStart * 60)'
  )
  convert = re.sub(r'^export ', '', (src / 'msltrace1.js').read_text(), flags=re.M)
  template = Path(__file__).with_name('review.html').read_text()
  review = json.loads(Path('review.json').read_text())
  review.update(labels=LABELS, groups=CATEGORIES.tolist())
  output = Path('intent_review.html')
  licenses = ['Slippi Lab viewer', (dist / 'LICENSE').read_text()]
  for dep in (
    '@shelacek/ubjson',
    '@solid-primitives/raf',
    '@solid-primitives/utils',
    'component-register',
    'fflate',
    'picocolors',
    'reconnecting-websocket',
    'solid-element',
    'solid-js',
    'tailwindcss',
  ):
    for lic in (dist / 'node_modules' / dep).iterdir():
      if lic.is_file() and lic.name.lower().split('.')[0] in ('license', 'notice'):
        licenses.extend((dep, lic.read_text()))
  with output.open('w') as out:
    before, after = template.split('<!--EMBED-->')
    out.write(before.replace('<!--LICENSES-->', html.escape('\n'.join(licenses))))

    def blob(key, content):
      out.write(f'<script type="application/octet-stream" id="{key}">{content}</script>\n')

    blob('results', encode(review))
    for name in ['fox', 'falco', 'captainFalcon', 'marth', 'sheik', 'zelda', 'peach']:
      blob(name + '.zip', base64.b64encode((assets / (name + '.zip')).read_bytes()).decode())
    with tarfile.open('sample.tar') as tar, tempfile.TemporaryDirectory() as tmp:
      games = [x for x in json.load(tar.extractfile('index.json')) if x['split'] == 'test']
      timing = timing_records(tar, games, tmp)
      for i, g in enumerate(games):
        assert g['length'] == review['sequences'][i * 2]['length']
        blob('game' + str(i), encode(export_game(tar, timing, g)))
    out.write('<script>' + bundle + '</script>\n<script>' + convert + '</script>\n')
    out.write(after)
  print(output, output.stat().st_size, 'bytes')


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('msl', type=Path)
  package(parser.parse_args().msl)
