"""Add Arrow recordings and clip indexes to a training corpus."""

import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
import tempfile


SCHEMA_VERSION = 3
CATEGORIES = {
    'full_game': (1, 'Full recorded match', 'General play in its original context.'),
    'synthetic_singles': (1, 'Full matches between released singles policies.',
                          'Practice strong singles play across full game states.'),
    'synthetic_doubles': (2, 'Full generated doubles match with controller targets for selected players.',
                          'Practice strong doubles play across full game states.'),
    'edgeguard': (5, 'Singles KO after an observable offstage recovery state and a hit over 1%.',
                  'Practice converting an offstage advantage against a recovering defender.'),
    'armada_shine': (4, 'Fox shines offstage Fox or Falco during up-B charge as the last hit before KO.',
                     'Practice intercepting up-B startup.'),
    'fox_shine_gimp': (4, 'Fox closes out an offstage Falcon, Sheik, Marth, or Peach with shine.',
                       'Practice low-knockback edgeguard conversions.'),
    'marth_gimp': (4, 'Marth launches a low- to mid-percent spacie and lands an offstage KO follow-up.',
                   'Practice converting early offstage openings.'),
    'sheik_peach_needle_float': (4, 'Grounded Sheik throws a needle while teammate Peach floats above its path.',
                                'Practice a coordinated approach from two heights.'),
    'teammate_save_candidate': (4, 'A teammate hits a helpless offstage player who subsequently recovers.',
                               'Review potential team saves. The unaided outcome has not been simulated.'),
    'peach_low_float': (6, 'Peach subfloats or hyperfloats into shield pressure, out of a struck shield, or into a ledge aerial.',
                        'Practice low floats in situations with a clear use.'),
    'grab_break_ko': (9, 'A teammate hits the grabber near the ledge and the held opponent is KO’d within five seconds of release.',
                      'Practice holding the grab and timing the release hit.'),
    'throw_body_candidate': (6, 'A thrown opponent appears to hit their teammate.',
                              'Practice aiming a throw at the second opponent.'),
    'throw_invincibility_candidate': (6, 'An attack appears to overlap the invulnerable thrower.',
                                      'Practice using throw invincibility.'),
    'hit_through_team_shield': (6, 'An attacker hits an opponent across their teammate’s shield.',
                                'Practice attacking and holding shield in coordination.'),
    'teammate_wake': (6, 'A teammate interrupts Rest or shield-break stun and the player recovers.',
                      'Practice waking a teammate and resuming play.'),
    'marth_finisher_ko': (6, 'Marth finishes a combo with dair or the strong hit of up-B.',
                         'Practice converting a combo into a stock.'),
    'luigi_platform_warp_nair': (8, 'Luigi drops through a platform straight into nair and lands back on it.',
                                 'Practice platform drop cancels.'),
    'sheik_diagonal_needle_ko': (6, 'A downward aerial needle is the final hit before an offstage opponent is KO’d.',
                                'Practice finishing an edgeguard with needles.'),
    'occupied_platform_dj_land': (1, 'Peach double-jump lands onto a platform occupied by an opponent.',
                                  'Practice closing distance and following up on platforms.'),
    'shield_dj_land': (1, 'Peach leaves shield and double-jump lands with little airtime.',
                      'Practice fast out-of-shield movement.'),
    'team_combo_ko': (1, 'A 2v1 combo from a grab KOs the defender before a recovery phase.',
                      'Practice converting a held defender into a stock.'),
    'team_combo_edgeguard': (1, 'A 2v1 combo leads to a qualified offstage recovery and then a KO.',
                             'Practice continuing a combo into a coordinated edgeguard.'),
    'pure_edgeguard': (1, 'A 2v1 offstage start ends in KO after an attacker connects during the edgeguard.',
                       'Practice coordinated edgeguards from varied recovery starts.'),
}

SCHEMA = '''
CREATE TABLE categories (
  name TEXT PRIMARY KEY, version INTEGER NOT NULL, definition TEXT NOT NULL, purpose TEXT NOT NULL
);
CREATE TABLE sources (
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, path TEXT NOT NULL UNIQUE, settings TEXT NOT NULL
);
CREATE TABLE recordings (
  id INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE, source_id INTEGER NOT NULL REFERENCES sources,
  origin TEXT NOT NULL, mode TEXT NOT NULL, stage INTEGER NOT NULL, frames INTEGER NOT NULL CHECK (frames > 0),
  first_frame INTEGER, shard TEXT NOT NULL, batch INTEGER NOT NULL CHECK (batch >= 0),
  players TEXT NOT NULL, archive TEXT, member TEXT, UNIQUE(shard, batch)
);
CREATE TABLE events (
  id INTEGER PRIMARY KEY, recording_id INTEGER NOT NULL REFERENCES recordings,
  kind TEXT NOT NULL, frame INTEGER NOT NULL, subject INTEGER NOT NULL,
  UNIQUE(recording_id, kind, frame, subject)
);
CREATE TABLE labels (
  event_id INTEGER NOT NULL REFERENCES events, category TEXT NOT NULL REFERENCES categories,
  source_id INTEGER NOT NULL REFERENCES sources, start INTEGER NOT NULL, stop INTEGER NOT NULL,
  anchor INTEGER NOT NULL, ports TEXT NOT NULL, evidence TEXT NOT NULL,
  start_percent REAL, position TEXT, surface TEXT, damage REAL, defender_policy TEXT,
  defender_checkpoint TEXT,
  grabber INTEGER, partner INTEGER, defender INTEGER, action_targets INTEGER,
  PRIMARY KEY (event_id, category), CHECK (0 <= start AND start <= anchor AND anchor < stop)
);
'''

IDENTITY_SCHEMA = """
CREATE TABLE replay_identities (
  recording_id INTEGER PRIMARY KEY REFERENCES recordings,
  match_id TEXT, game_number INTEGER, tiebreaker INTEGER,
  stage INTEGER NOT NULL, seed INTEGER NOT NULL, teams INTEGER NOT NULL, lineup BLOB NOT NULL,
  CHECK(length(lineup) = 16)
);
CREATE INDEX replay_start ON replay_identities(stage, seed, teams, lineup);
"""

DEDUP_SCHEMA = """
CREATE TABLE game_aliases (
  recording_id INTEGER PRIMARY KEY REFERENCES recordings,
  game_id INTEGER NOT NULL REFERENCES recordings,
  CHECK (recording_id != game_id)
);
CREATE INDEX game_aliases_canonical ON game_aliases(game_id);
CREATE TABLE duplicate_labels (
  event_id INTEGER NOT NULL, category TEXT NOT NULL, kept_event_id INTEGER NOT NULL,
  PRIMARY KEY (event_id, category),
  FOREIGN KEY (event_id, category) REFERENCES labels(event_id, category),
  FOREIGN KEY (kept_event_id, category) REFERENCES labels(event_id, category),
  CHECK (event_id != kept_event_id)
);
"""

INDEXES = '''
CREATE INDEX recording_mode ON recordings(origin, mode, stage);
CREATE INDEX label_category ON labels(category, defender_policy, start_percent);
CREATE VIEW examples AS
  SELECT r.id AS recording_id, r.key, r.origin, r.mode, r.stage, r.shard, r.batch, r.players,
         NULL AS event_id, 'full_game' AS category, 0 AS start, r.frames AS stop, 0 AS anchor,
         NULL AS ports, NULL AS evidence, NULL AS start_percent, NULL AS position,
         NULL AS surface, NULL AS damage, NULL AS defender_policy, NULL AS defender_checkpoint, NULL AS grabber,
         NULL AS partner, NULL AS defender, NULL AS action_targets, r.id AS game_id
  FROM recordings r WHERE r.origin='human'
    AND NOT EXISTS (SELECT 1 FROM game_aliases a WHERE a.recording_id=r.id)
  UNION ALL
  SELECT r.id, r.key, r.origin, r.mode, r.stage, r.shard, r.batch, r.players,
         e.id, l.category, l.start, l.stop, l.anchor, l.ports, l.evidence, l.start_percent,
         l.position, l.surface, l.damage, l.defender_policy, l.defender_checkpoint, l.grabber, l.partner,
         l.defender, l.action_targets, coalesce(a.game_id,r.id) AS game_id
  FROM labels l JOIN events e ON e.id=l.event_id JOIN recordings r ON r.id=e.recording_id
  LEFT JOIN game_aliases a ON a.recording_id=r.id
  WHERE NOT EXISTS (
    SELECT 1 FROM duplicate_labels d WHERE d.event_id=l.event_id AND d.category=l.category
  );
'''


def encode(value):
  return json.dumps(value, separators=(',', ':'), allow_nan=False)


def read_only(path):
  return Path(path).resolve().as_uri() + '?mode=ro'


def add_source(db, kind, path, settings):
  path, settings = os.path.relpath(path), encode(settings)
  existing = db.execute('SELECT id,kind FROM sources WHERE path IN (?,?) ORDER BY id LIMIT 1',
                        (path, os.path.abspath(path))).fetchone()
  if existing is None:
    return db.execute('INSERT INTO sources(kind,path,settings) VALUES (?,?,?)',
                      (kind, path, settings)).lastrowid
  source, previous_kind = existing
  if previous_kind != kind:
    raise ValueError(f'{path} was already imported as {previous_kind}')
  return source


def same_trajectory(left, right):
  """Confirm legacy candidates from their observed play over the common range."""
  from slippi_db import arrow_frames

  common = min(left[2], right[2])
  if common < 123 + 3600:
    return False
  records = [arrow_frames.read_batch(path, batch) for path, batch, _, _ in (left, right)]
  if any(len(record) != data[2] for record, data in zip(records, (left, right), strict=True)):
    raise ValueError('Arrow length differs from the catalog during replay import')
  a, b = (record.column('game') for record in records)
  informative = False
  for player in json.loads(left[3]):
    p = f'p{player["port"]}'
    for field in ('action', 'x', 'y', 'percent', 'stocks_left', 'facing', 'shield_strength'):
      sample = a.field(p).field(field).slice(0, common)
      if not sample.equals(b.field(p).field(field).slice(0, common)):
        return False
      if field == 'percent':
        percent = sample.slice(123, 3600).to_numpy(zero_copy_only=False)
        informative |= bool((percent != percent[0]).any())
  return informative


def link_replay(db, recording, identity, trajectory):
  signature = (identity['stage'], identity['seed'], identity['teams'], bytes.fromhex(identity['lineup']))
  match = (identity['match_id'], identity['game_number'], identity['tiebreaker'])
  hits = db.execute("""
    SELECT coalesce(a.game_id,i.recording_id),i.match_id,i.game_number,i.tiebreaker,
           r.shard,r.batch,r.frames,r.players
    FROM replay_identities i JOIN recordings r ON r.id=i.recording_id
    LEFT JOIN game_aliases a ON a.recording_id=i.recording_id
    WHERE (i.stage,i.seed,i.teams,i.lineup)=(?,?,?,?)
  """, signature).fetchall()
  exact = {parent for parent, game, number, tie, *_ in hits
           if match[0] and match == (game, number, tie)}
  # A larger legacy capture can reveal a second plausible match. Keep it
  # independent if the observations cannot disambiguate the existing games.
  legacy = set()
  if not exact:
    known = {parent for parent, game, *_ in hits if game}
    for parent, _, _, _, *other in hits:
      if (not match[0] or parent not in known) and parent not in legacy:
        if same_trajectory(trajectory, other):
          legacy.add(parent)
  confirmed = exact or legacy
  if len(confirmed) == 1:
    db.execute('INSERT INTO game_aliases VALUES (?, ?)', (recording, confirmed.pop()))
  db.execute('INSERT INTO replay_identities VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
             (recording, *match, *signature))


@contextmanager
def attached(db, paths):
  for name, path in paths.items():
    db.execute(f'ATTACH DATABASE ? AS {name}', (read_only(path),))
  try:
    yield
  finally:
    for name in paths:
      db.execute(f'DETACH DATABASE {name}')


def import_human(db, spec):
  from slippi_db import arrow_frames

  path, arrow = Path(spec['catalog']), Path(spec['arrow'])
  source = add_source(db, 'human', path, spec)
  rows = db.execute("""
    SELECT replay_key, is_teams, stage, metadata, last_frame
    FROM human_input.replays m
    WHERE is_training=1 AND NOT EXISTS(SELECT 1 FROM recordings WHERE key=m.replay_key)
    ORDER BY last_frame DESC,
      (SELECT count(*) FROM json_each(m.metadata,'$.players') p
       WHERE coalesce(json_extract(p.value,'$.netplay.code'),'') != '') DESC,
      replay_key
  """)
  count = 0
  for key, teams, stage, encoded, last in rows:
    row = json.loads(encoded)
    if row['frames'] != last + 124:
      raise ValueError(f'Human Arrow frame numbering differs for {key}')
    shard = os.path.relpath(arrow / row['arrow_shard'])
    batch, frames, players = row['arrow_batch'], row['frames'], encode(row['players'])
    identity = row.get('game_identity')
    if not identity or identity['teams'] != teams or identity['stage'] != stage:
      raise ValueError(f'Missing or inconsistent Game Start identity for {key}')
    arrow_frames.check_batch_address(shard, batch)
    rid = db.execute("""
      INSERT INTO recordings(key,source_id,origin,mode,stage,frames,first_frame,
                             shard,batch,players,archive,member)
      VALUES (?,?,'human',?,?,?,-123,?,?,?,?,?)
    """, (key, source, 'doubles' if teams else 'singles', stage, frames, shard, batch,
          players, row['raw'], row['name'])).lastrowid
    link_replay(db, rid, identity, (shard, batch, frames, players))
    count += 1
  return count


def refresh_human_locations(db, spec):
  from slippi_db import arrow_frames

  relative = os.path.relpath(spec['arrow']) + '/'
  absolute = os.path.abspath(spec['arrow']) + '/'
  rows = db.execute("""
    SELECT r.id,r.key,r.frames,r.first_frame,r.stage,r.mode,r.players,m.metadata
    FROM human_input.replays m JOIN recordings r ON r.key=m.replay_key
    WHERE m.is_training=1 AND r.origin='human' AND (
      r.shard NOT IN (? || json_extract(m.metadata,'$.arrow_shard'),
                     ? || json_extract(m.metadata,'$.arrow_shard'))
      OR r.batch != json_extract(m.metadata,'$.arrow_batch'))
  """, (relative, absolute))
  count = 0
  for rid, key, frames, first, stage, mode, players, raw in rows:
    row = json.loads(raw)
    ports = sorted(p['port'] for p in json.loads(players))
    if (frames, first, stage, mode == 'doubles', ports) != (
        row['frames'], row['lastFrame'] - row['frames'] + 1,
        row['stage'], row['is_teams'], row['ports']):
      raise ValueError(f'Reprocessed frame or port layout differs for {key}')
    shard, batch = relative + row['arrow_shard'], row['arrow_batch']
    arrow_frames.check_batch_address(shard, batch)
    # Keep the recording ID and its labels in place when replacing storage.
    db.execute('UPDATE recordings SET shard=?,batch=? WHERE id=?', (shard, batch, rid))
    count += 1
  return count


def refresh_duplicate_labels(db):
  db.execute('DELETE FROM duplicate_labels')
  db.execute("""
    INSERT INTO duplicate_labels
    WITH linked AS (
      SELECT recording_id,game_id FROM game_aliases
      UNION ALL SELECT game_id,game_id FROM game_aliases GROUP BY game_id
    ), representatives AS (
      SELECT l.event_id,l.category,first_value(l.event_id) OVER (
        PARTITION BY a.game_id,e.kind,e.frame,e.subject,l.category,
          (SELECT json_group_array(port) FROM (
             SELECT DISTINCT value AS port FROM json_each(l.ports) ORDER BY value))
        ORDER BY l.stop-l.start DESC,e.recording_id=a.game_id DESC,l.event_id
      ) AS kept_event_id
      FROM linked a JOIN events e ON e.recording_id=a.recording_id
      JOIN labels l ON l.event_id=e.id
    )
    SELECT event_id,category,kept_event_id FROM representatives WHERE event_id!=kept_event_id
  """)


def add_generated(db, key, source, mode, stage, frames, first, shard, batch, players):
  from slippi_db import arrow_frames

  if any('name' in player for player in players):
    raise ValueError(f'Generated recording {key} has human player names')
  existing = db.execute("""
    SELECT id,origin,mode,stage,frames,first_frame,players,shard,batch FROM recordings
    WHERE key=? OR (shard IN (?,?) AND batch=?)
  """, (key, shard, os.path.abspath(shard), batch)).fetchall()
  if existing:
    (rid, origin, old_mode, old_stage, old_frames, old_first, old_players, old_shard, old_batch), = existing
    if ('generated', mode, stage, frames, first, players) != (
        origin, old_mode, old_stage, old_frames, old_first, json.loads(old_players)):
      raise ValueError(f'Conflicting Arrow recording for {key}')
    if (os.path.abspath(shard), batch) != (os.path.abspath(old_shard), old_batch):
      if not arrow_frames.read_batch(shard, batch).equals(arrow_frames.read_batch(old_shard, old_batch)):
        raise ValueError(f'Conflicting Arrow data for {key}')
    return rid
  arrow_frames.check_batch_address(shard, batch)
  return db.execute("""
    INSERT INTO recordings(key,source_id,origin,mode,stage,frames,first_frame,shard,batch,players)
    VALUES (?,?,'generated',?,?,?,?,?,?,?)
  """, (key, source, mode, stage, frames, first, shard, batch, encode(players))).lastrowid


def add_event(db, recording, kind, frame, subject):
  values = (recording, kind, frame, subject)
  db.execute("""
    INSERT INTO events(recording_id,kind,frame,subject) VALUES (?,?,?,?)
    ON CONFLICT(recording_id,kind,frame,subject) DO NOTHING
  """, values)
  return db.execute("""
    SELECT id FROM events WHERE recording_id=? AND kind=? AND frame=? AND subject=?
  """, values).fetchone()[0]


def import_scenarios(db, spec, bank):
  path, categories = Path(spec['path']), spec['categories']
  if not categories or set(categories) - CATEGORIES.keys():
    raise ValueError(f'Unknown or empty category selection for {path}: {categories}')
  (version, enabled), = db.execute(f'SELECT version, situations FROM scenario_meta_{bank}')
  if any(name not in json.loads(enabled) or CATEGORIES[name][0] != version for name in categories):
    raise ValueError(f'Detector version or categories do not match the definitions: {path}')
  source = add_source(db, 'hand_picked_scenarios', path, dict(spec, detector=version))
  db.execute(f'''
    CREATE TEMP TABLE incoming AS
    SELECT r.id AS recording_id, e.kind, e.event_frame, e.defender_port, l.key AS category,
           json_extract(l.value, '$.first_frame') - r.first_frame AS start,
           json_extract(l.value, '$.last_frame') - r.first_frame + 1 AS stop,
           json_extract(l.value, '$.anchor_frame') - r.first_frame AS anchor,
           CASE
             WHEN l.key IN ('teammate_save_candidate', 'teammate_wake')
               THEN json_insert(json_extract(l.value, '$.attacker_ports'), '$[#]', e.defender_port)
             WHEN l.key='marth_finisher_ko'
               THEN json_array(json_extract(l.value, '$.attacker_ports[0]'))
             ELSE json_extract(l.value, '$.attacker_ports')
           END AS ports,
           json_extract(l.value, '$.evidence') AS evidence,
           json_extract(l.value, '$.defender_character') AS defender
    FROM scenario_events_{bank} e JOIN recordings r ON r.key=e.replay_key
    CROSS JOIN json_each(e.labels) l
    WHERE l.key IN (SELECT value FROM json_each(?))
  ''', (encode(categories),))
  db.execute('''
    INSERT INTO events(recording_id, kind, frame, subject)
    SELECT DISTINCT recording_id, kind, event_frame, defender_port FROM incoming
    WHERE 1 ON CONFLICT(recording_id, kind, frame, subject) DO NOTHING
  ''')
  count = db.execute('''
    INSERT INTO labels(event_id, category, source_id, start, stop, anchor, ports, evidence,
                       damage, defender)
    SELECT e.id, i.category, ?, i.start, i.stop, i.anchor, i.ports, i.evidence,
           json_extract(i.evidence, '$.damage'), i.defender
    FROM incoming i JOIN events e ON e.recording_id=i.recording_id AND e.kind=i.kind
                      AND e.frame=i.event_frame AND e.subject=i.defender_port
    WHERE 1 ON CONFLICT(event_id,category) DO NOTHING
  ''', (source,)).rowcount
  expected = db.execute(f'''
    SELECT count(*) FROM scenario_events_{bank} e CROSS JOIN json_each(e.labels) l
    WHERE l.key IN (SELECT value FROM json_each(?))
  ''', (encode(categories),)).fetchone()[0]
  imported = db.execute('SELECT count(*) FROM incoming').fetchone()[0]
  if imported != expected:
    raise ValueError(f'{expected - imported} scenario labels reference games outside the corpus: {path}')
  db.execute('DROP TABLE incoming')
  return count


def manifest(path):
  with path.open() as stream:
    for line in stream:
      yield json.loads(line)


def import_peach(db, path):
  count = 0
  source = add_source(db, 'peach', path, {'version': 1})
  for row in manifest(path):
    cat = row['tag']
    if cat not in ('occupied_platform_dj_land', 'shield_dj_land'):
      raise ValueError(f'Unknown Peach tag {cat!r}')
    rid, first_frame = db.execute('SELECT id, first_frame FROM recordings WHERE key=?',
                                 (row['key'],)).fetchone()
    event = add_event(db, rid, cat, row['landing'], row['peach'])
    inserted = db.execute('''
      INSERT INTO labels(event_id, category, source_id, start, stop, anchor, ports, evidence, surface)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(event_id,category) DO NOTHING
    ''', (event, cat, source, row['first_frame'] - first_frame,
          row['clip_last'] - first_frame + 1, row['landing'] - first_frame,
          encode([row['peach']]), encode(row), row['surface']))
    count += inserted.rowcount
  return count


def generated_players(row):
  # Native three-player scenarios put the defender on port zero.
  characters = [row['defender'], *row['attackers']]
  roles = ['defender', 'attacker', 'attacker']
  if row['start'] == 'grab' and row['mode'] == 'combo_practice':
    roles[row['grabber']] = 'grabber'
    roles[3 - row['grabber']] = 'partner'
  return [dict(port=port, character=character, role=roles[port], team=int(port != 0),
               generator_conditioning_name=row['names'][port])
          for port, character in enumerate(characters)]


def generation_runs(path, pure):
  candidates = [path.parent / 'run.json'] if pure else sorted(path.parent.glob('*/run.json'))
  result = {}
  for config in candidates:
    if not config.exists():
      continue
    run = json.loads(config.read_text())
    result[config.parent.name] = {name: run[name] for name in (
        'seed', 'checkpoints', 'attacker_checkpoint', 'defender_checkpoint',
        'edgeguard_success', 'edgeguard_distance', 'minimum_added_damage') if name in run}
  return result


def import_demos(db, path, arrow_root, *, pure=False, exclude_stages=()):
  count = 0
  runs = generation_runs(path, pure)
  source_path = os.path.relpath(path)
  source = add_source(db, 'edgeguard_demo' if pure else 'combo_demo', source_path,
                      dict(arrow=os.path.relpath(arrow_root), exclude_stages=exclude_stages,
                           runs=runs))
  for row in manifest(path):
    if row['stage'] in exclude_stages or (pure and not row['demo_eligible']):
      continue
    category = ('pure_edgeguard' if pure else
                {'ko': 'team_combo_ko', 'combo_edgeguard': 'team_combo_edgeguard'}[row['outcome']])
    if not row['ko'] or row['num_players'] != 3 or row['supervised_actions'] <= 0:
      raise ValueError(f'Invalid accepted demo in {path}: {row["case_id"]}')
    shard = os.path.relpath(arrow_root / row['arrow']['shard'])
    batch = row['arrow']['batch']
    players = generated_players(row)
    # Demo manifests count executed transitions. Arrow also holds the initial observation.
    frames = row['clip_frames'] + 1
    cohort = path.parent.name if pure else row['cohort']
    run = runs.get(cohort, {})
    defender_policy = row['defender_policy']
    checkpoint = (run.get('checkpoints', {}).get(defender_policy) if pure else
                  run.get('defender_checkpoint'))
    # Case identity persists when Arrow shards are repacked.
    key = f'{source_path}:{cohort}:{row["case_id"]}'
    rid = add_generated(db, key, source, '2v1', row['stage'], frames, None, shard, batch, players)
    anchor = min(frames - 1, row.get('phase_split_frame', row.get('release_frame', 0)))
    event = add_event(db, rid, 'demo', anchor, 0)
    evidence = {name: row[name] for name in (
        'seed', 'start', 'outcome', 'added_damage', 'friendly_fire_damage', 'action_delay',
        'combo_frames', 'edgeguard_frames', 'phase_split_frame', 'combo_supervised_frames',
        'edgeguard_supervised_frames', 'ko_direction', 'damage_after_launch', 'finish_direction',
        'release_frame', 'release_height', 'release_outside', 'start_x', 'start_y', 'start_jumps',
        'attacker_policy', 'policy', 'cohort') if name in row}
    inserted = db.execute('''
      INSERT INTO labels(event_id, category, source_id, start, stop, anchor, ports, evidence,
                         start_percent, position, surface, damage, defender_policy, defender_checkpoint, grabber,
                         partner, defender, action_targets)
      VALUES (?, ?, ?, 0, ?, ?, '[1,2]', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(event_id,category) DO NOTHING
    ''', (event, category, source, frames, anchor, encode(evidence),
          row['start_percent'], row.get('position'), row.get('surface'), row['added_damage'],
          defender_policy, checkpoint.get('sha256') if isinstance(checkpoint, dict) else None,
          None if pure else row['grabber_character'],
          None if pure else row['teammate_character'], row['defender'], row['supervised_actions']))
    count += inserted.rowcount
  return count


def import_synthetic_doubles(db, directory):
  import melee
  from slippi_db.replay_situations import EDGE_BOUNDS

  stage_ids = {melee.enums.to_internal_stage(stage).value: stage for stage in EDGE_BOUNDS}
  run_path = directory / 'run.json'
  run = json.loads(run_path.read_text())
  checkpoints = [c['sha256'] for c in run['checkpoints']]
  if len(checkpoints) not in (1, 2):
    raise ValueError(f'Invalid checkpoint assignments: {run_path}')
  match = 'self_play' if len(checkpoints) == 1 else 'frozen_imitation'
  supervision = run.get('supervision', 'winner')
  if supervision not in ('actor', 'winner'):
    raise ValueError(f'Invalid supervision rule: {run_path}')
  count = added = 0
  source = add_source(db, 'synthetic_doubles', run_path, run)
  for path in sorted((directory / 'manifests').glob('*.jsonl')):
    for row in manifest(path):
      winner = row['winner_team']
      teacher = row['teacher_team']
      teams = (0, 1, 1, 0)
      selected_team = teacher if supervision == 'actor' else winner
      ports = [p for p, team in enumerate(teams) if selected_team == -1 or team == selected_team]
      valid_teams = (-1,) if match == 'self_play' else (0, 1)
      counts = row['target_counts']
      if (row['mode'] != '2v2' or winner not in (0, 1, None) or teacher not in valid_teams or
          (supervision == 'winner' and (winner is None or (teacher >= 0 and teacher != winner))) or
          len(counts) != len(teams) or [p for p, count in enumerate(counts) if count > 0] != ports or
          row['training_ports'] != ports or row['arrow_frames'] != row['frames'] + 1):
        raise ValueError(f'Invalid synthetic recording: {path}, case {row["case_id"]}')
      players = [dict(port=p, character=char, team=team, generator_conditioning_name=name,
                      checkpoint=checkpoints[int(match != 'self_play' and team != teacher)])
                 for p, (char, name, team) in enumerate(zip(row['assigned_characters'],
                                                            row['names'], teams, strict=True))]
      shard = os.path.relpath(directory / 'arrow' / row['arrow']['shard'])
      key = ':'.join(map(str, ('synthetic_doubles', *checkpoints, run['seed'], run['lanes'],
                              run['shard'], row['case_id'])))
      frames = row['arrow_frames']
      rid = add_generated(db, key, source, 'doubles', stage_ids[row['stage_id']], frames,
                          row['frame_id'] - frames + 1, shard, row['arrow']['batch'], players)
      event = add_event(db, rid, 'match', row['frame_id'], -1 if winner is None else winner)
      evidence = dict(matchup=match, winner_team=winner, case_id=row['case_id'],
                      stockout=row['stockout'], timeout=row['max_frame_reached'],
                      target_counts=row['target_counts'])
      inserted = db.execute('''
        INSERT INTO labels(event_id, category, source_id, start, stop, anchor, ports, evidence,
                           action_targets)
        VALUES (?, 'synthetic_doubles', ?, 0, ?, 0, ?, ?, ?)
        ON CONFLICT(event_id,category) DO NOTHING
      ''', (event, source, frames, encode(ports), encode(evidence), sum(row['target_counts'])))
      count += 1
      added += inserted.rowcount
  expected = json.loads((directory / 'summary.json').read_text())['stored']
  if count != expected:
    raise ValueError(f'{directory} contains {count} indexed matches, expected {expected}')
  return added


def import_synthetic_singles(db, directory, match, *, selected_character=None):
  import melee

  run_path = directory / 'run.json'
  run = json.loads(run_path.read_text())
  lineup = [(p['path'].removesuffix('.onnx'), p['sha256']) for p in run['policy']]
  models = dict(lineup)
  if [name for name, _ in lineup] != match['models']:
    raise ValueError(f'Checkpoint lineup differs from the matchup summary: {run_path}')
  source = add_source(db, 'synthetic_singles', run_path, run)
  count = added = 0
  for row in manifest(directory / 'games.jsonl'):
    winner, targets = row['winner_team'], row['target_counts']
    frames = row['arrow_frames']
    ports = row['training_ports']
    if (row['mode'] != '1v1' or winner not in (None, 0, 1) or len(targets) != 2
        or ports != [p for p, n in enumerate(targets) if n] or frames != row['frames'] + 1):
      raise ValueError(f'Invalid synthetic singles case: {run_path}, case {row["case_id"]}')
    players = []
    for port, (char, label) in enumerate(zip(row['assigned_characters'], row['names'], strict=True)):
      model, name = label.split(' / ', 1)
      players.append(dict(port=port, character=char, team=port, generator_conditioning_name=name,
                          checkpoint=models[model], model=model))
    if selected_character is not None:
      ports = [p for p in ports if players[p]['character'] == selected_character]
      if len(ports) != 1:
        raise ValueError(f'Supervised side is unavailable in {run_path}, case {row["case_id"]}')
    shard = os.path.relpath(directory / 'arrow' / row['arrow']['shard'])
    key = ':'.join(map(str, ('synthetic_singles', *models.values(), run['seed'], row['case_id'])))
    rid = add_generated(db, key, source, 'singles', melee.Stage[row['stage']].value,
                        frames, row['frame_id'] - frames + 1, shard, row['arrow']['batch'], players)
    event = add_event(db, rid, 'match', row['frame_id'], -1 if winner is None else winner)
    evidence = dict(winner_team=winner, stockout=row['stockout'], target_counts=targets)
    inserted = db.execute("""
      INSERT INTO labels(event_id,category,source_id,start,stop,anchor,ports,evidence,action_targets)
      VALUES (?,'synthetic_singles',?,0,?,0,?,?,?) ON CONFLICT(event_id,category) DO NOTHING
    """, (event, source, frames, encode(ports), encode(evidence), sum(targets[p] for p in ports)))
    count += 1
    added += inserted.rowcount
  if count != run['games']:
    raise ValueError(f'Indexed {count} games from {directory}, expected {run["games"]}')
  return count, added


def import_singles_bank(db, spec):
  import re
  import melee

  root = Path(spec['directory'])
  summary = json.loads(Path(spec['summary']).read_text())
  count = added = 0
  for match in summary['by_matchup']:
    name = re.sub(r'[^a-z0-9]+', '-', match['matchup'].lower()).strip('-')
    wins = {char: n for char, n in match['wins'].items() if char != 'draw'}
    selected = None
    if 'ditto' not in name and wins:
      winner = max(wins, key=wins.get)
      if wins[winner] * 10 > match['games'] * 7:
        selected = melee.Character[winner].value
    games = 0
    for run in sorted((root / name).glob('*/run.json')):
      indexed, inserted = import_synthetic_singles(db, run.parent, match, selected_character=selected)
      games += indexed
      added += inserted
    if games != match['games']:
      raise ValueError(f'Indexed {games} games for {name}, expected {match["games"]}')
    count += games
  if count != summary['games']:
    raise ValueError(f'Indexed {count} singles matches, expected {summary["games"]}')
  return added


def _upgrade_generated_names(db):
  rows = db.execute("""
    SELECT id, players FROM recordings
    WHERE origin='generated' AND EXISTS (
      SELECT 1 FROM json_each(players) p WHERE json_type(p.value, '$.name') IS NOT NULL)
  """)
  for recording, encoded_players in rows:
    players = json.loads(encoded_players)
    for player in players:
      if 'name' in player:
        name = player.pop('name')
        if player.setdefault('generator_conditioning_name', name) != name:
          raise ValueError(f'Conflicting generator names for recording {recording}')
    db.execute('UPDATE recordings SET players=? WHERE id=?', (encode(players), recording))
  db.execute(f'PRAGMA user_version={SCHEMA_VERSION}')


def add_arrow(db, spec):
  """Add reviewed Arrow sources and update eligibility in one transaction."""
  allowed = {'human', 'hand_picked_scenarios', 'peach', 'combos', 'edgeguard_banks',
             'synthetic_doubles', 'synthetic_singles'}
  if not spec or set(spec) - allowed:
    raise ValueError(f'Invalid Arrow source list: {set(spec) - allowed}')
  db.execute('PRAGMA foreign_keys=ON')
  counts = {}
  # SQLite limits the number of attached databases. Read detector indexes one
  # at a time into temp tables, then import all sources in a single transaction.
  banks = spec.get('hand_picked_scenarios', [])
  try:
    with db:
      for i, bank in enumerate(banks):
        with attached(db, {'detector_input': bank['path']}):
          db.execute(f'''CREATE TEMP TABLE scenario_events_{i} AS
              SELECT replay_key,kind,event_frame,defender_port,labels FROM detector_input.events''')
          db.execute(f'CREATE TEMP TABLE scenario_meta_{i} AS SELECT * FROM detector_input.detector')
    paths = {'human_input': spec['human']['catalog']} if 'human' in spec else {}
    with attached(db, paths), db:
      db.execute('BEGIN IMMEDIATE')
      version, = db.execute('PRAGMA user_version').fetchone()
      if version == 2:
        _upgrade_generated_names(db)
      elif version != SCHEMA_VERSION:
        raise ValueError(f'Expected corpus schema 2 or {SCHEMA_VERSION}, found {version}')
      if 'human' in spec:
        human = spec['human']
        counts['full_game'] = import_human(db, human)
        if human.get('refresh'):
          counts['refreshed_recordings'] = refresh_human_locations(db, human)
      for i, bank in enumerate(banks):
        counts[bank['path']] = import_scenarios(db, bank, i)
      for path in map(Path, spec.get('peach', [])):
        counts[str(path)] = import_peach(db, path)
      for path in map(Path, spec.get('combos', [])):
        counts[str(path)] = import_demos(db, path, path.parent)
      for path in map(Path, spec.get('edgeguard_banks', [])):
        summary = json.loads(path.read_text())
        for bank in summary['banks']:
          for batch in bank['batches']:
            directory = Path(bank['directory']) / batch
            manifests = sorted(directory.glob('specialist__*.jsonl'))
            if not manifests:
              raise FileNotFoundError(f'No edgeguard manifests in {directory}')
            counts[str(directory)] = sum(import_demos(db, m, directory / 'arrow', pure=True,
                                                     exclude_stages=bank['excluded_stage_ids'])
                                         for m in manifests)
      for directory in map(Path, spec.get('synthetic_doubles', [])):
        counts[str(directory)] = import_synthetic_doubles(db, directory)
      for bank in spec.get('synthetic_singles', []):
        counts[bank['directory']] = import_singles_bank(db, bank)
      invalid = db.execute("""
        SELECT e.id, l.category FROM labels l JOIN events e ON e.id=l.event_id
        JOIN recordings r ON r.id=e.recording_id
        WHERE l.stop > r.frames OR json_array_length(l.ports)=0 OR EXISTS (
          SELECT 1 FROM json_each(l.ports) p WHERE p.type!='integer' OR NOT EXISTS (
            SELECT 1 FROM json_each(r.players) f WHERE json_extract(f.value,'$.port')=p.value))
        LIMIT 1
      """).fetchone()
      if invalid:
        raise ValueError(f'Clip bounds or ports are invalid: {invalid}')
      if banks or spec.get('peach') or counts.get('full_game'):
        refresh_duplicate_labels(db)
  finally:
    db.execute('DROP TABLE IF EXISTS incoming')
    for i in range(len(banks)):
      db.execute(f'DROP TABLE IF EXISTS scenario_events_{i}')
      db.execute(f'DROP TABLE IF EXISTS scenario_meta_{i}')
  return counts


def build(db, spec):
  db.execute('PRAGMA journal_mode=WAL')
  db.executescript(SCHEMA + IDENTITY_SCHEMA + DEDUP_SCHEMA + INDEXES)
  db.execute(f'PRAGMA user_version={SCHEMA_VERSION}')
  with db:
    db.executemany('INSERT INTO categories VALUES (?, ?, ?, ?)',
                   ((name, *fields) for name, fields in CATEGORIES.items()))
  counts = add_arrow(db, spec)
  db.execute('ANALYZE')
  db.commit()
  return counts


def add_to_corpus(path, spec):
  path = Path(path)
  if path.exists():
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=rw', uri=True, timeout=60)) as db:
      return add_arrow(db, spec)
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=path.parent) as temp:
    pending = Path(temp) / path.name
    with closing(sqlite3.connect(pending.resolve().as_uri(), uri=True)) as db:
      counts = build(db, spec)
    os.link(pending, path)
  return counts


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('sources', type=Path, help='JSON file listing reviewed Arrow sources')
  parser.add_argument('catalog', type=Path, help='New or existing corpus catalog')
  args = parser.parse_args()
  counts = add_to_corpus(args.catalog, json.loads(args.sources.read_text()))
  print(json.dumps(counts, indent=2))


if __name__ == '__main__':
  main()
