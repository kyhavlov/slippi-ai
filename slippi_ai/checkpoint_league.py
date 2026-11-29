"""Persistent, outcome-rated checkpoint comparisons. No policy/runtime imports."""

import hashlib
import json
from pathlib import Path
import random
import sqlite3

import trueskill

from scripts.run_evaluator import win_rate_interval


def file_hash(path):
  with open(path, 'rb') as stream:
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def connect(path):
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  db = sqlite3.connect(path)
  db.row_factory = sqlite3.Row
  db.execute('PRAGMA foreign_keys = ON')
  db.executescript('''
    CREATE TABLE IF NOT EXISTS models (
      id TEXT PRIMARY KEY, label TEXT NOT NULL UNIQUE, path TEXT NOT NULL,
      policy_step INTEGER
    );
    CREATE TABLE IF NOT EXISTS runs (
      id TEXT PRIMARY KEY, created TEXT NOT NULL, profile TEXT NOT NULL,
      model_a TEXT NOT NULL REFERENCES models(id),
      model_b TEXT NOT NULL REFERENCES models(id), seed INTEGER NOT NULL,
      status TEXT NOT NULL, config TEXT NOT NULL, summary TEXT,
      UNIQUE(profile, model_a, model_b, seed)
    );
    CREATE TABLE IF NOT EXISTS games (
      run_id TEXT NOT NULL REFERENCES runs(id), game_no INTEGER NOT NULL,
      winner TEXT NOT NULL CHECK(winner IN ('model_a', 'model_b', 'tie')),
      stage TEXT NOT NULL, stats_a TEXT NOT NULL, stats_b TEXT NOT NULL,
      record TEXT NOT NULL, PRIMARY KEY(run_id, game_no)
    );
    CREATE TABLE IF NOT EXISTS ratings (
      profile TEXT NOT NULL, model_id TEXT NOT NULL REFERENCES models(id),
      mu REAL NOT NULL, sigma REAL NOT NULL, games INTEGER NOT NULL,
      PRIMARY KEY(profile, model_id)
    );
    CREATE VIEW IF NOT EXISTS model_games AS
      SELECT r.profile, r.created, g.run_id, g.game_no,
        r.model_a AS model_id, r.model_b AS opponent_id, g.stage,
        g.winner = 'model_a' AS won, g.winner = 'tie' AS tied, g.stats_a AS stats
      FROM games g JOIN runs r ON r.id = g.run_id WHERE r.status = 'complete'
      UNION ALL
      SELECT r.profile, r.created, g.run_id, g.game_no,
        r.model_b, r.model_a, g.stage,
        g.winner = 'model_b', g.winner = 'tie', g.stats_b
      FROM games g JOIN runs r ON r.id = g.run_id WHERE r.status = 'complete';
  ''')
  return db


def register_model(db, path, label=None, policy_step=None):
  path = Path(path).resolve()
  if path.name == 'latest.pkl':
    raise ValueError('Use an immutable archived checkpoint, not latest.pkl')
  model_id = file_hash(path)
  existing = db.execute('SELECT * FROM models WHERE id = ?', (model_id,)).fetchone()
  if existing:
    return model_id
  with db:
    db.execute('INSERT INTO models VALUES (?, ?, ?, ?)',
               (model_id, label or path.stem, str(path), policy_step))
  return model_id


def team_stats(game, model_team):
  """Convert victim-indexed native counters into one model's offensive totals."""
  teams = (0, 1, 1, 0)
  combat = game['combat']
  if len(combat) != 4:
    raise ValueError('Checkpoint league currently evaluates doubles')
  stats = {name: sum(player[name] for player, team in zip(combat, teams)
                     if team != model_team) for name in combat[0]}
  stats['friendly_fire_damage'] = sum(
      player['friendly_fire_damage'] for player, team in zip(combat, teams)
      if team == model_team)
  return stats


def summarize_stats(rows):
  totals = {key: sum(row[key] for row in rows) for key in rows[0]} if rows else {}
  def ratio(numerator, denominator):
    return totals[numerator] / totals[denominator] if totals.get(denominator) else None
  return dict(
      totals=totals,
      damage_per_punish=ratio('punish_damage', 'punishes'),
      passes_per_punish=ratio('punish_handoffs', 'punishes'),
      team_punish_fraction=ratio('team_punishes', 'punishes'),
      kill_conversion=ratio('kill_punishes', 'punishes'),
      handoff_damage_fraction=ratio('handoff_damage', 'damage'),
      friendly_fire_per_game=totals.get('friendly_fire_damage', 0) / len(rows) if rows else None,
  )


def update_ratings(db, profile):
  # Each immutable checkpoint is one competitor controlling both teammates.
  env = trueskill.TrueSkill(tau=0, draw_probability=.01)
  ratings, counts = {}, {}
  for run in db.execute(
      "SELECT * FROM runs WHERE profile = ? AND status = 'complete' ORDER BY created, id",
      (profile,)).fetchall():
    a, b = run['model_a'], run['model_b']
    # Self-play measures roster performance, not relative checkpoint strength.
    if a == b:
      continue
    for model in (a, b):
      ratings.setdefault(model, env.create_rating())
      counts.setdefault(model, 0)
    games = db.execute('SELECT winner FROM games WHERE run_id = ? ORDER BY game_no',
                       (run['id'],)).fetchall()
    # Completion order depends on game duration; don't feed that order into TS.
    random.Random(run['seed']).shuffle(games)
    for game in games:
      ranks = {'model_a': (0, 1), 'model_b': (1, 0), 'tie': (0, 0)}[game['winner']]
      (ra,), (rb,) = env.rate([(ratings[a],), (ratings[b],)], ranks=ranks)
      ratings[a], ratings[b] = ra, rb
      counts[a] += 1
      counts[b] += 1
  db.execute('DELETE FROM ratings WHERE profile = ?', (profile,))
  db.executemany('INSERT INTO ratings VALUES (?, ?, ?, ?, ?)', [
      (profile, model, rating.mu, rating.sigma, counts[model])
      for model, rating in ratings.items()])


def finish_run(db, run_id, results):
  run = db.execute('SELECT * FROM runs WHERE id = ?', (run_id,)).fetchone()
  if run['status'] == 'complete':
    return json.loads(run['summary'])
  config = json.loads(run['config'])
  records = []
  if len(results) != len(config['shards']):
    raise ValueError('Missing evaluation shard')
  for result, shard in zip(results, config['shards']):
    expected = dict(model_a=config['path_a'], model_b=config['path_b'],
                    seed=shard['seed'], num_players=4, games=shard['games'],
                    swap_sides=True, character_pool=config['characters'],
                    stage_pool=config['stages'], max_game_frames=config['max_game_frames'],
                    name_pool=config.get('name_pool', ''))
    if 'parallel_sides' in config:
      expected['parallel_sides'] = config['parallel_sides']
    if any(result.get(key) != value for key, value in expected.items()):
      raise ValueError('Evaluation shard does not match its scheduled job')
    if result.get('trained_names', False) != config.get('trained_names', False):
      raise ValueError('Evaluation name selection does not match its scheduled job')
    if result.get('name_allowlist', '') != config.get('name_allowlist', ''):
      raise ValueError('Evaluation name allowlist does not match its scheduled job')
    if result.get('team_pool') != config.get('team_pool'):
      raise ValueError('Evaluation team pool does not match its scheduled job')
    if result.get('inactivity_frames', 0) != config.get('inactivity_frames', 0):
      raise ValueError('Evaluation inactivity rule differs from the scheduled job')
    if result.get('tail_fraction', 0) != config.get('tail_fraction', 0):
      raise ValueError('Evaluation tail rule differs from the scheduled job')
    games = result['game_records']
    if (config.get('trained_names') or config.get('name_allowlist')) and any(
        len(game.get('names') or []) != 4 for game in games):
      raise ValueError('Game records must include the trained conditioning names')
    if config.get('team_pool') is not None:
      import melee
      from slippi_ai.nametags import normalize_name
      teams = {tuple(sorted((melee.Character[c.upper()].value, normalize_name(n))
                            for c, n in team)) for team in config['team_pool']}
      for game in games:
        characters, names = game.get('assigned_characters', []), game.get('names') or []
        if len(characters) != 4 or len(names) != 4:
          raise ValueError('Team-pool games require assigned characters and names')
        if any(tuple(sorted((characters[p], names[p]) for p in ports)) not in teams
               for ports in ((0, 3), (1, 2))):
          raise ValueError('Game roster is outside the scheduled team pool')
    identities = {(g['round'], g['env_id'], g['episode_id']) for g in games}
    if len(games) != shard['games'] or len(identities) != len(games):
      raise ValueError('Wrong game count or duplicate games in evaluation shard')
    if config.get('name_pool'):
      names = {name.strip() for name in config['name_pool'].split(',')}
      if any(len(game.get('names') or []) != 4 or not set(game['names']) <= names for game in games):
        raise ValueError('Game names do not match the scheduled pool')
    for team in (0, 1):
      if sum(g['model_a_team'] == team for g in games) != shard['games'] // 2:
        raise ValueError('Unbalanced model/team assignments')
    records.extend(games)
  if sum(g.get('tail_timeout', False) for g in records) > int(len(records) * config.get('tail_fraction', 0)):
    raise ValueError('Too many forced tail outcomes for the scheduled rule')
  a_stats = [team_stats(g, g['model_a_team']) for g in records]
  b_stats = [team_stats(g, 1 - g['model_a_team']) for g in records]
  wins = sum(g['winner_model'] == 'model_a' for g in records)
  losses = sum(g['winner_model'] == 'model_b' for g in records)
  summary = dict(
      run_id=run_id, profile=run['profile'], games=len(records),
      model_a=config['label_a'], model_b=config['label_b'],
      wins=wins, losses=losses, ties=len(records) - wins - losses,
      win_rate=wins / len(records), win_rate_95_ci=win_rate_interval(wins, len(records)),
      timeouts=sum(g['max_frame_reached'] or g.get('inactivity_timeout', False) or g.get('tail_timeout', False) for g in records),
      tail_timeouts=sum(g.get('tail_timeout', False) for g in records),
      inactivity_timeouts=sum(g.get('inactivity_timeout', False) for g in records),
      mean_game_seconds=sum(g['frames'] for g in records) / len(records) / 60,
      stats_a=summarize_stats(a_stats), stats_b=summarize_stats(b_stats),
      evaluation_seconds=sum(r['seconds'] for result in results for r in result['rounds']))
  with db:
    db.executemany('INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?)', [
        (run_id, i, game['winner_model'], game['stage'], json.dumps(a), json.dumps(b),
         json.dumps(game)) for i, (game, a, b) in enumerate(zip(records, a_stats, b_stats))])
    db.execute("UPDATE runs SET status = 'complete', summary = ? WHERE id = ?",
               (json.dumps(summary, allow_nan=False), run_id))
    update_ratings(db, run['profile'])
  return summary


def rankings(db):
  return [dict(row) for row in db.execute('''
    SELECT profile, m.label, m.policy_step, mu, sigma, mu - 3 * sigma AS conservative,
      games FROM ratings r JOIN models m ON m.id = r.model_id
    ORDER BY profile, mu DESC
  ''')]
