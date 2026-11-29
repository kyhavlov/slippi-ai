import json
from pathlib import Path
import tempfile
import unittest

from slippi_ai import checkpoint_league as league


def counters(value=0):
  return dict(damage=value, friendly_fire_damage=0, handoff_damage=0,
              punish_damage=value, punishes=int(value > 0), handoffs=0,
              punish_handoffs=0, team_punishes=0, kill_punishes=0, open_punishes=0)


class CheckpointLeagueTest(unittest.TestCase):
  def setUp(self):
    self.folder = tempfile.TemporaryDirectory()
    self.addCleanup(self.folder.cleanup)
    self.root = Path(self.folder.name)
    self.db = league.connect(self.root / 'league.sqlite3')
    self.addCleanup(self.db.close)
    self.models = []
    for name in ('a', 'b'):
      path = self.root / f'{name}.pkl'
      path.write_bytes(name.encode())
      self.models.append(league.register_model(self.db, path, name))
    self.config = dict(path_a=str(self.root / 'a.pkl'), path_b=str(self.root / 'b.pkl'),
                       label_a='a', label_b='b', characters='fox,falco', stages='battlefield',
                       max_game_frames=1000, shards=[dict(seed=7, games=4)])
    self.add_run('first', 'profile')

  def add_run(self, run_id, profile):
    with self.db:
      self.db.execute('INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)',
                      (run_id, run_id, profile, *self.models, 7, 'running', json.dumps(self.config)))


  def result(self):
    games = [dict(round=i // 2, model_a_team=i // 2, env_id=i % 2, episode_id=0,
                  winner_model='model_a', stage='BATTLEFIELD', frames=500,
                  max_frame_reached=False, combat=[counters(8)] * 4) for i in range(4)]
    return dict(model_a=self.config['path_a'], model_b=self.config['path_b'],
                seed=7, num_players=4, games=4, swap_sides=True,
                character_pool='fox,falco', stage_pool='battlefield', name_pool='', max_game_frames=1000,
                game_records=games, rounds=[dict(seconds=1)])

  def test_team_pool_provenance_and_rosters_are_validated(self):
    import melee
    self.config['team_pool'] = [[['fox', 'Cody'], ['falco', 'Ralph']]]
    with self.db:
      self.db.execute('UPDATE runs SET config=? WHERE id=?', (json.dumps(self.config), 'first'))
    result = self.result()
    with self.assertRaisesRegex(ValueError, 'team pool'):
      league.finish_run(self.db, 'first', [result])
    result['team_pool'] = self.config['team_pool']
    with self.assertRaisesRegex(ValueError, 'assigned characters'):
      league.finish_run(self.db, 'first', [result])
    for game in result['game_records']:
      game['assigned_characters'] = [melee.Character.FOX.value, melee.Character.FALCO.value,
                                     melee.Character.FOX.value, melee.Character.FALCO.value]
      game['names'] = ['Cody', 'Ralph', 'Cody', 'Ralph']
    result['game_records'][0]['names'][0] = 'Ralph'
    with self.assertRaisesRegex(ValueError, 'roster'):
      league.finish_run(self.db, 'first', [result])
    result['game_records'][0]['names'][0] = 'Cody'
    league.finish_run(self.db, 'first', [result])


  def test_pool_uses_content_identity_and_rejects_latest(self):
    same = self.root / 'same.pkl'
    same.write_bytes(b'a')
    self.assertEqual(league.register_model(self.db, same), self.models[0])
    with self.assertRaises(ValueError):
      league.register_model(self.db, self.root / 'latest.pkl')


  def test_victim_counters_map_to_attacking_team(self):
    game = dict(combat=[counters(value) for value in (10, 20, 30, 40)])
    game['combat'][0]['friendly_fire_damage'] = 3
    self.assertEqual(league.team_stats(game, 0)['damage'], 50)
    self.assertEqual(league.team_stats(game, 0)['friendly_fire_damage'], 3)
    self.assertEqual(league.team_stats(game, 1)['friendly_fire_damage'], 0)

  def test_persistence_ratings_and_idempotent_completion(self):
    summary = league.finish_run(self.db, 'first', [self.result()])
    self.assertEqual(summary['wins'], 4)
    self.assertEqual(summary['stats_a']['damage_per_punish'], 8)
    ranking = league.rankings(self.db)
    self.assertEqual(ranking[0]['label'], 'a')
    self.assertEqual(ranking[0]['games'], 4)
    self.assertEqual(league.finish_run(self.db, 'first', []), summary)
    self.assertEqual(league.rankings(self.db), ranking)
    reopened = league.connect(self.root / 'league.sqlite3')
    try:
      self.assertEqual(reopened.execute('SELECT count(*) FROM games').fetchone()[0], 4)
      self.assertEqual(reopened.execute('SELECT count(*) FROM model_games').fetchone()[0], 8)
    finally:
      reopened.close()

  def test_partial_or_duplicate_results_do_not_update_bank(self):
    result = self.result()
    result['game_records'][1] = result['game_records'][0]
    with self.assertRaises(ValueError):
      league.finish_run(self.db, 'first', [result])
    with self.assertRaises(ValueError):
      league.finish_run(self.db, 'first', [])
    self.assertEqual(self.db.execute('SELECT count(*) FROM games').fetchone()[0], 0)
    self.assertEqual(league.rankings(self.db), [])

  def test_self_play_preserves_games_without_affecting_ratings(self):
    league.finish_run(self.db, 'first', [self.result()])
    ranking = league.rankings(self.db)
    self.models[1] = self.models[0]
    self.config.update(path_b=self.config['path_a'], label_b=self.config['label_a'])
    for run_id, profile in (('self_play', 'profile'), ('self_only', 'new_profile')):
      with self.subTest(profile=profile):
        self.add_run(run_id, profile)
        summary = league.finish_run(self.db, run_id, [self.result()])
        self.assertEqual(summary['games'], 4)
        self.assertEqual(summary['model_a'], summary['model_b'])
        self.assertEqual(league.rankings(self.db), ranking)
        self.assertEqual(league.finish_run(self.db, run_id, []), summary)
        self.assertEqual(self.db.execute(
            'SELECT count(*) FROM games WHERE run_id=?', (run_id,)).fetchone()[0], 4)
        self.assertEqual(self.db.execute(
            'SELECT count(*) FROM model_games WHERE run_id=?', (run_id,)).fetchone()[0], 8)

  def test_profiles_have_independent_ratings(self):
    league.finish_run(self.db, 'first', [self.result()])
    self.add_run('second', 'other_profile')
    result = self.result()
    for game in result['game_records']:
      game['winner_model'] = 'model_b'
    league.finish_run(self.db, 'second', [result])
    ranking = league.rankings(self.db)
    self.assertEqual([row['label'] for row in ranking if row['profile'] == 'profile'], ['a', 'b'])
    self.assertEqual([row['label'] for row in ranking if row['profile'] == 'other_profile'], ['b', 'a'])

  def test_draws_and_empty_punish_denominators(self):
    result = self.result()
    for game in result['game_records']:
      game['winner_model'] = 'tie'
      game['combat'] = [counters()] * 4
    summary = league.finish_run(self.db, 'first', [result])
    self.assertEqual(summary['ties'], 4)
    self.assertIsNone(summary['stats_a']['damage_per_punish'])
    ranking = league.rankings(self.db)
    self.assertAlmostEqual(ranking[0]['mu'], ranking[1]['mu'])

  def test_random_name_pool_is_validated_and_preserved(self):
    self.config['name_pool'] = 'Cody,Ralph'
    with self.db:
      self.db.execute('UPDATE runs SET config = ? WHERE id = ?',
                      (json.dumps(self.config), 'first'))
    result = self.result()
    result['name_pool'] = 'Cody,Ralph'
    with self.assertRaisesRegex(ValueError, 'Game names'):
      league.finish_run(self.db, 'first', [result])
    for game in result['game_records']:
      game['names'] = ['Cody', 'Ralph', 'Cody', 'Ralph']
    league.finish_run(self.db, 'first', [result])
    saved = json.loads(self.db.execute('SELECT record FROM games LIMIT 1').fetchone()[0])
    self.assertEqual(saved['names'], ['Cody', 'Ralph', 'Cody', 'Ralph'])

  def test_trained_name_selection_is_part_of_the_evaluation_protocol(self):
    result = self.result()
    result['trained_names'] = True
    with self.assertRaisesRegex(ValueError, 'name selection'):
      league.finish_run(self.db, 'first', [result])
    self.config['trained_names'] = True
    with self.db:
      self.db.execute('UPDATE runs SET config = ? WHERE id = ?',
                      (json.dumps(self.config), 'first'))
    with self.assertRaisesRegex(ValueError, 'conditioning names'):
      league.finish_run(self.db, 'first', [result])
    for game in result['game_records']:
      game['names'] = ['a', 'b', 'b', 'a']
    league.finish_run(self.db, 'first', [result])

  def test_tail_rule_limits_forced_outcomes_and_reports_them_separately(self):
    self.config['tail_fraction'] = .25
    with self.db:
      self.db.execute('UPDATE runs SET config = ? WHERE id = ?',
                      (json.dumps(self.config), 'first'))
    result = self.result()
    with self.assertRaisesRegex(ValueError, 'tail rule'):
      league.finish_run(self.db, 'first', [result])
    result['tail_fraction'] = .25
    for game in result['game_records'][:2]:
      game['tail_timeout'] = True
    with self.assertRaisesRegex(ValueError, 'Too many forced tail'):
      league.finish_run(self.db, 'first', [result])
    result['game_records'][1]['tail_timeout'] = False
    summary = league.finish_run(self.db, 'first', [result])
    self.assertEqual(summary['games'], 4)
    self.assertEqual(summary['tail_timeouts'], 1)
    self.assertEqual(summary['timeouts'], 1)
    self.assertEqual(summary['inactivity_timeouts'], 0)

  def test_common_allowlist_is_part_of_the_evaluation_protocol(self):
    self.config['name_allowlist'] = 'ALL:Master Player,FOX:Cody,FALCO:Ralph'
    with self.db:
      self.db.execute('UPDATE runs SET config = ? WHERE id = ?',
                      (json.dumps(self.config), 'first'))
    result = self.result()
    with self.assertRaisesRegex(ValueError, 'name allowlist'):
      league.finish_run(self.db, 'first', [result])
    result['name_allowlist'] = self.config['name_allowlist']
    with self.assertRaisesRegex(ValueError, 'conditioning names'):
      league.finish_run(self.db, 'first', [result])
    for game in result['game_records']:
      game['names'] = ['Cody', 'Ralph', 'Master Player', 'Master Player']
    league.finish_run(self.db, 'first', [result])


if __name__ == '__main__':
  unittest.main()
