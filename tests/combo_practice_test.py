import json
import tempfile
import unittest
from pathlib import Path

import jax.numpy as jnp
import melee
from slippi_ai import msl as melee_sim
import numpy as np

from slippi_ai.sim_env.scenarios import Scenario, Combo
from slippi_ai.sim_env.layout import Layout
from slippi_ai.msl import reward as native_reward, scenarios as native_scenarios

from slippi_ai import controller_nerfs, dolphin, sim_env, utils
from slippi_ai.evaluators import GameOutcome
from slippi_ai.jax.value_function import combat_returns
from slippi_ai.sim_env.practice import CHARACTERS, Metrics, verify_trace
from slippi_ai.sim_env.matchmaking import Matchmaking, Matchmaker
from slippi_ai.sim_env.observations import OUTCOME_DTYPE


PLAYERS = {p: dolphin.AI() for p in (1, 2, 3)}
NERFS = {p: controller_nerfs.Config(enabled=True) for p in PLAYERS}


class ComboPracticeTest(unittest.TestCase):
  def sampler(self, num_envs, seed, defender_characters=CHARACTERS, attacker_characters=None,
              attacker_max_percent=0, defender_high_percent_probability=0):
    config = Combo(defenders=tuple(defender_characters), attackers=tuple(attacker_characters or ()),
                   attacker_max_percent=attacker_max_percent,
                   high_percent_probability=defender_high_percent_probability)
    if attacker_characters is not None and not attacker_characters:
      raise ValueError('Explicit attacker pool must not be empty')
    env = melee_sim.EnvBatch(num_envs, num_players=3)
    self.addCleanup(env.close)
    env.configure_match(players=tuple(melee_sim.PlayerConfig(character=c, team_id=t)
        for c, t in zip((1, 1, 7), (0, 1, 1))), is_teams=True, stocks=1)
    native_scenarios.configure(env, kind=native_scenarios.COMBO, seed=seed,
        defenders=config.defenders, attackers=config.attackers,
        attacker_max_percent=attacker_max_percent,
        high_percent_probability=defender_high_percent_probability)
    class Sampler:
      def prepare(self, ids):
        native_scenarios.prepare(env, ids)
        self.characters = env.match_config_view['players']['character'][:, :3].copy()
        self.percents = env.match_config_view['players']['start_percent'][:, :3].copy()
    sampler = Sampler()
    sampler.prepare(np.arange(num_envs))
    return sampler

  def test_high_percent_sampling_and_worker_partitions(self):
    options = dict(defender_characters=(7,), attacker_max_percent=150,
                   defender_high_percent_probability=.2)
    whole = self.sampler(16, 37, **options)
    parts = [self.sampler(8, seed, **options) for seed in (37, 45)]
    samples = []
    for _ in range(1024):
      for name in ('characters', 'percents'):
        np.testing.assert_array_equal(getattr(whole, name),
            np.concatenate([getattr(part, name) for part in parts]))
      samples.append(whole.percents.copy())
      whole.prepare(np.arange(16))
      for part in parts:
        part.prepare(np.arange(8))
    samples = np.concatenate(samples)
    defender = samples[:, 0]
    self.assertAlmostEqual(float((defender == 0).mean()), .16, delta=.015)
    self.assertAlmostEqual(float(((defender >= 1) & (defender <= 100)).mean()), .64, delta=.015)
    self.assertAlmostEqual(float((defender > 100).mean()), .2, delta=.015)
    self.assertEqual(set(defender), set(range(151)))
    for port in (1, 2):
      self.assertEqual(set(samples[:, port]), set(range(151)))
      self.assertAlmostEqual(float(samples[:, port].mean()), 75, delta=1.5)
    self.assertLess(abs(np.corrcoef(samples[:, 1:].T)[0, 1]), .03)
    for options in (dict(attacker_max_percent=-1), dict(attacker_max_percent=151),
                    dict(attacker_max_percent=1.5), dict(defender_high_percent_probability=-.1),
                    dict(defender_high_percent_probability=1.1)):
      with self.subTest(options=options), self.assertRaises(ValueError):
        self.sampler(1, 0, **options)

  def test_randomized_rosters_cover_all_triples_and_worker_partitions(self):
    whole = self.sampler(16, 37, attacker_characters=CHARACTERS)
    parts = [self.sampler(8, seed, attacker_characters=CHARACTERS) for seed in (37, 45)]
    rosters = []
    for _ in range(1024):
      for name in ('characters', 'percents'):
        np.testing.assert_array_equal(getattr(whole, name),
            np.concatenate([getattr(part, name) for part in parts]))
      rosters.extend(map(tuple, whole.characters.copy()))
      np.testing.assert_array_equal(whole.percents[:, 1:], 0)
      whole.prepare(np.arange(16))
      for part in parts:
        part.prepare(np.arange(8))
    self.assertEqual(len(set(rosters)), len(CHARACTERS) ** 3)
    rosters = np.asarray(rosters)
    for port in range(3):
      for character in CHARACTERS:
        self.assertAlmostEqual(float((rosters[:, port] == character).mean()), 1/8, delta=.015)

  def test_matchup_details_stay_out_of_wandb_summaries(self):
    with tempfile.TemporaryDirectory() as directory:
      metrics = Metrics(directory)
      row = dict(defender=7, attackers=[1, 22], start_percent=0, added_damage=30,
                 ko=True, ko_direction='top', frames=120, end_reason='ko', defender_policy='opponent')
      recorded = metrics.record([row, dict(row, attackers=[22, 1])])
      expected = {'all', 'defender_policy/imitation', 'defender_policy/learning',
                  'defender_policy/opponent',
                  *(melee.Character(c).name.lower() for c in CHARACTERS),
                  *(f'{melee.Character(c).name.lower()}/{band}' for c in CHARACTERS
                    for band in ('0', '1-25', '26-50', '51-75', '76-100', '101-125', '126-150'))}
      self.assertEqual(set(recorded), expected)
      self.assertEqual(recorded['defender_policy/opponent']['attempts'], 2)
      self.assertEqual(recorded['defender_policy/learning']['attempts'], 0)
      self.assertEqual(set(metrics.summary()), expected)
      self.assertEqual(set(metrics.flush()), expected)
      matchups = json.loads((Path(directory) / 'matchups.json').read_text())
      self.assertEqual(list(matchups), ['fox+falco/vs/sheik'])
      self.assertEqual(matchups['fox+falco/vs/sheik']['attempts'], 2)
      self.assertEqual(matchups['fox+falco/vs/sheik']['ko_rate'], 1)
      self.assertEqual(matchups['fox+falco/vs/sheik']['added_damage'], 30)
      metrics.record([dict(row, start_percent=150), dict(row, start_percent=101)])
      self.assertEqual(metrics.summary()['sheik/126-150']['attempts'], 1)
      self.assertEqual(metrics.summary()['sheik/101-125']['attempts'], 1)

  def test_sampling_is_uniform_and_invariant_to_worker_partition(self):
    whole = self.sampler(16, 37)
    parts = [self.sampler(8, seed) for seed in (37, 45)]
    characters, percents = [], []
    for _ in range(256):
      for name in ('characters', 'percents'):
        np.testing.assert_array_equal(getattr(whole, name),
            np.concatenate([getattr(part, name) for part in parts]))
      characters.extend(whole.characters[:, 0])
      percents.extend(whole.percents[:, 0])
      np.testing.assert_array_equal(whole.characters[:, 1:], np.tile([1, 7], (16, 1)))
      np.testing.assert_array_equal(whole.percents[:, 1:], 0)
      whole.prepare(np.arange(16))
      for part in parts:
        part.prepare(np.arange(8))
    percents = np.array(percents)
    self.assertAlmostEqual(float((percents == 0).mean()), .2, delta=.025)
    self.assertTrue(np.all((percents >= 0) & (percents <= 100)))
    for character in CHARACTERS:
      self.assertAlmostEqual(float((np.array(characters) == character).mean()), 1/8, delta=.025)
    for low in (1, 26, 51, 76):
      self.assertAlmostEqual(float(((percents >= low) & (percents < low + 25)).mean()), .2, delta=.025)

  def test_explicit_rosters_still_balance_names(self):
    config = Matchmaking.build(CHARACTERS, ('ALL:Master Player,Cody',) * 2, ((), ()))
    sampler = Matchmaker(config, 16, 3, 7)
    rosters = np.tile([18, 1, 7], (16, 1))
    sampler.reset(np.arange(16), np.zeros((16, 3)), np.zeros(16), rosters)
    np.testing.assert_array_equal(sampler.assignments['character'], rosters)
    for port in range(3):
      self.assertEqual(np.bincount(sampler.assignments['name'][:, port]).tolist(), [8, 8])
    sampler.reset([0, 4], np.full((2, 3), 100), [100, 100], rosters[:2])
    np.testing.assert_array_equal(sampler.live_characters.sum(axis=1), 16)

  def test_single_defender_preserves_attackers_and_percent_sampling(self):
    whole = self.sampler(16, 37, defender_characters=(7,))
    parts = [self.sampler(8, seed, defender_characters=(7,)) for seed in (37, 45)]
    percents = []
    for _ in range(128):
      np.testing.assert_array_equal(whole.characters, np.tile([7, 1, 7], (16, 1)))
      np.testing.assert_array_equal(whole.percents[:, 1:], 0)
      for name in ('characters', 'percents'):
        np.testing.assert_array_equal(getattr(whole, name),
            np.concatenate([getattr(part, name) for part in parts]))
      percents.extend(whole.percents[:, 0])
      whole.prepare(np.arange(16))
      for part in parts:
        part.prepare(np.arange(8))
    percents = np.array(percents)
    self.assertAlmostEqual(float((percents == 0).mean()), .2, delta=.03)
    for low in (1, 26, 51, 76):
      self.assertAlmostEqual(float(((percents >= low) & (percents < low + 25)).mean()), .2, delta=.03)

  def test_invalid_defender_pool(self):
    for characters in ((), (19,), (1, 19)):
      with self.subTest(characters=characters), self.assertRaises(ValueError):
        self.sampler(1, 0, defender_characters=characters)
      with self.subTest(attackers=characters), self.assertRaises(ValueError):
        self.sampler(1, 0, attacker_characters=characters)

  def test_old_commands_are_neutral_for_exactly_the_new_episode_delay(self):
    env = sim_env.SimBatchedEnvironment(1, PLAYERS, stocks=1, scenario=Scenario(type='combo'), action_delay=21)
    controls = {p: sim_env.neutral_controllers(1) for p in PLAYERS}
    for control in controls.values():
      control.main_stick.y[:] = 1
      control.buttons.A[:] = True
    try:
      for _ in range(2):
        for t in range(22):
          env.advance(controls)
          for control in env._last_controllers.values():
            np.testing.assert_array_equal(control.main_stick.y, .5 if t < 21 else 1)
            np.testing.assert_array_equal(control.buttons.A, t >= 21)
        env.reset()
    finally:
      env.stop()

  def test_cut_bootstrap_and_legacy_episode_terminal_handling(self):
    shape = (5, 1)
    ended = np.zeros(shape, bool)
    ended[2] = True
    outcome = GameOutcome(np.zeros(shape), np.zeros(shape, bool), ended,
                          np.zeros(shape, bool))
    rewards = jnp.array([[1.], [2.], [999.], [4.]])
    discounts = jnp.array([[.5], [.5], [0.], [.5]])
    for value in (100., -100.):
      with self.subTest(escape_value=value):
        values = jnp.array([[0.], [0.], [value], [9999.], [8.]])
        escape = combat_returns(rewards, discounts, values, outcome)
        np.testing.assert_array_equal(escape[:, 0],
                                      [2 + .25 * value, 2 + .5 * value, value, 8])
        ko = combat_returns(rewards, discounts, values,
                            outcome._replace(episode_terminal=ended))
        np.testing.assert_array_equal(ko[:, 0], [2, 2, 0, 8])

  def test_practice_end_flags_distinguish_escapes_from_kos_and_elimination(self):
    env = sim_env.SimBatchedEnvironment(6, PLAYERS, stocks=1, scenario=Scenario(type='combo'))
    output = np.zeros(24, OUTCOME_DTYPE)
    output['result'] = -1
    try:
      # Ground, air, ledge, timeout, defender KO, attacker-team elimination.
      env.last_step_info.terminal['done'] = True
      env.last_step_info.terminal['match_ended'] = [0, 0, 0, 0, 1, 1]
      env.last_step_info.terminal['truncated'] = [1, 1, 1, 1, 1, 0]
      env._env.current_frame['slots'][4, 0]['stocks'] = 0
      env._env.current_frame['slots'][5, 1:3]['stocks'] = 0
      env.write_outcomes(output, np.zeros(6, bool), slice(1, 7))
      rows = output.reshape(3, 8)
      np.testing.assert_array_equal(rows['truncated'][:, 1:7],
                                    np.tile([1, 1, 1, 1, 0, 0], (3, 1)))
      np.testing.assert_array_equal(rows['terminal'][:, 1:7],
                                    np.tile([0, 0, 0, 0, 1, 1], (3, 1)))
      self.assertFalse(rows['episode_terminal'].any())
      np.testing.assert_array_equal(rows['result'][:, 5:7], [[0, 1], [1, 0], [1, 0]])
      np.testing.assert_array_equal(rows['result'][:, [0, 7]], -1)
      # Reset frames cannot inherit terminal flags from the prior attempt.
      env.write_outcomes(output, np.ones(6, bool), slice(1, 7))
      for field in ('truncated', 'terminal', 'episode_terminal'):
        self.assertFalse(rows[field][:, 1:7].any())
    finally:
      env.stop()

  def test_live_resets_terminal_observation_and_trace(self):
    with tempfile.TemporaryDirectory() as directory:
      env = sim_env.SimBatchedEnvironment(2, PLAYERS, stocks=1, scenario=Scenario(type='combo'),
          controller_nerfs=NERFS, scenario_trace_dir=directory)
      controls = {p: sim_env.neutral_controllers(2) for p in PLAYERS}
      output = np.zeros(6, OUTCOME_DTYPE)
      reward_frames = np.zeros((2, 6), native_reward.FRAME_DTYPE)
      completed = []
      previous_done = np.zeros(2, bool)
      try:
        for _ in range(350):
          reset = env.advance(controls)
          np.testing.assert_array_equal(reset, previous_done)
          env.write_outcomes(output, reset)
          done = env.last_step_info.terminal['done'].astype(bool)
          np.testing.assert_array_equal(output['truncated'].reshape(3, 2), np.tile(done, (3, 1)))
          self.assertFalse(output['episode_terminal'].any())
          self.assertFalse(output['terminal'].any())
          if reset.any():
            for states in env._execution.states.values():
              np.testing.assert_array_equal(states['tick'][reset], 0)
            env.write_reward_data(reward_frames[1], reset)
            np.testing.assert_array_equal(native_reward.compute(reward_frames)[0].reshape(3, 2)[:, reset], 0)
            for c in env._last_controllers.values():
              np.testing.assert_array_equal(c.main_stick.x[reset], .5)
          completed.extend(env.pop_completed_games())
          previous_done = done.copy()
      finally:
        env.stop()
      self.assertGreater(len(completed), 2)
      self.assertTrue(all(row['end_reason'] == 'ground_escape' for row in completed))
      self.assertTrue(all(row['defender_policy'] == 'opponent' for row in completed))
      self.assertTrue(all('reached_ledge_region' not in row for row in completed))
      self.assertEqual(len(list(Path(directory).glob('attempt_*'))), min(8, len(completed)))
      if len(completed) >= 8:
        self.assertFalse(env._scenario.practice.traces)
      trace = next(Path(directory).glob('attempt_*'))
      verify_trace(trace)
      with np.load(trace / 'frames.npz', allow_pickle=False) as data, melee_sim.EnvBatch(1, length=512, num_players=3) as replay:
        replay.restore(0, (trace / 'start.mslstate').read_bytes())
        replay.observe()
        np.testing.assert_array_equal(replay.current_frame[0], data['observations'][0])
        self.assertEqual(len(data['requested']), len(data['executed']))
        self.assertEqual(len(data['observations']), len(data['executed']) + 1)
        for t, action in enumerate(data['executed']):
          replay.current_action_frame[0] = action
          replay.step()
          np.testing.assert_array_equal(replay.current_frame[0], data['observations'][t + 1])

  def test_multiprocess_practice_matches_single_process(self):
    scenario = Scenario(type='combo', combo=Combo(defenders=CHARACTERS, attackers=CHARACTERS))
    kwargs = dict(num_envs=4, players=[PLAYERS] * 4, stage=[melee.Stage.FINAL_DESTINATION] * 4,
                  seed_offset=11, controller_nerfs=NERFS)
    reference = sim_env.AsyncSimBatchedEnvironment(scenario=scenario, **kwargs)
    parallel = None
    try:
      parallel = sim_env.MultiprocessSimEnvironment(inner_batch_size=2, layout=Layout([scenario], [4]), **kwargs)
      controls = {p: sim_env.neutral_controllers(4) for p in PLAYERS}
      for _ in range(250):
        utils.map_nt(np.testing.assert_array_equal, reference.pop(), parallel.pop())
        reference.push(controls)
        parallel.push(controls)
      utils.map_nt(np.testing.assert_array_equal, reference.pop(), parallel.pop())
    finally:
      if parallel is not None:
        parallel.stop()
      reference.stop()

  def test_empty_metric_groups_remain_missing(self):
    metrics = Metrics()
    metrics.record([])
    result = metrics.summary()
    self.assertEqual(result['all']['attempts'], 0)
    self.assertNotIn('ko_rate', result['all'])
    self.assertNotIn('time_to_ko_seconds', result['all'])

  def test_logging_windows_do_not_reuse_earlier_attempts(self):
    metrics = Metrics()
    first = dict(defender=1, attackers=[1, 7], start_percent=0, added_damage=10, ko=False,
                 ko_direction=None, frames=60, end_reason='air_escape')
    second = dict(first, added_damage=30, ko=True, ko_direction='top',
                  frames=120, end_reason='ko')
    metrics.record([first])
    self.assertEqual(metrics.flush()['all']['added_damage'], 10)
    metrics.record([second])
    recent = metrics.flush()['all']
    self.assertEqual(recent['attempts'], 1)
    self.assertEqual(recent['added_damage'], 30)
    self.assertEqual(recent['top_side_ko_rate'], 1)
    self.assertEqual(recent['time_to_ko_seconds'], 2)
    self.assertEqual(metrics.summary()['all']['added_damage'], 20)
    empty = metrics.flush()['all']
    self.assertEqual(empty['attempts'], 0)
    self.assertNotIn('added_damage', empty)


if __name__ == '__main__':
  unittest.main()
