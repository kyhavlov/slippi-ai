import tempfile
import unittest
from pathlib import Path

import jax.numpy as jnp
import melee
import melee_sim
import numpy as np
from melee_sim import reward as native_reward

from slippi_ai import controller_nerfs, dolphin, sim_env, utils
from slippi_ai.evaluators import GameOutcome
from slippi_ai.jax.value_function import combat_returns
from slippi_ai.sim_env.combo_practice import CHARACTERS, Metrics, Practice, verify_trace
from slippi_ai.sim_env.matchmaking import Matchmaking, Matchmaker
from slippi_ai.sim_env.observations import OUTCOME_DTYPE


PLAYERS = {p: dolphin.AI() for p in (1, 2, 3)}
NERFS = {p: controller_nerfs.Config(enabled=True) for p in PLAYERS}


class ComboPracticeTest(unittest.TestCase):
  def test_sampling_is_uniform_and_invariant_to_worker_partition(self):
    whole = Practice(16, 37)
    parts = [Practice(8, seed) for seed in (37, 45)]
    characters, percents = [], []
    for _ in range(256):
      for name in ('characters', 'percents', 'seeds'):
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
    whole = Practice(16, 37, defender_characters=(7,))
    parts = [Practice(8, seed, defender_characters=(7,)) for seed in (37, 45)]
    percents = []
    for _ in range(128):
      np.testing.assert_array_equal(whole.characters, np.tile([7, 1, 7], (16, 1)))
      np.testing.assert_array_equal(whole.percents[:, 1:], 0)
      for name in ('characters', 'percents', 'seeds'):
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
        Practice(1, 0, defender_characters=characters)

  def test_old_commands_are_neutral_for_exactly_the_new_episode_delay(self):
    env = sim_env.SimBatchedEnvironment(1, PLAYERS, stocks=1, combo_practice=True, action_delay=21)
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

  def test_practice_returns_keep_incoming_reward_without_bootstrap_or_fake_win(self):
    shape = (5, 1)
    ended = np.zeros(shape, bool)
    ended[2] = True
    result = GameOutcome(np.zeros(shape), np.zeros(shape, bool), ended, ended)
    returns = combat_returns(jnp.array([[1.], [2.], [0.], [4.]]),
        jnp.full((4, 1), .5), jnp.full(shape, 100.), result)
    np.testing.assert_array_equal(returns[:, 0], [2, 2, 0, 54])
    ordinary = result._replace(episode_terminal=())
    legacy = combat_returns(jnp.array([[1.], [2.], [0.], [4.]]),
        jnp.full((4, 1), .5), jnp.full(shape, 100.), ordinary)
    np.testing.assert_array_equal(legacy[:, 0], [27, 52, 100, 54])

  def test_live_resets_terminal_observation_and_trace(self):
    with tempfile.TemporaryDirectory() as directory:
      env = sim_env.SimBatchedEnvironment(2, PLAYERS, stocks=1, combo_practice=True,
          controller_nerfs=NERFS, combo_practice_trace_dir=directory)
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
          np.testing.assert_array_equal(output['episode_terminal'].reshape(3, 2), np.tile(done, (3, 1)))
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
    kwargs = dict(num_envs=4, players=[PLAYERS] * 4, stage=[melee.Stage.FINAL_DESTINATION] * 4,
                  seed_offset=11, stocks=1, combo_practice=True, combo_defender_characters=(7,),
                  controller_nerfs=NERFS)
    reference = sim_env.AsyncSimBatchedEnvironment(**kwargs)
    parallel = None
    try:
      parallel = sim_env.MultiprocessSimEnvironment(inner_batch_size=2, **kwargs)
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
    first = dict(defender=1, start_percent=0, added_damage=10, ko=False,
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
