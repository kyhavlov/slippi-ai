import dataclasses
import copy
import unittest
from unittest import mock

import jax
import numpy as np
from flax import nnx

from slippi_ai import batched_evaluation
from slippi_ai.sim_env.env import AsyncSimBatchedEnvironment
from tests.imitation_jax_test import make_policy, tiny_config


class BatchedEvaluationTest(unittest.TestCase):
  def test_different_input_layouts_share_simulation_with_device_batches(self):
    old_config = tiny_config()
    old_config.policy.delay = 21
    modern_config = copy.deepcopy(old_config)
    modern_config.embed.with_match_time = True
    modern_config.embed.player.with_ledge_limit = True
    states = {}
    for name, config in [('old', old_config), ('old2', modern_config), ('modern', modern_config)]:
      policy = make_policy(config)
      params = policy.get_state()
      if name == 'old2':
        params = jax.tree.map(lambda x: x + .01, params)
      states[name] = dict(config=dataclasses.asdict(config), name_map={'Master Player':0},
                         state=dict(policy=params))
    spec = dict(characters='fox,falco', stages='battlefield,final_destination',
                max_game_frames=24, team_pool=[[['fox','Master Player'],['falco','Master Player']]],
                shards=[dict(seed=55001,games=4)])
    jobs = [dict(spec,path_a='modern',path_b=name) for name in ('old','old2')]
    devices = (jax.devices() * 2)[:2]
    with mock.patch.object(jax, 'devices', return_value=devices):
      results, health = batched_evaluation.evaluate(jobs, states, max_steps=400,
          device_groups=[dict(device=0, paths=['old']), dict(device=0, paths=['old2']),
                         dict(device=1, paths=['modern'])])
      reference, _ = batched_evaluation.evaluate(jobs, states, max_steps=400,
          device_groups=[dict(device=1, paths=['old']), dict(device=1, paths=['old2']),
                         dict(device=0, paths=['modern'])])
    self.assertTrue(health['complete'])
    self.assertEqual(health['inference_processes'], 1)
    self.assertEqual([g['players'] for g in health['device_groups']], [8,8,16])
    self.assertEqual([g['checkpoint_blocks'] for g in health['device_groups']], [1,1,1])
    for group in health['device_groups']:
      self.assertEqual(group['state_devices'], [group['device']])
      self.assertEqual(group['output_devices'], [group['device']])
    for actual, expected in zip(results, reference):
      self.assertEqual(sorted(actual[0]['game_records'],key=lambda r:r['env_id']),
                       sorted(expected[0]['game_records'],key=lambda r:r['env_id']))

  def test_ownership_routes_uneven_checkpoint_participation_without_padding(self):
    owners = np.array([2, 0, 1, 0, 0, 2, 1, 0])
    order, inverse, blocks, width = batched_evaluation.ownership_blocks(owners)
    np.testing.assert_array_equal(np.arange(8)[order][inverse], np.arange(8))
    np.testing.assert_array_equal(owners[order], np.repeat(blocks, width))
    self.assertEqual(width, 2)
    np.testing.assert_array_equal(blocks, [0, 0, 1, 2])

  def test_one_process_records_each_matchup_and_both_sides(self):
    config = tiny_config()
    config.policy.delay = 21
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), name_map={'Master Player':0},
                 state=dict(policy=policy.get_state()))
    second = dict(state, state=dict(policy=jax.tree.map(lambda x:x+.01, policy.get_state())))
    spec = dict(characters='fox,falco', stages='battlefield,final_destination',
                max_game_frames=24, team_pool=[[['fox','Master Player'],['falco','Master Player']]],
                shards=[dict(seed=55001,games=4)])
    jobs = [dict(spec,path_a='a',path_b='b'),dict(spec,path_a='b',path_b='a')]
    completed = []
    results, health = batched_evaluation.evaluate(
        jobs, {'a':state,'b':second}, max_steps=400, on_game=completed.append)
    self.assertEqual(len(completed), 8)
    for job, shards in enumerate(results):
      self.assertEqual([r['game'] for r in completed if r['job'] == job], shards[0]['game_records'])
    self.assertTrue(all(r['shard'] == 0 for r in completed))
    def serial_environment(**kwargs):
      kwargs.pop('inner_batch_size')
      env = AsyncSimBatchedEnvironment(**kwargs)
      env._num_workers = 0
      return env
    with mock.patch.object(batched_evaluation.multiprocess_env,
                           'MultiprocessSimEnvironment', serial_environment):
      reference, _ = batched_evaluation.evaluate(jobs, {'a':state,'b':second},max_steps=400)
    for actual, expected in zip(results, reference):
      self.assertEqual(sorted(actual[0]['game_records'], key=lambda r:r['env_id']),
                       sorted(expected[0]['game_records'], key=lambda r:r['env_id']))
    self.assertTrue(health['complete'])
    self.assertEqual(health['games'], 8)
    self.assertEqual(health['inference_processes'], 1)
    self.assertGreaterEqual(health['inference_calls'], 1)
    for pair in results:
      records = pair[0]['game_records']
      self.assertEqual({r['env_id'] for r in records},set(range(4)))
      self.assertEqual(sorted(r['model_a_team'] for r in records),[0,0,1,1])
      self.assertTrue(all(len(r['combat']) == 4 for r in records))
    a,b = [sorted(pair[0]['game_records'],key=lambda r:r['env_id']) for pair in results]
    for x,y in zip(a,b):
      for field in ('names','stage','assigned_characters','model_a_team'):
        self.assertEqual(x[field],y[field])

  def test_tail_cutoff_finishes_survivors_without_advancing_them(self):
    config = tiny_config(); config.policy.delay = 21
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), name_map={'Master Player':0},
                 state=dict(policy=policy.get_state()))
    job = dict(characters='fox,falco', stages='battlefield', max_game_frames=88,
               team_pool=[[['fox','Master Player'],['falco','Master Player']]],
               shards=[dict(seed=17,games=2),dict(seed=18,games=2)],
               path_a='a', path_b='b', tail_fraction=.5)
    original = batched_evaluation.multiprocess_env.MultiprocessSimEnvironment
    def environment(**kwargs):
      if kwargs['seed_offset'] == 17:
        kwargs['max_frame_id'] = 8
      return original(**kwargs)
    progress = []
    with mock.patch.object(batched_evaluation.multiprocess_env,
                           'MultiprocessSimEnvironment', environment):
      results, health = batched_evaluation.evaluate([job], {'a':state,'b':state},
                                                   progress=progress.append)
    self.assertTrue(health['complete'])
    self.assertEqual(health['games'], 4)
    early, forced = [s['game_records'] for s in results[0]]
    self.assertFalse(any(g['tail_timeout'] for g in early))
    self.assertTrue(all(g['tail_timeout'] and not g['max_frame_reached']
                        and not g['inactivity_timeout'] for g in forced))
    self.assertEqual({g['frames'] for g in forced}, {g['frames'] for g in early})
    self.assertEqual(sum(p.get('forced_games',0) for p in progress), 2)
    self.assertEqual({g['model_a_team'] for g in forced}, {0,1})
    self.assertTrue(all(len(g['combat']) == 4 for g in forced))

  def test_finished_slots_are_removed_without_changing_remaining_games(self):
    config = tiny_config();config.policy.delay = 21
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config),name_map={'Master Player':0},state=dict(policy=policy.get_state()))
    spec = dict(characters='fox,falco',stages='battlefield',
                team_pool=[[['fox','Master Player'],['falco','Master Player']]],
                shards=[dict(seed=17,games=4)],path_a='a',path_b='b')
    jobs=[dict(spec,max_game_frames=8),dict(spec,max_game_frames=88)]
    actual,health=batched_evaluation.evaluate(jobs,{'a':state,'b':state},compact=True)
    reference,full=batched_evaluation.evaluate(jobs,{'a':state,'b':state},compact=False)
    self.assertTrue(health['complete'])
    self.assertLess(health['forward_player_frames'],full['forward_player_frames'])
    self.assertLess(health['env_frames'],health['slot_capacity_frames'])
    for a,b in zip(actual,reference):
      self.assertEqual(sorted(a[0]['game_records'],key=lambda r:r['env_id']),
                       sorted(b[0]['game_records'],key=lambda r:r['env_id']))


if __name__ == '__main__':
  unittest.main()
