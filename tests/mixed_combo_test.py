import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import jax.numpy as jnp
import melee
import numpy as np

from slippi_ai.sim_env.scenarios import Scenario, Combo

from slippi_ai import controller_nerfs, dolphin, sim_env, utils
from slippi_ai.jax import jax_utils, value_function
from slippi_ai.jax.rl import learner, run_lib
from slippi_ai.sim_env.practice import CHARACTERS, verify_trace
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.matchmaking import Matchmaking
from tests.frameskip_test import frameskip_config
from tests.imitation_jax_test import tiny_config, make_policy

NAMES = ('Master Player', 'Cody', 'Ralph', 'Dragunov', 'Darkatma', 'Tempo', 'Amsa')
ALLOWLIST = ('FOX:Master Player,Cody,Ralph,Dragunov,SHEIK:Darkatma,Tempo,'
             'FALCO:Master Player,Ralph,MARTH:Dragunov,Master Player,'
             'PEACH:Darkatma,Master Player,CPTFALCON:Ralph,Master Player,'
             'JIGGLYPUFF:Dragunov,Darkatma,YOSHI:Amsa')


class MixedComboTest(unittest.TestCase):
  def test_exact_five_group_partition(self):
    c = run_lib.config_from_dict({'actor': dict(use_sim_envs=True,
        num_envs=2560, async_envs=True, inner_batch_size=64,
        sim_env_mix='1v1:4,2v1:11,2v2:5', sim_combo_practice=True,
        sim_combo_practice_fraction=10/11, sim_combo_frozen_defender_fraction=.5,
        sim_endgame_capacity=0)}).actor
    layout = c.build_layout(train_opponent=True)
    self.assertEqual(sum(g.num_envs for g in layout.groups if g.scenario.type == 'combo'), 1280)
    self.assertEqual(len(layout.agent_indices['main']), 7168)
    self.assertEqual([(g.name, g.num_envs) for g in layout.groups],
                     [('1v1', 512), ('combo_frozen', 640), ('combo', 640), ('2v1', 128), ('2v2', 640)])

  def test_mixed_combo_workers_match_separate_games_across_resets(self):
    players = [{p: dolphin.AI(melee.Character.FOX) for p in range(1, count + 1)}
               for count in (2, 2, 3, 3, 3, 3, 3, 3, 4, 4)]
    nerfs = [{p: controller_nerfs.Config(enabled=True) for p in ports} for ports in players]
    matchmaking = Matchmaking.build(CHARACTERS, (ALLOWLIST,) * 2, ((), ()))
    setup = Combo(defenders=CHARACTERS, attackers=CHARACTERS, attacker_max_percent=150,
                  high_percent_probability=.2)
    scenarios = [Scenario(type='1v1'),
                 Scenario(type='combo', name='combo_frozen', policies=('teacher','main','main'), combo=setup),
                 Scenario(type='combo', policies=('main',)*3, combo=setup),
                 Scenario(type='2v1'), Scenario(type='2v2')]
    layout = Layout(scenarios, [2]*5)
    options = dict(frame_buffer_length=16, runahead=2, max_frame_id=50,
                   action_delay=21, matchmaking=matchmaking)
    refs = []
    mixed = None
    try:
      for group in range(5):
        start = group * 2
        refs.append(sim_env.AsyncSimBatchedEnvironment(num_envs=2,
            players=players[start:start+2], stage=melee.Stage.BATTLEFIELD,
            scenario=scenarios[group], seed_offset=31+start,
            controller_nerfs=nerfs[start:start+2], **options))
      mixed = sim_env.MultiprocessSimEnvironment(num_envs=10, inner_batch_size=2,
          players=players, stage=[melee.Stage.BATTLEFIELD]*10, layout=layout,
          seed_offset=31, controller_nerfs=nerfs, **options)
      controllers = sim_env.neutral_controllers(30)
      for frame in range(260):
        expected = utils.map_nt(lambda *xs: np.concatenate(xs), *[env.pop() for env in refs])
        utils.map_nt(np.testing.assert_array_equal, expected, mixed.pop())
        np.testing.assert_array_equal(mixed.team_pass_data,
                                     np.concatenate([env.team_pass_data for env in refs]))
        controllers.main_stick.x[:] = .5 if frame % 3 else 1
        controllers.buttons.A[:] = frame % 17 < 5
        for group, env in zip(mixed.layout.groups, refs):
          env.push(utils.map_nt(lambda x: x[group.player_slice], controllers))
        mixed.push(controllers)
    finally:
      if mixed is not None:
        mixed.stop()
      for env in refs:
        env.stop()

  def test_counts_and_exact_worker_partition(self):
    old = dict(use_sim_envs=True, num_envs=2048, async_envs=True, inner_batch_size=64,
        sim_env_mix='1v1:1,2v1:2,2v2:1', sim_combo_practice=True,
        sim_combo_frozen_defender_fraction=.5, sim_endgame_capacity=0)
    config = run_lib.config_from_dict({'actor': old}).actor
    layout = config.build_layout(train_opponent=True)
    self.assertEqual(len(layout.agent_indices['teacher']), 512)
    self.assertEqual(len(layout.agent_indices['main']), 5632)
    config.num_envs = 2304
    self.assertEqual(len(config.build_layout(train_opponent=True).agent_indices['main']), 6336)
    old.update(num_envs=2304, sim_combo_frozen_defender_fraction=.3)
    with self.assertRaisesRegex(ValueError, 'whole workers'):
      run_lib.config_from_dict({'actor': old})

  def test_learner_never_consumes_or_updates_frozen_actor(self):
    manager = object.__new__(run_lib.LearnerManager)
    manager._config = run_lib.Config(actor=run_lib.ActorConfig(use_sim_envs=True),
        opponent=run_lib.OpponentConfig(type=run_lib.OpponentType.SELF, train=True))
    manager._port, manager._enemy_port = 1, 2
    manager._unroll_length, manager._num_ppo_batches = 80, 1
    manager._agent_dtype = manager._learner_dtype = jnp.float32
    manager._hidden_state = object()
    manager._stall_streaks = np.zeros((1, 4), np.uint32)
    manager.characters = None
    manager._respawn_idle = object()
    manager.win_calibration = None
    manager.return_calibration = None
    manager.update_profiler = utils.Profiler()
    manager.rollout_profiler = utils.Profiler()
    manager.learner_profiler = utils.Profiler()
    main, frozen, variables = object(), object(), object()
    manager.actor = mock.Mock(learner_policy=None)
    manager.actor.rollout.return_value = ({1: main, 2: frozen}, {'completed_games': []})
    manager._learner = mock.Mock()
    manager._learner.policy_variables.return_value = variables
    manager._learner.ppo.return_value = (manager._hidden_state, {})
    trajectories, _ = manager.step(10)
    self.assertEqual(trajectories, [main])
    manager.actor.update_variables.assert_called_once_with({1: variables})
    manager._learner.ppo.assert_called_once_with(
        [main], manager._hidden_state, step=10, synchronized=True,
        stall_streaks=manager._stall_streaks, respawn_idle=manager._respawn_idle)

  def test_mixed_rollout_masks_names_boundaries_and_likelihoods(self):
    config = tiny_config()
    config.policy.delay = 21
    self._check_mixed_rollout(config, 80)

  def test_mixed_frameskip_rollout(self):
    self._check_mixed_rollout(frameskip_config(), 84)

  def _check_mixed_rollout(self, config, length):
    chunks = config.policy.frame_skip > 1
    config.policy.win_probability = False
    config.max_names = len(NAMES)
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), name_map=dict(zip(NAMES, range(len(NAMES)))),
                 state=dict(policy=jax_utils.get_module_state(policy)))
    state = controller_nerfs.configure_training(state, controller_nerfs.Override(enabled=True))
    players = [{p: dolphin.AI() for p in range(1, count + 1)} for count in (2, 2, 3, 3, 3, 3, 4, 4)]
    setup = Combo(defenders=CHARACTERS, attackers=CHARACTERS, attacker_max_percent=150,
                  high_percent_probability=.2, defender_nerfs=True)
    layout = Layout([Scenario(type='1v1'),
        Scenario(type='combo', name='combo_frozen', policies=('teacher','main','main'), combo=setup),
        Scenario(type='combo', policies=('main',)*3, combo=setup), Scenario(type='2v2')], [2]*4)
    self.assertEqual([g.name for g in layout.groups], ['1v1', 'combo_frozen', 'combo', '2v2'])
    frozen = np.arange(4, 6)
    learning = np.setdiff1d(np.arange(24), frozen)
    checker = learner.Learner(learner.LearnerConfig(learning_rate=0),
        make_policy(config), make_policy(config), value_function.FakeValueFunction())
    matchmaking = Matchmaking.build(CHARACTERS, (ALLOWLIST,) * 2, ((), ()))
    self.assertEqual(sum(map(len, matchmaking.allowed[0])), 17)
    seen_modes, defender_policies = set(), set()
    with tempfile.TemporaryDirectory() as directory:
      worker = JaxSimRolloutWorker(
          agent_kwargs={key: dict(state=state, name='Master Player', batch_steps=0 if chunks else 8)
                        for key in (1, 2)},
          agent_indices={1: learning, 2: frozen},
          dolphin_kwargs=[dict(players=p, stage=melee.Stage.RANDOM_STAGE, infinite_time=False)
                          for p in players],
          num_envs=8, rollout_length=length, async_envs=True, inner_batch_size=2,
          collect_policy_chunks=chunks,
          layout=layout,
          matchmaking=matchmaking, scenario_log_dir=directory, max_game_frames=180)
      self.assertIn(melee.Stage.FOUNTAIN_OF_DREAMS, worker._env_kwargs['stage'][:2])
      self.assertNotIn(melee.Stage.FOUNTAIN_OF_DREAMS, worker._env_kwargs['stage'][2:])
      for ports in worker._env_kwargs['controller_nerfs']:
        self.assertTrue(all(c.enabled for c in ports.values()))
      teacher_state = checker.initial_state(len(learning)).teacher
      with worker.run():
        for _ in range(5):
          trajectories, stats = worker.rollout(length)
          self.assertTrue(trajectories[1].reward_data.flags.c_contiguous)
          self.assertTrue(trajectories[1].is_resetting.flags.c_contiguous)
          trajectory = learner.update_rewards(trajectories[1], checker._config.reward)
          self.assertEqual(trajectory.is_resetting.shape, (length + 1, 22))
          self.assertEqual(trajectories[2].is_resetting.shape, (length + 1, 2))
          for group in worker.layout.groups:
            columns = np.flatnonzero((learning >= group.player_slice.start) &
                                     (learning < group.player_slice.stop))
            if group.num_players > 2:
              self.assertFalse(np.any(trajectory.states.stage[:, columns] ==
                                      melee.Stage.FOUNTAIN_OF_DREAMS.value))
            for weights in trajectory.loss_weights:
              positive = weights[weights > 0]
              selected = weights[:, columns]
              np.testing.assert_array_equal(selected[selected > 0],
                                            np.full(np.count_nonzero(selected), positive[0]))
            if group.num_players != 3:
              self.assertFalse(trajectory.policy_seed_mask[:, columns].any())
          combo_columns = np.flatnonzero((learning >= 4) & (learning < 16))
          np.testing.assert_array_equal(trajectory.policy_seed_mask[:, combo_columns],
                                        trajectory.is_resetting[:, combo_columns])
          for row in stats['completed_games']:
            seen_modes.add(row['mode'])
            if row['mode'] == 'combo_practice':
              self.assertIn(row['env_id'], (2, 3, 4, 5))
              defender_policies.add(row['defender_policy'])
            else:
              self.assertIn(row['env_id'], (0, 1, 6, 7))
          teacher_logits, teacher_state = checker.unroll_teacher(trajectory, teacher_state)
          _, losses = checker.ppo_loss(checker.policy, jnp.ones((length, 22)), teacher_logits, trajectory)
          self.assertLess(float(np.max(np.abs(losses['actor_kl']))), 1e-6)
          self.assertLess(float(np.max(np.abs(losses['teacher_kl']))), 1e-6)
          self.assertTrue(np.isfinite(losses['total_loss']).all())
      self.assertEqual(seen_modes, {'combo_practice', '1v1', '2v2'})
      self.assertEqual(defender_policies, {'imitation', 'learning'})
      attempts = [json.loads(line) for path in Path(directory).glob('*/attempts.jsonl')
                  for line in path.read_text().splitlines()]
      self.assertTrue(all(row['mode'] == 'combo_practice' for row in attempts))
      traces = sorted(Path(directory).glob('*/traces/attempt_*'))
      self.assertEqual({trace.parent.parent.name for trace in traces}, {'combo_frozen', 'combo'})
      for trace in traces:
        verify_trace(trace)


if __name__ == '__main__':
  unittest.main()
