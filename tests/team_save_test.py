import dataclasses
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import melee
import numpy as np

from slippi_ai import dolphin, reward
from slippi_ai.evaluators import GameOutcome, Trajectory
from slippi_ai.jax import jax_utils
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env import scenario_runtime
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from slippi_ai.sim_env.layout import Layout, loss_weights
from slippi_ai.sim_env.practice import verify_trace
from slippi_ai.sim_env.scenarios import (
    CHARACTERS, TEAM_SAVE_RECOVERERS, Scenario, TeamSave, parse, serialize)
from tests.imitation_jax_test import tiny_config, make_policy


def _frames(steps, batch):
  frames = np.zeros((steps, batch), dtype=reward.native_reward.FRAME_DTYPE)
  frames['is_teams'] = 1
  for p in range(4):
    frames['players'][..., p]['present'] = 1
    frames['players'][..., p]['stocks'] = 1
    frames['players'][..., p]['team'] = p // 2
    frames['players'][..., p]['action'] = 14
  return frames


def _trajectory(frames, resets, scenario_ids=()):
  terminal = np.zeros(frames.shape, bool)
  return Trajectory(states=(), name=(), actions=(), rewards=(), initial_state=(),
      delayed_actions=[], is_resetting=resets, reward_data=frames, scenario_id=scenario_ids,
      outcome=GameOutcome(np.zeros(frames.shape, np.float32), terminal, terminal))


class TeamSaveTest(unittest.TestCase):

  def test_configuration_round_trip_and_validation(self):
    spec = Scenario(type='team_save', reward={'escape_reward': 2},
                    team_save=TeamSave(recoverers=(2, 7), others=(18, 15)))
    self.assertEqual(parse(serialize([spec])), (spec,))
    self.assertEqual(spec.policies, ('main',) * 4)
    self.assertEqual(Scenario(type='team_save').reward, {'escape_reward': .5})
    self.assertEqual(TeamSave().recoverers, TEAM_SAVE_RECOVERERS)
    self.assertEqual(TeamSave().others, CHARACTERS)
    for kwargs in (dict(recoverers=(9,)), dict(recoverers=(15,)), dict(others=(3,))):
      with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
        TeamSave(**kwargs)
    with self.assertRaises(ValueError):
      reward.RewardConfig(escape_reward=-1)

  def test_escape_reward_is_signed_by_team_and_skips_resets(self):
    frames = _frames(4, 3)
    frames['practice_escape'][2] = (1, 2, 1)
    resets = np.zeros((4, 3), bool)
    resets[2, 2] = True  # A reset frame never pays the escape.
    config = reward.RewardConfig(damage_ratio=0, escape_reward=3)
    rewards = learner.update_rewards(_trajectory(frames, resets), config).rewards
    np.testing.assert_allclose(rewards, [[0, 0, 0], [3, -3, 0], [0, 0, 0]])
    zero = learner.update_rewards(_trajectory(frames, resets),
                                  dataclasses.replace(config, escape_reward=0)).rewards
    np.testing.assert_allclose(zero, 0)

  def test_escape_reward_override_is_a_practice_component(self):
    frames = _frames(3, 2)
    frames['practice_escape'][1] = 1
    ids = np.zeros((3, 2), np.uint32)
    ids[:, 1] = 1
    specs = [Scenario(type='team_save', reward={'escape_reward': 2}), Scenario(type='2v2')]
    t = learner.update_rewards(
        _trajectory(frames, np.zeros((3, 2), bool), ids), reward.RewardConfig(damage_ratio=0),
        scenario_rewards=[s.reward for s in specs], combo_scenarios=[s.is_practice for s in specs])
    np.testing.assert_allclose(t.rewards[0], [2, 0])
    np.testing.assert_allclose(t.combo_rewards[0], [2, 0])

  def test_scripted_inputs_are_excluded_from_policy_losses(self):
    frames = _frames(6, 2)
    frames['practice_forced'][3, 0] = 1  # Input executed into frame 3, row 0.
    t = types.SimpleNamespace(reward_data=frames, is_resetting=np.zeros((6, 2), bool),
                              states=types.SimpleNamespace(
                                  p0=types.SimpleNamespace(stocks_left=np.ones((6, 2))),
                                  p1=types.SimpleNamespace(stocks_left=np.ones((6, 2))),
                                  is_teams=np.ones((6, 2), bool)))
    weights = loss_weights(t, delay=1)
    np.testing.assert_array_equal(weights.policy[:, 0] > 0, [0, 1, 0, 1, 1, 0])
    np.testing.assert_array_equal(weights.policy[:, 1] > 0, [0, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(weights.value[:-1] > 0, True)

  def test_practice_marks_escapes_for_each_perspective(self):
    escape = scenario_runtime.ESCAPE_REASONS
    status = np.zeros(3, [('end_reason', 'u1'), ('scripted', 'u1')])
    status['scripted'] = (0b0011, 0, 0b1111)
    status['end_reason'] = (escape[0], 1, escape[2])  # Ground escape, KO, ledge escape.
    owner = types.SimpleNamespace(_last_step_info=types.SimpleNamespace(
        terminal=np.array([(1,), (1,), (0,)], [('done', 'u1')])))
    stub = types.SimpleNamespace(owner=owner, spec=Scenario(type='team_save'),
                                 practice=types.SimpleNamespace(status=status))
    output = np.zeros(4 * 3, reward.native_reward.FRAME_DTYPE)
    scenario_runtime.Practice.mark_reward_frames(stub, output, slice(0, 3))
    # Sources 0 and 3 are the recoverer's team; only the finished escape is marked.
    np.testing.assert_array_equal(output['practice_escape'].reshape(4, 3),
                                  [[1, 0, 0], [2, 0, 0], [2, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(output['practice_forced'].reshape(4, 3),
                                  [[1, 0, 1], [1, 0, 1], [0, 0, 1], [0, 0, 1]])

  def test_rollouts_sample_rosters_and_mark_every_escape(self):
    config = tiny_config()
    config.policy.delay = 21
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), name_map={'Master Player': 0},
                 state=dict(policy=jax_utils.get_module_state(policy)))
    spec = Scenario(type='team_save', policies=('main',) * 4, reward={'escape_reward': 2})
    layout = Layout([spec], [4])
    players = [dict(players={p: dolphin.AI() for p in range(1, 5)},
                    stage=melee.Stage.BATTLEFIELD, infinite_time=True) for _ in range(4)]
    completed, marked, scripted = [], 0, np.zeros(4)
    with tempfile.TemporaryDirectory() as directory:
      worker = JaxSimRolloutWorker(agent_kwargs={1: dict(state=state, name='Master Player', batch_steps=4)},
          agent_indices={1: np.arange(layout.num_players)}, dolphin_kwargs=players,
          num_envs=4, rollout_length=80, async_envs=True, inner_batch_size=2,
          layout=layout, scenario_log_dir=directory)
      with worker.run():
        for _ in range(8):
          trajectories, stats = worker.rollout(80)
          trajectory = trajectories[1]
          escape = trajectory.reward_data['practice_escape'][1:]
          forced = trajectory.reward_data['practice_forced'][1:] > 0
          # Scripted inputs carry no policy weight; rows are player-major.
          self.assertTrue(np.all(trajectory.loss_weights.policy[:-1][forced] == 0))
          scripted += forced.reshape(80, 4, 4).sum(axis=(0, 2))
          # Recoverer rows are the first num_envs perspectives.
          marked += int(np.sum(escape[:, :4] == 1))
          self.assertTrue(np.all(escape[:, 4:12] != 1))
          completed.extend(stats['completed_games'])
      self.assertTrue(completed)
      # Beyond the shared input delay, only the recoverer and hogger are scripted.
      self.assertGreater(scripted[0], scripted[3])
      self.assertGreater(scripted[1], scripted[2])
      for row in completed:
        self.assertEqual(row['mode'], 'team_save')
        self.assertIn(row['defender'], TEAM_SAVE_RECOVERERS)
        self.assertLessEqual(row['start_percent'], 120)
      escapes = sum(row['end_reason'] in ('ledge_escape', 'ground_escape', 'air_escape')
                    for row in completed)
      self.assertEqual(marked, escapes)
      for trace in list(Path(directory).glob('*/traces/attempt_*'))[:4]:
        self.assertEqual(verify_trace(trace)['mode'], 'team_save')


  def test_training_launcher_runs_team_save_with_self_play(self):
    from flax import nnx
    from slippi_ai import flag_utils
    from slippi_ai.jax import train_lib
    from slippi_ai.jax.rl import run_lib
    config = tiny_config()
    config.policy.delay = 21
    config.policy.win_probability = False
    policy = make_policy(config)
    saved_config = dataclasses.asdict(config)
    saved_config['value_function'] = {'separate_network_config': False}
    vf = train_lib.value_function_from_config(
        flag_utils.dataclass_from_dict(train_lib.Config, saved_config), nnx.Rngs(0))
    checkpoint = dict(config=saved_config, name_map={'Master Player': 0},
        state=dict(policy=jax_utils.get_module_state(policy), value_function=jax_utils.get_module_state(vf)))
    observed = []
    parent = run_lib.LearnerManager
    test = self

    class InspectManager(parent):
      def __init__(manager, **kwargs):
        super().__init__(**kwargs)
        try:
          trajectories, _ = manager.actor.rollout(80)
          trajectory = trajectories[1]
          forced = trajectory.reward_data['practice_forced'][1:] > 0
          test.assertTrue(forced.any())
          test.assertTrue(np.all(trajectory.loss_weights.policy[:-1][forced] == 0))
          prepared = manager._learner.prepare_rewards(trajectory)
          test.assertTrue(np.isfinite(prepared.rewards).all())
          manager._hidden_state, metrics = manager._learner.ppo(
              [trajectory], manager._hidden_state, step=0)
          test.assertTrue(np.isfinite(float(metrics['post_update']['actor_kl']['mean'])))
          observed.append(True)
        except BaseException:
          manager.actor.stop()
          raise

    scenarios = [Scenario(type='2v2'),
                 Scenario(type='team_save', team_save=TeamSave(recoverers=(1, 7), others=(1, 7)))]
    with tempfile.TemporaryDirectory() as directory:
      cfg = run_lib.Config(teacher='tiny',
          runtime=run_lib.RuntimeConfig(expt_dir=directory, max_step=0),
          actor=run_lib.ActorConfig(use_sim_envs=True, async_envs=True, inner_batch_size=1,
              num_envs=4, rollout_length=80, sim_character_pool='fox,sheik', scenarios=serialize(scenarios)),
          learner=learner.LearnerConfig(learning_rate=0, microbatch_size=1,
              optimizer_burnin_epochs=0, value_burnin_epochs=0,
              reward=reward.RewardConfig(handoff_damage_ratio=0)),
          agent=run_lib.AgentConfig(batch_steps=8, name_allowlist='ALL:Master Player'),
          opponent=run_lib.OpponentConfig(type=run_lib.OpponentType.SELF, train=True))
      with mock.patch.object(run_lib.jax_saving, 'load_state_from_disk', return_value=checkpoint), \
           mock.patch.object(run_lib, 'LearnerManager', InspectManager):
        run_lib.run(cfg)
    self.assertEqual(observed, [True])


if __name__ == '__main__':
  unittest.main()
