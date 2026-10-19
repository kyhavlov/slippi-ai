import dataclasses
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import melee
import numpy as np

from slippi_ai import dolphin
from slippi_ai.jax import jax_utils, value_function
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env.scenarios import Scenario, Edgeguard, parse, serialize
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from slippi_ai.sim_env.practice import verify_trace
from tests.imitation_jax_test import tiny_config, make_policy


class EdgeguardTest(unittest.TestCase):
  def test_formats_and_configuration_round_trip(self):
    specs = [Scenario(type='edgeguard_1v1'), Scenario(type='edgeguard_2v1')]
    self.assertEqual(parse(serialize(specs)), tuple(specs))
    self.assertEqual([s.num_players for s in specs], [2, 3])
    self.assertEqual([s.stocks for s in specs], [4, 1])
    self.assertEqual(Scenario(type='edgeguard_1v1', stocks=1).stocks, 1)
    self.assertEqual(Scenario(type='edgeguard_2v1', stocks=4).stocks, 1)
    self.assertTrue(all(s.replay_inputs for s in specs))
    self.assertEqual(specs[0].policies, ('opponent', 'main'))
    self.assertEqual(specs[1].policies, ('opponent', 'main', 'main'))
    for kwargs in (dict(type='edgeguard_2v1', stages=(melee.Stage.FOUNTAIN_OF_DREAMS.value,)),
                   dict(type='1v1', edgeguard=Edgeguard())):
      with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
        Scenario(**kwargs)
    with self.assertRaises(ValueError):
      Edgeguard(start='unknown')

  def test_mixed_edgeguards_use_delayed_actions_ppo_masks_and_exact_traces(self):
    config = tiny_config()
    config.policy.delay = 21
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), name_map={'Master Player': 0},
                 state=dict(policy=jax_utils.get_module_state(policy)))
    checker = learner.Learner(learner.LearnerConfig(learning_rate=0),
        make_policy(config), make_policy(config), value_function.FakeValueFunction())
    specs = [Scenario(type='edgeguard_1v1', policies=('main', 'main'),
                      edgeguard=Edgeguard(defenders=(1,), attackers=(18,), start='throw')),
             Scenario(type='edgeguard_2v1', policies=('main',)*3,
                      edgeguard=Edgeguard(defenders=(22,), attackers=(7,), start='fall')),
             Scenario(type='combo', policies=('main',)*3)]
    layout = Layout(specs, [2]*3)
    players = [dict(players={p:dolphin.AI() for p in range(1,g.num_players+1)},
                    stage=melee.Stage.FINAL_DESTINATION, infinite_time=False)
               for g in layout.groups for _ in range(g.num_envs)]
    with tempfile.TemporaryDirectory() as directory:
      worker = JaxSimRolloutWorker(agent_kwargs={1:dict(state=state, name='Master Player', batch_steps=4)},
          agent_indices={1:np.arange(layout.num_players)}, dolphin_kwargs=players,
          num_envs=6, rollout_length=80, async_envs=True, inner_batch_size=2,
          layout=layout, scenario_log_dir=directory, max_game_frames=180)
      seen = set()
      completed = []
      saw_terminal = False
      with worker.run():
        for _ in range(5):
          trajectories, stats = worker.rollout(80)
          trajectory = learner.update_rewards(trajectories[1], checker._config.reward)
          teacher_logits, _ = checker.unroll_teacher(
              trajectory, jax.tree.map(jnp.copy, trajectory.initial_state))
          _, losses = checker.ppo_loss(checker.policy, jnp.ones((80,layout.num_players)), teacher_logits, trajectory)
          self.assertLess(float(np.max(np.abs(losses['actor_kl']))), 1e-6)
          self.assertTrue(np.isfinite(losses['total_loss']).all())
          ended = trajectory.outcome.terminal
          own_alive = (trajectory.states.p0.stocks_left > 0) | (trajectory.states.p1.stocks_left > 0)
          enemy_alive = (trajectory.states.p2.stocks_left > 0) | (trajectory.states.p3.stocks_left > 0)
          self.assertFalse(np.any(ended & own_alive & enemy_alive))
          self.assertFalse(np.any(ended & trajectory.outcome.truncated))
          self.assertFalse(np.any(ended & trajectory.is_resetting))
          saw_terminal |= bool(ended.any())
          seen.update(row['scenario'] for row in stats['completed_games'])
          completed.extend(stats['completed_games'])
      edgeguards = [row for row in completed if row['mode'] == 'edgeguard']
      combos = [row for row in completed if row['mode'] == 'combo_practice']
      for rows, summary, interval in (
          (edgeguards, worker.edgeguard_summary(), worker.edgeguard_interval()),
          (combos, worker.combo_summary(), worker.combo_interval())):
        self.assertEqual(summary['all']['attempts'], len(rows))
        self.assertEqual(interval, summary)
        self.assertAlmostEqual(summary['all']['ko_rate'], np.mean([r['ko'] for r in rows]))
        self.assertAlmostEqual(summary['all']['added_damage'], np.mean([r['added_damage'] for r in rows]))
        self.assertEqual(summary['defender_policy/learning']['attempts'], len(rows))
      self.assertEqual(worker.edgeguard_interval()['all'], {'attempts': 0})
      self.assertEqual(worker.combo_interval()['all'], {'attempts': 0})
      self.assertEqual(seen, {s.name for s in specs})
      self.assertTrue(saw_terminal)
      traces = list(Path(directory).glob('*/traces/attempt_*'))
      self.assertGreaterEqual(len(traces), 3)
      for trace in traces:
        info = verify_trace(trace)
        self.assertIn(info['num_players'], (2, 3))
        if info['mode'] == 'edgeguard':
          self.assertTrue(np.isfinite(info['closest_ledge_distance']))
          self.assertGreaterEqual(info['damage_after_launch'], 0)
          self.assertIsInstance(info['reached_ledge_region'], bool)
        else:
          self.assertNotIn('reached_ledge_region', info)
        if info['start'] == 'fall':
          with np.load(trace/'frames.npz') as frames:
            np.testing.assert_allclose(
                frames['executed']['players'][:21, 0]['main_stick_x'],
                .5 + info['startup_stick_x'] / 160)


if __name__ == '__main__':
  unittest.main()
