import dataclasses
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import melee
import numpy as np

from slippi_ai import dolphin, reward, sim_env, utils
from slippi_ai.evaluators import GameOutcome, Trajectory
from slippi_ai.jax.rl import learner, run_lib
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.scenarios import Scenario, Combo, Capture, parse, serialize
from tests import damage_anneal_test


class ScenarioTest(unittest.TestCase):
  def test_rl_toml_preserves_timing_masks_and_precision(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / 'run.toml'
      path.write_text("""
[config.runtime]
max_policy_updates = 10000
[config.actor]
rollout_length = 84
num_envs = 2
inner_batch_size = 1
[[config.actor.scenarios]]
type = "2v2"
[config.agent.jax]
dtype = "float16"
[config.learner]
policy_dtype = "float16"
teacher_dtype = "float16"
value_dtype = "float16"
[config.animation]
mask_tech_chase = false
mask_ledge = true
[config.opponent]
type = "self"
train = true
[wandb]
mode = "disabled"
""")
      settings, wandb = run_lib.read_run(path)
    cfg = run_lib.config_from_dict(settings)
    self.assertEqual(wandb, dict(mode='disabled'))
    self.assertIsNone(cfg.runtime.max_step)
    self.assertEqual(cfg.runtime.max_policy_updates, 10000)
    self.assertEqual(cfg.actor.rollout_length, 84)
    self.assertFalse(cfg.animation.mask_tech_chase)
    self.assertTrue(cfg.animation.mask_ledge)
    self.assertIs(cfg.opponent.type, run_lib.OpponentType.SELF)
    for dtype in (cfg.agent.jax.dtype, cfg.learner.policy_dtype, cfg.learner.teacher_dtype,
                  cfg.learner.value_dtype):
      self.assertIs(dtype, run_lib.DType('float16'))
    layout = cfg.actor.build_layout(train_opponent=True)
    self.assertEqual(len(layout.agent_indices['main']), 8)

  def test_same_format_groups_keep_identity_and_policy_ownership(self):
    layout = Layout.allocate([
        Scenario(name='singles', weight=2, policies=('main','main')),
        Scenario(name='singles_other_reward', policies=('main','main'), reward={'damage_ratio': .02}),
        Scenario(type='combo', name='frozen', policies=('teacher', 'main', 'main')),
    ], 8, 2)
    self.assertEqual([(g.name, g.num_envs) for g in layout.groups],
                     [('singles', 4), ('singles_other_reward', 2), ('frozen', 2)])
    np.testing.assert_array_equal(layout.scenario_ids, [0]*8 + [1]*4 + [2]*6)
    rows = layout.agent_indices
    np.testing.assert_array_equal(rows['teacher'], [12, 13])
    np.testing.assert_array_equal(rows['main'], [*range(12), *range(14,18)])
    self.assertEqual(parse(serialize(g.scenario for g in layout.groups)),
                     tuple(g.scenario for g in layout.groups))

  def test_capture_links_and_names_are_validated_before_workers(self):
    for scenarios in ([Scenario(), Scenario()],
                      [Scenario(type='2v1', source='missing')],
                      [Scenario(type='2v1', source='2v2'), Scenario(type='2v2')]):
      with self.subTest(scenarios=scenarios), self.assertRaises(ValueError):
        Layout(scenarios, [1]*len(scenarios))
    with self.assertRaises(ValueError):
      Scenario(type='combo', source='2v2')
    with self.assertRaises(ValueError):
      Scenario(type='combo', stocks=4)

  def test_file_config_resolves_to_portable_checkpoint_data(self):
    entries = [dict(type='1v1', name='fox_singles', characters=['fox'], stages=['battlefield']),
               dict(type='combo', combo=dict(defenders=['sheik'], attackers=['fox','sheik'], allow_edgeguard=True))]
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'scenarios.json'
      path.write_text(json.dumps(entries))
      scenarios = parse('@' + str(path))
      saved = serialize(scenarios)
    self.assertEqual(parse(saved), scenarios)
    self.assertEqual(scenarios[0].characters, (melee.Character.FOX.value,))
    self.assertEqual(scenarios[1].combo.attackers, (1, 7))
    self.assertTrue(scenarios[1].combo.allow_edgeguard)
    self.assertFalse(Combo().allow_edgeguard)

  def test_v53_saved_configuration_preserves_counts_roles_and_rewards(self):
    old = dict(actor=dict(use_sim_envs=True, num_envs=3584, inner_batch_size=64,
        async_envs=True, sim_env_mix='1v1:14,2v1:25,2v2:17', sim_combo_practice=True,
        sim_combo_practice_fraction=.88, sim_combo_frozen_defender_fraction=.5,
        sim_endgame_capacity=0, sim_combo_attacker_max_percent=150,
        sim_combo_defender_high_percent_probability=.2, sim_combo_defender_nerfs=True),
        learner=dict(stock_reward_scale=1, shaping_scale=1, win_reward=5,
                     reward=dict(damage_ratio=.0025, handoff_damage_ratio=0)))
    config = run_lib.config_from_dict(old)
    layout = config.actor.build_layout(config.learner.reward, False, True)
    self.assertEqual([(g.name, g.num_envs) for g in layout.groups],
        [('1v1',896), ('combo_frozen',704), ('combo',704), ('2v1',192), ('2v2',1088)])
    self.assertEqual(len(layout.agent_indices['main']), 10240)
    self.assertEqual(len(layout.agent_indices['teacher']), 704)
    self.assertTrue(all(g.scenario.adjudicate_timeouts for g in layout.groups))
    self.assertNotIn('shaping_scale', dataclasses.asdict(config.learner.reward))
    self.assertNotIn('shaping_scale', dataclasses.asdict(config.learner))
    self.assertEqual(config.learner.reward.win_reward, 5)
    self.assertNotIn('stock_reward_scale', dataclasses.asdict(config.learner))
    self.assertEqual(run_lib.config_from_dict(dataclasses.asdict(config)), config)

  def test_native_rewards_follow_scenario_ids_through_batching_and_reordering(self):
    frames = np.zeros((4,3), reward.native_reward.FRAME_DTYPE)
    for port in (0, 2):
      player = frames['players'][..., port]
      player['stocks'] = player['present'] = 1
      player['team'] = port // 2
      player['action'] = 14
    frames['players']['percent'][1:,:,2] = 20
    frames['players']['action'][2:,:,2] = 0
    resets = np.zeros((4,3), bool)
    resets[3] = True  # Independent of the packed input's reset flags.
    terminal = np.zeros((4,3), bool)
    terminal[2:] = True
    ids = np.broadcast_to(np.arange(3, dtype=np.uint32), (4,3))
    trajectory = Trajectory(states=(), name=(), actions=(), rewards=(), is_resetting=resets,
        initial_state=(), delayed_actions=[], reward_data=frames, scenario_id=ids,
        outcome=GameOutcome(np.ones((4,3), np.float32), terminal, np.zeros((4,3),bool)))
    configs = ({}, dict(damage_ratio=.05, stock_scale=.25, win_reward=2),
               dict(stock_scale=0, damage_ratio=0, win_reward=0))
    base = reward.RewardConfig(win_reward=5)
    expected = np.array([[.2, 1, 0], [6, 2.25, 0], [0,0,0]], np.float32)
    actual = learner.update_rewards(trajectory, base, configs)
    np.testing.assert_allclose(actual.rewards, expected)
    parts = [utils.map_nt(lambda x: x[:,i:i+1], trajectory) for i in (2,0,1)]
    combined = Trajectory.batch(parts)
    np.testing.assert_array_equal(combined.scenario_id, ids[:,[2,0,1]])
    np.testing.assert_allclose(learner.update_rewards(combined, base, configs).rewards,
                               expected[:,[2,0,1]])
    agent = damage_anneal_test.DamageAnnealTest().agent(scheduled=False)
    agent._scenario_rewards = configs
    agent.set_live_values({'damage_ratio': .0025})
    current = agent.prepare_rewards(trajectory)
    # Shared live defaults affect unpinned coefficients; explicit scenario
    # settings retain their own objective and terminal reward.
    np.testing.assert_allclose(current.rewards[0], [.05, 1, 0])

  def test_combo_and_captured_endgame_share_workers_without_crossed_resets(self):
    layout = Layout([
        Scenario(type='2v2', name='source', stocks=1, max_frames=-1, capture=Capture(1,32)),
        Scenario(type='2v1', name='captured', source='source', max_frames=20),
        Scenario(type='combo', combo=Combo(defenders=(7,))),
        Scenario(type='1v1', name='singles', stocks=1, max_frames=0),
    ], [1]*4)
    players = [{p:dolphin.AI(melee.Character.FOX) for p in range(1,g.num_players+1)} for g in layout.groups]
    env = sim_env.MultiprocessSimEnvironment(num_envs=4, inner_batch_size=1, players=players,
        layout=layout, stage=[melee.Stage.FINAL_DESTINATION]*4, action_delay=3, frame_buffer_length=16)
    controls = sim_env.neutral_controllers(layout.num_players)
    controls.main_stick.x[3] = 1
    captured = layout.groups[1].player_slice
    seen_warmup = False
    completed = []
    try:
      for _ in range(800):
        env.pop()
        warmup = env.replay_inputs.warmup
        seen_warmup |= bool(warmup[captured].any())
        self.assertFalse(warmup[:captured.start].any())
        self.assertFalse(warmup[captured.stop:].any())
        completed.extend(env.pop_completed_games())
        env.push(controls)
      env.pop()
      completed.extend(env.pop_completed_games())
      self.assertGreater(env.endgame_banks['source'].stats()['admitted'], 0)
      self.assertGreater(env.endgame_banks['source'].stats()['drawn'], 0)
      self.assertTrue(seen_warmup)
      self.assertTrue({'combo','singles'} <= {game['scenario'] for game in completed})
    finally:
      env.stop()

  def test_launcher_uses_one_layout_and_keeps_teacher_rows_out_of_learning(self):
    from flax import nnx
    from slippi_ai import flag_utils
    from slippi_ai.jax import jax_utils, train_lib
    from tests.imitation_jax_test import tiny_config, make_policy
    config = tiny_config()
    config.policy.delay = 21
    config.policy.win_probability = False
    policy = make_policy(config)
    saved_config = dataclasses.asdict(config)
    saved_config['value_function'] = {'separate_network_config': False}
    vf = train_lib.value_function_from_config(
        flag_utils.dataclass_from_dict(train_lib.Config, saved_config), nnx.Rngs(0))
    checkpoint = dict(config=saved_config, name_map={'Master Player':0, 'Cody':1},
        state=dict(policy=jax_utils.get_module_state(policy), value_function=jax_utils.get_module_state(vf)))
    observed = []
    parent = run_lib.LearnerManager

    class InspectManager(parent):
      def __init__(manager, **kwargs):
        super().__init__(**kwargs)
        try:
          self.assertIs(manager.actor.layout, kwargs['layout'])
          self.assertIs(manager.actor._env.layout, kwargs['layout'])
          trajectories, _ = manager.actor.rollout(80)
          prepared = manager._learner.prepare_rewards(trajectories[1])
          self.assertEqual(prepared.rewards.shape, (80, 11))
          self.assertEqual(trajectories[3].is_resetting.shape, (81, 1))
          self.assertTrue(np.isfinite(prepared.rewards).all())
          self.assertEqual(set(prepared.scenario_id[0]), {0,1,2,3})
          with mock.patch.object(reward.native_reward, 'compute', wraps=reward.native_reward.compute) as compute:
            manager._hidden_state, metrics = manager._learner.ppo(
                [trajectories[1]], manager._hidden_state, step=0)
          self.assertEqual(compute.call_count, 1)
          self.assertTrue(np.isfinite(float(metrics['post_update']['actor_kl']['mean'])))
          observed.append(True)
        except BaseException:
          manager.actor.stop()
          raise

    scenarios = [Scenario(), Scenario(type='2v2'),
        Scenario(type='combo', name='frozen', policies=('teacher','main','main'),
                 combo=Combo(defenders=(7,))),
        Scenario(type='combo', combo=Combo(defenders=(7,)))]
    with tempfile.TemporaryDirectory() as directory:
      cfg = run_lib.Config(teacher='tiny',
          runtime=run_lib.RuntimeConfig(expt_dir=directory, max_step=0),
          actor=run_lib.ActorConfig(use_sim_envs=True, async_envs=True, inner_batch_size=1,
              num_envs=4, rollout_length=80, sim_character_pool='fox,sheik', scenarios=serialize(scenarios)),
          learner=learner.LearnerConfig(learning_rate=0, microbatch_size=1,
              optimizer_burnin_epochs=0, value_burnin_epochs=0,
              reward=reward.RewardConfig(handoff_damage_ratio=0)),
          agent=run_lib.AgentConfig(batch_steps=8, name_allowlist='ALL:Master Player,Cody'),
          opponent=run_lib.OpponentConfig(type=run_lib.OpponentType.SELF, train=True))
      with mock.patch.object(run_lib.jax_saving, 'load_state_from_disk', return_value=checkpoint), \
           mock.patch.object(run_lib, 'LearnerManager', InspectManager):
        run_lib.run(cfg)
      self.assertTrue((Path(directory)/'latest.pkl').exists())
    self.assertEqual(observed, [True])


if __name__ == '__main__':
  unittest.main()
