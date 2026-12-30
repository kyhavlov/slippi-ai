import dataclasses
import pickle
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import melee
from melee_sim import dtypes
import numpy as np

from slippi_ai import dolphin, flag_utils, reward, sim_env, utils
from slippi_ai.evaluators import GameOutcome, Trajectory
from slippi_ai.jax import agents, jax_utils, saving, train_lib, value_function
from slippi_ai.jax.rl import learner
from slippi_ai.jax.match_rules_migration import migrate
from slippi_ai.jax.value_function import combat_returns
from slippi_ai.match_rules import MatchRulesTracker, MATCH_FRAMES
from slippi_ai.sim_env.observations import timeout_winners, write_outcomes, OUTCOME_DTYPE, TEAM_IDS
from slippi_ai.sim_env.scenarios import Scenario
from slippi_db.parse_libmelee import get_game
from tests.imitation_jax_test import tiny_config, make_policy


class MatchRulesTest(unittest.TestCase):
  def frame(self, frame, catching=()):
    game = melee.GameState()
    game.frame = frame
    game.stage = melee.Stage.FINAL_DESTINATION
    for port in range(1, 5):
      player = melee.PlayerState()
      player.character = melee.Character.FOX
      player.stock = 4
      player.action = melee.Action.EDGE_CATCHING if port in catching else melee.Action.STANDING
      game.players[port] = player
    return game

  def test_libmelee_counts_entries_rollbacks_duplicates_and_new_games(self):
    tracker = MatchRulesTracker()
    for frame, catching in [(0, ()), (1, (2,)), (2, (2,)), (3, ()), (4, (2,))]:
      game = self.frame(frame, catching)
      tracker.update(game)
    self.assertEqual(int(game.custom['ledge_grabs'][1]), 2)
    tracker.update(game)
    self.assertEqual(int(game.custom['ledge_grabs'][1]), 2)
    correction = self.frame(4)
    tracker.update(correction)
    self.assertEqual(int(correction.custom['ledge_grabs'][1]), 1)
    dead = self.frame(5)
    dead.players[2].stock = 0
    tracker.update(dead)
    self.assertEqual(int(dead.custom['ledge_grabs'][1]), 1)
    beginning = self.frame(-123)
    tracker.update(beginning)
    np.testing.assert_array_equal(beginning.custom['ledge_grabs'], 0)
    self.assertEqual(beginning.custom['match_time'], 0)
    final = self.frame(MATCH_FRAMES)
    tracker.update(final)
    self.assertEqual(final.custom['match_time'], 1)
    MatchRulesTracker(None).update(final)
    self.assertEqual(final.custom['match_time'], -1)

  def test_libmelee_perspectives_preserve_eliminated_ledge_usage(self):
    game = self.frame(7200)
    game.custom['ledge_grabs'] = np.array([0, 60, 61, 15], np.uint32)
    game.custom['match_time'] = .25
    del game.players[3]
    parsed = get_game(game, ports=(4, 3, 1, 2), legacy_observation_compat=False)
    self.assertEqual(parsed.match_time, .25)
    np.testing.assert_allclose([p.ledge_remaining for p in parsed[:4]], [.75, 0, 1, 0])
    self.assertEqual([bool(p.ledge_exceeded) for p in parsed[:4]], [False, True, False, False])
    self.assertTrue(parsed.p1.is_dead)
    game.custom['ledge_grabs'][2] = 0
    parsed = get_game(game, ports=(4, 3, 1, 2), legacy_observation_compat=False)
    self.assertEqual(parsed.p1.ledge_remaining, 1)
    self.assertFalse(parsed.p1.ledge_exceeded)

  def test_lgl_precedes_timeout_standings_and_both_exceeded_cancel(self):
    for count in (2, 3, 4):
      with self.subTest(players=count):
        frame = np.zeros(4, dtypes.gamestate_dtype())
        frame['slots']['source_player'] = 255
        for p, team in enumerate(TEAM_IDS[count]):
          frame['slots'][:, p]['source_player'] = p
          frame['slots'][:, p]['stocks'] = 4 if team == 0 else 1
        # 2v1's two-survivor rule makes team 1 the base winner.
        base = 1 if count == 3 else 0
        offender = next(p for p, team in enumerate(TEAM_IDS[count]) if team == base)
        other = next(p for p, team in enumerate(TEAM_IDS[count]) if team != base)
        frame['slots'][0, offender]['ledge_grabs'] = 60
        frame['slots'][1:, offender]['ledge_grabs'] = 61
        frame['slots'][2, other]['ledge_grabs'] = 61
        if count == 4:
          frame['slots'][3, offender]['stocks'] = 0
        np.testing.assert_array_equal(timeout_winners(frame, count), [base, 1-base, base, 1-base])

  def test_draw_is_terminal_zero_reward_without_bootstrap(self):
    frame = np.zeros(1, dtypes.gamestate_dtype())
    frame['slots']['source_player'] = [0, 1, 255, 255]
    terminal = np.zeros(1, dtypes.terminal_dtype())
    terminal['done'] = terminal['match_ended'] = True
    output = np.zeros(2, OUTCOME_DTYPE)
    write_outcomes(frame, terminal, [False], output, 2, slice(None), True)
    np.testing.assert_array_equal(output['result'], .5)
    self.assertTrue(output['terminal'].all())
    self.assertFalse(output['truncated'].any())
    rewards = reward.native_reward.compute(np.zeros((2, 2), reward.native_reward.FRAME_DTYPE),
        stock_scale=0, damage_ratio=0, win_reward=5,
        results=np.tile(output['result'], (2, 1)), terminal=np.array([[False]*2, [True]*2]))
    np.testing.assert_array_equal(rewards, 0)
    outcome = GameOutcome(np.full((2, 2), .5), np.array([[False]*2, [True]*2]), np.zeros((2, 2), bool))
    np.testing.assert_array_equal(combat_returns(jnp.asarray(rewards), jnp.ones((1, 2)),
        jnp.full((2, 2), 999.), outcome), 0)

  def test_native_drill_clock_is_randomized_and_saved(self):
    for kind, count in [('combo', 3), ('edgeguard_1v1', 2), ('edgeguard_2v1', 3)]:
      with self.subTest(kind=kind):
        env = sim_env.SimBatchedEnvironment(16,
            {p: dolphin.AI(melee.Character.FOX) for p in range(1, count + 1)},
            scenario=Scenario(type=kind))
        try:
          frame = env._env.current_frame
          self.assertTrue(((frame['match_time'] >= .125) & (frame['match_time'] <= .5)).all())
          self.assertGreater(np.ptp(frame['match_time']), .1)
          np.testing.assert_array_equal(frame['slots']['ledge_grabs'], 0)
          saved = env._env.save(0)
          original = frame[0].copy()
          env.advance({p: sim_env.neutral_controllers(16) for p in range(1, count + 1)})
          env._env.restore(0, saved)
          env._env.observe()
          np.testing.assert_array_equal(env._env.current_frame[0], original)
        finally:
          env.stop()

  def test_migration_preserves_actor_and_critic_with_opponent_pooling(self):
    self.check_migration(tiny_config())

  def test_migration_preserves_chunked_actor_and_single_frame_critic(self):
    config = tiny_config()
    config.policy.delay = 18
    config.policy.frame_skip = 6
    config.controller_head['name'] = 'autoregressive'
    component = config.controller_head['autoregressive']['component']
    component['name'] = 'tx_like'
    component['tx_like'].update(hidden_size=8, layer_norm='nnx', gelu_approximate=True)
    config.embed.controller.type = 'custom_v1'
    config.embed.player.with_timing = True
    config.embed.player.with_status = True
    config.embed.player.with_stored_fighter_state = True
    config.embed.player.with_speeds = True
    config.embed.player.legacy_jumps_left = False
    config.embed.with_randall_phase = False
    config.embed.with_randall_xy = True
    config.embed.with_fod = True
    config.embed.items.type = 'mlp'
    config.embed.items.with_motion = True
    self.check_migration(config)

  def check_migration(self, config):
    config.policy.win_probability = False
    config.policy.opponent_pooling.enabled = True
    config.policy.opponent_pooling.mode = 'process_set'
    config.policy.opponent_pooling.k = 4
    original = dataclasses.asdict(config)
    original['value_function'] = dict(separate_network_config=False,
        opponent_pooling=dataclasses.asdict(config.policy.opponent_pooling))
    old_actor = make_policy(config)
    old_critic = train_lib.value_function_from_config(
        flag_utils.dataclass_from_dict(train_lib.Config, original), nnx.Rngs(5))
    old = dict(config=original, name_map={'test': 0}, state=dict(
        policy=jax_utils.get_module_state(old_actor), value_function=jax_utils.get_module_state(old_critic)))
    new = pickle.loads(pickle.dumps(migrate(old)))
    new_actor = saving.load_policy_from_state(new)
    new_critic = train_lib.value_function_from_config(
        flag_utils.dataclass_from_dict(train_lib.Config, new['config']), nnx.Rngs(8))
    jax_utils.set_module_state(new_critic, new['state']['value_function'])
    for previous, migrated in [(old_actor, new_actor), (old_critic, new_critic)]:
      inputs = migrated.network.dummy((5, 4))
      rng = np.random.default_rng(42)
      for player in inputs.state[:4]:
        player.percent[:] = rng.integers(0, 150, player.percent.shape)
        player.x[:] = rng.uniform(-100, 100, player.x.shape)
        player.ledge_remaining[:] = rng.uniform(0, 1, player.ledge_remaining.shape)
        player.ledge_exceeded[:] = rng.integers(0, 2, player.ledge_exceeded.shape)
      inputs.state.match_time[:] = rng.uniform(0, 1, inputs.state.match_time.shape)
      resets = np.zeros((5, 4), bool)
      state = previous.network.initial_state(4, nnx.Rngs(0))
      expected = previous.network.unroll(inputs, resets, state)
      actual = migrated.network.unroll(inputs, resets, state)
      jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5), expected, actual)

  def test_character_kl_uses_decision_frame_and_preserves_raw_metrics(self):
    config = tiny_config()
    config.policy.win_probability = False
    policy = make_policy(config)
    actor = agents.BasicAgent(nnx.clone(policy), 8, 0, seed=3)
    states = policy.network.dummy((13, 8)).state
    chars = np.array([1, 22, 7, 18, 2, 9, 15, 14], np.uint8)
    states.p0.character[:] = np.stack([np.roll(chars, t) for t in range(13)])
    resets = np.zeros((13, 8), bool)
    resets[0] = True
    initial = actor.hidden_state()
    samples = actor.multi_step_encoded((policy.encode_game(states), resets))
    physical = [actor.dummy_sample_outputs((8,))] * 3 + samples
    trajectory = Trajectory(states=policy.encode_game(states), name=np.zeros((13, 8), np.int32),
        actions=utils.map_nt(lambda *x: np.stack(x), *physical[:13]),
        rewards=np.zeros((12, 8), np.float32), is_resetting=resets, initial_state=initial,
        delayed_actions=physical[13:15])
    teacher = utils.map_nt(lambda *x: np.stack(x), *[s.logits for s in samples[:12]])
    teacher = jax.tree.map(lambda x: x * 2, teacher)
    factors = dict(fox=2, yoshi=.5, marth=.5, jigglypuff=.5, peach=.5)
    plain = learner.Learner(learner.LearnerConfig(kl_teacher_weight=.1,
        character_kl_multipliers={}), policy, nnx.clone(policy), value_function.FakeValueFunction())
    scaled = learner.Learner(learner.LearnerConfig(kl_teacher_weight=.1,
        character_kl_multipliers=factors), nnx.clone(policy), nnx.clone(policy), value_function.FakeValueFunction())
    advantages = np.zeros((12, 8), np.float32)
    _, reference = plain.ppo_loss(plain.policy, advantages, teacher, trajectory)
    _, actual = scaled.ppo_loss(scaled.policy, advantages, teacher, trajectory)
    expected = np.asarray(scaled._character_kl)[states.p0.character[:10]]
    np.testing.assert_allclose(actual['total_loss'], reference['total_loss'] * expected, atol=1e-7)
    np.testing.assert_array_equal(actual['teacher_kl'], reference['teacher_kl'])
    self.assertGreater(float(np.max(reference['teacher_kl'])), 0)


if __name__ == '__main__':
  unittest.main()
