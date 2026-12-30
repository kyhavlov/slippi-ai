"""Opponent routing, recurrent state and snapshot lifetime in frameskip RL."""

import dataclasses
import pickle
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import melee
import numpy as np

from slippi_ai import data, dolphin, eval_lib
from slippi_ai.jax.rl import opponent_pool, run_lib
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.scenarios import Scenario
from tests.frameskip_test import frameskip_config
from tests.imitation_jax_test import make_policy
from tests.sim_matchmaking_test import rules


class OpponentPoolTest(unittest.TestCase):

  def test_new_pool_only_on_explicit_pre_policy_fork(self):
    before = {'state': {'policy_optimizer': {'step': np.uint32(0)}}}
    trained = {'state': {'policy_optimizer': {'step': np.uint32(1)}}}
    validate = run_lib._validate_pool_restore
    validate(0, 2000, before, in_place=False)
    validate(2000, 2000, trained, in_place=True)
    for old, new, state, in_place in (
        (0, 2000, before, True), (0, 2000, trained, False),
        (0, 2000, dict(before, opponent_pool={}), False),
        (1000, 2000, before, False), (1000, 0, trained, False)):
      with self.assertRaisesRegex(ValueError, 'pool schedule'):
        validate(old, new, state, in_place=in_place)

  def test_interval_change_keeps_ages_across_restarts(self):
    saved = dict(interval=2000, updates=[0, 38000, 40000, 36000],
                 snapshots={s: s for s in (36000, 38000, 40000)})
    run_lib._validate_pool_restore(2000, 5000, {'opponent_pool': saved}, in_place=True)
    pool = opponent_pool.OpponentPool(5000, 19, 40177, saved)
    self.assertEqual(pool.updates, saved['updates'])
    for t, ages in ((42000, saved['updates']), (45000, [0, 38000, 40000, 45000]),
                    (50000, [0, 50000, 40000, 45000]), (55000, [0, 50000, 55000, 45000])):
      pool.slots = pool.updates.copy()
      pool.pending = np.zeros((4, 1), bool)
      pool._copy = lambda x: x
      pool.advance(t, lambda to_numpy: t)
      self.assertEqual(pool.updates, ages)
      pool = opponent_pool.OpponentPool(5000, 19, t, pool.checkpoint())
      self.assertEqual(pool.updates, ages)
    with self.assertRaises(ValueError):
      opponent_pool.OpponentPool(5000, 19, 40177, dict(saved, snapshots={}))
    with self.assertRaises(ValueError):
      opponent_pool.OpponentPool(5000, 19, 42000, saved)

  def test_training_layout(self):
    specs = []
    counts = []
    for name, seats, live, frozen in (
        ('1v1', 2, 820, 204), ('2v2', 4, 1120, 284), ('combo', 3, 240, 60),
        ('edgeguard_1v1', 2, 118, 30), ('edgeguard_2v1', 3, 118, 30),
        ('armada', 2, 8, 2), ('marth', 2, 8, 2)):
      spec = dict(type=name, name=name)
      if name in ('armada', 'marth'):
        spec.update(type='replay_1v1', tasks=('armada_shine' if name == 'armada' else 'marth_gimp',),
                    bank='practice.zip')
      specs.append(Scenario(**spec, policies=('main',) * seats, live_armada_defender=name=='armada'))
      roles = ('teacher' if name == 'armada' else 'opponent',) + ('main',) * (seats - 1)
      if seats == 4:
        roles = ('main', 'opponent', 'opponent', 'main')
      specs.append(dataclasses.replace(specs[-1], name=name+'_pool', policies=roles,
                                       live_armada_defender=False))
      counts.extend((live, frozen))

    layout = Layout(specs, counts)
    frozen = opponent_pool.frozen_rows(layout)
    trained = layout.agent_indices['main']
    self.assertEqual(len(trained), 3 * 2816)
    self.assertEqual(len(frozen), 4 * 224)
    np.testing.assert_array_equal(np.sort(np.r_[trained, frozen]), np.arange(layout.num_players))
    self.assertTrue(set(layout.agent_indices['teacher']) <= set(frozen[:224]))
    for slot in frozen.reshape(4, -1):
      rows = slot[layout.scenario_ids[slot] == 3]
      envs, players = np.unique(layout.env_indices[rows], return_counts=True)
      self.assertEqual(len(envs), 71)
      np.testing.assert_array_equal(players, 2)
    bad = Scenario(type='2v2', policies=('opponent', 'main', 'opponent', 'main'))
    with self.assertRaisesRegex(ValueError, 'whole team'):
      opponent_pool.frozen_rows(Layout([bad], [4]))
    with self.assertRaisesRegex(ValueError, 'equal'):
      opponent_pool.frozen_rows(Layout([Scenario(type='1v1')], [3]))

  def test_disabled_and_conflicting_schedules(self):
    cfg = run_lib.Config()
    self.assertEqual(cfg.opponent.pool_interval, 0)
    cfg.actor.use_sim_envs = cfg.actor.async_envs = True
    cfg.opponent.type = run_lib.OpponentType.SELF
    cfg.opponent.pool_interval = 1000
    opponent_pool.validate(cfg)
    cfg.learner.ppo.num_epochs = 2
    with self.assertRaisesRegex(ValueError, 'one PPO epoch'):
      opponent_pool.validate(cfg)
    cfg.learner.ppo.num_epochs = 1
    cfg.opponent.update_interval = 10
    with self.assertRaises(ValueError):
      opponent_pool.validate(cfg)
    cfg.opponent.update_interval = None
    cfg.opponent.train = True
    with self.assertRaises(ValueError):
      opponent_pool.validate(cfg)

  def test_learner_only_rollout_matches_full_batch(self):
    config = frameskip_config()
    config.max_names = 5
    config.policy.teammate_name_conditioning = True
    name_map = dict(zip(('Master Player', 'Cody', 'Dragunov', 'Darkatma', 'Ralph'), range(5)))
    state = dict(config=dataclasses.asdict(config), name_map=name_map,
                 state=dict(policy=make_policy(config).get_state()))
    scenarios = [
        Scenario(type='2v2', name='frozen', max_frames=43,
                 policies=('main', 'opponent', 'opponent', 'main')),
        Scenario(type='2v2', name='self', max_frames=41, policies=('main',) * 4)]
    layout = Layout(scenarios, [4, 2])
    rows = {1: layout.agent_indices['main'], 2: opponent_pool.frozen_rows(layout)}

    def collect(learner_only):
      worker = JaxSimRolloutWorker(
          agent_kwargs={1: dict(state=state, name='Master Player'),
                        2: dict(state=state, name='Master Player',
                                opponent_pool=opponent_pool.OpponentPool(1000, 42))},
          agent_indices=rows, layout=layout, num_envs=6,
          dolphin_kwargs=dict(players={p: dolphin.AI() for p in range(1, 5)},
                              stage=melee.Stage.BATTLEFIELD, infinite_time=False),
          async_envs=True, inner_batch_size=2, rollout_length=48, matchmaking=rules(),
          collect_policy_chunks=True, copy_data=not learner_only,
          learner_port=1 if learner_only else None)
      batches = []
      saw_reset = np.zeros(len(rows[1]), bool)
      with worker.run():
        for _ in range(4):
          trajectories, _ = worker.rollout(48)
          self.assertEqual(set(trajectories), {1} if learner_only else {1, 2})
          tr = trajectories[1]
          saw_reset |= tr.is_resetting[1:].any(axis=0)
          batches.append([np.array(x, copy=True) for x in jax.tree.leaves(tr)])
      self.assertTrue(saw_reset.all())
      return batches

    for full, packed in zip(collect(False), collect(True), strict=True):
      for reference, actual in zip(full, packed, strict=True):
        np.testing.assert_array_equal(reference, actual)

  def test_slot_handoff_and_resume(self):
    config = frameskip_config()
    config.max_names = 2
    policy = make_policy(config)
    initial = policy.get_state()
    def agent(pool):
      return eval_lib.build_delayed_agent(
          state=dict(config=dataclasses.asdict(config), state=dict(policy=initial),
                     name_map={'Cody': 0, 'Mixed': 1}),
          batch_size=8, console_delay=0, name=['Cody', 'Mixed'] * 4,
          opponent_pool=pool)

    # Compare each independent two-seat policy with the vectorized eight-seat
    # policy. Retiring and incoming weights share RNGs, never player states.
    pool = opponent_pool.OpponentPool(1000, 123)
    actor = agent(pool)
    basic = actor._agent
    game = policy.network.dummy((8,)).state
    game = game._replace(stage=np.arange(8, dtype=np.uint8)+1)
    old = policy.get_state(to_numpy=False)
    changed = jax.tree.map(lambda x: x * .25, old)
    graph = nnx.graphdef(policy)

    @jax.jit
    def single(params, key, frames, prev, names, carry, reset):
      p = nnx.merge(graph, params)
      x = data.StateAction(state=frames, action=prev, name=names)
      return p.sample(nnx.Rngs(key), x, carry, reset, temperature=1.)

    def check_decision():
      reset = np.zeros(8, bool)
      block = basic._prev_controller
      hidden = basic.hidden_state()
      resetting = basic._reset_slots > 0
      # The mid-chunk reset must get the neutral prior block.
      previous = jax.tree.map(lambda x, n: jnp.where(resetting[None, :], n, x),
                              block, basic._neutral_block)
      encoded = policy.network.encode_game(game)
      outputs = [basic.step_device(game, reset) for _ in range(6)]
      keys = jax.random.split(jax.random.fold_in(jax.random.key(123), pool.draw), 4)
      for s in range(4):
        pair = slice(2*s, 2*s+2)
        take = lambda tree: jax.tree.map(lambda x: x[pair], tree)
        pred = {}
        for i in range(2):
          updated = pool.updates[s] and not pool.pending[s, i]
          if updated not in pred:
            pred[updated] = single(changed if updated else old, keys[s], take(encoded),
                jax.tree.map(lambda x: x[:, pair], previous), basic.name_code[pair],
                take(hidden), resetting[pair])
          expected, memory = pred[updated]
          for x, y in zip(jax.tree.leaves((outputs, basic.hidden_state())),
                          jax.tree.leaves((expected, memory)), strict=True):
            np.testing.assert_allclose(x[2*s+i], y[i], rtol=1e-5, atol=2e-6)

    check_decision()
    pool.advance(999, policy.get_state)
    self.assertEqual(pool.updates, [0, 0, 0, 0])
    policy.set_state(changed)
    pool.advance(1000, policy.get_state)
    policy.set_state(old)
    pool.advance(1000, policy.get_state)
    self.assertEqual(pool.updates, [0, 1000, 0, 0])
    for t in range(6):
      basic.step_device(game, (np.arange(8) == 2) & (t == 3))
    check_decision()
    self.assertEqual(pool.pending.sum(), 1)
    self.assertTrue(pool.pending[1, 1])
    saved = pickle.loads(pickle.dumps(pool.checkpoint()))
    restored = opponent_pool.OpponentPool(1000, 123, accepted=1022, saved=saved)
    agent(restored)
    self.assertFalse(restored.retiring)
    self.assertEqual(restored.updates, pool.updates)
    jax.tree.map(np.testing.assert_array_equal, restored.slots[1], changed)
    jax.tree.map(np.testing.assert_array_equal, restored.slots[0], old)
    with self.assertRaisesRegex(ValueError, 'Missing'):
      opponent_pool.OpponentPool(1000, 123, accepted=1022)
    for step in (2000, 3000, 4000):
      restored.advance(step, policy.get_state)
    self.assertEqual(restored.updates, [0, 4000, 2000, 3000])
    jax.tree.map(np.testing.assert_array_equal, restored.slots[0], old)


if __name__ == '__main__':
  unittest.main()
