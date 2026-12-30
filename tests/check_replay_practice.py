"""Exercise actual replay-backed resets and 18/6 policy scoring on a supplied bank."""

import argparse
import dataclasses

import jax
import melee
import numpy as np
from flax import nnx
from slippi_ai import dolphin
from slippi_ai.jax import value_function
from slippi_ai.jax.rl import learner
from slippi_ai.sim_env.experimental import needles
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from slippi_ai.sim_env.layout import Layout
from slippi_ai.sim_env.matchmaking import Matchmaking
from slippi_ai.sim_env.replay_bank import Bank
from slippi_ai.sim_env.replay_scores import SINGLES, DOUBLES
from slippi_ai.sim_env.scenarios import Scenario
from tests.frameskip_test import frameskip_config
from tests.imitation_jax_test import make_policy


def check(bank):
  spec = [Scenario(type='1v1', weight=7, policies=('main', 'main'))]
  available = {r['name'] for r in Bank.list_starts(bank) if r['partition'] == 'practice'}
  for k in (*SINGLES, *DOUBLES):
    if k not in available:
      continue
    roles = ('teacher', 'main') if k in SINGLES else ('teacher', 'main', 'main', 'teacher')
    spec.append(
      Scenario(
        name=k,
        type='replay_1v1' if k in SINGLES else 'replay_2v2',
        policies=roles,
        bank=bank,
        tasks=(k,),
        weight=4,
      )
    )
  layout = Layout.allocate(spec, 7 + 4 * (len(spec) - 1), 5)
  main = layout.agent_indices['main']
  batch = len(main)
  chars = tuple(melee.Character(k) for k in (1, 22, 2, 7, 9, 14, 15, 18, 17, 5))
  names = ('Mixed', 'Cody')
  match = Matchmaking.build(chars, ('ALL:Mixed,FOX:Cody',) * 2, (names,) * 2)
  config = frameskip_config()
  config.max_names = 2
  config.observation.animation.mask_tech_chase = False
  policy = make_policy(config)
  state = dict(
    config=dataclasses.asdict(config),
    name_map={'Mixed': 0, 'Cody': 1},
    state=dict(policy=policy.get_state()),
  )
  checker = learner.Learner(
    learner.LearnerConfig(
      learning_rate=1e-5,
      optimizer_burnin_epochs=0,
      value_burnin_epochs=0,
      microbatch_size=batch,
      ppo=learner.PPOConfig(num_epochs=1, beta=0.3, exact_first_update=True),
    ),
    nnx.clone(policy),
    nnx.clone(policy),
    value_function.ValueFunction(nnx.Rngs(11), config.network, config.max_names, config.embed),
  )
  length = 84
  games = []
  for g in layout.groups:
    games.extend(
      dict(
        players={p + 1: dolphin.AI() for p in range(g.num_players)},
        stage=melee.Stage.BATTLEFIELD,
        infinite_time=False,
      )
      for _ in range(g.num_envs)
    )
  worker = JaxSimRolloutWorker(
    agent_kwargs={p: dict(state=state, name='Mixed') for p in (1, 3)},
    agent_indices={1: main, 3: layout.agent_indices['teacher']},
    dolphin_kwargs=games,
    num_envs=len(games),
    rollout_length=length,
    layout=layout,
    matchmaking={g.name: match for g in layout.groups},
    collect_policy_chunks=True,
    async_envs=True,
    inner_batch_size=5,
  )
  teacher = checker.initial_state(batch).teacher
  float_rows = np.array([layout.groups[i].name == needles.FLOAT for i in layout.scenario_ids[main]])
  first_live = np.where(float_rows, needles.FLOAT_PREFIX, 54)
  float_phases = set()
  interrupted = np.zeros_like(float_rows)
  previous_terminal = np.zeros_like(float_rows)
  exceptions = 0
  phase = set()
  resets = changes = 0
  last = {}
  with worker.run():
    for step in range(32 if float_rows.any() else 15):
      trajectories, _ = worker.rollout(length)
      for p, indices in ((1, main), (3, layout.agent_indices['teacher'])):
        observed = trajectories[p]
        assigned = worker._assignments[:, indices]
        np.testing.assert_array_equal(observed.name, assigned['name'])
        names = observed.name
        assert np.all((names == 0) | ((names == 1) & (assigned['character'] == 1)))
        changed = names[1:] != names[:-1]
        changes += int(changed.sum())
        assert not (changed & ~observed.is_resetting[1:]).any()
        if p in last:
          np.testing.assert_array_equal(last[p], names[0])
        last[p] = names[-1].copy()
        if 'armada_shine' in available and p == 3:
          scripted = observed.reward_data['practice_forced'][1:] > 0
          assert not (observed.loss_weights.policy[:-1][scripted] > 0).any()
      tr = learner.update_rewards(
        trajectories[1],
        checker._config.reward,
        scenario_rewards=[g.scenario.reward for g in layout.groups],
      )
      logits, teacher = checker.unroll_teacher(tr, teacher)
      slots, _ = learner.chunk_policy_weights(tr, 18, 6)
      valid = np.asarray(slots).reshape(-1, batch)
      for pred, actual in zip(jax.tree.leaves(logits), jax.tree.leaves(tr.actions.logits)):
        np.testing.assert_allclose(
          np.asarray(pred[: length - 18])[valid],
          np.asarray(actual[19:])[valid],
          atol=4e-6,
          rtol=1e-5,
        )
      for i in range(length):
        new = tr.is_resetting[i]
        clock = step * length + i
        if clock:
          # A true match result overrides the replay clock. Only that lane
          # can start at an unusual phase until its next aligned decision.
          ended = new & float_rows
          interrupted |= ended & previous_terminal
          duration = clock - first_live[ended & ~previous_terminal] - 1
          assert np.isin(duration, (needles.FLOAT_SHORT, needles.FLOAT_FRAMES)).all(), duration
        previous_terminal = tr.outcome.terminal[i].copy()
        first_live[new] = clock + 54 + (-clock % 6)
        first_live[new & float_rows] = clock + needles.float_prefix(clock, 60, 18, 6)
        phase.update([clock % 6] if new[14:].any() else [])
        resets += int(new[14:].sum())
        expected = clock >= first_live[14:]
        opening = float_rows & (first_live == clock)
        if opening.any():
          if i - 18 in (0, 6):
            interrupted[opening] = False
            float_phases.add(i - 18)
          else:
            assert interrupted[opening].all(), (clock, i, opening)
            exceptions += int(opening.sum())
          assert i >= 18 and i % 6 == 0
          assert valid[i - 18, opening].all()
        np.testing.assert_array_equal(tr.loss_weights.value[i, 14:] > 0, expected)
        if i >= 18:
          can_act = (tr.states.p0.stocks_left[i, 14:] > 0) | (
            tr.states.is_teams[i, 14:] & (tr.states.p1.stocks_left[i, 14:] > 1)
          )
          np.testing.assert_array_equal(
            tr.loss_weights.policy[i, 14:] > 0, expected & can_act & ~tr.is_resetting[i + 1, 14:]
          )
      print(step, valid.sum(), resets, sorted(phase), flush=True)
    print('tag changes', changes)
    assert changes > 0 and resets > 100
    if float_rows.any():
      print('first float decisions', sorted(float_phases), 'seats after match endings', exceptions)
      assert float_phases and float_phases <= {0, 6}, float_phases
    else:
      assert len(phase) == 6
  print('PASS replay handoff and masked PPO samples')


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('bank')
  check(parser.parse_args().bank)
