import dataclasses
import unittest
from unittest import mock
from types import SimpleNamespace

import melee
import numpy as np

from slippi_ai import dolphin, embed, eval_lib, evaluators, observations, utils
from slippi_ai.jax import jax_utils
from slippi_ai.sim_env.jax_rollout import JaxSimRolloutWorker
from tests.imitation_jax_test import tiny_config, make_policy


class FakeAgent:
  """Capture actor inputs while retaining the delayed-agent queue contract."""
  def __init__(self, batch_size, **kwargs):
    self.observation_filter = observations.ObservationFilter(observations.ObservationConfig())
    self.embed_controller = embed.get_controller_embedding()
    self._policy = SimpleNamespace(embed_game=SimpleNamespace(from_state=lambda x: x))
    self.name_code = np.zeros(batch_size, np.int32)
    self.hidden_state = np.zeros((batch_size, 1), np.float32)
    self.dummy_sample_outputs = eval_lib.dummy_sample_outputs(self.embed_controller, [batch_size])
    self.delay, self.batch_steps = 2, 1
    self.step_profiler = utils.Profiler()
    self.queue = utils.PeekableQueue()
    for _ in range(self.delay):
      self.queue.put(self.dummy_sample_outputs)
    self.pop, self.peek_n = self.queue.get, self.queue.peek_n
    self.observed = []
  def push(self, game, needs_reset):
    with self.step_profiler:
      game = self.observation_filter.filter(game, needs_reset)
      self.observed.append(game.p2.action.copy())
      self.queue.put(self.dummy_sample_outputs)
    return game
  def start(self):
    pass
  def stop(self):
    pass


class ObservationRolloutTest(unittest.TestCase):
  def test_dolphin_recorder_masks_both_fused_and_separate_agents(self):
    config = tiny_config()
    state = dict(config=dataclasses.asdict(config), name_map={})
    for fused in (False, True):
      with self.subTest(fused=fused), mock.patch.object(eval_lib, 'build_delayed_agent', FakeAgent):
        worker = evaluators.RolloutWorker(
            agent_kwargs={p: dict(state=state, name=['test']) for p in (1, 2)},
            dolphin_kwargs=dict(players={p: dolphin.AI(melee.Character.FOX) for p in (1, 2)},
                                online_delay=0),
            num_envs=1, use_fake_envs=True, fuse_ports_inference=fused)
        with worker.run():
          worker._env._episode_length = 100
          worker._env._steps_until_reset.fill(100)
          pop, peek = worker._env.pop, worker._env.peek
          def set_actions(output):
            for game in output.gamestates.values():
              game.p0.stocks_left[:] = game.p2.stocks_left[:] = 4
              game.p0.action[:] = game.p2.action[:] = 200
            return output
          with mock.patch.object(worker._env, 'pop', side_effect=lambda: set_actions(pop())),                mock.patch.object(worker._env, 'peek', side_effect=lambda: set_actions(peek())):
            first, _ = worker.rollout(4)
            second, _ = worker.rollout(4)
          for port in (1, 2):
            recorded = np.concatenate([first[port].states.p2.action[:-1], second[port].states.p2.action])
            np.testing.assert_array_equal(recorded[:, 0], [199]*4 + [200]*5)
            np.testing.assert_array_equal(first[port].states.p0.action, 200)

  def test_native_records_actor_mask_and_previews_overlap_without_advancing(self):
    config = tiny_config()
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), name_map={},
                 state=dict(policy=jax_utils.get_module_state(policy)))
    for count in (2, 4):
      with self.subTest(players=count):
        ports = tuple(range(1, count + 1))
        worker = JaxSimRolloutWorker(
            agent_kwargs={ports: dict(state=state, name=None, batch_steps=1)},
            dolphin_kwargs=dict(players={p: dolphin.AI(melee.Character.FOX) for p in ports},
                                stage=melee.Stage.BATTLEFIELD, infinite_time=False),
            num_envs=1, rollout_length=4)
        with worker.run():
          original_pop, original_peek = worker._env.pop, worker._env.peek
          def set_actions(batch):
            # Deterministic observations isolate the filter from native animation timing.
            batch.game.p0.action[:] = 200
            batch.game.p2.action[:] = 200
            return batch
          agent = worker._agents[0].agent
          actor_actions = []
          original_push = agent.push
          def push(*args, **kwargs):
            filtered = original_push(*args, **kwargs)
            actor_actions.append(filtered.p2.action.copy())
            return filtered
          with mock.patch.object(worker._env, 'pop', side_effect=lambda: set_actions(original_pop())), \
               mock.patch.object(worker._env, 'peek', side_effect=lambda: set_actions(original_peek())), \
               mock.patch.object(agent, 'push', side_effect=push):
            first, _ = worker.rollout(4)
            second, _ = worker.rollout(4)
            expected = np.broadcast_to(np.array([199]*4 + [200]*5)[:, None], (9, count))
            recorded = np.concatenate([first[1].states.p2.action[:-1], second[1].states.p2.action])
            np.testing.assert_array_equal(recorded, expected)
            np.testing.assert_array_equal(np.stack(actor_actions), expected[:-1])
            np.testing.assert_array_equal(first[1].states.p0.action, 200)
            np.testing.assert_array_equal(worker._env.peek().game.p2.action, 200)


if __name__ == '__main__':
  unittest.main()
