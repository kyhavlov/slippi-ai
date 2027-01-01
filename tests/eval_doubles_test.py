import threading
from concurrent.futures import ThreadPoolExecutor
import types
import unittest
from unittest import mock

import melee
import numpy as np

from scripts import eval_doubles
from slippi_ai import dolphin, eval_lib
from slippi_ai.controller_lib import neutral_controller


class LocalWeightsTest(unittest.TestCase):
  def test_ema_and_raw_ports_use_separate_groups_without_changing_checkpoint(self):
    raw, ema = dict(w=1), dict(w=2)
    checkpoint = dict(config={}, step=100, state=dict(policy=raw, actor_ema=ema))
    players = {port: types.SimpleNamespace(value=dict(ai=dict(
        path='same.pkl', use_ema=port in (1, 4)))) for port in eval_doubles.PORTS}
    with (mock.patch.object(eval_doubles, 'PLAYERS', players),
          mock.patch.object(eval_lib, 'load_state', return_value=checkpoint)):
      groups = eval_doubles._group_ai_ports(list(eval_doubles.PORTS))
      self.assertEqual(groups, [[1, 4], [2, 3]])
      for ports, expected in zip(groups, (ema, raw)):
        config = eval_doubles._load_agent_config(ports)
        self.assertIs(config['state']['state']['policy'], expected)
        self.assertNotIn('use_ema', config)
    self.assertIs(checkpoint['state']['policy'], raw)

  def test_single_policy_checkpoint_is_used_as_saved(self):
    checkpoint = dict(config={}, state=dict(policy={}))
    player = types.SimpleNamespace(value=dict(ai=dict(tag='older', use_ema=True)))
    with (mock.patch.object(eval_doubles, 'PLAYERS', {1: player}),
          mock.patch.object(eval_lib, 'load_state', return_value=checkpoint) as load):
      config = eval_doubles._load_agent_config([1])
    load.assert_called_once_with(path=None, tag='older')
    self.assertIs(config['state'], checkpoint)


class QueuedInferenceTest(unittest.TestCase):
  def test_first_timing_report_avoids_numpy_percentile_and_preserves_p95(self):
    # Shuffled 300-frame windows put p95 between the 285th and 286th values.
    gaps = [(.010 + (i * 17 % 300) / 10000) for i in range(300)]
    responses = [(.001 + (i * 31 % 300) / 100000) for i in range(300)]
    with (mock.patch.object(np, 'percentile', side_effect=AssertionError('cold percentile')),
          mock.patch.object(eval_doubles.logging, 'info') as info):
      self.assertEqual(eval_doubles._report_timing(gaps, responses, [], 0), 0)
    _, fps, gap_p95, mean, response_p95, waits, blocked = info.call_args.args
    self.assertAlmostEqual(fps, 1 / .02495)
    self.assertAlmostEqual(gap_p95, 38.405)
    self.assertAlmostEqual(mean, 2.495)
    self.assertAlmostEqual(response_p95, 3.8405)
    self.assertEqual((waits, blocked), (0, 0.))

  def test_warn_only_for_sustained_inference_delays(self):
    def interval(previous, fps=50, waits=70, seconds=1.2):
      queue = types.SimpleNamespace(waits=waits, wait_seconds=seconds)
      return eval_doubles._report_timing([1/fps]*300, [.004]*300, [queue], previous)

    with mock.patch.object(eval_doubles.logging, 'warning') as warning:
      self.assertEqual(interval(1, fps=59.94), 0)
      self.assertEqual(interval(1, waits=1), 0)  # one hitch
      self.assertEqual(interval(1, seconds=.02), 0)  # slow emulator
      self.assertEqual(interval(1, waits=0, seconds=0), 0)
      slow = interval(0)
      warning.assert_not_called()
      slow = interval(slow)
      slow = interval(slow)
      warning.assert_called_once()
      message, *args = warning.call_args.args
      self.assertIn('50.0 FPS', message % tuple(args))
      self.assertIn('4.00 ms/frame', message % tuple(args))
      healthy = interval(slow, fps=60)
      interval(interval(healthy))
      self.assertEqual(warning.call_count, 2)

  def test_only_blocking_waits_count_towards_inference_time(self):
    queue = eval_doubles._QueuedInference(types.SimpleNamespace(delay=1))
    due = mock.Mock()
    due.done.side_effect = [True, False]
    queue.pending.extend([due, due])
    with mock.patch.object(eval_doubles.time, 'perf_counter', side_effect=[1., 1.012]):
      queue.pop(False)
      self.assertEqual(queue.wait_seconds, 0.)
      queue.pop(False)
    self.assertEqual(queue.waits, 1)
    self.assertAlmostEqual(queue.wait_seconds, .012)

  def test_only_the_due_input_can_block_and_rematches_clear_the_queue(self):
    release = threading.Event()

    def predict(frame, reset):
      if frame == 1 and not release.wait(3):
        raise TimeoutError('Waited for inference before its deadline')
      return frame

    actor = types.SimpleNamespace(
        delay=19, dummy_sample_outputs=None, step_undelayed=predict)
    queue = eval_doubles._QueuedInference(actor)
    with ThreadPoolExecutor(max_workers=1) as worker:
      try:
        for frame in range(20):
          output = queue.pop(new_game=frame == 0)
          self.assertEqual(output, None if frame < 19 else 0)
          queue.submit(worker, frame, frame == 0)
        self.assertEqual(len(queue.pending), 19)
      finally:
        release.set()
      self.assertEqual(queue.pop(new_game=False), 1)
      # Rematch comes mid-chunk. No previous input may leak into it.
      for frame in range(20):
        output = queue.pop(new_game=frame == 0)
        self.assertEqual(output, None if frame < 19 else 100)
        queue.submit(worker, 100 + frame, frame == 0)


class FusedBackendTest(unittest.TestCase):
  def test_nan_controller_logits_identify_the_failing_group(self):
    logits = dict(buttons=np.zeros((2, 728)), main_stick=np.zeros((2, 85)))
    eval_doubles._check_controller_logits(logits, [2, 3], -104)
    logits['main_stick'][1, 0] = np.nan
    with self.assertRaisesRegex(FloatingPointError, r'ports \[2, 3\] at frame -104.*bfloat16'):
      eval_doubles._check_controller_logits(logits, [2, 3], -104)

  def test_fused_worker_uses_detected_backend(self):
    for params, platform in (({}, 'jax'), ([], 'tf')):
      with self.subTest(platform=platform):
        state = dict(config={}, state=dict(policy=params))
        flags = {port: types.SimpleNamespace(value=dict(ai=dict(
            path='checkpoint.pkl', name=f'player{port}', platform='auto',
            async_inference=False, movement_profile=None))) for port in (1, 2, 3, 4)}
        agent = types.SimpleNamespace(batch_steps=1, delay=1)
        stop = RuntimeError('stop before starting Dolphin')
        with (mock.patch.object(eval_doubles, 'PLAYERS', flags),
              mock.patch.object(eval_doubles, 'DOLPHIN', types.SimpleNamespace(value=dict(online_delay=0))),
              mock.patch.object(eval_lib, 'load_state', return_value=state),
              mock.patch.object(eval_lib, 'build_delayed_agent', return_value=agent) as build,
              mock.patch.object(eval_lib, 'update_character'),
              mock.patch.object(dolphin.DolphinConfig, 'kwargs_from_flags', return_value={}),
              mock.patch.object(dolphin, 'Dolphin', side_effect=stop)):
          with self.assertRaisesRegex(RuntimeError, 'stop before starting Dolphin'):
            eval_doubles._run_fused_loop({p: dolphin.AI() for p in (1, 2, 3, 4)})
        build.assert_called_once()
        self.assertEqual(build.call_args.kwargs['platform'], platform)
        self.assertEqual(build.call_args.kwargs['threaded_inference'], platform == 'tf')
        self.assertEqual(build.call_args.kwargs['batch_size'], 4)

  def test_fused_mixed_agents_keep_observations_and_overlap_delayed_push(self):
    game = melee.GameState()
    game.frame = 500
    game.stage = melee.Stage.YOSHIS_STORY
    for port in (1, 2, 3, 4):
      player = melee.PlayerState()
      player.stock = 4
      player.character = melee.Character.FOX
      player.action = melee.Action.STANDING
      game.players[port] = player
    game.projectiles = [types.SimpleNamespace(
        type=types.SimpleNamespace(value=1), subtype=2,
        speed=types.SimpleNamespace(x=0., y=0.), owner=1, spawn_id=42,
        position=types.SimpleNamespace(x=3.0, y=4.0))]
    flags = {port: types.SimpleNamespace(value=dict(ai=dict(
        path='checkpoint.pkl', name=f'player{port}', platform='auto',
        async_inference=False, movement_profile=None, legacy_observation_compat=port in (1, 4))))
        for port in (1, 2, 3, 4)}
    agents = []
    events = []
    next_step = threading.Event()
    main = threading.get_ident()

    def push(game, reset):
      # A synchronous push would block Dolphin from flushing this frame.
      events.append(('push', threading.get_ident() != main, next_step.wait(2)))

    def build(**kwargs):
      controller = neutral_controller([kwargs['batch_size']])
      output = types.SimpleNamespace(controller_state=controller)
      agent = mock.Mock(spec=eval_lib.JaxDelayedAgent, batch_steps=1, delay=19,
                        embed_controller=mock.Mock())
      agent.policy.frame_skip = 1 if not agents else 4
      agent.step.return_value = output
      agent.dummy_sample_outputs = output
      agent.step_undelayed.side_effect = push
      agent.embed_controller.decode.side_effect = lambda value: value
      agents.append(agent)
      return agent

    def frames():
      yield game
      next_step.set()

    console = mock.Mock()
    console.step.side_effect = frames()
    console.controllers = {port: mock.Mock() for port in (1, 2, 3, 4)}
    with (mock.patch.object(eval_doubles, 'PLAYERS', flags),
          mock.patch.object(eval_doubles, 'DOLPHIN', types.SimpleNamespace(value=dict(online_delay=0))),
          mock.patch.object(eval_lib, 'load_state', return_value=dict(config={}, state=dict(policy={}))),
          mock.patch.object(eval_lib, 'build_delayed_agent', side_effect=build),
          mock.patch.object(eval_lib, 'update_character'),
          mock.patch.object(dolphin.DolphinConfig, 'kwargs_from_flags', return_value={}),
          mock.patch.object(dolphin, 'Dolphin', return_value=console),
          mock.patch('builtins.print')):
      eval_doubles._run_fused_loop({p: dolphin.AI() for p in (1, 2, 3, 4)})
    self.assertEqual(len(agents), 2)
    sync, delayed = agents
    sync.step_undelayed.assert_not_called()
    delayed.step.assert_not_called()
    delayed.step_undelayed.assert_called_once()
    self.assertEqual(events, [('push', True, True)])
    legacy = sync.step.call_args.args[0]
    modern = delayed.step_undelayed.call_args.args[0]
    np.testing.assert_array_equal(legacy.items.item_0.exists, [False, False])
    np.testing.assert_array_equal(legacy.randall.x, [0, 0])
    np.testing.assert_array_equal(modern.items.item_0.exists, [True, True])
    np.testing.assert_array_equal(modern.items.item_0.x, [3, 3])
    self.assertTrue(np.all(modern.randall.x != 0))


if __name__ == '__main__':
  unittest.main()
