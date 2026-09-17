import dataclasses
import itertools
import unittest
from unittest import mock

import numpy as np

from slippi_ai import controller_nerfs as execution
from tests import controller_nerfs_reference as reference


def requests(n):
  value = np.zeros((n, 13), np.float32)
  value[:, :4] = .5
  return value


def executor(n=1, **kwargs):
  cfg = execution.Config(enabled=True, **kwargs)
  return execution.Executor(cfg, np.arange(n), seed=1729)


def set_rng(e, predicate):
  # Choose known draws without adding a production hook to replace randomness.
  seeds = np.arange(1024, dtype=np.uint64)
  oracle = reference.Executor(e.config, seeds)
  draws = oracle._random(np.ones(len(seeds), bool))
  matches = np.flatnonzero(predicate(draws))
  assert len(matches)
  e.state['rng'][:] = seeds[matches[0]]


class ExecutionTest(unittest.TestCase):

  def test_config(self):
    self.assertFalse(execution.config_from_checkpoint({}).enabled)
    config = execution.Config(enabled=True)
    self.assertEqual(config, execution.config_from_checkpoint(
        {'controller_nerfs': dataclasses.asdict(config)}))
    with self.assertRaises(ValueError):
      execution.config_from_checkpoint({'controller_nerfs': {'version': 2}})
    state = {'config': {'controller_nerfs': dataclasses.asdict(
        execution.Config(enabled=True, shared_delay_probability=.3))}}
    inherited = execution.configure_training(state, execution.Override())
    self.assertEqual(inherited, state)
    changed = execution.configure_training(state, execution.Override(placement_units=0))
    self.assertEqual(changed['config']['controller_nerfs']['shared_delay_probability'], .3)
    self.assertEqual(state['config']['controller_nerfs']['placement_units'], 1)
    self.assertFalse(execution.configure_training(state, execution.Override(enabled=False))[
        'config']['controller_nerfs']['enabled'])
    a = execution.Controllers({1: execution.Config(enabled=True, shared_delay_probability=1)}, 1)
    b = execution.Controllers({1: execution.Config(enabled=True, shared_delay_probability=1.)}, 1)
    np.testing.assert_array_equal(a.config_ids, b.config_ids)

  def test_queue_preserves_order_and_merges_equal_due_times(self):
    e = executor(placement_units=0, sdi_repeat_frames=0,
                 shared_delay_probability=.5, independent_delay_probability=.5)
    # Both channels first change with a two-frame delay. The subsequent
    # immediate release shares that due time and cancels the unobserved tap.
    set_rng(e, lambda r: (r[:, 0] < .5) & (r[:, 3] < .5) & (r[:, 4] < .5))
    r = requests(1)
    r[0, 5] = 1
    r[0, 4] = .7
    r[0, 10:12] = 1
    self.assertEqual(e.step(r)[0, 5], 0)
    set_rng(e, lambda r: (r[:, 0] >= .5) & (r[:, 4] >= .5))
    r[0, 5] = 0
    self.assertEqual(e.step(r)[0, 5], 0)
    out = e.step(r)
    self.assertEqual(out[0, 5], 0)
    np.testing.assert_array_equal(out[0, [4, 10, 11]], r[0, [4, 10, 11]])

  def test_all_three_event_delay_orderings(self):
    for delays in itertools.product(range(3), repeat=3):
      with self.subTest(delays=delays):
        e = executor(placement_units=0, sdi_repeat_frames=0,
                     shared_delay_probability=.5, independent_delay_probability=.5)
        request = requests(1)
        due = -1
        pending = []
        expected = 0
        for t in range(5):
          if t < 3:
            request[0, 5] = 1 - t % 2
            set_rng(e, lambda r: (r[:, 0] < .5).astype(int) + (r[:, 4] < .5) == delays[t])
            due = max(t + delays[t], due)
            pending.append((due, request[0, 5]))
          ready = [(d, value) for d, value in pending if d <= t]
          if ready:
            expected = ready[-1][1]
          pending = [(d, value) for d, value in pending if d > t]
          self.assertEqual(e.step(request)[0, 5], expected)

  def test_batches_resets_pauses_and_snapshot(self):
    e = executor(3)
    singles = [execution.Executor(e.config, [i], seed=1729) for i in range(3)]
    rng = np.random.default_rng(1)
    for t in range(80):
      r = requests(3)
      r[:, :5] = rng.random((3, 5))
      r[:, 5:] = rng.integers(0, 2, (3, 8))
      active = np.array([True, t % 4 != 0, True])
      if t == 30:
        e.reset([2])
        singles[2].reset([0])
      if t == 40:
        restored = executor(3)
        restored.state[:] = e.state.copy()
        e = restored
      actual = e.step(r, active)
      for i in range(3):
        expected = singles[i].step(r[i:i+1], active[i:i+1])
        np.testing.assert_array_equal(actual[i], expected[0])
        np.testing.assert_array_equal(e.state[i:i+1], singles[i].state)

  def test_placement_anchors_correlation_and_stable_hold(self):
    e = executor(shared_delay_probability=0, independent_delay_probability=0,
                 sdi_repeat_frames=0)
    set_rng(e, lambda r: np.all(r[:, 9:] < .25, axis=1))
    r = requests(1)
    r[0, :2] = (1., .5)
    np.testing.assert_array_equal(e.step(r)[0, :2], r[0, :2])
    r[0, :2] = (60 / 160 + .5, 30 / 160 + .5)
    np.testing.assert_allclose(e.step(r)[0, :2], r[0, :2] - 1 / 160)
    set_rng(e, lambda r: np.all(r[:, 9:] >= .75, axis=1))
    r[0, 0] -= 1 / 160
    np.testing.assert_allclose(e.step(r)[0, :2], r[0, :2] - 1 / 160)
    output = e.state['output'].copy()
    for _ in range(20):
      np.testing.assert_array_equal(e.step(r), output)
    r[0, 0] -= 1 / 160
    set_rng(e, lambda r: np.all(r[:, 9:] >= .75, axis=1))
    np.testing.assert_allclose(e.step(r)[0, :2], r[0, :2] + 1 / 160)

  def test_repeated_sdi_and_initial_turn(self):
    guard = execution.SDIGuard(1, 6)
    raw = [[80, 0], [80, 80], [80, 0], [80, 80], [80, 80],
           [80, 80], [80, 80], [80, 80]]
    output = []
    for t, value in enumerate(raw):
      v = np.array([value], np.int16)
      guard.step(v, np.array([t]), np.array([True]))
      output.append(v[0].copy())
    np.testing.assert_array_equal(output[:3], raw[:3])
    self.assertLess(np.linalg.norm(output[3]), 56)
    np.testing.assert_array_equal(output[7], raw[7])

  def test_distinct_directions_and_exact_repeat_boundary(self):
    for target in ([0, 80], [-80, 0]):
      guard = execution.SDIGuard(1, 6)
      for t, value in enumerate(([80, 0], [0, 0], target)):
        raw = np.array([value], np.int16)
        self.assertFalse(guard.step(raw, np.array([t]), np.array([True]))[0])
        np.testing.assert_array_equal(raw[0], value)
    guard = execution.SDIGuard(1, 6)
    for t in range(7):
      raw = np.array([[80 if t % 2 == 0 else 0, 0]], np.int16)
      blocked = guard.step(raw, np.array([t]), np.array([True]))
      self.assertEqual(bool(blocked[0]), t in (2, 4))

  def test_sender_matches_batch_and_reuses_rollback_outputs(self):
    from slippi_ai import controller_lib, utils
    cfg = execution.Config(enabled=True)
    sender = controller_lib.ControllerSender(cfg, port=2, seed_offset=5)
    batch = execution.Controllers({2: cfg}, 1, seed_offset=5)
    transport = mock.Mock()
    rng = np.random.default_rng(7)
    expected_outputs = []
    for frame in range(-123, 80):
      request = controller_lib.neutral_controller(())
      request = request._replace(main_stick=request.main_stick._make(rng.random(2)),
                                  shoulder=np.float32(rng.random()))
      expected = batch.apply({2: request})[2]
      actual = sender.send(transport, request, frame)
      utils.map_nt(lambda a, b: np.testing.assert_array_equal(a, b[0]), actual, expected)
      expected_outputs.append(actual)
      if frame == 50:
        snapshot = sender.execution.snapshot(0)
        for old_frame in range(40, 51):
          reused = sender.send(transport, controller_lib.neutral_controller(()), old_frame)
          utils.map_nt(np.testing.assert_array_equal, reused, expected_outputs[old_frame + 123])
        np.testing.assert_array_equal(snapshot, sender.execution.snapshot(0))
    disabled = controller_lib.ControllerSender.from_checkpoint({})
    self.assertIsNone(disabled.execution)
    self.assertIsNone(disabled._cache)
    request = controller_lib.neutral_controller(())
    self.assertIs(disabled.send(transport, request, 0), request)


if __name__ == '__main__':
  unittest.main()
