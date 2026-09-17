import dataclasses
import unittest

import numpy as np

from slippi_ai import controller_nerfs as nerfs
from slippi_ai.types import Buttons, Controller, Stick
from tests import controller_nerfs_reference as reference


class NativeNerfsTest(unittest.TestCase):

  def test_matches_numpy_outputs_and_full_state(self):
    configs = [nerfs.Config(enabled=True),
        nerfs.Config(enabled=True, placement_units=0, shared_delay_probability=0,
                     independent_delay_probability=0),
        nerfs.Config(enabled=True, sdi_repeat_frames=0, placement_units=4,
                     placement_correlation_frames=1, shared_delay_probability=.5,
                     independent_delay_probability=.5),
        nerfs.Config(enabled=True, shared_delay_probability=1,
                     independent_delay_probability=1, sdi_repeat_frames=1)]
    rng = np.random.default_rng(72198)
    for cfg in configs:
      with self.subTest(cfg=dataclasses.asdict(cfg)):
        ids = np.arange(33)
        native, oracle = nerfs.Executor(cfg, ids, 892), reference.Executor(cfg, ids, 892)
        requested = np.full((len(ids), 13), .5, np.float32)
        for frame in range(300):
          # Include stable holds, analog values, exact raw points and half-unit ties.
          if frame % 8 != 0:
            requested = rng.random(requested.shape, dtype=np.float32)
            requested[:, 5:] = requested[:, 5:] > .5
            if frame % 3 == 0:
              requested[:, :2] = rng.integers(0, 161, (len(ids), 2)) / 160
            if frame % 11 == 0:
              requested[:, :2] = (rng.integers(0, 160, (len(ids), 2)) + .5) / 160
          active = rng.random(len(ids)) > .1
          if frame % 37 == 0:
            native.reset([1, 5]); oracle.reset([1, 5])
          if frame == 150:
            restored = nerfs.Executor(cfg, ids, 0)
            restored.state[:] = oracle.state
            native = restored
          np.testing.assert_array_equal(native.step(requested, active), oracle.step(requested, active))
          np.testing.assert_array_equal(native.state, oracle.state)

  def test_guard_matches_numpy_raw_adc_and_history(self):
    rng = np.random.default_rng(23984)
    for dtype in (np.int8, np.int16):
      native, oracle = nerfs.SDIGuard(128, 6), reference.SDIGuard(128, 6)
      ticks = np.zeros(128, np.int64)
      for frame in range(150):
        raw = rng.integers(-100, 101, (128, 2), dtype=dtype)
        raw[:8] = [[80, 6], [76, 23], [55, 0], [56, 0], [80, 80], [0, 0], [-80, 0], [80, -23]]
        expected = raw.copy()
        active = rng.random(128) > .1
        if frame == 73:
          native.reset([9]); oracle.reset([9]); ticks[9] = 0
        np.testing.assert_array_equal(native.step(raw, ticks, active), oracle.step(expected, ticks, active))
        np.testing.assert_array_equal(raw, expected)
        for name in nerfs.GUARD_FIELDS:
          np.testing.assert_array_equal(getattr(native, name), getattr(oracle, name))
        ticks += active

  def test_controller_buffers_match_packed_reference(self):
    cfg = nerfs.Config(enabled=True)
    n = 7
    adapter = nerfs.Controllers({p: cfg for p in range(1, 5)}, n)
    ids = np.concatenate([np.arange(n)*4+p-1 for p in range(1, 5)])
    oracle = reference.Executor(cfg, ids)
    rng = np.random.default_rng(782)
    for frame in range(90):
      # Field views are strided, with negative strides and scalar broadcasts.
      source = rng.random((4, n, 13))
      source[..., 5:] = source[..., 5:] > .5
      source = source[:, ::-1]
      controls = {p+1: Controller(Stick(a[:, 0], a[:, 1]), Stick(a[:, 2], a[:, 3]), .75,
                         Buttons(*(a[:, i].astype(bool) for i in range(5, 13))))
                  for p, a in enumerate(source)}
      packed = source.reshape(4*n, 13).astype(np.float32)
      packed[:, 4] = .75
      active = rng.random(n) > .15
      expected = oracle.step(packed, np.tile(active, 4))
      output = adapter.apply(controls, active)
      for p in range(1, 5):
        c = output[p]
        actual = np.stack((*c.main_stick, *c.c_stick, c.shoulder, *c.buttons), axis=-1)
        np.testing.assert_array_equal(actual, expected[(p-1)*n:p*n])
        np.testing.assert_array_equal(adapter.states[p], oracle.state[(p-1)*n:p*n])

  def test_native_writer_matches_mixed_models_and_intent_capture(self):
    from melee_sim import dtypes
    from slippi_ai.controller_lib import neutral_controller
    from slippi_ai import utils
    configs = {1: nerfs.Config(enabled=True), 3: nerfs.Config(enabled=True,
        shared_delay_probability=1, independent_delay_probability=1)}
    n = 7
    execution = nerfs.Controllers(configs, n, seed_offset=11)
    oracles = {p: reference.Executor(cfg, (np.arange(n)+11)*4+p-1)
               for p, cfg in configs.items()}
    outputs = {p: neutral_controller((n,)) for p in range(1, 5)}
    action = np.zeros(n, dtypes.controller_input_dtype())
    intents = np.zeros_like(action)
    writer = nerfs.NativeWriter(tuple(outputs), outputs, execution, n, action.dtype)
    rng = np.random.default_rng(83271)
    for frame in range(150):
      controls = {}
      for p in outputs:
        x = rng.random((n, 5), dtype=np.float32)
        bs = rng.integers(0, 2, (n, 8), dtype=bool)
        controls[p] = Controller(Stick(x[:, 0], x[:, 1]), Stick(x[:, 2], x[:, 3]), x[:, 4],
                                 Buttons(*(bs[:, f] for f in range(8))))
      active = rng.random(n) > .1
      if frame == 77:
        execution.reset([2])
        for oracle in oracles.values(): oracle.reset([2])
      expected = dict(controls)
      for p, oracle in oracles.items():
        c = controls[p]
        packed = np.stack((*c.main_stick, *c.c_stick, c.shoulder, *c.buttons), axis=-1).astype(np.float32)
        x = oracle.step(packed, active)
        expected[p] = Controller(Stick(x[:, 0], x[:, 1]), Stick(x[:, 2], x[:, 3]), x[:, 4],
                                Buttons(*(x[:, f].astype(bool) for f in range(5, 13))))
      writer.write(action, controls, active, intents)
      for p in outputs:
        utils.map_nt(np.testing.assert_array_equal, outputs[p], expected[p])
        for buffer, control in [(action, expected[p]), (intents, controls[p])]:
          row = buffer['players'][:, p-1]
          analog = (*control.main_stick, *control.c_stick, control.shoulder)
          for name, value in zip(('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y', 'shoulder'), analog):
            np.testing.assert_array_equal(row[name], value)
          for name in Buttons._fields:
            np.testing.assert_array_equal(row['buttons'][name], getattr(control.buttons, name))
      for p in configs:
        np.testing.assert_array_equal(execution.states[p], oracles[p].state)
    with self.assertRaises(ValueError):
      writer.write(action[:1], controls)
    with self.assertRaises(ValueError):
      nerfs.NativeWriter(tuple(outputs), outputs, execution, n, np.dtype('float32'))

  def test_invalid_buffers_raise(self):
    e = nerfs.Executor(nerfs.Config(enabled=True), [0, 1])
    valid = np.zeros((2, 13), np.float32)
    for bad in (valid.astype(np.float64), valid[:, :-1], valid[::-1]):
      with self.assertRaises(ValueError):
        e.step(bad)
    with self.assertRaises(ValueError):
      e.step(valid, np.ones(2, np.int8))
    controls = nerfs.Controllers({1: e.config}, 2)
    with self.assertRaises(ValueError):
      controls.apply({1: (None, None, 0., None)})


if __name__ == '__main__':
  unittest.main()
