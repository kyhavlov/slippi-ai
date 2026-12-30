"""Bind owned NumPy columns to the native observation and reward writers."""
import ctypes as ct
from functools import lru_cache

import jax
import numpy as np

from . import _native, dtypes, reward

# Depth-first NumPy type codes for the pointer structures in observations.c.
_BODY = 'H?ffH?BBf?'
_STATE = '?BBBBIffffffHH?IBHBB'
_CONTROLS = 'fffff????????'
_PLAYER = _BODY + '?B' + _CONTROLS + '?' + _BODY + _STATE + 'f?' + _STATE
_COLUMNS = 4*_PLAYER + 'Bfff' + 15*'?HBffffIBB' + '?fff?'


@lru_cache(maxsize=1)
def _library():
  lib = _native.library()
  ptr, size = ct.c_void_p, ct.c_size_t
  lib.msl_pack_observations.argtypes = [ptr]*4 + [size]*3 + [ct.c_int]*2 + [ptr]*3
  lib.msl_pack_observations.restype = ct.c_int
  lib.msl_pack_rewards.argtypes = [ptr]*4 + [size, size, ct.c_int, ptr, ptr]
  lib.msl_pack_rewards.restype = ct.c_int
  lib.msl_pack_outcomes.argtypes = [ptr]*4 + [size, size, ct.c_int, ptr, ptr]
  lib.msl_pack_outcomes.restype = ct.c_int
  return lib


def _inputs(frame, reset, target, stride):
  if frame.ndim != 1 or frame.dtype != dtypes.gamestate_dtype():
    raise ValueError('Expected a vector of simulator observations')
  n = len(frame)
  start, stop, step = target.indices(stride)
  if step != 1 or stop - start != n:
    raise ValueError('Invalid simulator output slice')
  reset = np.ascontiguousarray(reset, np.bool_)
  if reset.size == 1 and n != 1:
    reset = np.full(n, reset.item(), np.bool_)
  if reset.shape != (n,):
    raise ValueError('Invalid reset mask')
  return np.ascontiguousarray(frame), reset, start


def _order(players, perspectives):
  # In 2v1 the fourth controller can be a captured teammate during warmup.
  order = np.array([[p if p is not None else (3 if players == 3 else -1)
                     for p in view] for view in perspectives], np.int8)
  if (players not in (2, 3, 4) or order.shape != (len(perspectives), 4)
      or order.min() < -1 or order.max() > 3):
    raise ValueError('Invalid perspective order')
  return order


def _bind(leaves, layout, size, write=False):
  pointers = []
  for array, kind in zip(leaves, layout, strict=True):
    if (array.dtype != np.dtype(kind) or array.shape != (size,)
        or not array.flags.c_contiguous or not array.flags.aligned
        or (write and not array.flags.writeable)):
      raise ValueError('Incompatible simulator column layout')
    pointers.append(array.ctypes.data)
  return pointers


class ObservationWriter:
  def __init__(self, leaves, players, stride, perspectives, stages, randall):
    self.players = players
    if stages.shape != (256,) or stages.dtype != np.uint8 or randall.shape != (1200, 2) or randall.dtype != np.float32:
      raise ValueError('Invalid stage tables')
    self.stride = stride
    self.order = _order(players, perspectives)
    self.stages = np.ascontiguousarray(stages)
    self.randall = np.ascontiguousarray(randall)
    self.leaves = leaves
    self.columns = (ct.c_void_p * len(_COLUMNS))(
        *_bind(leaves, _COLUMNS, stride * len(perspectives), write=True))
    self.pads = (ct.c_void_p * (4*len(_CONTROLS)))()
    self.bound = ()
    self.count = 0
    self.write = _library().msl_pack_observations

  def fill(self, frame, reset, target, controllers):
    frame, reset, start = _inputs(frame, reset, target, self.stride)
    controls = tuple(controllers.get(p) for p in range(1, 5)) if controllers else (None,)*4
    if not self.bound or len(frame) != self.count or any(
        a is not b for a, b in zip(controls, self.bound)):
      arrays = []
      pointers = []
      for c in controls:
        if c is None:
          pointers.extend([None]*len(_CONTROLS))
          continue
        inputs = [np.require(x, dtype=k, requirements=['C','A'])
                  for x,k in zip(jax.tree.leaves(c), _CONTROLS, strict=True)]
        pointers.extend(_bind(inputs, _CONTROLS, len(frame)))
        arrays.extend(inputs)
      self.pads[:] = pointers
      self.inputs = arrays
      # A noncontiguous source requires a fresh copy on the next call.
      self.bound = controls if all(x is y for x,y in zip(
          arrays, jax.tree.leaves(controls))) else ()
      self.count = len(frame)
    _native.check(self.write(frame.ctypes.data, reset.ctypes.data, self.pads, self.columns,
                            len(frame), start, self.stride, self.players, len(self.order),
                            self.order.ctypes.data, self.stages.ctypes.data,
                            self.randall.ctypes.data), 'pack observations')


class StartupFilter:
  """Worker-local history for non-self player and follower animation masks."""

  def __init__(self, config, views, target):
    from slippi_ai import observations

    animation, self.timing, self.status = config
    self.views = views
    self.start = target.start
    self.count = target.stop - target.start
    self.history = np.zeros((views, 3, self.count, 2), np.uint32)
    self.targets = observations.animation_targets(animation.mask and animation.mask_tech_chase,
                                                  animation.mask and animation.mask_ledge)
    self.phases = np.arange(len(self.targets), dtype=np.uint16)
    for second, first in observations.CONTINUATIONS:
      self.phases[second] = first
    self.duration = observations.STARTUP_FRAMES
    lib = _library()
    self.filter = lib.msl_filter_observations
    ptr = ct.c_void_p
    self.filter.argtypes = [ptr] + [ct.c_size_t]*3 + [ct.c_uint] + [ptr]*3 + [
        ct.c_uint, ct.c_int, ct.c_int]
    self.filter.restype = ct.c_int

  def apply(self, writer):
    if self.views != len(writer.order):
      raise ValueError('Observation view count changed')
    _native.check(self.filter(
        writer.columns, self.count, self.start, writer.stride, self.views,
        self.targets.ctypes.data, self.phases.ctypes.data, self.history.ctypes.data,
        self.duration, self.timing, self.status), 'filter observations')


class RewardWriter:
  def __init__(self, players, perspectives, edges):
    self.players = players
    self.order = _order(players, perspectives)
    if len(perspectives) != players or edges.shape != (256,) or edges.dtype != np.float32:
      raise ValueError('Invalid reward tables')
    self.edges = np.ascontiguousarray(edges)

  def fill(self, frame, events, reset, output, target):
    stride, extra = divmod(output.size, self.players)
    if (extra or output.dtype != reward.FRAME_DTYPE or not output.flags.c_contiguous
        or not output.flags.writeable or output.ctypes.data % 4):
      raise ValueError('Invalid reward output')
    if events.dtype != reward.EVENT_DTYPE or events.shape != (len(frame), 4):
      raise ValueError('Invalid reward events')
    events = np.ascontiguousarray(events)
    frame, reset, start = _inputs(frame, reset, target, stride)
    _native.check(_library().msl_pack_rewards(
        frame.ctypes.data, events.ctypes.data, reset.ctypes.data,
        output.ctypes.data + output.itemsize * start, len(frame), stride,
        self.players, self.order.ctypes.data, self.edges.ctypes.data), 'pack rewards')

OUTCOME_DTYPE = np.dtype([
    ('result', np.float32), ('terminal', np.bool_), ('truncated', np.bool_),
    ('episode_terminal', np.bool_)])


def outcomes(frame, terminal, reset, output, target, teams, winners):
  stride, extra = divmod(output.size, len(teams))
  if (extra or any(t not in (0, 1) for t in teams) or output.dtype != OUTCOME_DTYPE or not output.flags.c_contiguous
      or not output.flags.writeable or len(teams) not in (2, 3, 4)):
    raise ValueError('Invalid outcome output')
  frame, reset, start = _inputs(frame, reset, target, stride)
  if terminal.dtype != dtypes.terminal_dtype() or terminal.shape != frame.shape:
    raise ValueError('Invalid terminal rows')
  terminal = np.ascontiguousarray(terminal)
  if winners is not None:
    winners = np.ascontiguousarray(winners, np.int32)
    if winners.shape != frame.shape:
      raise ValueError('Invalid timeout results')
  _native.check(_library().msl_pack_outcomes(
      frame.ctypes.data, terminal.ctypes.data, reset.ctypes.data,
      output.ctypes.data + output.itemsize * start, len(frame), stride,
      len(teams), bytes(teams), None if winners is None else winners.ctypes.data), 'pack outcomes')
