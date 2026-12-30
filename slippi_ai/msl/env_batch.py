from __future__ import annotations

import ctypes
from dataclasses import dataclass, field

import numpy as np
import melee_sim

from . import _native, dtypes, reward


@dataclass(slots=True)
class Buffers(melee_sim.Buffers):
    reward_events: np.ndarray = field(init=False)
    team_passes: np.ndarray = field(init=False)

    def __post_init__(self):
        shape = self.length, self.batch_size, dtypes.MAX_PLAYERS
        self.reward_events = np.zeros(shape, reward.EVENT_DTYPE)
        self.team_passes = np.zeros(shape, np.uint32)


class WindowTrace:
    """Non-observation fields needed while consuming each staged POST."""

    def __init__(self, env, *, holds=False, practice=False, contacts=False):
        from .scenarios import STATUS_DTYPE
        shape = (env.length, env.batch_size)
        self.holders = np.empty((*shape, 4), np.int8) if holds else None
        self.status = np.empty(shape, STATUS_DTYPE) if practice else None
        self.contacts = np.empty((*shape, 2, 4), np.uint8) if contacts else None
        self.lanes = None
        # Do not require this symbol for the scalar API or ordinary fixed panels.
        self.write = _native.library().msl_python_window
        self.write.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.c_void_p] * 12
        self.write.restype = ctypes.c_int

    def pointers(self, index):
        return tuple(None if a is None else _native.pointer(a[index])
                     for a in (self.holders, self.status, self.contacts))


class EnvBatch(melee_sim.EnvBatch):
    """Simulator batch with per-player training outputs and scenario state."""

    buffer_type = Buffers

    def __init__(self, *args, **kwargs):
        _native.library()
        self.window_trace = None
        super().__init__(*args, **kwargs)

    def bind(self, buffers):
        if not isinstance(buffers, Buffers):
            raise TypeError("Expected slippi_ai.msl.Buffers")
        super().bind(buffers)

    def reset_all(self):
        super().reset_all()
        self.buffers.reward_events.fill(0)
        self.buffers.team_passes.fill(0)

    def _mask(self, step_mask):
        if step_mask is None:
            return None
        if step_mask.shape != (self.batch_size,):
            raise ValueError("step_mask must have shape (batch_size,)")
        return step_mask[None]

    def step(self, step_mask=None):
        self.step_window(1, self._mask(step_mask))

    def step_and_reset(self, step_mask=None):
        fresh, terminal = self.step_and_reset_window(1, self._mask(step_mask))
        return fresh[0], terminal[0]

    def _write_window(self, frame, count, inputs, mask, fresh):
        outputs = (self.buffers.gamestate[frame + 1:], self.buffers.terminal[frame:],
                   self.buffers.reward_events[frame:], self.buffers.team_passes[frame:])
        args = (self._handle, count, _native.pointer(inputs),
                None if mask is None else _native.pointer(mask), *map(_native.pointer, outputs))
        reset = ((None, None) if fresh is None else
                 (_native.pointer(self.buffers.match_config), _native.pointer(fresh)))
        trace = self.window_trace
        if trace is not None:
            lanes = trace.lanes
            if lanes is not None and (lanes.dtype != np.bool_ or lanes.shape != (self.batch_size,)
                                      or not lanes.flags.c_contiguous):
                raise ValueError("Window lane selection requires a contiguous bool per match")
            result = trace.write(*args, *trace.pointers(frame),
                                 None if lanes is None else _native.pointer(lanes), *reset)
        else:
            result = _native.library().msl_python_rollout(*args, *reset)
        _native.check(result, "step window")

    def combat_stats(self) -> np.ndarray:
        """Cumulative accepted-damage statistics, indexed by damaged player."""
        stats = np.empty((self.batch_size, dtypes.MAX_PLAYERS), reward.COMBAT_DTYPE)
        _native.check(_native.library().msl_batch_combat_stats(
            self._handle, _native.pointer(stats)), "read combat statistics")
        return stats

    def restore(self, match_index: int, state: bytes | bytearray | memoryview, *, as_start=False) -> None:
        view = memoryview(state)
        if not view.contiguous:
            raise ValueError("savestate must be contiguous")
        buffer = (ctypes.c_ubyte * view.nbytes).from_buffer_copy(view)
        lib = _native.library()
        restore = lib.msl_batch_restore_start if as_start else lib.msl_batch_restore
        _native.check(restore(self._handle, int(match_index), buffer, view.nbytes), "restore match")
