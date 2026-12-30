"""Replay access with optional practice augmentation."""
import ctypes as ct

import numpy as np

from melee_sim.replay import (
    advance, branch, contacts as _contacts, step, tape_frames, pads, HEADER_BYTES, FRAME_BYTES, PAD_BYTES,
)
from . import _native

__all__ = [
    'advance', 'branch', 'contacts', 'step', 'tape_frames', 'pads',
    'HEADER_BYTES', 'FRAME_BYTES', 'PAD_BYTES', 'set_practice_percent',
]


def contacts(env):
    trace = getattr(env, 'window_trace', None)
    if trace is None or trace.contacts is None:
        return _contacts(env)
    data = trace.contacts[env.t - 1].copy()
    return data[:, 0], data[:, 1]


def set_practice_percent(env, lane, percent):
    """Set four port-ordered percents before replaying the entire practice lead-in."""
    values = np.asarray(percent)
    if (values.shape != (4,) or values.dtype.kind not in 'iu' or
            (values < 0).any() or (values > 150).any() or not 0 <= lane < env.batch_size):
        raise ValueError('Expected four integer percentages in 0..150 and a valid lane')
    values = np.ascontiguousarray(values, np.uint8)
    fn = _native.library().msl_python_replay_percent
    fn.argtypes = (ct.c_void_p, ct.c_uint32, ct.c_void_p)
    fn.restype = ct.c_int
    _native.check(fn(env._handle, lane, _native.pointer(values)), 'practice percent')
