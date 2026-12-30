"""Native team-combo windows and escape reasons."""

import ctypes
from functools import lru_cache

import numpy as np

from . import _native, dtypes
from .env_batch import EnvBatch


WINDOW_DTYPE = np.dtype([
    ('start_frame', '<i4'), ('end_frame', '<i4'),
    ('damage', '<f4'), ('starter_damage', '<f4'), ('hits', '<u4'), ('passes', '<u4'),
    ('active', 'u1'), ('end_reason', 'u1'), ('stocks', 'u1'), ('attacker_team', 'u1'),
    ('attackers', 'u1'), ('last_attacker', 'i1'), ('previous_holder', 'i1'),
    ('free_air_frames', 'u1'), ('hit_this_frame', 'u1'),
    ('free_ground_frames', 'u1'), ('_reserved', 'u1', (2,))])
END_REASONS = ('open', 'ko', 'ground_escape', 'air_escape', 'timeout', 'ledge_escape')


@lru_cache(maxsize=1)
def _library():
    lib = _native.library()
    lib.msl_batch_punish_windows.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.msl_batch_punish_windows.restype = ctypes.c_int
    return lib


def windows(env: EnvBatch, out=None):
    if out is None:
        out = np.empty((env.batch_size, dtypes.MAX_PLAYERS), WINDOW_DTYPE)
    if out.shape != (env.batch_size, dtypes.MAX_PLAYERS) or out.dtype != WINDOW_DTYPE:
        raise ValueError('punish windows need the native per-environment/player layout')
    _native.check(_library().msl_batch_punish_windows(env._handle, _native.pointer(out)),
                  'read punish windows')
    return out
