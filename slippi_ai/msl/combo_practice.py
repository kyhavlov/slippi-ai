"""Fresh native team-combo starts; call after an ordinary reset."""

import ctypes
from functools import lru_cache

import numpy as np

from . import _native


@lru_cache(maxsize=1)
def _library():
    lib = _native.library()
    lib.msl_batch_combo_practice_start.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p]
    lib.msl_batch_combo_practice_start.restype = ctypes.c_int
    return lib


def start(env, seeds, mask=None, teammate_range=.6):
    seeds = np.ascontiguousarray(seeds, dtype=np.uint32)
    if seeds.shape != (env.batch_size,):
        raise ValueError('seeds must contain one value per environment')
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.shape != seeds.shape:
            raise ValueError('reset mask must contain one value per environment')
    _native.check(_library().msl_batch_combo_practice_start(
        env._handle, _native.pointer(seeds),
        None if mask is None else _native.pointer(mask), teammate_range,
        _native.pointer(env.current_frame)), 'start combo practice')
    return env.current_frame
