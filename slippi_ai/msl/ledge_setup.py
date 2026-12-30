"""Stage-relative setup for the experimental three-player ledge-save evaluator."""

import ctypes

import numpy as np

from . import _native

DTYPE = np.dtype([
    ('guard_inside', 'f4'), ('ally_outside', 'f4'), ('ally_height', 'f4'),
    ('saver_inside', 'f4'), ('side', 'i4'), ('guard_stocks', 'i4'),
], align=True)


def start(env, starts):
    """Place all lanes immediately after a fresh reset. Positive side is right.

    Zero guard_inside requests a ledge catch. Positive values start Fox onstage.
    """
    rows = np.ascontiguousarray(starts, dtype=DTYPE)
    if rows.shape != (env.batch_size,) or env.t != 0:
        raise ValueError('Need one ledge setup per freshly reset lane')
    setup = _native.library().msl_python_ledge_setup
    setup.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    setup.restype = ctypes.c_int
    _native.check(setup(env._handle, _native.pointer(rows), len(rows)), 'ledge save setup')
    env.observe()
