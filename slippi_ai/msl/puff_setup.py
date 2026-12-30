"""Initial placement for offline 2v2 Rest starts. Gameplay uses live inputs."""

import ctypes

import numpy as np

from . import _native

DTYPE = np.dtype([
    ('x', '<f4', 4), ('level', '<i4', 4), ('facing', '<i4', 4),
    ('victim_height', '<f4'), ('outside', '<f4'), ('fall_frames', '<f4'),
], align=True)


def start(env, starts):
    """Place victim, helper, Puff, enemy in port order after a fresh reset.

    Levels 0, 1 and 2 select the main floor, side and top platforms.
    Drop the victim from victim_height above Puff. A positive outside distance
    puts the other opponent offstage on the side indicated by their inward
    facing. Their altitude is fall_frames times the fighter's terminal speed.
    """
    rows = np.ascontiguousarray(starts, dtype=DTYPE)
    if rows.shape != (env.batch_size,) or env.t != 0:
        raise ValueError('Expected one Puff setup per freshly reset match')
    setup = _native.library().msl_python_puff_opening
    setup.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    setup.restype = ctypes.c_int
    _native.check(setup(env._handle, _native.pointer(rows), len(rows)), 'Puff setup')
    env.observe()
