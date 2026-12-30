"""Additional bindings for the Slippi-AI build of the simulator."""
import ctypes
from functools import lru_cache

from melee_sim import _native
from melee_sim._native import NativeError, check as check, pointer as pointer


@lru_cache(maxsize=1)
def library():
    lib = _native.library()
    if not hasattr(lib, "msl_adapter_version") or lib.msl_adapter_version() not in (2, 3):
        raise NativeError(
            "This library lacks the matching Slippi-AI adapter. Run "
            "bash scripts/build_msl.sh and source scripts/msl_env.sh.")
    ptr, u32, size = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t
    lib.msl_batch_combat_stats.argtypes = [ptr, ptr]
    lib.msl_batch_combat_stats.restype = ctypes.c_int
    lib.msl_batch_restore_start.argtypes = [ptr, u32, ptr, size]
    lib.msl_batch_restore_start.restype = ctypes.c_int
    lib.msl_python_rollout.argtypes = [ptr, u32] + [ptr] * 8
    lib.msl_python_rollout.restype = ctypes.c_int
    return lib
