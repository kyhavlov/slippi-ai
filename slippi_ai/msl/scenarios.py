"""Batched native scenario configuration, sampling and episode status."""

import ctypes
from functools import lru_cache

import numpy as np

from . import _native

MATCH, ENDGAME, COMBO, EDGEGUARD = range(4)
ARMADA_SHINE, TECH_CHASE, REST_PUNISH, REST_WAKE = range(5, 9)
START_NAMES = ('grab', 'launch', 'fall', 'throw', 'rest', 'tech_in_place', 'tech_forward',
               'tech_back', 'missed_tech')
FOLLOWUPS = ('none', 'hit', 'grab', 'wake')
MIXED, LAUNCH, FALL, THROW = range(4)
END_REASONS = ('open', 'ko', 'ground_escape', 'air_escape', 'timeout', 'ledge_escape', 'attacker_team_out',
               'conversion', 'miss')
CONFIG_DTYPE = np.dtype([
    ('random_seed', '<u4'), ('defenders', '<u4'), ('attackers', '<u4'),
    ('high_percent_probability', '<f4'), ('input_delay', '<u2'),
    ('attacker_max_percent', 'u1'), ('kind', 'u1'), ('start', 'u1'), ('stock_stealing', 'u1'), ('allow_edgeguard', 'u1'), ('combo_flags', 'u1'),
], align=True)
STATUS_DTYPE = np.dtype([
    ('random_seed', '<u4'), ('start_frame', '<i4'), ('elapsed', '<u4'),
    ('kind', 'u1'), ('start', 'u1'), ('end_reason', 'u1'), ('side', 'i1'),
    ('grabber', 'i1'), ('free_ground_frames', 'u1'), ('capture_ready', 'u1'),
    ('sources', 'u1', (4,)), ('startup_stick_x', 'i1'), ('scripted', 'u1'),
    # Same offset as C's per-scenario union.
    (('followup', 'shine_hit'), 'u1'), ('shine_ko', 'u1'), ('wall_tech', 'u1'),
], align=True)


@lru_cache(maxsize=1)
def _library():
    lib = _native.library()
    for name, count in (('configure', 3), ('prepare', 3), ('status', 2)):
        fn = getattr(lib, 'msl_batch_scenario_' + name)
        fn.argtypes = [ctypes.c_void_p] * count
        fn.restype = ctypes.c_int
    return lib


def configure(env, *, kind=MATCH, seed=0, defenders=(), attackers=(),
              high_percent_probability=0, input_delay=0, attacker_max_percent=0, start=MIXED, stock_stealing=False,
              allow_edgeguard=False, balanced_combo_starts=False, platform_grabs=False):
    if not 0 <= input_delay <= 120 or int(input_delay) != input_delay:
        raise ValueError('Scenario input delay must be an integer in 0..120')
    if not 0 <= attacker_max_percent <= 150 or int(attacker_max_percent) != attacker_max_percent:
        raise ValueError('Scenario attacker percent must be an integer in 0..150')
    if not 0 <= high_percent_probability <= 1:
        raise ValueError('Scenario high-percent probability must be in [0, 1]')
    configs = np.zeros(env.batch_size, CONFIG_DTYPE)
    configs['kind'], configs['start'] = kind, start
    configs['random_seed'] = (np.arange(env.batch_size, dtype=np.uint32) + seed
                              if np.ndim(seed) == 0 else seed)
    for name, values in (('defenders', defenders), ('attackers', attackers)):
        values = set(values)
        if not values <= {1, 22, 7, 18, 2, 9, 15, 14}:
            raise ValueError('Scenario characters must belong to the supported practice roster')
        configs[name] = sum(1 << int(value) for value in values)
    configs['high_percent_probability'] = high_percent_probability
    configs['input_delay'] = input_delay
    configs['attacker_max_percent'] = attacker_max_percent
    configs['stock_stealing'] = stock_stealing
    configs['allow_edgeguard'] = allow_edgeguard
    configs['combo_flags'] = int(balanced_combo_starts) | (int(platform_grabs) << 1)
    _native.check(_library().msl_batch_scenario_configure(
        env._handle, _native.pointer(configs), None), 'configure scenarios')


def prepare(env, ids=None):
    mask = None
    if ids is not None:
        mask = np.zeros(env.batch_size, np.uint8)
        mask[ids] = 1
    _native.check(_library().msl_batch_scenario_prepare(
        env._handle, _native.pointer(env.match_config_view),
        None if mask is None else _native.pointer(mask)), 'sample scenario starts')


def status(env, out=None):
    if out is None:
        out = np.empty(env.batch_size, STATUS_DTYPE)
    if out.dtype != STATUS_DTYPE or out.shape != (env.batch_size,) or not out.flags.c_contiguous:
        raise ValueError('Scenario status must be a contiguous record per environment')
    if env.window_trace is not None and env.window_trace.status is not None:
        out[:] = env.window_trace.status[env.t - 1]
        return out
    _native.check(_library().msl_batch_scenario_status(
        env._handle, _native.pointer(out)), 'read scenario status')
    return out
