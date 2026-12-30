"""C reward calculations for time-major recorded or simulated observations."""
from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np

from . import _native

COMPONENTS = ('death', 'damage', 'handoff', 'teammate_hit',
              'ledge', 'stalling', 'zelda', 'approach', 'coordination',
              'peach_downsmash', 'marth_fsmash', 'needle_support')
EVENT_DTYPE = np.dtype([
    ('handoff_damage', '<f4'), ('offstage_teammate_damage', '<f4'),
    ('offstage_teammate_hits', '<u4'),
    ('rest_wake_damage', '<f4'), ('rest_wakes', '<u4'), ('teammate_help_hits', '<u4'),
    ('needle_support', '<u4'),
])
COMBAT_DTYPE = np.dtype([
    (name, '<f4') for name in ('damage', 'friendly_fire_damage', 'handoff_damage', 'punish_damage')
] + [(name, '<u4') for name in (
    'punishes', 'handoffs', 'punish_handoffs', 'team_punishes', 'kill_punishes', 'open_punishes',
)])
PLAYER_DTYPE = np.dtype([
    ('percent', '<f4'), ('x', '<f4'), ('y', '<f4'), ('handoff_damage', '<f4'),
    ('offstage_teammate_damage', '<f4'), ('offstage_teammate_hits', '<u4'),
    ('rest_wake_damage', '<f4'), ('rest_wakes', '<u4'), ('teammate_help_hits', '<u4'),
    ('needle_support', '<u4'),
    ('action', '<u2'), ('stocks', 'u1'), ('team', 'u1'),
    ('invulnerable', 'u1'), ('on_ground', 'u1'), ('character', 'u1'), ('present', 'u1'),
])
FRAME_DTYPE = np.dtype([
    ('edge_x', '<f4'), ('is_teams', 'u1'), ('is_resetting', 'u1'), ('practice_escape', 'u1'),
    ('practice_forced', 'u1'),
    ('players', PLAYER_DTYPE, (4,)),
])


class _Config(ctypes.Structure):
    _fields_ = [(name, ctypes.c_float) for name in (
        'damage_ratio', 'ledge_grab_penalty', 'approaching_factor', 'stalling_penalty',
        'stalling_threshold', 'zelda_penalty', 'singles_scale', 'doubles_scale',
    )] + [('team_size_normalization', ctypes.c_uint32),
          ('handoff_damage_ratio', ctypes.c_float),
          ('teammate_hit_discount', ctypes.c_float),
          ('coordination_per_second', ctypes.c_float),
          ('peach_downsmash_penalty', ctypes.c_float),
          ('marth_fsmash_penalty', ctypes.c_float),
          ('needle_support_bonus', ctypes.c_float),
          ('stock_scale', ctypes.c_float),
          ('win_reward', ctypes.c_float),
          ('escape_reward', ctypes.c_float)]


class _IdleRollout(ctypes.Structure):
    _fields_ = [('state', ctypes.c_void_p), ('rates', ctypes.c_void_p),
                ('component', ctypes.c_void_p), ('occurrences', ctypes.c_uint32),
                ('frames', ctypes.c_uint32), ('cost', ctypes.c_double)]


class RespawnIdle:
    """One clock per focal learner seat. Metrics accumulate across PPO batches."""

    def __init__(self, batch):
        if _library().msl_adapter_version() < 3:
            raise RuntimeError('Respawn idle penalty requires a new build via scripts/build_msl.sh')
        self.state = np.zeros(batch, np.uint16)
        self.clear_counts()

    def clear_counts(self):
        self.occurrences = self.frames = 0
        self.cost = 0.


class SmashStats(ctypes.Structure):
    """Additive player-zero totals, one record per configured move."""
    _fields_ = [('frames', ctypes.c_uint32), ('entries', ctypes.c_uint32),
                ('refunds', ctypes.c_uint32), ('cost', ctypes.c_float)]


SmashCounters = SmashStats * 2


@lru_cache(maxsize=1)
def _library():
    lib = _native.library()
    lib.msl_reward_compute_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(_Config), ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.msl_reward_compute_batch.restype = ctypes.c_int
    lib.msl_reward_compute_pair_batch.argtypes = lib.msl_reward_compute_batch.argtypes + [
        ctypes.POINTER(_Config), ctypes.c_void_p]
    lib.msl_reward_compute_pair_batch.restype = ctypes.c_int
    return lib


def compute(
    frames: np.ndarray, *, damage_ratio: float = .01, ledge_grab_penalty: float = 0,
    approaching_factor: float = 0, stalling_penalty: float = 0,
    stalling_threshold: float = 20, zelda_penalty: float = 0,
    team_size_normalization: bool = True,
    singles_scale: float | None = None, doubles_scale: float | None = None,
    handoff_damage_ratio: float | None = None,
    teammate_hit_discount: float = 0, coordination_per_second: float = 0,
    peach_downsmash_penalty: float = 0, marth_fsmash_penalty: float = 0,
    needle_support_bonus: float = 0, respawn_idle_penalty: float = 0,
    stock_scale: float = 1, win_reward: float = 0, escape_reward: float = 0,
    configs=None, scenario_ids=None, is_resetting=None, results=None, terminal=None,
    components: bool = False, baseline_configs=None,
    stalling_grace_frames: int = 0, stall_streaks=None, live_weights=None, smash_stats=None,
    respawn_idle: RespawnIdle | None = None,
):
    """Compute team rewards and optional helper-only teammate-hit credit.

    coordination_per_second scales the team proximity difference in doubles.
    needle_support_bonus pays both allies once per qualifying volley in stock units.
    respawn_idle_penalty charges the focal seat in stocks/sec. For consecutive
    rollouts pass the same RespawnIdle instance to retain the clock.
    Stock rewards are fixed at one in singles and one half in team formats.
    Approach shaping applies only to singles. A qualifying teammate hit gives
    player zero a credit of teammate_hit_discount damage units, while keeping
    the ordinary damage and KO costs. Rest/offstage overlap is counted once.
    """
    if frames.dtype != FRAME_DTYPE or frames.ndim < 1 or frames.shape[0] < 1:
        raise ValueError('frames must have reward FRAME_DTYPE and a nonempty time axis')
    frames = np.ascontiguousarray(frames)
    shape = (frames.shape[0] - 1, *frames.shape[1:])
    batch = int(np.prod(frames.shape[1:], dtype=np.int64))
    rewards = np.empty(shape, np.float32)
    terms = np.empty((*shape, len(COMPONENTS)), np.float32) if components else None
    base = dict(damage_ratio=damage_ratio, ledge_grab_penalty=ledge_grab_penalty,
        approaching_factor=approaching_factor, stalling_penalty=stalling_penalty,
        stalling_threshold=stalling_threshold, zelda_penalty=zelda_penalty,
        singles_scale=singles_scale, doubles_scale=doubles_scale,
        team_size_normalization=team_size_normalization,
        handoff_damage_ratio=handoff_damage_ratio, teammate_hit_discount=teammate_hit_discount,
        coordination_per_second=coordination_per_second,
        peach_downsmash_penalty=peach_downsmash_penalty, marth_fsmash_penalty=marth_fsmash_penalty,
        needle_support_bonus=needle_support_bonus, respawn_idle_penalty=respawn_idle_penalty,
        stock_scale=stock_scale, win_reward=win_reward, escape_reward=escape_reward)
    settings = [base.copy()] if configs is None else [dict(base, **config) for config in configs]
    if not settings:
        raise ValueError('At least one reward configuration is required')
    config_count = len(settings)
    if baseline_configs is not None:
        if len(baseline_configs) != config_count:
            raise ValueError('Baseline and objective configurations must have the same length')
        settings += [dict(base, **config) for config in baseline_configs]
    native_configs = (_Config * len(settings))()
    rates = []
    for index, config in enumerate(settings):
        if config.keys() != base.keys():
            raise ValueError(f'Unknown reward fields: {config.keys() - base.keys()}')
        config['singles_scale'] = 1 if config['singles_scale'] is None else config['singles_scale']
        config['doubles_scale'] = 1 if config['doubles_scale'] is None else config['doubles_scale']
        if config['handoff_damage_ratio'] is None:
            config['handoff_damage_ratio'] = config['damage_ratio']
        rates.append(config.pop('respawn_idle_penalty'))
        native_configs[index] = _Config(**config)
    idle = idle_terms = None
    if any(rates):
        if respawn_idle is None:
            respawn_idle = RespawnIdle(batch)
        state = respawn_idle.state
        if (state.shape != (batch,) or state.dtype != np.uint16 or
                not state.flags.c_contiguous or not state.flags.writeable):
            raise ValueError('Expected one writable uint16 respawn clock per batch row')
        if components:
            idle_terms = np.empty(shape, np.float32)
        rates = np.asarray(rates, np.float32)
        idle = _IdleRollout(_native.pointer(state), _native.pointer(rates), _native.pointer(idle_terms))
    arrays = []
    for name, value, dtype in (('scenario_ids', scenario_ids, np.uint32),
                               ('is_resetting', is_resetting, np.uint8),
                               ('results', results, np.float32), ('terminal', terminal, np.uint8)):
        if value is not None:
            value = np.ascontiguousarray(value, dtype=dtype)
            if value.shape != frames.shape:
                raise ValueError(f'{name} must have the same shape as reward frames')
        arrays.append(value)
    arguments = (
        _native.pointer(frames), shape[0], batch, native_configs, config_count,
        *(_native.pointer(array) for array in arrays),
        _native.pointer(rewards), _native.pointer(terms))
    baseline_pointer = baseline_output = None
    if baseline_configs is not None:
        baseline_rewards = np.empty(shape, np.float32)
        baseline_pointer = ctypes.cast(
            ctypes.byref(native_configs, config_count * ctypes.sizeof(_Config)),
            ctypes.POINTER(_Config))
        baseline_output = _native.pointer(baseline_rewards)
    if stalling_grace_frames:
        if type(stalling_grace_frames) is not int or not 0 < stalling_grace_frames <= 0xffffffff:
            raise ValueError('Invalid stalling grace period')
        if (not isinstance(stall_streaks, np.ndarray) or stall_streaks.dtype != np.uint32 or
                stall_streaks.shape != (batch, 4) or not stall_streaks.flags.c_contiguous or
                not stall_streaks.flags.writeable):
            raise ValueError('Stall counters must be writable contiguous uint32 [batch, 4]')
    if smash_stats is not None and not isinstance(smash_stats, SmashCounters):
        raise TypeError('Expected a SmashCounters array')
    if stalling_grace_frames or live_weights is not None or smash_stats is not None or idle is not None:
        if live_weights is not None:
            live_weights = np.ascontiguousarray(live_weights, np.float32)
            if live_weights.shape != shape:
                raise ValueError('Expected live weights per transition')
        compute_rollout = _library().msl_reward_compute_rollout
        extra = ()
        argtypes = _library().msl_reward_compute_pair_batch.argtypes + [
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(SmashStats)]
        if idle is not None:
            compute_rollout = _library().msl_reward_compute_rollout_with_idle
            argtypes.append(ctypes.POINTER(_IdleRollout))
            extra = (idle,)
        compute_rollout.argtypes = argtypes
        compute_rollout.restype = ctypes.c_int
        result = compute_rollout(*arguments, baseline_pointer, baseline_output,
            stalling_grace_frames, _native.pointer(stall_streaks if stalling_grace_frames else None),
            _native.pointer(live_weights), smash_stats, *extra)
    elif baseline_configs is not None:
        result = _library().msl_reward_compute_pair_batch(*arguments, baseline_pointer, baseline_output)
    else:
        result = _library().msl_reward_compute_batch(*arguments)
    _native.check(result, 'compute rewards')
    if idle is not None:
        respawn_idle.occurrences += idle.occurrences
        respawn_idle.frames += idle.frames
        respawn_idle.cost += idle.cost
    outputs = (rewards, baseline_rewards) if baseline_configs is not None else (rewards,)
    if components:
        parts = {name: terms[..., i] for i, name in enumerate(COMPONENTS)}
        if idle_terms is not None:
            parts['respawn_idle'] = idle_terms
        return *outputs, parts
    return outputs if baseline_configs is not None else rewards
