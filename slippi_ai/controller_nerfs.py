"""Checkpoint-defined controller nerfs shared by native and Dolphin paths."""

import dataclasses
import hashlib
import json
import typing as tp

import numpy as np

from slippi_ai import _controller_nerfs as _native


@dataclasses.dataclass(frozen=True)
class Config:
  enabled: bool = False
  version: int = 1
  shared_delay_probability: float = .02
  independent_delay_probability: float = .02
  placement_units: int = 1
  placement_correlation_frames: int = 4
  sdi_repeat_frames: int = 6

  def __post_init__(self):
    if not isinstance(self.enabled, bool):
      raise ValueError('Controller execution enabled must be a boolean')
    if self.version != 1:
      raise ValueError(f'Unsupported controller execution version: {self.version}')
    if any(type(value) is not int for value in (self.version, self.placement_units,
        self.placement_correlation_frames, self.sdi_repeat_frames)):
      raise ValueError('Controller execution version, raw units and frame intervals must be integers')
    for value in (self.shared_delay_probability, self.independent_delay_probability):
      if not 0 <= value <= 1:
        raise ValueError('Controller delay probabilities must be in [0, 1]')
    if not 0 <= self.placement_units <= 4:
      raise ValueError('Controller placement error must be between zero and four raw units')
    if self.placement_correlation_frames < 1 or self.sdi_repeat_frames < 0:
      raise ValueError('Invalid controller execution frame interval')


@dataclasses.dataclass
class Override:
  """Training flags; unspecified fields inherit the restored model's config."""
  enabled: tp.Optional[bool] = None
  shared_delay_probability: tp.Optional[float] = None
  independent_delay_probability: tp.Optional[float] = None
  placement_units: tp.Optional[int] = None
  placement_correlation_frames: tp.Optional[int] = None
  sdi_repeat_frames: tp.Optional[int] = None

  def resolve(self, saved: Config) -> Config:
    return dataclasses.replace(saved, **{k: v for k, v in dataclasses.asdict(self).items()
                                         if v is not None})


def config_from_checkpoint(config: dict) -> Config:
  saved = config.get('controller_nerfs')
  return Config() if saved is None else Config(**saved)


def configure_training(state: dict, override: Override) -> dict:
  config = dict(state['config'])
  effective = override.resolve(config_from_checkpoint(config))
  config['controller_nerfs'] = dataclasses.asdict(effective)
  return dict(state, config=config)


def processed_stick(raw):
  """Game radial clamp and axis deadzone, expressed in signed raw units."""
  radius = np.sqrt(np.sum(raw.astype(np.float64) ** 2, axis=-1))
  xy = np.trunc(raw * np.minimum(1., 80. / np.maximum(radius, 1.))[:, None])
  return np.where(np.abs(xy) <= 22, 0, xy)


# Packed controls: main XY, C XY, shoulder, A B X Y Z L R D_UP.
STATE_DTYPE = np.dtype([
    ('tick', np.int64), ('rng', np.uint64),
    ('requested', np.float32, (13,)), ('target', np.float32, (13,)),
    ('output', np.float32, (13,)),
    ('queue', np.float32, (3, 12)), ('pending', np.bool_, (3, 8)),
    ('due', np.int64, (8,)), ('error', np.int16, (2,)),
    ('error_tick', np.int64), ('zone', np.int8),
    ('entries', np.int64, (9,)), ('tilt', np.int8, (2,)),
    ('armed', np.int64, (2,)), ('activated', np.int64, (2,)), ('raw_history', np.int16, (2, 2)),
    ('blocked_zone', np.int8),
    ('axis_entries', np.int64, (4,)), ('axis_ready', np.bool_, (4,)),
])


GUARD_FIELDS = ('zone', 'entries', 'tilt', 'armed', 'activated', 'raw_history',
                'blocked_zone', 'axis_entries', 'axis_ready')

if (_native.STATE_SIZE != STATE_DTYPE.itemsize or
    _native.STATE_OFFSETS != tuple(STATE_DTYPE.fields[name][1] for name in STATE_DTYPE.names)):
  raise RuntimeError('Controller-nerf native state layout does not match Python; rebuild the extension')


def reset_guard(state, indices):
  for name in GUARD_FIELDS:
    state[name][indices] = 0
  for name in ('entries', 'armed', 'activated', 'axis_entries'):
    state[name][indices] = -1_000_000_000
  state['axis_ready'][indices] = True


class SDIGuard:
  """Raw-input analysis adapter for the same native guard used by the executor."""

  def __init__(self, batch_size: int, repeat_frames: int):
    self.repeat_frames = repeat_frames
    self.state = np.zeros(batch_size, STATE_DTYPE)
    for name in GUARD_FIELDS:
      setattr(self, name, self.state[name])
    self.reset(np.arange(batch_size))

  def reset(self, indices):
    reset_guard(self.state, indices)

  def step(self, raw, ticks, active):
    blocked = np.empty(len(self.state), bool)
    _native.step_guard(self.state, raw, ticks, active, blocked, self.repeat_frames)
    return blocked


class Executor:
  """One independent native execution stream per batch lane.

  Output is a reusable view. State copies include pending events and private
  RNG state for exact continuation/remapping. Held lanes do not advance.
  """

  def __init__(self, config: Config, stream_ids, seed: int = 0):
    if not config.enabled:
      raise ValueError('Disabled controller execution must bypass the executor')
    self.config = config
    self.state = np.zeros(len(stream_ids), STATE_DTYPE)
    self.state['rng'] = np.asarray(stream_ids, np.uint64) ^ np.uint64(seed)
    self._output = self.state['output']
    self._args = (config.shared_delay_probability, config.independent_delay_probability,
                  config.placement_units, config.placement_correlation_frames, config.sdi_repeat_frames)
    self.reset(np.arange(len(self.state)))

  def reset(self, indices):
    # Preserve random streams across games, resetting only game-local history.
    for field in STATE_DTYPE.names:
      if field != 'rng':
        self.state[field][indices] = 0
    for field in ('requested', 'target', 'output'):
      self.state[field][indices, :4] = .5
    self.state['due'][indices] = -1
    self.state['error_tick'][indices] = -1_000_000_000
    reset_guard(self.state, indices)

  def step(self, requested, active=None):
    _native.step(self.state, requested, active, *self._args)
    return self._output


class Controllers:
  """Port adapter, batching equal configurations through the shared executor."""

  @classmethod
  def build(cls, configs, num_envs, seed_offset=0):
    configs = {p: c for p, c in configs.items() if c.enabled}
    return cls(configs, num_envs, seed_offset) if configs else None

  def __init__(self, configs, num_envs, seed_offset=0):
    from slippi_ai.types import Buttons, Controller, Stick
    self.num_envs = num_envs
    self.config_ids = np.zeros(4, np.uint64)
    self.groups = []
    self.states = {}
    self.outputs = {}
    for cfg in dict.fromkeys(configs.values()):
      ports = [p for p, c in configs.items() if c == cfg]
      ids = np.concatenate([(np.arange(num_envs) + seed_offset) * 4 + p - 1 for p in ports])
      executor = Executor(cfg, ids)
      output = np.empty((5, len(ids)), np.float32)
      buttons = np.empty((8, len(ids)), bool)
      self.groups.append((ports, executor, output, buttons))
      canonical = dataclasses.asdict(cfg)
      for name in ('shared_delay_probability', 'independent_delay_probability'):
        canonical[name] = float(canonical[name])
      config_id = int.from_bytes(hashlib.sha256(
          json.dumps(canonical, sort_keys=True).encode()).digest()[:8], 'little')
      for i, port in enumerate(ports):
        sl = slice(i * num_envs, (i + 1) * num_envs)
        self.config_ids[port - 1] = config_id
        self.states[port] = executor.state[sl]
        out = output[:, sl]
        self.outputs[port] = Controller(Stick(out[0], out[1]),
            Stick(out[2], out[3]), out[4],
            Buttons(*(buttons[j, sl] for j in range(8))))

  def reset(self, indices):
    for ports, executor, _, _ in self.groups:
      executor.reset(np.concatenate([np.asarray(indices, dtype=np.int64) + i * self.num_envs
                                     for i in range(len(ports))]))

  def apply(self, controllers, active=None):
    result = dict(controllers)
    for ports, executor, output, buttons in self.groups:
      _native.step_controllers(executor.state, tuple(controllers[p] for p in ports),
          output, buttons, active, self.num_envs, *executor._args)
    result.update(self.outputs)
    return result

  def snapshot(self, lane):
    state = np.zeros(4, STATE_DTYPE)
    for port, rows in self.states.items():
      state[port - 1] = rows[lane]
    return state

  def restore(self, lane, states, config_ids):
    if not np.array_equal(config_ids, self.config_ids[:len(config_ids)]):
      raise ValueError('Replay controller execution configuration does not match the receiving model')
    for port, rows in self.states.items():
      rows[lane] = states[port - 1]


class NativeWriter:
  """Encode simulator inputs and controller history in one native call."""

  def __init__(self, ports, outputs, execution, num_envs, action_dtype):
    from slippi_ai.types import Buttons
    player_dtype = np.dtype([
        ('buttons', [(name, np.uint8) for name in Buttons._fields]),
        *[(name, np.float32) for name in
          ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y', 'shoulder')]])
    if action_dtype != np.dtype([('players', player_dtype, (4,))]):
      raise ValueError('Native controller layout does not match the simulator')
    self.ports = tuple(ports)
    groups = () if execution is None else tuple(
        (executor.state, executor._args, tuple(self.ports.index(p) for p in group_ports))
        for group_ports, executor, _, _ in execution.groups)
    self._writer = _native.make_writer(tuple(outputs[p] for p in self.ports), groups, num_envs)

  def write(self, action, controllers, active=None, requested_action=None):
    _native.write_native(self._writer, action, tuple(controllers[p] for p in self.ports),
                         active, requested_action)
