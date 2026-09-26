"""Fresh team-combo sampling and complete-attempt reporting."""

import dataclasses
import json
from pathlib import Path

import melee
from melee_sim import combo_practice as native_practice, punish
import numpy as np


CHARACTERS = (1, 22, 7, 18, 2, 9, 15, 14)
PERCENT_BANDS = ('0', '1-25', '26-50', '51-75', '76-100', '101-125', '126-150')


def percent_band(percent):
  return PERCENT_BANDS[0 if percent == 0 else 1 + (int(percent) - 1) // 25]


class Practice:
  def __init__(self, num_envs, seed_offset, trace_directory=None, action_delay=0,
               defender_characters=None, attacker_characters=None,
               attacker_max_percent=0, defender_high_percent_probability=0):
    self.defender_characters = tuple(CHARACTERS if defender_characters is None else defender_characters)
    if not self.defender_characters or not set(self.defender_characters).issubset(CHARACTERS):
      raise ValueError('Combo defenders must be a nonempty subset of supported practice characters')
    self.attacker_characters = None if attacker_characters is None else tuple(attacker_characters)
    if self.attacker_characters is not None and (
        not self.attacker_characters or not set(self.attacker_characters).issubset(CHARACTERS)):
      raise ValueError('Combo attackers must be a nonempty subset of supported practice characters')
    if not 0 <= attacker_max_percent <= 150 or int(attacker_max_percent) != attacker_max_percent:
      raise ValueError('Combo attacker max percent must be an integer in 0..150')
    if not 0 <= defender_high_percent_probability <= 1:
      raise ValueError('Combo defender high-percent probability must be in [0, 1]')
    self.attacker_max_percent = attacker_max_percent
    self.defender_high_percent_probability = defender_high_percent_probability
    self.action_delay = action_delay
    self.trace_directory = None if trace_directory is None else Path(trace_directory)
    self.trace_count = 0
    self.trace = None
    self.rngs = [np.random.default_rng(np.random.SeedSequence([seed_offset + i, 0xC0B0]))
                 for i in range(num_envs)]
    self.characters = np.tile([1, 1, 7], (num_envs, 1))
    self.percents = np.zeros((num_envs, 3), np.uint16)
    self.seeds = np.zeros(num_envs, np.uint32)
    self.windows = np.empty((num_envs, 4), punish.WINDOW_DTYPE)
    self.starts = [None] * num_envs
    self.prepare(np.arange(num_envs))

  def prepare(self, ids):
    for lane in ids:
      rng = self.rngs[lane]
      self.characters[lane, 0] = rng.choice(self.defender_characters)
      if self.attacker_characters is not None:
        self.characters[lane, 1:] = rng.choice(self.attacker_characters, size=2)
      if self.defender_high_percent_probability and rng.random() < self.defender_high_percent_probability:
        self.percents[lane, 0] = rng.integers(101, 151)
      else:
        self.percents[lane, 0] = 0 if rng.random() < .2 else rng.integers(1, 101)
      if self.attacker_max_percent:
        self.percents[lane, 1:] = rng.integers(0, self.attacker_max_percent + 1, size=2)
      self.seeds[lane] = rng.integers(0, 2**32, dtype=np.uint32)

  def start(self, env, ids, execution=None):
    mask = np.zeros(env.batch_size, np.uint8)
    mask[ids] = 1
    native_practice.start(env, self.seeds, mask)
    punish.windows(env, self.windows)
    slots = env.current_frame['slots']
    for lane in ids:
      # Viewpoint zero keeps physical slots in source order in this task.
      self.starts[lane] = dict(
          defender=int(self.characters[lane, 0]), start_percent=int(self.percents[lane, 0]),
          attackers=self.characters[lane, 1:].tolist(),
          attacker_percents=self.percents[lane, 1:].tolist(),
          stage=int(env.match_config_view['stage'][lane]),
          grabber=int(self.windows[lane, 0]['last_attacker']), seed=int(self.seeds[lane]),
          action_delay=self.action_delay,
          start_x=slots[lane, :3]['pos_x'].tolist(),
          start_y=slots[lane, :3]['pos_y'].tolist())
    if self.trace_directory is not None and self.trace_count < 8 and 0 in ids:
      self.trace = dict(state=env.save(0), observations=[env.current_frame[0].copy()],
                        requested=[], executed=[], execution=None if execution is None else execution.snapshot(0),
                        execution_config={} if execution is None else
                        {p: dataclasses.asdict(executor.config)
                         for ports, executor, _, _ in execution.groups for p in ports})

  def before_step(self, requested, executed):
    if self.trace is not None:
      self.trace['requested'].append(requested[0].copy())
      self.trace['executed'].append(executed[0].copy())

  def write_inputs(self, output, age, neutral, env_slice=None):
    from slippi_ai import utils
    size = len(age)
    total = output.warmup.size // 3
    env_slice = slice(0, size) if env_slice is None else env_slice
    for player in range(3):
      target = slice(player * total + env_slice.start, player * total + env_slice.stop)
      output.warmup[target] = False
      output.forced[target] = False
      output.previous_forced[target] = age <= self.action_delay
      output.seed_forced[target] = age == 0
      def copy(dst, src):
        dst[target] = src
      utils.map_nt(copy, output.previous, neutral)
      utils.map_nt(copy, output.seed, neutral)
      utils.map_nt(copy, output.future, neutral)

  def finish_step(self, env, active, terminal, episode_ids):
    punish.windows(env, self.windows)
    target = self.windows[:, 0]
    # Death-entry cuts retain the KO reward and bootstrap the remaining outcome.
    done = active & ((target['end_reason'] != 0) | terminal['done'].astype(bool))
    ids = np.flatnonzero(done)
    if self.trace is not None and active[0]:
      self.trace['observations'].append(env.current_frame[0].copy())
    rows = []
    if ids.size:
      combat = env.combat_stats()
      slots = env.current_frame['slots']
      for lane in ids:
        window = target[lane]
        reason = int(window['end_reason'])
        ko = reason == 1
        action = int(slots[lane, 0]['action_id'])
        direction = ('bottom' if action == 0 else 'side' if action in (1, 2) else 'top') if ko else None
        rows.append(dict(self.starts[lane], env_id=int(lane), episode_id=int(episode_ids[lane]),
            mode='combo_practice', end_reason=(punish.END_REASONS[reason] if reason else
                'timeout' if terminal[lane]['max_frame_reached'] else 'attacker_team_out'),
            frames=int(env.current_frame[lane]['frame_id'] - window['start_frame']),
            added_damage=float(window['damage']), ko=ko, ko_direction=direction,
            friendly_fire_damage=float(combat[lane, 1:3]['friendly_fire_damage'].sum()),
            attacker_deaths=int(np.sum((slots[lane, 1:3]['stocks'] == 0) |
                                       (slots[lane, 1:3]['action_id'] <= 10)))))
        if lane == 0 and self.trace is not None:
          directory = self.trace_directory / f'attempt_{self.trace_count:03d}'
          directory.mkdir(parents=True, exist_ok=True)
          (directory / 'start.mslstate').write_bytes(self.trace.pop('state'))
          execution = self.trace.pop('execution')
          config = self.trace.pop('execution_config')
          arrays = {key: np.asarray(value) for key, value in self.trace.items()}
          if execution is not None:
            arrays['execution_start'] = execution
          np.savez_compressed(directory / 'frames.npz', **arrays)
          (directory / 'info.json').write_text(json.dumps(dict(rows[-1], controller_nerfs=config), indent=2) + '\n')
          self.trace = None
          self.trace_count += 1
    return ids, rows


class Metrics:
  def __init__(self, directory=None):
    self.directory = None if directory is None else Path(directory)
    if self.directory is not None:
      self.directory.mkdir(parents=True, exist_ok=True)
    self.groups = {f'{melee.Character(c).name.lower()}/{band}': np.zeros(7, np.float64)
                   for c in CHARACTERS for band in PERCENT_BANDS}
    self.groups.update({melee.Character(c).name.lower(): np.zeros(7, np.float64) for c in CHARACTERS})
    self.groups['all'] = np.zeros(7, np.float64)
    self.groups.update({f'defender_policy/{policy}': np.zeros(7, np.float64)
                        for policy in ('imitation', 'learning')})
    self.matchups = {}
    self._logged = {key: values.copy() for key, values in self.groups.items()}

  def record(self, attempts):
    if attempts and self.directory is not None:
      with (self.directory / 'attempts.jsonl').open('a') as output:
        for row in attempts:
          output.write(json.dumps(row) + '\n')
    for row in attempts:
      key = f"{melee.Character(row['defender']).name.lower()}/{percent_band(row['start_percent'])}"
      values = np.array([1, row['added_damage'], row['ko'], row['ko_direction'] == 'bottom',
                         row['frames'], row['frames'] if row['ko'] else 0,
                         row['end_reason'] == 'timeout'])
      self.groups[key] += values
      self.groups[melee.Character(row['defender']).name.lower()] += values
      self.groups['all'] += values
      if 'defender_policy' in row:
        self.groups[f'defender_policy/{row["defender_policy"]}'] += values
      attackers = sorted(row['attackers'])
      matchup = '+'.join(melee.Character(c).name.lower() for c in attackers)
      matchup += '/vs/' + melee.Character(row['defender']).name.lower()
      self.matchups.setdefault(matchup, np.zeros(7, np.float64))[:] += values
    if self.directory is not None:
      temporary = self.directory / 'summary.json.tmp'
      temporary.write_text(json.dumps(self.summary(), indent=2, allow_nan=False) + '\n')
      temporary.replace(self.directory / 'summary.json')
      temporary = self.directory / 'matchups.json.tmp'
      temporary.write_text(json.dumps(self._summarize(self.matchups), indent=2, allow_nan=False) + '\n')
      temporary.replace(self.directory / 'matchups.json')
    names = ('attempts', 'added_damage_total', 'kos', 'bottom_kos', 'frames', 'ko_frames', 'timeouts')
    return {key: dict(zip(names, values)) for key, values in self.groups.items()}

  def summary(self):
    return self._summarize(self.groups)

  def flush(self):
    interval = {key: values - self._logged[key] for key, values in self.groups.items()}
    self._logged = {key: values.copy() for key, values in self.groups.items()}
    return self._summarize(interval)

  @staticmethod
  def _summarize(groups):
    result = {}
    for key, (count, damage, kos, bottom, frames, ko_frames, stalls) in groups.items():
      result[key] = dict(attempts=int(count))
      if count:
        result[key].update(added_damage=damage / count, ko_rate=kos / count,
            top_side_ko_rate=(kos - bottom) / count, bottom_ko_rate=bottom / count,
            duration_seconds=frames / count / 60, timeout_rate=stalls / count)
      if kos:
        result[key]['time_to_ko_seconds'] = ko_frames / kos / 60
    return result


def verify_trace(directory, data_dir=None):
  """Re-execute recorded intent and require exact native observations."""
  from melee_sim import EnvBatch
  from slippi_ai import controller_nerfs, sim_env
  from slippi_ai.sim_env.endgames import copy_controller

  directory = Path(directory)
  info = json.loads((directory / 'info.json').read_text())
  configs = {int(p): controller_nerfs.Config(**config) for p, config in info['controller_nerfs'].items()}
  execution = controller_nerfs.Controllers.build(configs, 1)
  controls = {p: sim_env.neutral_controllers(1) for p in (1, 2, 3)}
  outputs = {p: sim_env.neutral_controllers(1) for p in controls}
  with np.load(directory / 'frames.npz', allow_pickle=False) as data, EnvBatch(
      1, length=len(data['executed']) + 1, num_players=3, data_dir=data_dir) as env:
    env.restore(0, (directory / 'start.mslstate').read_bytes())
    env.observe()
    np.testing.assert_array_equal(env.current_frame[0], data['observations'][0])
    if execution is not None:
      execution.restore(0, data['execution_start'], execution.config_ids)
    initial = data['requested']['players'][:info.get('action_delay', 0), :3]
    for field in ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'):
      np.testing.assert_array_equal(initial[field], .5)
    np.testing.assert_array_equal(initial['shoulder'], 0)
    for field in initial['buttons'].dtype.names:
      np.testing.assert_array_equal(initial['buttons'][field], 0)
    writer = controller_nerfs.NativeWriter(tuple(controls), outputs, execution, 1,
                                          env.current_action_frame.dtype)
    for t, requested in enumerate(data['requested']):
      for port, controller in controls.items():
        copy_controller(controller, requested['players'][port - 1:port])
      writer.write(env.current_action_frame, controls)
      np.testing.assert_array_equal(env.current_action_frame[0], data['executed'][t])
      env.step()
      np.testing.assert_array_equal(env.current_frame[0], data['observations'][t + 1])
  return info
