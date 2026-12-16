"""Native practice attempt reporting and trace capture."""

import dataclasses
import json
import os
from pathlib import Path

import melee
from melee_sim import scenarios as native_scenarios
import numpy as np

from slippi_ai.sim_env.scenarios import CHARACTERS
PERCENT_BANDS = ('0', '1-25', '26-50', '51-75', '76-100', '101-125', '126-150')


def percent_band(percent):
  return PERCENT_BANDS[0 if percent == 0 else 1 + (int(percent) - 1) // 25]


def write_startup_inputs(actions, status, delay):
  """Mirror native forced controls after the policy executor, for history/traces."""
  cold = status['elapsed'] < delay
  players = actions['players']
  players[cold] = 0
  for field in ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'):
    players[field][cold] = .5
  players['main_stick_x'][cold, 0] = .5 + status['startup_stick_x'][cold] / 160


class Attempts:
  def __init__(self, env, trace_directory=None, action_delay=0, *, edgeguard=False,
               team_save=False, objective=None):
    self.num_players = env.num_players
    self.action_delay = action_delay
    self.edgeguard = edgeguard
    # Team saves trace every lane and keep each successful save for review.
    self.team_save = team_save
    self.objective = objective
    self.trace_directory = None if trace_directory is None else Path(trace_directory)
    self.trace_count = 0
    self.traces = {}
    trace_lanes = env.batch_size if team_save else min(8, env.batch_size)
    self.trace_lanes = set(np.arange(trace_lanes) * env.batch_size // trace_lanes)
    self.status = np.empty(env.batch_size, native_scenarios.STATUS_DTYPE)
    self.starts = [None] * env.batch_size
    if edgeguard:
      self.ledge_x = np.zeros(env.batch_size)
      self.ledge_y = np.zeros(env.batch_size)
      self.closest = np.full(env.batch_size, np.inf)
      self.reached_ledge = np.zeros(env.batch_size, bool)
      self.released = np.zeros(env.batch_size, bool)
      self.seen_stun = np.zeros(env.batch_size, bool)
      self.previous_percent = np.zeros(env.batch_size)
      self.extra_damage = np.zeros(env.batch_size)

  def success(self):
    status = self.status
    if self.objective == 'armada_shine':
      return status['shine_ko'].astype(bool)
    if self.objective == 'rest_punish':
      return status['end_reason'] == native_scenarios.END_REASONS.index('ko')
    return status['end_reason'] == native_scenarios.END_REASONS.index('conversion')

  def start(self, env, ids, execution=None):
    native_scenarios.status(env, self.status)
    slots = env.current_frame['slots']
    players = self.num_players
    for lane in ids:
      # In doubles, viewpoint zero lists the teammate before both opponents.
      percents = env.match_config_view['players']['start_percent'][lane, :players]
      starts = ('grab', 'launch', 'fall', 'throw')
      if self.objective:
        starts = native_scenarios.START_NAMES
        percents = slots[lane, :players]['percent'].astype(int)
      self.starts[lane] = dict(
          defender=int(slots[lane, 0]['char_id']), start_percent=int(percents[0]),
          attackers=slots[lane, 1:players]['char_id'].tolist(),
          attacker_percents=percents[1:].tolist(),
          stage=int(env.match_config_view['stage'][lane]),
          grabber=int(self.status[lane]['grabber']),
          num_players=players, start=starts[self.status[lane]['start']],
          side=int(self.status[lane]['side']), seed=int(self.status[lane]['random_seed']),
          startup_stick_x=int(self.status[lane]['startup_stick_x']),
          action_delay=self.action_delay,
          start_jumps=slots[lane, :players]['jumps_left'].tolist(),
          start_stocks=slots[lane, :players]['stocks'].tolist(),
          start_x=slots[lane, :players]['pos_x'].tolist(),
          start_y=slots[lane, :players]['pos_y'].tolist())
      if self.edgeguard:
        self.ledge_x[lane] = melee.stages.EDGE_GROUND_POSITION[
            melee.enums.to_internal_stage(self.starts[lane]['stage'])]
        self.ledge_y[lane] = -3.5 if self.starts[lane]['stage'] == 8 else 0
        self.closest[lane] = np.inf
        self.reached_ledge[lane] = self.released[lane] = False
        self.seen_stun[lane] = slots[lane, 0]['hitstun'] > 0
        self.previous_percent[lane] = slots[lane, 0]['percent']
        self.extra_damage[lane] = 0
    if self.trace_directory is not None:
      for lane in ids:
        sampled = self.trace_count + len(self.traces) < 8
        if lane in self.trace_lanes and lane not in self.traces and (
            sampled or self.edgeguard or self.team_save):
          self.traces[int(lane)] = dict(sample=sampled,
              state=env.save(int(lane)), observations=[env.current_frame[lane].copy()],
              requested=[], executed=[], execution=None if execution is None else execution.snapshot(lane),
              execution_config={} if execution is None else
              {p: dataclasses.asdict(executor.config)
               for ports, executor, _, _ in execution.groups for p in ports})

  def before_step(self, requested, executed):
    for lane, trace in self.traces.items():
      trace['requested'].append(requested[lane].copy())
      trace['executed'].append(executed[lane].copy())

  def write_inputs(self, output, age, neutral, env_slice=None):
    from slippi_ai import utils
    size = len(age)
    total = output.warmup.size // self.num_players
    env_slice = slice(0, size) if env_slice is None else env_slice
    for player in range(self.num_players):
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
      if player == 0:
        output.previous.main_stick.x[target] = .5 + self.status['startup_stick_x'] / 160
        output.seed.main_stick.x[target] = .5 + self.status['startup_stick_x'] / 160

  def _track_recovery(self, env, active):
    """Track ledge proximity and post-launch damage for edgeguard review."""
    slots = env.current_frame['slots']
    defender = slots[:, 0]
    outside = self.status['side'] * defender['pos_x'] - self.ledge_x
    height = defender['pos_y'] - self.ledge_y
    started = active & (self.status['elapsed'] >= self.action_delay)
    distance = np.hypot(outside, height)
    self.closest[started] = np.minimum(self.closest[started], distance[started])
    self.reached_ledge |= started & (np.abs(outside) <= 20) & (height >= -35) & (height <= 25)
    throw_hit = active & (self.status['start'] == native_scenarios.THROW) & ~self.seen_stun & (defender['hitstun'] > 0)
    counted = active & ~throw_hit
    self.extra_damage[counted] += np.maximum(0, defender['percent'][counted] - self.previous_percent[counted])
    self.previous_percent[active] = defender['percent'][active]
    self.seen_stun |= active & (defender['hitstun'] > 0)
    for lane in np.flatnonzero(started & ~self.released & (defender['hitstun'] == 0) &
                              (self.seen_stun | (self.status['start'] == native_scenarios.FALL))):
      self.starts[lane].update(release_outside=float(outside[lane]), release_height=float(height[lane]),
                               release_frame=int(self.status[lane]['elapsed']))
      self.released[lane] = True

  def finish_step(self, env, active, terminal, episode_ids):
    native_scenarios.status(env, self.status)
    players = self.num_players
    # Death-entry cuts retain the KO reward and bootstrap the remaining outcome.
    done = active & terminal['done'].astype(bool)
    ids = np.flatnonzero(done)
    if self.edgeguard:
      self._track_recovery(env, active)
    for lane, trace in self.traces.items():
      if active[lane]:
        trace['observations'].append(env.current_frame[lane].copy())
    rows = []
    if ids.size:
      successes = self.success() if self.objective else None
      combat = env.combat_stats()
      slots = env.current_frame['slots']
      for lane in ids:
        window = self.status[lane]
        reason = int(window['end_reason'])
        ko = reason == 1
        action = int(slots[lane, 0]['action_id'])
        direction = ('bottom' if action == 0 else 'side' if action in (1, 2) else 'top') if ko else None
        rows.append(dict(self.starts[lane], env_id=int(lane), episode_id=int(episode_ids[lane]),
            mode=self.objective or ('combo_practice' if window['kind'] == native_scenarios.COMBO
                                    else 'team_save' if self.team_save else 'edgeguard'),
            end_reason=(native_scenarios.END_REASONS[reason] if reason else
                'timeout' if terminal[lane]['max_frame_reached'] else 'attacker_team_out'),
            frames=int(window['elapsed']),
            added_damage=float(combat[lane, 0]['damage']), ko=ko, ko_direction=direction,
            friendly_fire_damage=float(combat[lane, 1:players]['friendly_fire_damage'].sum()),
            attacker_stock_losses=int(np.sum(np.asarray(self.starts[lane]['start_stocks'][1:]) -
                                               slots[lane, 1:players]['stocks'].astype(int))),
            attacker_deaths=int(np.sum((slots[lane, 1:players]['stocks'] == 0) |
                                       (slots[lane, 1:players]['action_id'] <= 10)))))
        if self.objective:
          rows[-1].update(success=bool(successes[lane]),
                          start=native_scenarios.START_NAMES[window['start']],
                          followup=native_scenarios.FOLLOWUPS[window['followup']],
                          added_damage=float(slots[lane, 0]['percent']) - rows[-1]['start_percent'])
          if self.objective == 'rest_wake':
            rows[-1]['wake_damage'] = float(combat[lane, 0]['friendly_fire_damage'])
        if self.objective == 'armada_shine':
          rows[-1].update(shine_hit=bool(window['shine_hit']), shine_ko=bool(window['shine_ko']),
                          wall_tech=bool(window['wall_tech']))
        if self.edgeguard:
          rows[-1].update(closest_ledge_distance=float(self.closest[lane]),
                          reached_ledge_region=bool(self.reached_ledge[lane]),
                          damage_after_launch=float(self.extra_damage[lane]))
        if lane in self.traces:
          trace = self.traces.pop(lane)
          sampled = trace.pop('sample')
          saved = rows[-1]['end_reason'] in ('ledge_escape', 'ground_escape')
          if self.team_save or self.objective:
            saved = rows[-1].get('success', saved)
            if not sampled and not saved:
              continue
          elif not sampled and not (ko and not self.reached_ledge[lane] and rows[-1]['damage_after_launch'] < .01):
            continue
          # Several worker processes can share one scenario directory.
          prefix = f'{os.getpid()}_' if self.team_save or self.objective else ''
          directory = self.trace_directory / f'attempt_{prefix}{self.trace_count:03d}'
          directory.mkdir(parents=True, exist_ok=True)
          (directory / 'start.mslstate').write_bytes(trace.pop('state'))
          execution = trace.pop('execution')
          config = trace.pop('execution_config')
          arrays = {key: np.asarray(value) for key, value in trace.items()}
          if execution is not None:
            arrays['execution_start'] = execution
          np.savez_compressed(directory / 'frames.npz', **arrays)
          (directory / 'info.json').write_text(json.dumps(dict(rows[-1], review_sample=sampled, controller_nerfs=config), indent=2) + '\n')
          self.trace_count += 1
    return ids, rows


class ObjectiveMetrics:
  """Score the actual drill objective, including successes without a KO."""

  def __init__(self, directory=None):
    self.directory = None if directory is None else Path(directory)
    if self.directory is not None:
      self.directory.mkdir(parents=True, exist_ok=True)
    self.total = np.zeros(3, np.int64)
    self.last = self.total.copy()

  def record(self, attempts):
    if attempts and self.directory is not None:
      with (self.directory / 'attempts.jsonl').open('a') as output:
        for row in attempts:
          output.write(json.dumps(row) + '\n')
    for row in attempts:
      self.total += (1, row['success'], row['frames'])
    return {'all': dict(zip(('attempts', 'successes', 'frames'), self.total))}

  def summary(self):
    return self._summary(self.total)

  def flush(self):
    delta = self.total - self.last
    self.last[:] = self.total
    return self._summary(delta)

  @staticmethod
  def _summary(values):
    count, successes, frames = map(int, values)
    return {'all': dict(attempts=count, successes=successes, success_rate=successes / max(count, 1),
                        duration_seconds=frames / max(count, 1) / 60)}


class Metrics:
  def __init__(self, directory=None, *, edgeguard=False):
    self.directory = None if directory is None else Path(directory)
    if self.directory is not None:
      self.directory.mkdir(parents=True, exist_ok=True)
    self.groups = {f'{melee.Character(c).name.lower()}/{band}': np.zeros(9, np.float64)
                   for c in CHARACTERS for band in PERCENT_BANDS}
    self.groups.update({melee.Character(c).name.lower(): np.zeros(9, np.float64) for c in CHARACTERS})
    self.groups['all'] = np.zeros(9, np.float64)
    self.groups.update({f'defender_policy/{policy}': np.zeros(9, np.float64)
                        for policy in ('imitation', 'learning', 'opponent')})
    if edgeguard:
      self.groups.update({f'start/{kind}': np.zeros(9, np.float64) for kind in ('launch', 'fall', 'throw')})
    self.matchups = {}
    self._logged = {key: values.copy() for key, values in self.groups.items()}

  def record(self, attempts):
    if attempts and self.directory is not None:
      with (self.directory / 'attempts.jsonl').open('a') as output:
        for row in attempts:
          output.write(json.dumps(row) + '\n')
    for row in attempts:
      key = f"{melee.Character(row['defender']).name.lower()}/{percent_band(row['start_percent'])}"
      clean_ko = (row['ko'] and row.get('attacker_deaths') == 0
                  and row.get('attacker_stock_losses') == 0)
      usable_frames = max(0, row['frames'] - row['action_delay']) if clean_ko else 0
      values = np.array([1, row['added_damage'], row['ko'], row['ko_direction'] == 'bottom',
                         row['frames'], row['frames'] if row['ko'] else 0,
                         row['end_reason'] == 'timeout', clean_ko, usable_frames])
      self.groups[key] += values
      self.groups[melee.Character(row['defender']).name.lower()] += values
      self.groups['all'] += values
      if f'start/{row.get("start")}' in self.groups:
        self.groups[f'start/{row["start"]}'] += values
      if 'defender_policy' in row:
        self.groups[f'defender_policy/{row["defender_policy"]}'] += values
      attackers = sorted(row['attackers'])
      matchup = '+'.join(melee.Character(c).name.lower() for c in attackers)
      matchup += '/vs/' + melee.Character(row['defender']).name.lower()
      self.matchups.setdefault(matchup, np.zeros(9, np.float64))[:] += values
    if self.directory is not None:
      temporary = self.directory / 'summary.json.tmp'
      temporary.write_text(json.dumps(self.summary(), indent=2, allow_nan=False) + '\n')
      temporary.replace(self.directory / 'summary.json')
      temporary = self.directory / 'matchups.json.tmp'
      temporary.write_text(json.dumps(self._summarize(self.matchups), indent=2, allow_nan=False) + '\n')
      temporary.replace(self.directory / 'matchups.json')
    names = ('attempts', 'added_damage_total', 'kos', 'bottom_kos', 'frames', 'ko_frames', 'timeouts',
             'clean_kos', 'usable_frames')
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
    for key, (count, damage, kos, bottom, frames, ko_frames, stalls, clean, usable) in groups.items():
      result[key] = dict(attempts=int(count))
      if count:
        result[key].update(added_damage=damage / count, ko_rate=kos / count,
            top_side_ko_rate=(kos - bottom) / count, bottom_ko_rate=bottom / count,
            duration_seconds=frames / count / 60, timeout_rate=stalls / count,
            clean_ko_rate=clean / count, usable_frames_per_start=usable / count)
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
  players = info.get('num_players', 3)
  controls = {p: sim_env.neutral_controllers(1) for p in range(1, players + 1)}
  outputs = {p: sim_env.neutral_controllers(1) for p in controls}
  with np.load(directory / 'frames.npz', allow_pickle=False) as data, EnvBatch(
      1, length=len(data['executed']) + 1, num_players=players, data_dir=data_dir) as env:
    env.restore(0, (directory / 'start.mslstate').read_bytes())
    env.observe()
    np.testing.assert_array_equal(env.current_frame[0], data['observations'][0])
    if execution is not None:
      execution.restore(0, data['execution_start'], execution.config_ids)
    initial = data['requested']['players'][:info.get('action_delay', 0), :players]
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
      write_startup_inputs(env.current_action_frame, native_scenarios.status(env), info['action_delay'])
      np.testing.assert_array_equal(env.current_action_frame[0], data['executed'][t])
      env.step()
      np.testing.assert_array_equal(env.current_frame[0], data['observations'][t + 1])
  return info
