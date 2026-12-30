"""Scenario setup and endings on the shared native environment lifecycle."""

import melee
from slippi_ai.msl import dtypes, scenarios as native_scenarios
import numpy as np

from slippi_ai import utils
from slippi_ai.sim_env.endgames import Recorder, Receiver, copy_controller
from slippi_ai.sim_env.observations import TEAM_IDS, write_outcomes
from slippi_ai.sim_env.scenarios import CHARACTERS, OBJECTIVE_TEAMS


ESCAPE_REASONS = [native_scenarios.END_REASONS.index(reason)
                  for reason in ('ground_escape', 'air_escape', 'ledge_escape')]


class Match:
  characters = None

  def __init__(self, owner, spec, bank, action_delay, trace_directory):
    self.owner, self.spec, self.bank = owner, spec, bank
    self.action_delay = action_delay
    self.recorder = None
    self.requested = self.recorded = None

  def close(self):
    """Release resources owned by the scenario."""

  def initialize(self):
    o = self.owner
    if self.spec.capture is not None:
      self.recorder = Recorder(o._env, self.bank, o._assignments, o._execution)
      self.recorded = np.empty(o._num_envs, dtypes.controller_input_dtype())
      if o._execution is not None:
        self.requested = np.empty_like(self.recorded)

  def configure(self):
    native_scenarios.configure(self.owner._env, seed=self.owner._seed_offset, stock_stealing=True)

  def prepare_reset(self, ids):
    if ids.size:
      native_scenarios.prepare(self.owner._env, ids)

  def start(self, ids):
    pass

  def restore(self, ids):
    pass

  def observe(self):
    return self.owner._env.current_frame

  def reward_events(self):
    return self.owner._env.buffers.reward_events[self.owner._env.t - 1]

  def mark_reward_frames(self, output, env_slice):
    pass

  def write_outcomes(self, output, needs_reset, env_slice):
    o = self.owner
    write_outcomes(o._observation_frame, o._last_step_info.terminal,
                   needs_reset, output, o._num_players, env_slice,
                   adjudicate_timeouts=self.spec.adjudicate_timeouts)

  def write_inputs(self, output, env_slice):
    # Clear this shard when the global buffer also contains replay/practice lanes.
    size = self.owner._num_envs
    env_slice = slice(0, size) if env_slice is None else env_slice
    total = output.warmup.size // self.spec.num_players
    for player in range(self.spec.num_players):
      target = slice(player * total + env_slice.start, player * total + env_slice.stop)
      for flag in (output.warmup, output.forced, output.previous_forced, output.seed_forced):
        flag[target] = False

  def controllers(self, controllers):
    return controllers

  def action_frame(self):
    return self.owner._env.current_action_frame

  def execution_active(self):
    return ~self.owner._last_step_info.terminal['done'].astype(bool)

  def before_step(self):
    if self.recorder is not None:
      np.copyto(self.recorded.view(np.uint8), self.owner._env.current_action_frame.view(np.uint8))
    return None

  def finish_step(self, is_resetting, terminal):
    pass

  def record_completed(self, terminal, frame):
    self.owner._record_completed_games(terminal, frame)

  def after_step(self, is_resetting, terminal):
    if self.recorder is not None:
      self.recorder.update(self.owner._env, self.recorded, is_resetting, terminal,
                           requested=self.requested)

  def natural_start(self, env_id):
    return False


class Endgame(Match):
  def __init__(self, owner, spec, bank, action_delay, trace_directory):
    super().__init__(owner, spec, bank, action_delay, trace_directory)
    self.receiver = None

  def configure(self):
    native_scenarios.configure(self.owner._env, kind=native_scenarios.ENDGAME,
                               seed=self.owner._seed_offset, stock_stealing=True)

  def initialize(self):
    if not self.spec.source:
      return
    from slippi_ai.sim_env.env import neutral_controllers
    o = self.owner
    self.receiver = Receiver(o._env, self.bank, self.action_delay, o._seed_offset, o._execution)
    o._last_controllers[4] = neutral_controllers(o._num_envs)
    self.logical_action = np.zeros(o._num_envs, dtypes.controller_input_dtype())
    for field in ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'):
      self.logical_action['players'][field] = .5

  def restore(self, ids):
    if self.receiver is None:
      return
    o = self.owner
    self.receiver.reset(o._env, ids)
    restored = ids[self.receiver.restored[ids]]
    assignments = self.receiver.assignments[restored, :o._num_players]
    if o._matchmaker is not None:
      o._matchmaker.restore(restored, assignments)
    else:
      o._assignments[restored] = assignments

  def observe(self):
    o = self.owner
    if self.receiver is None:
      return o._env.current_frame
    frame = self.receiver.observe(o._env.current_frame, o._last_controllers)
    from slippi_ai.sim_env.observations import _SIM_TO_MELEE_STAGE
    for lane in np.flatnonzero(self.receiver.age == 0):
      o._stage_by_env[lane] = melee.Stage(_SIM_TO_MELEE_STAGE[int(frame[lane]['stage_id'])])
    return frame

  def reward_events(self):
    events = super().reward_events()
    if self.receiver is not None:
      events = np.take_along_axis(events, self.receiver.sources, axis=1)
      events[self.receiver.age <= self.bank.prefix] = 0
    return events

  def write_inputs(self, output, env_slice):
    if self.receiver is None:
      super().write_inputs(output, env_slice)
    else:
      self.receiver.write_inputs(output, self.owner._last_controllers, env_slice)

  def action_frame(self):
    return super().action_frame() if self.receiver is None else self.logical_action

  def execution_active(self):
    active = super().execution_active()
    return active if self.receiver is None else active & ~self.receiver.warmup

  def before_step(self):
    if self.receiver is None:
      return None
    o = self.owner
    copy_controller(o._last_controllers[4], self.logical_action['players'][:, 3])
    o._env.current_action_frame['players'][np.arange(o._num_envs)[:, None], self.receiver.sources] = (
        self.logical_action['players'])
    hold = self.receiver.warmup
    self.receiver.age += 1
    return hold

  def natural_start(self, env_id):
    return bool(self.receiver is not None and self.receiver.restored[env_id])


class Practice(Match):

  def __init__(self, owner, spec, bank, action_delay, trace_directory):
    super().__init__(owner, spec, bank, action_delay, trace_directory)
    from slippi_ai.sim_env.env import neutral_controllers
    self.trace_directory = trace_directory
    self.neutral = neutral_controllers(owner._num_envs)

  @property
  def characters(self):
    return self.owner._env.match_config_view['players']['character'][:, :self.spec.num_players]

  def configure(self):
    from slippi_ai.sim_env.practice import Attempts
    o = self.owner
    if self.spec.type in OBJECTIVE_TEAMS:
      attackers = ()
      if self.spec.type in ('rest_punish', 'rest_wake'):
        attackers = self.spec.characters or CHARACTERS
      native_scenarios.configure(o._env, kind=getattr(native_scenarios, self.spec.type.upper()),
                                 attackers=attackers, seed=o._seed_offset, input_delay=self.action_delay)
      self.practice = Attempts(o._env, self.trace_directory, self.action_delay, objective=self.spec.type)
      return
    config = self.spec.combo or self.spec.edgeguard
    if self.spec.combo is not None:
      o._env.match_config_view['players']['character'][:, :3] = (1, 1, 7)
    native_scenarios.configure(o._env,
        kind=native_scenarios.COMBO if self.spec.combo is not None else native_scenarios.EDGEGUARD,
        seed=o._seed_offset, defenders=config.defenders, attackers=config.attackers,
        input_delay=self.action_delay, attacker_max_percent=config.attacker_max_percent,
        stock_stealing=True,
        allow_edgeguard=self.spec.combo.allow_edgeguard if self.spec.combo else False,
        **({'platform_grabs': True} if self.spec.combo and self.spec.combo.platform_grabs else {}),
        high_percent_probability=config.high_percent_probability if self.spec.combo else 0,
        start=0 if self.spec.combo else ('mixed', 'launch', 'fall', 'throw').index(config.start))
    self.practice = Attempts(o._env, self.trace_directory, self.action_delay,
                             edgeguard=self.spec.edgeguard is not None)

  def initialize(self):
    if self.practice.trace_directory is not None:
      self.requested = np.empty_like(self.owner._env.current_action_frame)

  def start(self, ids):
    self.practice.start(self.owner._env, ids, self.owner._execution)

  def write_inputs(self, output, env_slice):
    self.practice.write_inputs(output, self.owner._episode_frames, self.neutral, env_slice)

  def write_commands(self, block):
    # Native combo and edgeguard startups hold the defender's drawn
    # stick for the full delay. The other seats receive neutral inputs.
    remaining = np.maximum(self.action_delay - self.owner._episode_frames.astype(np.int32), 0)
    block['count'] = remaining
    if remaining.any():
      pads = block['pads']
      pads.fill(0)
      for field in ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'):
        pads[field] = .5
      pads[0]['main_stick_x'] = .5 + self.practice.status['startup_stick_x'][:, None] / 160

  def controllers(self, controllers, offset=0):
    # Discard queued commands from the previous episode before the executor
    # can retain them as pending input.
    cold = self.owner._episode_frames < self.action_delay - offset
    if not np.any(cold):
      return controllers
    return {port: utils.map_nt(lambda current, neutral: np.where(cold, neutral, current),
                               controller, self.neutral) for port, controller in controllers.items()}

  def before_step(self):
    from slippi_ai.sim_env.practice import write_startup_inputs
    o = self.owner
    write_startup_inputs(o._env.current_action_frame, self.practice.status, self.action_delay)
    for port, controller in o._last_controllers.items():
      copy_controller(controller, o._env.current_action_frame['players'][:, port - 1])
    if self.practice.traces:
      self.practice.before_step(self.requested, self.owner._env.current_action_frame)
    return None

  def finish_step(self, is_resetting, terminal):
    o = self.owner
    endings, attempts = self.practice.finish_step(o._env, ~is_resetting, terminal, o._episode_ids)
    if endings.size:
      for row in attempts:
        row['scenario'] = self.spec.name
        row['defender_policy'] = {'teacher': 'imitation', 'main': 'learning',
                                  'opponent': 'opponent'}[self.spec.policies[0]]
      o._completed_games.extend(attempts)

  def record_completed(self, terminal, frame):
    pass

  def write_outcomes(self, output, needs_reset, env_slice):
    if self.spec.type not in OBJECTIVE_TEAMS:
      super().write_outcomes(output, needs_reset, env_slice)
      return
    o = self.owner
    players = self.spec.num_players
    rows = output.reshape(players, -1)[:, env_slice]
    rows.fill(0)
    finished = o._last_step_info.terminal['done'].astype(bool) & ~needs_reset
    success = self.practice.success()[finished]
    for row, team in zip(rows, TEAM_IDS[players]):
      row['result'][finished] = success if team == OBJECTIVE_TEAMS[self.spec.type] else ~success
    rows['terminal'] = finished

  def mark_reward_frames(self, output, env_slice):
    o = self.owner
    if getattr(self, 'practice', None) is None or o._last_step_info is None:
      return
    players = self.spec.num_players
    rows = output.reshape(players, -1)[:, env_slice]
    status = self.practice.status
    # Inputs the scenario replaced in the step into this frame are not the
    # policy's actions; learners drop them from policy losses.
    for source in range(players):
      rows[source]['practice_forced'] = (status['scripted'] >> source) & 1
    # The final observation of an attempt that player zero escaped carries the
    # escape, relative to each perspective's team, for escape_reward.
    escaped = (o._last_step_info.terminal['done'].astype(bool) &
               np.isin(status['end_reason'], ESCAPE_REASONS))
    if not escaped.any():
      return
    teams = TEAM_IDS[players]
    for source in range(players):
      rows[source]['practice_escape'][escaped] = 1 if teams[source] == teams[0] else 2
