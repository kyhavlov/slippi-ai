"""Consume already committed commands in native windows, in POST order."""

import numpy as np

from slippi_ai import controller_nerfs
from slippi_ai.msl.env_batch import WindowTrace
from slippi_ai.sim_env.env import neutral_controllers
from slippi_ai.sim_env.practice import write_startup_inputs
from slippi_ai.sim_env.scenario_runtime import Match, Practice
from slippi_ai.sim_env.replay_runtime import ReplayPractice
from slippi_ai.sim_env.target_switch import TargetSwitch, LIVE_FRAMES


class TemporalSteps:
  """Stage native rows, retaining the simulator's ordinary publication clock.

  Never preselect the next opponent or advance an episode through a reset.
  A finished match freezes in MSL. Only its replacement has to catch up
  when a reset falls inside the staged interval.
  """

  def __init__(self, env):
    self.env = env
    self.native = native = env._env
    self.practice = type(env._scenario) is Practice
    self.replay = isinstance(env._scenario, ReplayPractice)
    if not self.supports(env):
      raise ValueError('This scenario requires scalar simulation')
    self.trace = WindowTrace(native, holds=env._team_holds is not None,
                             practice=self.practice, contacts=self.replay)
    # Speculatively encode only the already committed pad queue. The
    # chronological pass still owns the real executor and trace recorder.
    execution = env._execution
    scratch = {p: neutral_controllers(env._num_envs) for p in env._ports}
    self.writer = controller_nerfs.NativeWriter(
        env._ports, scratch, execution, env._num_envs, native.action_view.dtype)
    self.saved = ([] if execution is None else [
        (e.state.view(np.uint8), np.empty_like(e.state).view(np.uint8))
        for _, e, _, _ in execution.groups])
    self.neutral = np.zeros((), native.action_view.dtype)
    for key in ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'):
      self.neutral['players'][key][:] = .5
    self.pending = 0

  @staticmethod
  def supports(env):
    rt = env._scenario
    if env._fake or rt.recorder is not None or env._inactivity_limit or rt.requested is not None:
      return False
    if env._stop_after_game:
      return (isinstance(rt, ReplayPractice) and rt.defense is None
              and rt.variants is None)
    return type(rt) in (Match, Practice)

  def capacity(self, limit):
    env, native = self.env, self.native
    if self.replay:
      rt = env._scenario
      live = env._evaluation_active
      if not live.any() or np.any(rt.pos < rt.HISTORY_FRAMES):
        return 1
      if isinstance(rt, TargetSwitch):
        limit = min(limit, LIVE_FRAMES - int(rt.age[live].max()))
      else:
        limit = min(limit, rt.follow.safe_steps(live))
    elif env.last_step_info.terminal['done'].any():
      return 1
    if self.practice:
      limit = min(limit, max(1, env._scenario.action_delay))
    if self.replay and native.t < native.length:
      return min(limit, native.length - native.t)
    return min(limit, native.length)

  def stage(self, commands):
    """Stage committed port dictionaries without consuming an observation.

    A training worker must clear the old delay queue after every reset,
    including resets observed while consuming this block.
    """
    env, native = self.env, self.native
    count = len(commands)
    if self.pending or not 1 < count <= self.capacity(count):
      raise ValueError('Invalid or overlapping native window')
    # The worker has already published all rows through native.t.
    # Wrap before a full call instead of splitting it at the ring end.
    if native.t + count > native.length:
      native.reset_cursor()
    start = native.t
    for state, saved in self.saved:
      np.copyto(saved, state)
    mask = None
    if self.replay:
      rt = env._scenario
      mask = np.broadcast_to(env._evaluation_active, (count, env._num_envs))
      logical = np.empty_like(rt.commands)
    try:
      for j, pads in enumerate(commands):
        action = native.action_view[start + j]
        if self.replay:
          self.writer.write(logical, pads, rt.execution_active() if j == 0 else None)
          action['players'][rt.ids[:, None], rt.order] = logical['players'][:, :rt.players]
        elif self.practice:
          # Apply the same startup mask before the executor as at publication.
          # A forced stick alone cannot clear the executor's SDI history.
          rt = env._scenario
          self.writer.write(action, rt.controllers(pads, offset=j))
          write_startup_inputs(action, rt.practice.status, rt.action_delay - j)
        else:
          self.writer.write(action, pads)
    finally:
      for state, saved in self.saved:
        np.copyto(state, saved)
    native.window_trace = self.trace
    native.step_window(count, mask)
    native.t = start
    self.pending = count

  def consume(self):
    """Expose one POST. Later rows remain private to this worker."""
    env, native = self.env, self.native
    if not self.pending:
      raise RuntimeError('No staged input')
    self.pending -= 1
    resetting = env.last_step_info.terminal['done'].astype(bool)
    if self.replay:
      resetting.fill(False)
    if resetting.any():
      self._resume(resetting)
    else:
      native.t += 1
    terminal = native.terminal_view[native.t - 1].copy()
    if self.replay:
      terminal['done'] &= env._evaluation_active
    return resetting, terminal

  def _resume(self, resetting):
    """Refill affected lanes from their reset POST, preserving all other rows."""
    env, native = self.env, self.native
    t = native.t
    ids = np.flatnonzero(resetting)
    env._prepare_matchups(ids)
    native.t += 1  # Write the entry into the new POST, preserving the terminal.
    native.reset_matches(ids)
    native.t = t
    # Every remaining frame lies inside the new input delay. Neutral
    # requests pass through reset execution unchanged. Native practice
    # owns any startup overrides. A second terminal also freezes in place.
    count = self.pending + 1
    native.action_view[t+1:t+count, resetting] = self.neutral
    mask = np.ones((count, env._num_envs), bool)
    mask[0] = False
    self.trace.lanes = resetting
    try:
      native.step_window(count, mask)
    finally:
      self.trace.lanes = None
    native.t = t + 1

  def advance(self, commands):
    if not self.pending:
      return self.env.advance(commands)
    reset = self.env.advance(commands, window=self)
    if not self.pending:
      self.native.window_trace = None
    return reset


class ReplayStepper:
  """Run one clock tick after the caller pushes each actor's current POST.

  Each (agent, rows) pair maps that actor's seats into port-major order.
  Actor clocks can differ. Only commands already in every delay queue
  are read ahead. Observations, scores and queue pops stay framewise.
  """

  def __init__(self, env, actors, width=4):
    from slippi_ai.sim_env.inference_pages import decoder_table
    if not env._stop_after_game or not isinstance(env._scenario, ReplayPractice):
      raise ValueError('Expected a fixed replay evaluation')
    self.agents = [actor for actor, _ in actors]
    if not actors or type(width) is not int or not 1 <= width <= min(a.delay for a in self.agents):
      raise ValueError('Window must fit every actor delay')
    seats = np.concatenate([rows for _, rows in actors])
    self.inverse = np.argsort(seats)
    if not np.array_equal(seats[self.inverse], np.arange(env._num_players * env._num_envs)):
      raise ValueError('Every physical replay seat must be assigned exactly once')
    self.tables = [decoder_table(a.embed_controller) for a in self.agents]
    self.window = TemporalSteps(env)
    self.width = width

  def step(self):
    import jax
    from slippi_ai import utils
    from slippi_ai.sim_env.inference_pages import decode_commands
    window = self.window
    if not window.pending:
      count = window.capacity(self.width)
      queued = jax.device_get([[x.controller_state for x in a.peek_n(count)]
                               for a in self.agents])
      self.codes = queued
      actions = [decode_commands(table, utils.map_nt(lambda *xs: np.stack(xs), *codes))
                 for table, codes in zip(self.tables, queued, strict=True)]
      n = window.env._num_envs
      joined = utils.map_nt(lambda *xs: np.concatenate(xs, axis=1)[:, self.inverse], *actions)
      self.pads = [{p: utils.map_nt(lambda x: x[j, i*n:(i+1)*n], joined)
                    for i, p in enumerate(window.env._ports)} for j in range(count)]
      if count > 1:
        window.stage(self.pads)
      self.index = 0
    i = self.index
    self.index += 1
    for agent in self.agents:
      agent.pop()
    window.advance(self.pads[i])
    return [codes[i] for codes in self.codes]
