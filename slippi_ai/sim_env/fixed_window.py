"""Pack a fixed evaluation window once, including every intermediate POST."""
import numpy as np

from slippi_ai import controller_nerfs, types, utils
from slippi_ai.controller_lib import neutral_controller
from slippi_ai.sim_env.env import SimStepInfo
from slippi_ai.sim_env.observations import GameBatch, GameBatchBuffer
from slippi_ai.sim_env.scenario_runtime import Match


class FixedWindow:
  """Reusable port-major buffers for known inputs with no mid-window resets."""

  def __init__(self, env, stride):
    if (type(env._scenario) is not Match or not env._stop_after_game or env._fake
        or env._matchmaker is not None
        or env._team_holds is not None or env._inactivity_limit
        or env._scenario.recorder is not None):
      raise ValueError('Native windows require ordinary fixed games without extra callbacks')
    if not 0 < stride <= env._env.length:
      raise ValueError('Invalid native window length')
    self.env = env
    self.stride = stride
    self.n = n = env._num_envs
    ports = env._ports
    rows = n * stride
    self.controls = {p: neutral_controller([rows]) for p in ports}
    self.execution = env._execution
    if self.execution is None:
      self.writer = controller_nerfs.NativeWriter(
          ports, self.controls, None, rows, env._env.action_view.dtype)
    else:
      # All ports share the same executor as scalar stepping. Bind each
      # writer to its own chronological slice of the history buffer.
      self.writers = [
          controller_nerfs.NativeWriter(
              ports, utils.map_nt(lambda x: x[j*n:(j+1)*n], self.controls),
              self.execution, n, env._env.action_view.dtype)
          for j in range(stride)]
      self.saved = [(e.state, np.empty_like(e.state)) for _, e, _, _ in self.execution.groups]
    self.reset = np.zeros(rows, bool)
    arrays = utils.map_single_structure(
        lambda dtype: np.empty(rows * len(ports), dtype=dtype),
        types.reify_tuple_type(GameBatch))
    self.batch = GameBatchBuffer(arrays, len(ports))
    # Group each column by port, time and lane. The last
    # two dimensions are contiguous for each physical port.
    self.game = utils.map_nt(
        lambda x: x.reshape(len(ports), stride, n), self.batch.game)

  def advance(self, commands):
    env = self.env
    native = env._env
    n, count = self.n, self.stride
    if commands.shoulder.shape != (count, len(env._ports)*n):
      raise ValueError('Mismatched command window')
    if native.t + count > native.length:
      native.reset_cursor()
    start = native.t
    inputs = native.action_view[start:start+count]
    if self.execution is None:
      by_port = {p: utils.map_nt(
          lambda x: np.ascontiguousarray(x[:, i*n:(i+1)*n]).reshape(-1), commands)
                 for i, p in enumerate(env._ports)}
      self.writer.write(inputs.reshape(-1), by_port)
    else:
      pads = [{p: utils.map_nt(lambda x: x[j, i*n:(i+1)*n], commands)
               for i, p in enumerate(env._ports)} for j in range(count)]
      previous = env.last_step_info.terminal['done'].astype(bool)
      for state, saved in self.saved:
        np.copyto(saved.view(np.uint8), state.view(np.uint8))
      for j, writer in enumerate(self.writers):
        writer.write(inputs[j], pads[j], ~previous if j == 0 else None)
    live = env._evaluation_active
    native.step_window(count, None if live.all() else np.broadcast_to(live, (count, n)))
    frames = native.gamestate_view[start+1:native.t+1]
    terminals = native.terminal_view[start:native.t].copy()
    # The first done row is the only one that scores. Later rows are frozen.
    ended = terminals['done'].astype(bool)
    active = np.empty_like(ended)
    active[0] = live
    active[1:] = live & ~ended[:-1]
    terminals['done'] &= active
    env._episode_frames += active.sum(axis=0)
    live &= ~ended[-1]
    used = count if live.any() else int(np.flatnonzero(active.any(axis=1))[-1])+1
    if self.execution is not None and terminals['done'][:-1].any():
      # A completed game freezes in MSL. Recompute only controller history
      # to match the scalar one-shot done mask, including its RNG position.
      for state, saved in self.saved:
        np.copyto(state.view(np.uint8), saved.view(np.uint8))
      for j in range(used):
        self.writers[j].write(inputs[j], pads[j], ~previous)
        previous = terminals[j]['done'].astype(bool)
    native.t = start + used
    last = native.t - 1
    env._last_step_info = SimStepInfo(terminals[used-1], last)
    env._observation_frame = frames[used-1]
    env.team_pass_frames[:] = active[used-1]
    env.team_passes[:] = native.buffers.team_passes[last].sum(axis=1) * active[used-1]
    for port in env._ports:
      utils.map_nt(lambda dst, src: np.copyto(dst, src[(used-1)*n:used*n]),
                   env._last_controllers[port], self.controls[port])
    # Only terminal rows require Python game records. Their combat counters
    # remain valid through the end of the window because lanes never reset.
    finished = []
    for j in np.flatnonzero(terminals['done'].any(axis=1)):
      env._record_completed_games(terminals[j], frames[j])
      finished.append((int(j), env.pop_completed_games()))
    self.batch.fill(frames.reshape(-1), self.reset, self.controls)
    return self.game, used, finished
