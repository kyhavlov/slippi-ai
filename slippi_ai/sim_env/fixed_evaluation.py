"""One synchronized batch of complete games across CPU shards and delayed actors.

For fixed schedules only. Each worker owns its native environment and each
actor retains the same physical rows for the entire evaluation.
"""
from collections import Counter
import multiprocessing as mp
import time
import traceback

import numpy as np

from slippi_ai import utils
from slippi_ai.sim_env.env import SimBatchedEnvironment
from slippi_ai.sim_env.inference_pages import FixedPanel


def _advance_window(env, commands, emit):
  """Diagnostic callback path for inspecting the environment after each POST.

  Restricted to ordinary fixed matches. No per-step callbacks that could
  alter inputs or reset an episode are allowed between the four native steps.
  """
  from slippi_ai.sim_env.env import SimStepInfo
  from slippi_ai.sim_env.scenario_runtime import Match

  if (type(env._scenario) is not Match or not env._stop_after_game or env._fake
      or env._matchmaker is not None or env._execution is not None
      or env._team_holds is not None or env._inactivity_limit
      or env._scenario.recorder is not None):
    raise ValueError('Native windows require ordinary, fixed, unmodified games')
  native = env._env
  n = env._num_envs
  count = len(commands.shoulder)
  if count > native.length or count < 1:
    raise ValueError('Invalid native window length')
  if native.t + count > native.length:
    native.reset_cursor()
  start = native.t
  inputs = []
  for j in range(count):
    by_port = {
        port: utils.map_nt(lambda x: x[j, i*n:(i+1)*n], commands)
        for i, port in enumerate(env._ports)}
    env._controller_writer.write(native.action_view[start+j], by_port)
    inputs.append(by_port)
  live = env._evaluation_active
  mask = None if live.all() else np.broadcast_to(live, (count, n))
  native.step_window(count, mask)
  reset = np.zeros(n, bool)
  for j, controls in enumerate(inputs):
    t = start+j
    frame = native.gamestate_view[t+1]
    terminal = native.terminal_view[t].copy()
    terminal['done'] &= live
    env.team_pass_frames[:] = live
    env.team_passes[:] = native.buffers.team_passes[t].sum(axis=1) * live
    env._episode_frames += live
    env._last_step_info = SimStepInfo(terminal, t)
    env._observation_frame = frame
    live &= ~terminal['done'].astype(bool)
    if terminal['done'].any():
      # Native matches freeze on their last frame for the rest of the window.
      env._record_completed_games(terminal, frame)
    batch = env.game_batch_buffers
    batch.fill(frame, reset, controls)
    emit(j, batch.game)
    if not live.any():
      break


def _simulate(env, channel, shared, start, n, observer, native_window):
  port = shared.worker(start, n)
  batch = env.game_batch_buffers
  if batch.game.stage.shape != (n * len(shared.pages.actor),):
    raise ValueError('Environment POV count differs from the panel')
  reset = np.zeros(n, bool)
  env.write_current_game(batch, ~reset)
  port.write(batch.game)
  channel.send((0, []))
  live = np.ones(n, bool)
  tick = 0
  window = None
  if native_window:
    from slippi_ai.sim_env.fixed_window import FixedWindow
    window = FixedWindow(env, shared.pages.stride)

  def collect(last_tick, results):
    finished = []
    for result in results:
      i = result['env_id']
      if not 0 <= i < n or not live[i]:
        raise RuntimeError('Invalid or duplicate lane')
      live[i] = False
      if observer is not None:
        observer.finish(result)
      finished.append(dict(result, env_id=start+i, last_tick=last_tick))
    return finished

  while live.any():
    at, adjudicate = channel.recv()
    if at != tick:
      raise RuntimeError('Simulation and actor clocks diverged')
    if adjudicate:
      env.finish_games()
      finished = collect(tick-1, env.pop_completed_games())
      if live.any() or not all(r['tail_timeout'] for r in finished):
        raise RuntimeError('Incomplete tail adjudication')
    else:
      codes, commands = port.read()
      finished = []
      if window is not None:
        game, used, records = window.advance(commands)
        port.write_window(game, used)
        for j, results in records:
          finished.extend(collect(tick+j, results))
      else:
        for j in range(shared.pages.stride):
          if observer is not None:
            observer.observe(env, tick+j, live, utils.map_nt(lambda x: x[j], codes))
          env.advance(utils.map_nt(lambda x: x[j], commands))
          env.write_current_game(batch, reset)
          port.write(batch.game)
          finished.extend(collect(tick+j, env.pop_completed_games()))
          if not live.any():
            break
    tick += shared.pages.stride
    channel.send((tick, finished))


def _worker(shared, start, options, seeds, observer_factory, native_window, channel):
  try:
    env = SimBatchedEnvironment(**options)
    try:
      if seeds is not None:
        env._env.match_config_view['random_seed'][:] = seeds
        env.reset()
        np.testing.assert_array_equal(env._env.match_config_view['random_seed'], seeds)
      observer = observer_factory(env, start) if observer_factory is not None else None
      _simulate(env, channel, shared, start, options['num_envs'], observer, native_window)
    finally:
      env.stop()
  except Exception:
    channel.send((None, traceback.format_exc()))
    raise
  finally:
    channel.close()


def _matchups(owners, counts, fraction):
  """One budget per matchup across all its workers and both side assignments."""
  if not 0 <= fraction < 1:
    raise ValueError('tail_fraction must be in [0, 1)')
  groups, totals = [], Counter()
  start = 0
  for count in counts:
    ids = np.sort(owners[:, start:start+count], axis=0)
    if fraction and np.any(ids != ids[:, :1]):
      raise ValueError('A sim shard must stay within one matchup for tail adjudication')
    key = tuple(ids[:, 0]) if fraction else ()
    groups.append(key)
    totals[key] += count
    start += count
  return groups, totals, {k: int(n*fraction) for k, n in totals.items()}


def evaluate_fixed(agents, rows, shards, *, stride=4, tail_fraction=0.01,
                   seeds=None, observer_factory=None, native_window=False,
                   on_game=None, progress=None, ctx=None):
  """Evaluate preconfigured JaxDelayedAgents, adjudicating stragglers by stocks and percent.

  The default ends the last 1% of each matchup at the next barrier. Pass
  tail_fraction=0 explicitly only for protocols requiring the full clock.
  Each shard must use a single set of actors, in either side assignment.

  rows[i] = (ports, games) in actor i's exact sampling order, zero-based.
  shards lists SimBatchedEnvironment keyword dicts in global lane order.
  Optional seeds override the native match seeds in that order. A picklable
  observer_factory(env, first_lane) can add per-game stats on workers with
  observe(env, tick, live, codes) and finish(local_result). Call on the
  device hosting the agents. Use fresh agents and the same stride as the
  looped policy. All workers must use stop_after_game and finite games.
  """
  if native_window and observer_factory is not None:
    raise ValueError('Native windows do not support stateful pre-step observers')
  ctx = ctx or mp.get_context('forkserver')
  if ctx.get_start_method() == 'fork':
    raise ValueError('Fork is unsafe with JAX')
  counts = [s['num_envs'] for s in shards]
  if not counts or min(counts) <= 0 or any(
      not s.get('stop_after_game') or (s.get('max_frame_id') or 0) <= 0 for s in shards):
    raise ValueError('Expected nonempty single-game shards with a frame limit')
  n = sum(counts)
  if seeds is not None and np.shape(seeds) != (n,):
    raise ValueError('Expected one seed per game')
  panel = FixedPanel(ctx, agents, rows, n, stride)
  owners = panel.shared.pages.actor
  groups, outstanding, limits = _matchups(owners, counts, tail_fraction)
  jobs = []
  results = [None] * n
  timings = dict(wait=0., controls=0., submit=0.)
  started = time.monotonic()
  try:
    start = 0
    for config, count in zip(shards, counts, strict=True):
      end = start + count
      parent, child = ctx.Pipe()
      sub = None if seeds is None else seeds[start:end]
      p = ctx.Process(target=_worker,
                      args=(panel.shared, start, config, sub, observer_factory, native_window, child))
      p.start()
      child.close()
      jobs.append((p, parent, start, end))
      start = end
    remaining = counts.copy()
    unplayed = n
    tick = 0
    active = set(panel.active)
    close = set()
    forced = 0
    while unplayed:
      before = time.monotonic()
      changed = False
      for k, (process, channel, start, end) in enumerate(jobs):
        if not remaining[k]:
          continue
        if not channel.poll(900):
          raise TimeoutError(f'Worker {k} at tick {tick}, exit={process.exitcode}')
        t, finished = channel.recv()
        if t is None:
          raise RuntimeError(finished)
        if t != tick:
          raise RuntimeError('Wrong simulation tick')
        for game in finished:
          lane = game['env_id']
          if not start <= lane < end or results[lane] is not None:
            raise RuntimeError('Unexpected game result')
          results[lane] = game
          outstanding[groups[k]] -= 1
          forced += int(game.get("tail_timeout", False))
          remaining[k] -= 1
          unplayed -= 1
          if on_game is not None:
            on_game(game)
          changed = True
      if not unplayed:
        break
      if changed:
        close = {k for k, nleft in outstanding.items() if 0 < nleft <= limits[k]}
        if tail_fraction:
          active = {i for k, nleft in outstanding.items() if nleft and k not in close for i in k}
      now = time.monotonic()
      timings['wait'] += now - before
      panel.pop(tick, active)
      for k, (_, channel, _, _) in enumerate(jobs):
        if remaining[k]:
          channel.send((tick, groups[k] in close))
      submit = time.monotonic()
      timings['controls'] += submit - now
      panel.submit(tick)
      timings['submit'] += time.monotonic() - submit
      if progress is not None:
        progress(dict(tick=tick, games=n-unplayed, actors=len(active),
                      tail_timeouts=forced, seconds=time.monotonic()-started, **timings))
      tick += stride
    for p, *_ in jobs:
      p.join(60)
      if p.exitcode != 0:
        raise RuntimeError(f'Simulation worker failed with status {p.exitcode}')
    if progress is not None:
      progress(dict(tick=tick, games=n, actors=0, tail_timeouts=forced,
                    seconds=time.monotonic()-started, **timings))
    return results
  finally:
    for p, channel, *_ in jobs:
      channel.close()
      if p.is_alive():
        p.terminate()
    for p, *_ in jobs:
      p.join(5)
