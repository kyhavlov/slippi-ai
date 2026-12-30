"""Scripted ledgehog into live 2v1 practice, with ordinary match rewards."""

from bisect import bisect_right
from itertools import accumulate

import melee
from slippi_ai import msl
from slippi_ai.msl import dtypes, replay
import numpy as np

from slippi_ai import controller_nerfs, utils
from slippi_ai.sim_env.endgames import copy_controller
from slippi_ai.sim_env.experimental import ledge_openings as opening
from slippi_ai.sim_env.observations import _SIM_TO_MELEE_STAGE
from slippi_ai.sim_env.practice import ObjectiveMetrics
from slippi_ai.sim_env.replay_scores import EDGE_BOUNDS, recovery_safe
from slippi_ai.sim_env.scenario_runtime import Match

GUARD, ALLY, SAVER = opening.GUARD, opening.ALLY, opening.SAVER
CHUNK = 6
LIMIT = 420
AFTERMATH = 60
SCRIPT = opening.ANCHOR + max(
    spec.roll for group in (opening.OPENINGS, opening.OCCUPIED) for spec in group.values()
) + 1


def controllers_from_raw(raw):
  """Keep raw axes for MSL, but condition the actor on game-processed axes."""
  pad = np.zeros(raw.shape, dtypes.controller_player_dtype())
  for button, bit in zip(('A', 'B', 'X', 'Y', 'Z', 'L', 'R', 'D_UP'), (8, 9, 10, 11, 4, 6, 5, 3)):
    pad['buttons'][button] = (raw['buttons'] >> bit) & 1
  pad['shoulder'] = np.maximum(raw['l'], raw['r']) / 140.
  history = pad.copy()
  for src, dest in [('main', 'main_stick'), ('c', 'c_stick')]:
    xy = np.stack([raw[src + '_x'], raw[src + '_y']], axis=-1)
    processed = controller_nerfs.processed_stick(xy.reshape(-1, 2)).reshape(xy.shape)
    for i, axis in enumerate(('x', 'y')):
      pad[dest+'_'+axis] = .5 + xy[..., i] / 160.
      history[dest+'_'+axis] = .5 + processed[..., i] / 160.
  return pad, history


class LedgeSaveMetrics:
  """Write one attempt log and track each configured opening independently."""

  def __init__(self, directory, openings):
    self.all = ObjectiveMetrics(directory)
    self.by_opening = {entry.type: ObjectiveMetrics() for entry in openings}

  def record(self, attempts):
    result = self.all.record(attempts)
    for key, metrics in self.by_opening.items():
      result[key] = metrics.record([a for a in attempts if a['opening'] == key])['all']
    return result

  def summary(self):
    return {**self.all.summary(), **{k: m.summary()['all'] for k, m in self.by_opening.items()}}

  def flush(self):
    return {**self.all.flush(), **{k: m.flush()['all'] for k, m in self.by_opening.items()}}


class LedgeSave(Match):
  """Use one setup batch per worker so resetting lanes never touch live ones."""

  def configure(self):
    super().configure()
    if self.action_delay not in (18, 19):
      raise ValueError('Ledge saves require 18/6 or 19/4 timing')
    self.skip = 4 if self.action_delay == 19 else CHUNK
    o = self.owner
    self.n = o._num_envs
    self.lanes = np.arange(self.n)
    self.rng = np.random.default_rng(o._seed_offset)
    # Draw a type first, so roster sizes cannot bias the configured mix.
    entries = [e for e in self.spec.ledge_openings if e.probability > 0]
    self.kinds = tuple(e.type for e in entries)
    self.thresholds = tuple(accumulate(e.probability for e in entries[:-1]))
    self.pending = {key: [] for key in self.kinds}
    self.kind_by_lane = [None] * self.n
    self.rows = [None] * self.n
    self.clock = 0
    self.pos = np.zeros(self.n, int)
    self.release = np.zeros((self.n, 3), int)
    self.scripted = np.zeros_like(self.release, bool)
    self.raw = np.zeros((SCRIPT, self.n, 3), dtypes.controller_player_dtype())
    self.history = np.zeros_like(self.raw)
    self.ended = np.zeros(self.n, bool)
    self.edge, self.floor = np.zeros((2, self.n))
    self.ground, self.center = np.zeros((2, self.n), np.int32)
    self.saver_alive_at_return = np.zeros(self.n, bool)
    self.ko = np.zeros((self.n, 2), bool)
    self.prev = np.zeros_like(o._env.current_frame['slots'][:, :3])
    self.back, self.lost, self.touch, self.guard_hit = (np.full(self.n, -1) for _ in range(4))
    from slippi_ai.sim_env.env import neutral_controllers
    self.neutral = neutral_controllers(self.n)
    self.previous = neutral_controllers(self.n)
    self.setup = msl.EnvBatch(1, length=SCRIPT, num_players=3, action_format='raw',
                              data_dir=o._env.data_dir)

  def close(self):
    self.setup.close()

  @property
  def characters(self):
    return self.owner._env.match_config_view['players']['character'][:, :3]

  def prepare_reset(self, ids):
    # The matchmaker samples names for the actual roster on every reset.
    for i in ids:
      # Preserve the original RNG sequence for single-opening runs.
      index = bisect_right(self.thresholds, self.rng.random()) if self.thresholds else 0
      key = self.kind_by_lane[i] = self.kinds[index]
      pending = self.pending[key]
      if not pending:
        starts = opening.sample(self.rng, 1, opening=key, max_percent=self.spec.ledge_max_percent)
        pending.extend(r for r in starts if not self.spec.stages
                       or _SIM_TO_MELEE_STAGE[int(r.stage)] in self.spec.stages)
        if not pending:
          raise ValueError('No enabled ledge-save stages')
      r = self.rows[i] = pending.pop()
      self.characters[i] = (r.guard, r.ally, r.saver)
      self.owner._env.match_config_view['stage'][i] = int(r.stage)
      self.owner._stage_by_env[i] = melee.Stage(_SIM_TO_MELEE_STAGE[int(r.stage)])

  def restore(self, ids):
    # Align the common anchor to the first predicted input. Individual
    # releases on the original six-frame grid may split a four-frame block.
    extra = self.action_delay - opening.PRE + (-self.clock % self.skip)
    env = self.owner._env
    for i in ids:
      r = self.rows[i]
      self.edge[i], self.floor[i] = EDGE_BOUNDS[int(r.stage)]
      opening.prepare(self.setup, [r], ['live'], extra_lead=extra)
      env.copy_matches_from(self.setup, [i], [0])
      env.current_frame[i] = self.setup.current_frame[0]
      self.pos[i] = self.setup.t
      self.raw[:, i], self.history[:, i] = controllers_from_raw(
          self.setup.action_view['players'][:, 0, :3])
      self.release[i] = opening.ANCHOR + np.array([
          r.opening.roll, r.ally_live, r.saver_live])
      if (self.release[i] % CHUNK).any():
        raise ValueError('Script must end at a full action block')
    self.back[ids] = self.lost[ids] = self.touch[ids] = self.guard_hit[ids] = -1
    self.ground[ids] = self.center[ids] = 0
    self.saver_alive_at_return[ids] = False
    self.ko[ids] = False
    self.ended[ids] = False
    self.scripted[ids] = False

  def observe(self):
    # The writer received neutral on scripted seats. Observations and value
    # inputs must see the command actually sent on the previous frame.
    for port, dst in self.owner._last_controllers.items():
      p = port - 1
      mask = self.pos <= self.release[:, p]
      if mask.any():
        prev = self.history[np.minimum(self.pos - 1, SCRIPT - 1), self.lanes, p]
        copy_controller(self.previous, prev)
        utils.map_nt(lambda x, y: np.copyto(x, y, where=mask), dst, self.previous)
    return super().observe()

  def write_inputs(self, output, env_slice):
    # Input i produces observation i+1 on this tape.
    width = output.warmup.size // 3
    env_slice = env_slice or slice(0, self.n)
    future = self.pos + self.action_delay
    for port in range(3):
      ix = slice(port * width + env_slice.start, port * width + env_slice.stop)
      cutoff = self.release[:, port]
      output.warmup[ix] = self.pos < cutoff
      output.previous_forced[ix] = self.pos <= cutoff
      output.forced[ix] = future < cutoff
      output.seed_forced[ix] = False
      for dst, t in ((output.previous, self.pos - 1), (output.future, future)):
        copy_controller(utils.map_nt(lambda x: x[ix], dst),
                        self.history[np.minimum(t, SCRIPT - 1), self.lanes, port])

  def remaining_script(self):
    return np.maximum(self.release.T - self.pos, 0)

  def write_commands(self, block):
    block['count'] = np.minimum(self.remaining_script(), block['pads'].shape[-1])
    for port, i in zip(*np.nonzero(block['count'])):
      count = block['count'][port, i]
      block['pads'][port, i, :count] = self.history[self.pos[i]:self.pos[i]+count, i, port]

  def controllers(self, controllers):
    # Prevent unused sampled inputs from entering the SDI guard.
    forced = self.pos[:, None] < self.release
    if not forced.any():
      return controllers
    return {p: utils.map_nt(lambda x, y: np.where(forced[:, p-1], y, x), pad, self.neutral)
            for p, pad in controllers.items()}

  def before_step(self):
    env = self.owner._env
    self.prev[:] = env.current_frame['slots'][:, :3]
    self.scripted[:] = self.pos[:, None] < self.release
    i, p = np.nonzero(self.scripted)
    env.current_action_frame['players'][i, p] = self.raw[self.pos[i], i, p]
    self.clock += 1
    self.pos += 1

  def mark_reward_frames(self, output, env_slice):
    # The reward frame describes the transition INTO the current observation.
    output.reshape(3, -1)[:, env_slice]['practice_forced'] = self.scripted.T

  def finish_step(self, is_resetting, terminal):
    env = self.owner._env
    slots = env.current_frame['slots'][:, :3]
    active = ~is_resetting & ~self.ended
    age = self.pos - opening.ANCHOR
    hit = slots['percent'] > self.prev['percent']
    captured = (slots['action_id'] >= 223) & (slots['action_id'] <= 232)
    # The opening shine is intentional. Cancel later interrupted scripts,
    # padding only to the next complete block. Already queued policy actions
    # were sampled under the planned context, which PPO retains verbatim.
    cancel = (hit | captured) & (self.pos[:, None] < self.release)
    cancel &= (active & (age >= opening.ALLY_LIVE))[:, None]
    for i, p in zip(*np.nonzero(cancel)):
      stop = self.pos[i] + (-self.clock % CHUNK)
      self.release[i, p] = stop
      for commands in (self.raw, self.history):
        commands[self.pos[i]:stop, i, p] = self.history[-1, i, p]

    if hit.any():
      sources = replay.contacts(env)[0]
      for port, times in ((ALLY, self.touch), (GUARD, self.guard_hit)):
        credit = active & hit[:, port] & (sources[:, port] == SAVER) & (times < 0)
        times[credit] = age[credit]
    ally = slots[:, ALLY]
    lost = ally['stocks'] == 0
    first = active & (age > 0) & (self.lost < 0) & (self.back < 0)
    # Latch death even during a star KO. Leave enough simulation for the
    # stock debit and reward before starting the usual aftermath countdown.
    self.ko |= first[:, None] & opening.knocked_out(slots[:, ALLY:SAVER+1])
    safe = recovery_safe(ally, self.ko[:, 0], first, self.edge, self.floor, self.ground, self.center)
    returned = first & safe & ~self.ko[:, 0]
    self.lost[first & lost] = age[first & lost]
    self.back[returned] = age[returned]
    self.saver_alive_at_return[returned] = ~self.ko[returned, 1]
    outcome = np.maximum(self.lost, self.back)
    native = terminal['done'].astype(bool)
    end = active & (native | (age >= LIMIT) | ((outcome >= 0) & (age >= outcome + AFTERMATH)))
    if not end.any():
      return
    if not self.owner._stop_after_game and (end & ~native).any():
      env.truncate(np.flatnonzero(end & ~native))
    terminal['done'][end] = True
    self.ended |= end
    for i in np.flatnonzero(end):
      r = self.rows[i]
      helped = 0 < self.touch[i] <= self.back[i]
      alive = not opening.knocked_out(slots[i, ALLY:SAVER+1]).any()
      guard_data = (dict(fox_stocks=r.stocks, fox_hit=int(self.guard_hit[i]))
                    if r.occupied_by is None else
                    dict(guard=int(r.guard), guard_stocks=r.stocks,
                         guard_hit=int(self.guard_hit[i])))
      self.owner._completed_games.append(dict(
          mode='ledge_save', scenario=self.spec.name, opening=self.kind_by_lane[i],
          env_id=int(i), frames=int(age[i]),
          episode_id=int(self.owner._episode_ids[i]), stage=int(r.stage), side=r.side,
          ally=int(r.ally), saver=int(r.saver), action=r.action,
          back=int(self.back[i]), death=int(self.lost[i]), hit=int(self.touch[i]),
          ally_percent=r.ally_percent, saver_alive_at_return=bool(self.saver_alive_at_return[i]),
          survived=alive, success=bool(helped and self.saver_alive_at_return[i]), **guard_data))

  def record_completed(self, terminal, frame):
    # This objective is diagnostic only. Match.write_outcomes gives true
    # match endings normal rewards and bootstraps all artificial cutoffs.
    pass
