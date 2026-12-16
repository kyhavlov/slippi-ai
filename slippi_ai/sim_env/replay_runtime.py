"""Replay-backed practice. Recorded prefix, then live control of every player."""

import melee
from melee_sim import dtypes
import numpy as np

from slippi_ai import utils
from slippi_ai.sim_env.endgames import copy_controller
from slippi_ai.sim_env.observations import _SIM_TO_MELEE_STAGE, reorder_replay_players
from slippi_ai.sim_env.replay_bank import HISTORY, Bank, contacts
from slippi_ai.sim_env.replay_scores import Scores
from slippi_ai.sim_env.replay_follow import FollowThrough
from slippi_ai.sim_env.armada_defense import ArmadaDefense
from slippi_ai.sim_env.scenario_runtime import Match


def wake_at_cut(event):
  """Live diagnostic only. A completed aftermath can precede the 120f check."""
  return bool(
    event['contact']
    and event['recovered'] >= event['contact']
    and not (event['target_death'] or event['lost'] or event['escaped'])
    and event['frames'] >= event['safe_frame'] + 60
    and event['safe_frame'] >= event['contact']
  )


class ReplayPractice(Match):
  # First live action on a chunk boundary. After a partial reset include up to
  # five additional recorded frames, keeping the same physical handoff state.
  SKIP = 6
  PREFIX = HISTORY - SKIP

  def configure(self):
    super().configure()
    o = self.owner
    if self.action_delay != 18:
      raise ValueError('Replay practice currently requires 18/6 timing')
    self.bank = Bank(self.spec.bank)
    self.n = o._num_envs
    self.players = self.spec.num_players
    self.order = np.empty((self.n, self.players), int)
    self.slots = np.empty_like(self.order)
    self._characters = np.empty_like(self.order)
    self.ids = np.arange(self.n)
    self.step_count = 0
    self.pos = np.zeros(self.n, int)
    self.rows = [None] * self.n
    self.rng = np.random.default_rng(o._seed_offset)
    self.configure_scores()
    self.pool = []
    for row in self.bank.starts:
      if len(row['order']) != self.players or (
        self.spec.tasks and row['name'] not in self.spec.tasks
      ):
        continue
      if self.spec.stages and _SIM_TO_MELEE_STAGE[row['stage']] not in self.spec.stages:
        continue
      if self.spec.characters and not set(row['chars']) <= set(self.spec.characters):
        continue
      if row['partition'] != ('evaluation' if o._stop_after_game else 'practice'):
        continue
      self.pool.append(row)
    if not self.pool:
      raise ValueError(f'No eligible starts for {self.spec.name}')
    self.defense = None
    if any(r['name'] == 'armada_shine' for r in self.pool):
      if not o._stop_after_game and self.spec.policies[0] != 'teacher':
        raise ValueError('Scripted Armada defender must be excluded from learning')
      self.defense = ArmadaDefense(self.n)
    self.pools = [self.pool]
    if self.spec.balance_demonstrations:
      self.pools = [
        [r for r in self.pool if r.get('demonstrated', True) == value] for value in (True, False)
      ]
      if not all(self.pools):
        raise ValueError('Balanced practice requires demonstrated starts and opportunities')
    self.history = np.empty((HISTORY + 1, self.n), dtypes.gamestate_dtype())
    self.output = np.empty_like(o._env.current_frame)
    self.pads = np.empty((HISTORY + 1, self.n, self.players), dtypes.controller_player_dtype())
    self.commands = np.zeros_like(o._env.current_action_frame)

  def close(self):
    self.bank.close()

  def configure_scores(self):
    self.scores = Scores(self.n, self.players)
    self.follow = FollowThrough(self.scores)

  @property
  def characters(self):
    return self._characters

  def prepare_reset(self, ids):
    for lane in ids:
      if self.owner._stop_after_game:
        row = self.pool[(self.owner._seed_offset + int(lane)) % len(self.pool)]
      else:
        pool = self.pools[0] if len(self.pools) == 1 else self.pools[self.rng.integers(2)]
        row = pool[self.rng.integers(len(pool))]
      self.rows[lane] = row
      self.order[lane] = row['order']
      self.slots[lane] = row['slots']
      self._characters[lane] = row['chars']
    if ids.size:
      self.owner._env.match_config_view['players']['character'][ids, : self.players] = (
        self.characters[ids]
      )

  def restore(self, ids):
    if not ids.size:
      return
    o = self.owner
    env = o._env
    for lane in ids:
      r = self.rows[lane]
      self.history[:, lane] = self.bank.history(r)
      self.pads[:, lane] = self.bank.controls(r)
      if self.defense is not None:
        self.defense.reset(lane, self.bank, r)
      env.restore(int(lane), self.bank.read(r, 'state'), as_start=True)
      o._stage_by_env[lane] = melee.Stage(_SIM_TO_MELEE_STAGE[r['stage']])
    if env.t == env.length:
      env.reset_cursor()
    env.observe()
    self.pos[ids] = HISTORY - self.PREFIX - (-self.step_count % self.SKIP)
    # Items and controls use native IDs. Storage order depends on the viewpoint.
    source = np.take_along_axis(
      env.current_frame['slots']['source_player'][ids], self.slots[ids], axis=1
    )
    if not np.array_equal(source, self.order[ids]):
      raise ValueError('Replay role order does not match native player IDs')
    live = self.logical(env.current_frame)['slots'][:, : self.players]
    if not np.array_equal(live[ids]['char_id'], self.characters[ids]):
      raise ValueError('Replay restore changed the team or character order')
    for field in ('slots', 'followers', 'items'):
      if not np.array_equal(env.current_frame[field][ids], self.history[-1, ids][field]):
        raise ValueError(f'Replay restore changed {field} at the handoff')
    self.reset_scores(ids, live)

  def reset_scores(self, ids, live):
    self.scores.reset(
      ids, [self.rows[i] for i in ids], live, contacts(self.owner._env, self.order)[1]
    )
    self.follow.reset(ids, live)

  def logical(self, frame):
    """Map native sources to role order for actions, observations and scoring."""
    np.copyto(self.output, frame)
    reorder_replay_players(self.output, self.slots, self.order)
    return self.output

  def observe(self):
    o = self.owner
    if (self.pos <= HISTORY).any():
      frame = o._env.current_frame.copy()
      use = np.flatnonzero(self.pos <= HISTORY)
      frame[use] = self.history[self.pos[use], use]
      for port, dst in o._last_controllers.items():
        self._copy_subset(dst, use, port - 1)
    else:
      frame = o._env.current_frame
    return self.logical(frame)

  def _copy_subset(self, dst, ids, source):
    previous = self.pads[self.pos[ids], ids, source]
    dst.main_stick.x[ids] = previous['main_stick_x']
    dst.main_stick.y[ids] = previous['main_stick_y']
    dst.c_stick.x[ids] = previous['c_stick_x']
    dst.c_stick.y[ids] = previous['c_stick_y']
    dst.shoulder[ids] = previous['shoulder']
    for field in dst.buttons._fields:
      getattr(dst.buttons, field)[ids] = previous['buttons'][field]

  def write_inputs(self, output, env_slice):
    size = output.warmup.size // self.players
    env_slice = env_slice or slice(0, self.n)
    future = self.pos + self.action_delay
    for i in range(self.players):
      ix = slice(i * size + env_slice.start, i * size + env_slice.stop)
      output.warmup[ix] = self.pos < HISTORY
      output.previous_forced[ix] = self.pos <= HISTORY
      output.forced[ix] = future < HISTORY
      output.seed_forced[ix] = False
      for dst, pos in ((output.previous, self.pos), (output.future, future + 1)):
        copy_controller(
          utils.map_nt(lambda x: x[ix], dst), self.pads[np.minimum(pos, HISTORY), self.ids, i]
        )

  def action_frame(self):
    return self.commands

  def execution_active(self):
    return super().execution_active() & (self.pos >= HISTORY)

  def before_step(self):
    o = self.owner
    self.hold = self.pos < HISTORY
    if self.defense is not None:
      self.defense.apply(self)
    o._env.current_action_frame['players'][self.ids[:, None], self.order] = self.commands[
      'players'
    ][:, : self.players]
    self.pos += 1
    self.step_count += 1
    return self.hold

  def finish_step(self, is_resetting, terminal):
    o = self.owner
    env = o._env
    active = ~is_resetting & ~self.hold & ~self.follow.done
    if not active.any():
      return
    live = np.take_along_axis(env.current_frame['slots'], self.slots, axis=1)
    if (active & ~self.scores.done).any():
      self.scores.advance(live, *contacts(env, self.order), active)
    end = self.follow.advance(live, active)
    if o._stop_after_game:
      # Preserve the historical 120-frame post-contact survival comparison.
      # A training cut can be earlier, with the critic valuing the rest.
      pending = (
        (self.scores.events['contact'] > 0)
        & ~self.scores.done
        & np.isin(self.scores.kind, ('rest', 'shield_break'))
      )
      end &= ~pending
    native = terminal['done'].astype(bool)
    end |= active & native
    self.follow.done |= end
    if not end.any():
      return
    # Preserve a genuine game result. Only artificial boundaries need truncate.
    if not o._stop_after_game and (end & ~native).any():
      env.truncate(np.flatnonzero(end & ~native))
    terminal['done'][end] = True
    for i in np.flatnonzero(end):
      r = self.rows[i]
      event = dict(
        mode='replay_practice',
        scenario=self.spec.name,
        env_id=int(i),
        episode_id=int(o._episode_ids[i]),
        case=r['id'],
        task=r['name'],
        demonstrated=r.get('demonstrated', True),
        **self.follow.result(i),
        **self.scores.result(i),
      )
      if r['name'] in ('rest', 'shield_break'):
        event['survival_checked'] = bool(self.scores.done[i])
        if not o._stop_after_game and not self.scores.done[i]:
          event['success'] = wake_at_cut(event)
      if r['name'] == 'armada_shine':
        event['charged'] = bool(self.defense.charged[i])
        event['tech_pressed'] = bool(self.defense.tech[i])
      o._completed_games.append(event)

  def mark_reward_frames(self, output, env_slice):
    if self.defense is not None:
      rows = output.reshape(self.players, -1)[:, env_slice]
      rows[0]['practice_forced'] = self.defense.scripted

  def reward_events(self):
    events = super().reward_events()
    return np.take_along_axis(events, self.order, axis=1)

  def record_completed(self, terminal, frame):
    pass
