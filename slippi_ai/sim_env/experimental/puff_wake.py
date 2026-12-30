"""Rest wake credit in doubles and generated practice (victim, helper, Puff, survivor)."""

import numpy as np

from slippi_ai.sim_env.replay_follow import FollowThrough
from slippi_ai.sim_env.replay_runtime import ReplayPractice
from slippi_ai.sim_env.replay_scores import recovery_safe
from slippi_db.replay_situations import PUFF_REST

HELPER = 1
SAFE_DISTANCE = 55


class WakeFollowThrough(FollowThrough):
  """Training only. Truncate quiet positions, preserving live recovery and KO tails."""

  def __init__(self, scores):
    super().__init__(scores)
    self.helper_ground = np.zeros(scores.n, np.int32)
    self.helper_center = np.zeros(scores.n, np.int32)
    self.helper_stocks = np.zeros(scores.n, np.int32)
    self.safe_cut = np.zeros(scores.n, bool)

  def reset(self, ids, slots):
    super().reset(ids, slots)
    self.helper_ground[ids] = self.helper_center[ids] = 0
    self.helper_stocks[ids] = slots[ids, HELPER]['stocks']
    self.safe_cut[ids] = False

  def advance(self, slots, active):
    end, puff_safe = self._advance(slots, active)
    helper = slots[:, HELPER]
    lost = (helper['action_id'] <= 10) | (helper['stocks'] < self.helper_stocks)
    ready = recovery_safe(
      helper, lost, active, self.scores.edge, self.scores.floor,
      self.helper_ground, self.helper_center,
    )
    # The helper may also be a Puff. A sleeping fighter can be grounded.
    sleeping = (helper['char_id'] == 15) & np.isin(helper['action_id'], PUFF_REST)
    cut = active & ~end & puff_safe & ready & ~lost & ~sleeping
    if cut.any():
      # Both opponents must be far from BOTH teammates on this frame.
      for ally in (HELPER, 2):
        for enemy in (0, 3):
          dx = slots['pos_x'][:, ally] - slots['pos_x'][:, enemy]
          dy = slots['pos_y'][:, ally] - slots['pos_y'][:, enemy]
          cut &= dx * dx + dy * dy >= SAFE_DISTANCE ** 2
    self.safe_cut[active] = cut[active]
    return end | cut

  def result(self, i):
    return dict(super().result(i), safe_cut=bool(self.safe_cut[i]))



class PuffWake(ReplayPractice):
  """Replay the real Rest hitlag and KO before any live inputs can execute."""

  TRAINING_FOLLOW = WakeFollowThrough
  HISTORY_FRAMES = 48
  PREFIX = HISTORY_FRAMES - ReplayPractice.SKIP

  def allocate_history(self):
    if any(
      r.get('generated') != 'puff_wake' or r['name'] != 'rest' or r['chars'][2] != 15
      for r in self.pool
    ):
      raise ValueError('Use a generated Puff wake bank for puff_wake')
    # Size the history from the saved transitions. A bank may be from a
    # shorter lead-in, but all its starts need the same chunk alignment.
    length = len(self.bank.history(self.pool[0])) - 1
    if (
      length < self.action_delay + self.SKIP
      or any(r['setup'] != 1 - length for r in self.pool)
    ):
      raise ValueError('Puff wake requires one aligned lead-in length per bank')
    self.HISTORY_FRAMES = length
    self.PREFIX = length - self.SKIP
    super().allocate_history()

  def scoring_contacts(self):
    # Last-source attribution can credit a simultaneous enemy and ally hit.
    # Require the same unambiguous first-Rest event as the reward, even if
    # the hit is too late to earn a bonus. The follow timer advances next.
    source, combo = super().scoring_contacts()
    unique = super().reward_events()['rest_wakes'][:, HELPER] > 0
    sleeping = np.isin(self.scores.prev[:, 2]['action_id'], PUFF_REST)
    ignore = sleeping & ((self.follow.trigger != 0) | ~unique)
    source[ignore & (source[:, 2] == HELPER), 2] = 255
    return source, combo

  def reward_events(self):
    events = super().reward_events()
    # FollowThrough records the first exit from the opening Rest across
    # rollout boundaries. Subsequent Rests must not pay another bonus.
    first_exit = (self.follow.trigger > 0) & (self.follow.trigger == self.follow.frames)
    events['rest_wakes'][~first_exit, HELPER] = 0
    return events


def wake_credit(damage, maximum):
  """Helper credit in stocks for interrupting Rest, independent of elapsed time."""
  strength = 1 - 0.5 * np.clip((damage - 10.0) / (15 - 10), 0, 1)
  return maximum * strength


def training_roles(layout):
  """All normal seats retain their losses. Only the drill fixes a helper role."""
  learn = np.ones(layout.num_players, bool)
  credit = np.zeros(layout.num_players, np.float32)
  for group in layout.groups:
    spec = group.scenario
    if spec.type == 'puff_wake':
      roles = learn[group.player_slice].reshape(4, -1)
      roles[:] = False
      roles[HELPER] = True
      credit[group.player_slice].reshape(4, -1)[HELPER] = spec.wake_bonus
    elif spec.type == '2v2' and spec.wake_bonus:
      # Either teammate can be the helper in a full game.
      credit[group.player_slice] = (layout.policies[group.player_slice] == 'main') * spec.wake_bonus
  return learn, credit


def credit_frames(frames, maximum, live):
  """Reward t is for the transition into t+1. Use the native single-source event.

  Slot zero owns the hit, slot one is its ally. Gather the rare hits first
  so enabling ordinary matches never copies the entire player history.
  """
  credit = np.zeros_like(live, dtype=np.float32)
  rows = np.flatnonzero(maximum)
  players = frames['players']
  t, col = np.nonzero(players['rest_wakes'][1:, rows, 0])
  if not t.size:
    return credit
  seats = rows[col]
  ally = players[t, seats, 1]
  valid = (
    (ally['character'] == 15)
    & np.isin(ally['action'], PUFF_REST)
    & (frames['is_resetting'][t + 1, seats] == 0)
    & (live[t, seats] > 0)
  )
  t, seats = t[valid], seats[valid]
  damage = players['rest_wake_damage'][t + 1, seats, 1]
  credit[t, seats] = wake_credit(damage, maximum[seats])
  return credit
