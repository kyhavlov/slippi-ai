"""Replay labels shared by the two opt-in HAL O59 imitation objectives."""

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np
from scipy.signal import lfilter

HORIZON = 60
CALIBRATION_WINDOWS = 65_536
RETURN_DROPOUT = 0.2


@dataclass(frozen=True)
class Config:
  awr: bool = False
  return_conditioning: bool = False
  inference_return: float | None = None

  def __post_init__(self):
    if self.inference_return is not None:
      if not self.return_conditioning or not math.isfinite(self.inference_return):
        raise ValueError('inference_return requires return conditioning and a finite target')

  @property
  def enabled(self) -> bool:
    return self.awr or self.return_conditioning


class RewardWeights(NamedTuple):
  damage_ratio: float
  stock_scale: float
  win_reward: float

  @classmethod
  def from_config(cls, config):
    return cls(*(config[field] for field in cls._fields))

  def apply(self, events):
    return np.einsum('i,ij->j', np.asarray(self, dtype=np.float32), events)


class Labels(NamedTuple):
  full: np.ndarray | tuple = ()
  near: np.ndarray | tuple = ()
  present: np.ndarray | tuple = ()


def team_sides(players, port, singles):
  if singles:
    return (port,), tuple(sorted(p for p in players if p != port))
  team = players[port].get('team')
  return (
    tuple(sorted(p for p in players if players[p].get('team') == team)),
    tuple(sorted(p for p in players if players[p].get('team') != team)),
  )


def _events(game, sides, human):
  percents, stocks, observed = [], [], []
  for side in sides:
    players = [game.field(f'p{port}') for port in side]
    percents.append(
      np.stack([p.field('percent').to_numpy(zero_copy_only=False) for p in players]).astype(
        np.float32
      )
    )
    stocks.append(
      np.stack([p.field('stocks_left').to_numpy(zero_copy_only=False) for p in players]).astype(
        np.int32
      )
    )
    if human:
      # Peppi's missing post frames are zero-filled in Arrow with is_dead set.
      observed.append(
        np.stack([~p.field('is_dead').to_numpy(zero_copy_only=False) for p in players])
      )
  return percents, stocks, observed


def _unseen_share(stocks, observed):
  """A local slice can begin after an eliminated teammate's last observed zero."""
  for s, known in zip(stocks, observed):
    if len(s) == 1 or known[:, 0].all():
      continue
    before_first_post = ~np.logical_or.accumulate(known, axis=1)[:, :-1]
    returns = (before_first_post & known[:, 1:] & (s[:, 1:] > 0)).any(axis=0)
    donor = ((s[:, :-1] > s[:, 1:]) & known[:, :-1] & known[:, 1:]).any(axis=0)
    if (returns & donor).any():
      return True
  return False


def reward_events(percents, stocks, observed=(), terminal_row=None):
  """Net damage, stocks and stockout events on entry to each recorded row."""
  damage = [
    np.nan_to_num(np.maximum(np.diff(p, axis=-1), 0), nan=0, posinf=0, neginf=0) for p in percents
  ]
  deltas = [s[:, :-1] - s[:, 1:] for s in stocks]
  if len(observed):
    for s, percent, stock, known in zip(stocks, damage, deltas, observed):
      missing = ~(known[:, :-1] & known[:, 1:])
      percent[missing] = 0
      stock[missing] = 0
      restored = ~known[:, :-1] & known[:, 1:] & (s[:, 1:] > 0)
      if len(s) > 1 and restored.any():
        last_post = np.maximum.accumulate(np.where(known, np.arange(s.shape[1]), -1), axis=1)[
          :, :-1
        ]
        previous_stocks = np.take_along_axis(s, np.maximum(last_post, 0), axis=1)
        # An eliminated player can lack Post frames until respawning on a
        # teammate's stock. Preserve the recipient's gain to cancel the share.
        restored &= (last_post >= 0) & (previous_stocks == 0)
        stock[restored] = -s[:, 1:][restored]
  losses = [np.maximum(delta.sum(axis=0), 0) for delta in deltas]
  terminal = [0, 0]
  for side, (s, loss) in enumerate(zip(stocks, losses)):
    if terminal_row is not None:
      after = s[:, terminal_row].sum()
      before = s[:, terminal_row - 1].sum()
      if before > 0 and after == 0:
        terminal[side] = 1
        # Full-game metadata independently verifies the losing side ran out.
        loss[terminal_row - 1] = before
    if len(s) == 1:
      np.minimum(loss, 1, out=loss)
  events = np.zeros((3, stocks[0].shape[-1]), dtype=np.float32)
  events[0, 1:] = damage[1].sum(axis=0) - damage[0].sum(axis=0)
  events[1, 1:] = losses[1] - losses[0]
  if terminal_row is not None:
    events[2, terminal_row] = terminal[1] - terminal[0]
    events[:, terminal_row + 1 :] = 0
  return events


def recorded_events(game, sides, terminal_row=None, *, human=False):
  return reward_events(*_events(game, sides, human), terminal_row)


def full_returns(rewards, discount):
  return lfilter([1.0], [1.0, -discount], rewards[::-1])[::-1].astype(np.float32)


def near_returns(rewards, prefixes, terminal, discount):
  """The next 60 observed rewards, with the known terminal tail zero-extended."""
  available = (prefixes + HORIZON < len(rewards)) | terminal
  indices = prefixes[:, None] + np.arange(1, HORIZON + 1)
  padded = np.pad(rewards, (0, HORIZON))
  values = padded[indices] @ (discount ** np.arange(HORIZON))
  return np.where(available, values, np.nan).astype(np.float32)


# Timed from the action being scored, including its entering transition.
AWR_HORIZONS = (60, 180, 480, 1200)


def timed_returns(returns, first, discount, *, terminal):
  """Difference two discounted suffixes without allocating a time x horizon grid."""
  horizons = np.asarray(AWR_HORIZONS)
  start = first[:, None]
  stop = start + horizons
  end = len(returns)
  a = np.where(start < end, returns[np.minimum(start, end - 1)], 0.)
  b = np.where(stop < end, returns[np.minimum(stop, end - 1)], 0.)
  labels = a - (discount ** horizons) * b
  # A known stockout ends the return. An unknown tail is censored independently
  # at each horizon. A horizon ending on the last recorded POST is complete.
  return np.where(terminal | (stop <= end), labels, np.nan).astype(np.float32)


def frame_labels(record, prefixes, action_delay, sides, trace, weights, discount, human):
  first = prefixes[0] + action_delay + 1 + np.arange(6 * len(prefixes))
  if trace is not None:
    return timed_returns(trace[1], first, discount, terminal=True)
  # Without a verified ending, use any fully observed horizons, including
  # continuation beyond a clip. Avoid decoding the record for empty horizons.
  available = [h for h in AWR_HORIZONS if first[0] + h <= record.num_rows]
  if not available:
    return np.full((len(first), len(AWR_HORIZONS)), np.nan, np.float32)
  start = int(first[0] - 1)
  stop = min(record.num_rows, int(first[-1]) + available[-1])
  events = _events(record.slice(start, stop - start).column('game'), sides, human)
  if human and start > 0 and _unseen_share(events[1], events[2]):
    start = 0
    events = _events(record.slice(0, stop).column('game'), sides, human)
  rewards = weights.apply(reward_events(*events))
  return timed_returns(full_returns(rewards, discount), first - start, discount, terminal=False)


class ReplayLabels:
  """Extract labels from the source recording, including continuation past a clip."""

  def __init__(self, config, weights, discount, index_path=None, *, multi_horizon=False):
    self.multi_horizon = multi_horizon
    self.config = config
    self.weights = weights
    self.discount = discount
    self.index = None
    if index_path is not None:
      from slippi_db.offline_return_index import RewardIndex

      self.index = RewardIndex(index_path)
    # Cache one compact pair of return traces per recording, regardless of POV.
    self._complete = lru_cache(maxsize=128)(self._read_complete)

  def _read_complete(self, shard, batch, finish, sides, human):
    if self.index is not None:
      events = self.index.read(shard, batch, finish, sides)
    else:
      from slippi_db.arrow_frames import open_recording

      game = open_recording(shard, batch).slice(0, finish + 1).column('game')
      events = recorded_events(game, sides, finish, human=human)
    rewards = self.weights.apply(events)
    return rewards, full_returns(rewards, self.discount)

  def complete(self, recording, sides, finish, *, human):
    if sides[0] < sides[1]:
      return self._complete(*recording, finish, sides, human)
    rewards, returns = self._complete(*recording, finish, sides[::-1], human)
    return -rewards, -returns

  def read(
    self,
    record,
    window_rows,
    window_start,
    prefixes,
    sides,
    trace,
    keep_condition=None,
    *,
    action_delay,
    human=False,
  ):
    full = near = present = ()
    if self.multi_horizon:
      full = frame_labels(record, prefixes, action_delay, sides, trace, self.weights,
                          self.discount, human)
    elif self.config.awr:
      if trace is None:
        full = np.full(len(prefixes), np.nan, dtype=np.float32)
      else:
        _, returns = trace
        finish = len(returns) - 1
        full = np.where(prefixes < finish, returns[np.minimum(prefixes + 1, finish)], 0.0)

    if self.config.return_conditioning:
      # Reward rows are indexed by the entering transition. The first
      # new action lands on row prefix + action_delay + 1.
      prefixes = np.minimum(prefixes + action_delay, record.num_rows - 1)
      if trace is not None:
        rewards, _ = trace
        near = near_returns(rewards, np.minimum(prefixes, len(rewards) - 1), True, self.discount)
      else:
        start = prefixes[0]
        stop = min(record.num_rows, prefixes[-1] + HORIZON + 1)
        if stop - window_start <= window_rows.num_rows and start >= window_start:
          rows = window_rows.slice(start - window_start, stop - start)
        else:
          rows = record.slice(start, stop - start)
        events = _events(rows.column('game'), sides, human)
        if human and start > 0 and _unseen_share(events[1], events[2]):
          start = 0
          events = _events(record.slice(0, stop).column('game'), sides, human)
        rewards = self.weights.apply(reward_events(*events))
        near = near_returns(rewards, prefixes - start, False, self.discount)
      present = np.isfinite(near)
      if keep_condition is not None:
        present &= keep_condition
    return Labels(full, near, present)
