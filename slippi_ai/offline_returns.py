"""Replay labels shared by the two opt-in HAL O59 imitation objectives."""

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.signal import lfilter

@dataclass(frozen=True)
class Config:
  awr: bool = False

  @property
  def enabled(self) -> bool:
    return self.awr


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


class ReplayLabels:
  """Extract labels from the source recording, including continuation past a clip."""

  def __init__(self, config, weights, discount, index_path=None):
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
    *,
    human=False,
  ):
    full = ()
    if self.config.awr:
      if trace is None:
        full = np.full(len(prefixes), np.nan, dtype=np.float32)
      else:
        _, returns = trace
        finish = len(returns) - 1
        full = np.where(prefixes < finish, returns[np.minimum(prefixes + 1, finish)], 0.0)
    return Labels(full)
