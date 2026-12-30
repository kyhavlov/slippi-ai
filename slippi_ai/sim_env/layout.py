"""Compiled scenario, environment, and player slices shared by all actor layers."""

import dataclasses
import itertools

import numpy as np

from slippi_ai.sim_env.observations import TEAM_IDS
from slippi_ai.sim_env.scenarios import Scenario


@dataclasses.dataclass(frozen=True)
class Group:
  scenario: Scenario
  scenario_id: int
  start: int
  stop: int
  player_start: int

  @property
  def name(self):
    return self.scenario.name

  @property
  def num_players(self):
    return self.scenario.num_players

  @property
  def num_envs(self):
    return self.stop - self.start

  @property
  def player_slice(self):
    return slice(self.player_start, self.player_start + self.num_envs * self.num_players)


class Layout:
  def __init__(self, scenarios, counts):
    scenarios, counts = tuple(scenarios), tuple(counts)
    if not scenarios or len(scenarios) != len(counts):
      raise ValueError('Layout requires one environment count per scenario')
    if len({s.name for s in scenarios}) != len(scenarios):
      raise ValueError('Scenario names must be unique, even when their formats match')
    if any(type(n) is not int or n < 1 for n in counts):
      raise ValueError('Scenario environment counts must be positive integers')
    by_name = {s.name: s for s in scenarios}
    for scenario in scenarios:
      if scenario.source and (scenario.source not in by_name or
                              by_name[scenario.source].capture is None):
        raise ValueError(f'{scenario.name}: source must name a doubles scenario with capture enabled')
    self.groups = []
    start = offset = 0
    for index, (scenario, count) in enumerate(zip(scenarios, counts)):
      self.groups.append(Group(scenario, index, start, start + count, offset))
      start += count
      offset += scenario.num_players * count
    self.num_envs = start
    self.num_players = offset
    self.teams = np.concatenate([np.repeat(TEAM_IDS[g.num_players], g.num_envs)
                                 for g in self.groups])
    self.env_indices = np.concatenate([np.tile(np.arange(g.start, g.stop), g.num_players)
                                      for g in self.groups])
    self.scenario_ids = np.concatenate([np.full(g.num_envs * g.num_players, g.scenario_id, np.uint32)
                                       for g in self.groups])
    self.policies = np.concatenate([np.repeat(g.scenario.policies, g.num_envs) for g in self.groups])
    self.agent_indices = {name: np.flatnonzero(self.policies == name)
                          for name in ('main', 'opponent', 'teacher') if np.any(self.policies == name)}

  @classmethod
  def allocate(cls, scenarios, num_envs, worker_size=1):
    """Largest remainder in workers, or individual lanes for scripted openings."""
    scenarios = tuple(s for s in scenarios if s.weight > 0)
    if any(s.scripted_chunks for s in scenarios):
      worker_size = 1
    if num_envs < 1 or worker_size < 1 or num_envs % worker_size:
      raise ValueError('num_envs must be positive and divisible by inner_batch_size')
    if not scenarios:
      raise ValueError('At least one scenario must have positive weight')
    weights = np.asarray([s.weight for s in scenarios], np.float64)
    weights /= weights.max()
    target = weights / weights.sum() * (num_envs // worker_size)
    allocated = np.floor(target).astype(int)
    left = num_envs // worker_size - int(allocated.sum())
    allocated[np.argsort(-(target - allocated), kind='stable')[:left]] += 1
    if np.any(allocated == 0):
      raise ValueError('Too few workers for the requested scenarios')
    return cls(scenarios, [int(n) * worker_size for n in allocated])

  @classmethod
  def from_players(cls, players, stocks=4):
    """Default full matches for low-level callers without a training curriculum."""
    players = tuple(players)
    stocks = [stocks] * len(players) if isinstance(stocks, int) else list(stocks)
    if len(stocks) != len(players):
      raise ValueError('stocks must contain one value per environment')
    scenarios, counts = [], []
    used = {}
    for (count, stock), items in itertools.groupby(zip(players, stocks),
                                                  key=lambda item: (len(item[0]), item[1])):
      if count not in TEAM_IDS:
        raise ValueError('Sim environments require 2, 3, or 4 players')
      kind = {2: '1v1', 3: '2v1', 4: '2v2'}[count]
      used[kind] = used.get(kind, 0) + 1
      name = kind if used[kind] == 1 else f'{kind}_{used[kind]}'
      scenarios.append(Scenario(type=kind, name=name, stocks=stock))
      counts.append(len(list(items)))
    result = cls(scenarios, counts)
    result.validate_players(players)
    return result

  def validate_players(self, players):
    if len(players) != self.num_envs:
      raise ValueError('players must contain one configuration per environment')
    for group in self.groups:
      ports = tuple(range(1, group.num_players + 1))
      if any(tuple(sorted(p)) != ports for p in players[group.start:group.stop]):
        raise ValueError(f'{group.name}: player ports must match the scenario format')

  @property
  def uses_replay(self):
    return any(g.scenario.replay_inputs for g in self.groups)


def loss_weights(trajectory, delay: int, warmup=None):
  from slippi_ai.evaluators import LossWeights
  shape = trajectory.is_resetting.shape
  value_valid = np.ones(shape, bool) if warmup is None else ~warmup
  resets = np.cumsum(trajectory.is_resetting, axis=0)
  can_act = ((np.asarray(trajectory.states.p0.stocks_left) > 0)
             | (np.asarray(trajectory.states.is_teams)
                & (np.asarray(trajectory.states.p1.stocks_left) > 1)))
  policy_valid = np.zeros(shape, bool)
  policy_valid[delay:-1] = (resets[delay + 1:] == resets[:-delay - 1])
  policy_valid &= value_valid & can_act
  # Index t is the input executed into frame t + 1; scenario-scripted inputs
  # were not the policy's choice.
  frames = trajectory.reward_data
  if isinstance(frames, np.ndarray) and 'practice_forced' in (frames.dtype.names or ()):
    policy_valid[:-1] &= frames['practice_forced'][1:] == 0
  value_valid[-1] = False
  result = LossWeights(np.zeros(shape, np.float32), np.zeros(shape, np.float32))
  # Normalize once over all eligible player-frames, before microbatching.
  # Every eligible sample has equal weight, regardless of its scenario.
  for dst, valid, length in ((result.policy, policy_valid, shape[0] - delay - 1),
                             (result.value, value_valid, shape[0] - 1)):
    count = int(valid.sum())
    if count:
      dst[:] = valid * (length * shape[1] / count)
  return result
