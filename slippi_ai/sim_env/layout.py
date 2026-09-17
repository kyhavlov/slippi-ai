"""Fixed environment and player slices shared by sim workers and inference."""

import dataclasses
import itertools

import numpy as np

from slippi_ai.sim_env.observations import TEAM_IDS


@dataclasses.dataclass(frozen=True)
class Group:
  num_players: int
  start: int
  stop: int
  player_start: int

  @property
  def name(self):
    return {2: '1v1', 3: '2v1', 4: '2v2'}[self.num_players]

  @property
  def num_envs(self):
    return self.stop - self.start

  @property
  def player_slice(self):
    return slice(self.player_start, self.player_start + self.num_envs * self.num_players)


class Layout:
  def __init__(self, players):
    self.groups = []
    start = offset = 0
    for count, configs in itertools.groupby(players, key=len):
      configs = list(configs)
      if count not in TEAM_IDS or any(tuple(sorted(p)) != tuple(range(1, count + 1))
                                     for p in configs):
        raise ValueError('Sim player ports must be contiguous, starting at 1, with 2, 3, or 4 players')
      self.groups.append(Group(count, start, start + len(configs), offset))
      start += len(configs)
      offset += count * len(configs)
    if not self.groups:
      raise ValueError('At least one environment is required')
    self.num_envs = start
    self.num_players = offset
    self.teams = np.concatenate([np.repeat(TEAM_IDS[g.num_players], g.num_envs)
                                 for g in self.groups])
    self.env_indices = np.concatenate([np.tile(np.arange(g.start, g.stop), g.num_players)
                                      for g in self.groups])


def mix_counts(mix: str, num_envs: int, worker_size: int, default_players: int):
  """Allocate whole workers by largest remainder; return (player count, env count)."""
  if num_envs < 1 or worker_size < 1 or num_envs % worker_size:
    raise ValueError('num_envs must be positive and divisible by inner_batch_size')
  if not mix:
    if default_players not in TEAM_IDS:
      raise ValueError('num_players must be 2, 3, or 4')
    return [(default_players, num_envs)]
  modes = {'1v1': 2, '2v1': 3, '2v2': 4}
  weights = {}
  for item in mix.split(','):
    name, value = item.split(':')
    name = name.strip()
    if name not in modes or modes[name] in weights:
      raise ValueError('sim_env_mix must contain distinct 1v1, 2v1, or 2v2 weights')
    weight = float(value)
    if not np.isfinite(weight) or weight < 0:
      raise ValueError('Environment weights must be finite and nonnegative')
    weights[modes[name]] = weight
  weights = {p: w for p, w in weights.items() if w > 0}
  if not weights:
    raise ValueError('At least one environment weight must be positive')
  counts = sorted(weights)
  target = np.array([weights[p] for p in counts])
  target /= target.max()
  target = target / target.sum() * (num_envs // worker_size)
  allocated = np.floor(target).astype(int)
  left = num_envs // worker_size - int(allocated.sum())
  allocated[np.argsort(-(target - allocated), kind='stable')[:left]] += 1
  if np.any(allocated == 0):
    raise ValueError('Too few workers for the requested mix; increase num_envs or reduce inner_batch_size')
  return [(p, int(n) * worker_size) for p, n in zip(counts, allocated)]


def loss_weights(trajectory, layout: Layout, rows, delay: int, warmup=None):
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
  value_valid[-1] = False
  result = LossWeights(np.zeros(shape, np.float32), np.zeros(shape, np.float32))
  rows = np.arange(layout.num_players)[rows]
  # Each group's mean contributes its fraction of environments, independent
  # of player count, eliminated actors, warmup length, or minibatch boundaries.
  for group in layout.groups:
    columns = np.flatnonzero((rows >= group.player_slice.start) & (rows < group.player_slice.stop))
    if not columns.size:
      continue
    if columns[-1] - columns[0] + 1 == columns.size:
      columns = slice(columns[0], columns[-1] + 1)
    fraction = group.num_envs / layout.num_envs
    for dst, valid, length in ((result.policy, policy_valid, shape[0] - delay - 1),
                               (result.value, value_valid, shape[0] - 1)):
      selected = valid[:, columns]
      count = int(selected.sum())
      if count:
        dst[:, columns] = selected * (fraction * length * shape[1] / count)
  return result
