"""Undiscounted team-outcome targets and online forecast calibration."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from melee.enums import Character


@dataclasses.dataclass
class Config:
  enabled: bool = False
  loss_weight: float = 1.0
  advantage_weight: float = 0.0
  trunk_gradient_scale: float = 0.0
  source: str = 'critic'
  target_batches: int = 1

  def __post_init__(self):
    if self.source not in ('critic', 'policy'):
      raise ValueError('win_probability.source must be critic or policy')
    if self.target_batches < 1:
      raise ValueError('win_probability.target_batches must be positive')
    if self.source == 'critic' and self.target_batches != 1:
      raise ValueError('Multi-batch win targets require the policy head')
    for name in ('loss_weight', 'advantage_weight', 'trunk_gradient_scale'):
      value = getattr(self, name)
      if not np.isfinite(value) or value < 0:
        raise ValueError(f'win_probability.{name} must be finite and nonnegative')
    if not self.enabled and self.advantage_weight:
      raise ValueError('Win-probability advantages require the head to be enabled')


STATE_SIZE = 4 * (33 + 3) + 64 + 1


def state_features(game):
  """Compact team-ordered observation; canonicalize the two opponent slots."""
  players = []
  keys = []
  for player in (game.p0, game.p1, game.p2, game.p3):
    active = player.stocks_left > 0
    stocks = jnp.asarray(player.stocks_left, jnp.float32)
    percent = jnp.where(active, player.percent, 0).astype(jnp.float32)
    character = jnp.where(active, player.character, 0)
    players.append(jnp.concatenate([
        jax.nn.one_hot(character, 33) * active[..., None],
        jnp.stack([stocks / 4, percent / 100, active], axis=-1),
    ], axis=-1))
    keys.append((stocks, character, percent))
  # Lexicographic comparison avoids a sort across the time/batch dimensions.
  a, b = keys[2:]
  swap = ((a[0] > b[0]) | ((a[0] == b[0]) & (
      (a[1] > b[1]) | ((a[1] == b[1]) & (a[2] > b[2])))))[..., None]
  p2, p3 = players[2:]
  return jnp.concatenate([
      players[0], players[1], jnp.where(swap, p3, p2), jnp.where(swap, p2, p3),
      jax.nn.one_hot(game.stage, 64), game.is_teams[..., None].astype(jnp.float32),
  ], axis=-1)


def make_head(input_size, rngs, direct_state=False):
  head = nnx.Sequential(
      nnx.Linear(input_size, 128, rngs=rngs), jax.nn.relu,
      nnx.Linear(128, 1, kernel_init=nnx.initializers.zeros_init(), rngs=rngs))
  if direct_state:
    head.state_projection = nnx.Linear(
        STATE_SIZE, 128, use_bias=False,
        kernel_init=nnx.initializers.zeros_init(), rngs=rngs)
  return head


def logits(head, features, gradient_scale=0, game=None):
  features = jnp.asarray(features, jnp.float32)
  stopped = jax.lax.stop_gradient(features)
  features = stopped + gradient_scale * (features - stopped)
  if hasattr(head, 'state_projection'):
    hidden = head.layers[0](features) + head.state_projection(state_features(game))
    return head.layers[2](head.layers[1](hidden)).squeeze(-1)
  return head(features).squeeze(-1)


def batch_targets(probabilities, outcomes, resets, target_batches):
  """Join consecutive rollouts for targets, retaining their overlap only once."""
  if len(probabilities) % target_batches:
    raise ValueError('target_batches must divide the number of PPO batches')
  result = []
  for start in range(0, len(probabilities), target_batches):
    stop = start + target_batches
    def join(xs):
      return jax.tree.map(
          lambda *ys: jnp.concatenate([y[:-1] for y in ys] + [ys[-1][-1:]]), *xs)
    labels = targets(join(probabilities[start:stop]), join(outcomes[start:stop]),
                     join(resets[start:stop]))
    offset = 0
    for p in probabilities[start:stop]:
      length = len(p) - 1
      result.append(jax.tree.map(lambda x: x[offset:offset + length], labels))
      offset += length
  return result


def targets(probabilities, outcome, is_resetting):
  """One target per episode segment, anchored at its outcome or final forecast."""
  probabilities = jax.lax.stop_gradient(probabilities)

  def step(carry, inputs):
    future, known = carry
    current, following, result, terminal, truncated, resetting = inputs
    future = jnp.where(resetting, current, future)
    known = known & ~resetting
    future = jnp.where(truncated, following, future)
    known = known & ~truncated
    future = jnp.where(terminal, result, future)
    known = known | terminal
    return (future, known), (future, known)

  _, (labels, known) = jax.lax.scan(
      step, (probabilities[-1], jnp.zeros_like(outcome.terminal[-1])),
      (probabilities[:-1], probabilities[1:], outcome.result[1:],
       outcome.terminal[1:], outcome.truncated[1:], is_resetting[1:]),
      reverse=True)
  valid = ~(outcome.terminal[:-1] | outcome.truncated[:-1] | is_resetting[1:])
  return labels, known & valid, valid


class Calibration:
  """Score pre-update forecasts only after their actual game result arrives.

  Per-lane sufficient statistics span rollout boundaries without storing whole
  games. Counts are player perspectives, not independent physical matches.
  """

  def __init__(self, batch_size):
    # count, sum(p), sum(p**2), sum(log(p)), sum(log(1-p)), per probability bin
    self.pending = np.zeros((batch_size, 10, 5), np.float64)
    self.counts = np.zeros(10, np.float64)
    self.predicted = np.zeros(10, np.float64)
    self.wins = np.zeros(10, np.float64)
    self.brier_sum = self.log_loss_sum = self.correct = 0.0
    self.completed = self.truncated = 0
    self.age = np.full(batch_size, -1, np.int32)
    self.opening_prediction = np.full(batch_size, np.nan)
    self.opening_groups = [()] * batch_size
    self.openings = {}

  def update(self, probabilities, outcome, is_resetting, valid, games=None):
    probabilities = np.asarray(probabilities)
    rows = np.arange(probabilities.shape[1])
    for t, p in enumerate(probabilities):
      self.pending[is_resetting[t]] = 0
      self.age[is_resetting[t]] = 0
      self.opening_prediction[is_resetting[t]] = np.nan
      selected = valid[t] & ~outcome.terminal[t] & ~outcome.truncated[t]
      if games is not None:
        # Native full-game resets start at frame -123; score one GO-time
        # forecast per perspective, without overweighting long games.
        for row in np.flatnonzero((self.age == 123) & selected):
          players = (games.p0, games.p1, games.p2, games.p3)
          stocks = [int(player.stocks_left[t, row]) for player in players]
          if stocks[0] != 4 or stocks[2] != 4 or any(s not in (0, 4) for s in stocks):
            continue
          names = [Character(int(player.character[t, row])).name for player in players]
          mode = f'{1 + (stocks[1] > 0)}v{1 + (stocks[3] > 0)}'
          team = '+'.join(sorted(names[:2] if stocks[1] else names[:1]))
          self.opening_groups[row] = (f'character/{mode}/{names[0]}', f'team/{mode}/{team}')
          self.opening_prediction[row] = probabilities[t, row]
      r = rows[selected]
      p = np.clip(p[selected], 1e-7, 1 - 1e-7).astype(np.float64)
      bins = np.minimum((p * 10).astype(int), 9)
      self.pending[r, bins] += np.stack(
          (np.ones_like(p), p, p * p, np.log(p), np.log1p(-p)), axis=-1)

      ended = outcome.terminal[t + 1]
      for row in np.flatnonzero(ended & np.isfinite(self.opening_prediction)):
        prediction = self.opening_prediction[row]
        result = outcome.result[t + 1, row]
        for group in self.opening_groups[row]:
          stats = self.openings.setdefault(group, np.zeros(4, np.float64))
          stats += (1, prediction, result, (prediction - result) ** 2)
      stats = self.pending[ended]
      y = outcome.result[t + 1, ended, None]
      if len(stats):
        count, predicted, squared, log_p, log_q = np.moveaxis(stats, -1, 0)
        self.counts += count.sum(axis=0)
        self.predicted += predicted.sum(axis=0)
        self.wins += (count * y).sum(axis=0)
        self.brier_sum += (squared - 2 * y * predicted + y * count).sum()
        self.log_loss_sum -= (y * log_p + (1 - y) * log_q).sum()
        self.correct += (count * np.where(np.arange(10) >= 5, y, 1 - y)).sum()
        self.completed += int(np.count_nonzero(count.sum(axis=1)))
      cut = outcome.truncated[t + 1]
      self.truncated += int(np.count_nonzero(cut & np.any(self.pending[:, :, 0] > 0, axis=1)))
      self.pending[ended | cut | is_resetting[t + 1]] = 0
      self.opening_prediction[ended | cut | is_resetting[t + 1]] = np.nan
      self.age = np.where(self.age >= 0, self.age + 1, self.age)

  def flush(self):
    metrics = dict(completed_perspectives=self.completed,
                   truncated_perspectives=self.truncated,
                   forecasts=int(self.counts.sum()))
    if self.openings:
      metrics['opening'] = {
          group: dict(count=int(n), predicted=p / n, observed=y / n, brier=brier / n)
          for group, (n, p, y, brier) in self.openings.items()}
      self.openings.clear()
    total = self.counts.sum()
    if total:
      metrics.update(brier=self.brier_sum / total,
                     log_loss=self.log_loss_sum / total,
                     accuracy=self.correct / total,
                     calibration_error=np.abs(self.predicted - self.wins).sum() / total)
      metrics['bins'] = {
          str(i): dict(count=int(count), predicted=self.predicted[i] / count,
                       observed=self.wins[i] / count)
          for i, count in enumerate(self.counts) if count}
    self.counts.fill(0)
    self.predicted.fill(0)
    self.wins.fill(0)
    self.brier_sum = self.log_loss_sum = self.correct = 0.0
    self.completed = self.truncated = 0
    return metrics
