"""Predict what happens to each player during demonstrated play. IL only."""

from typing import NamedTuple

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from slippi_ai.jax.experimental import future

NAMES = ('damage', 'stun', 'held', 'death', 'vulnerable')
DAMAGE_UNIT = 20.


class Targets(NamedTuple):
  obs: jax.Array
  value: jax.Array  # decision, batch, horizon, player, outcome
  mask: jax.Array


def captured(action):
  # Victim pull, wait and pummel, cargo carry and character-specific holds.
  # CaptureCut/Jump are release states. Throws and their victims are separate.
  return (((action >= 223) & (action <= 228)) | (action == 231) | (action == 232)
          | ((action >= 266) & (action <= 270)) | (action == 275) | (action == 276)
          | ((action >= 278) & (action <= 280)) | ((action >= 283) & (action <= 285))
          | (action == 288) | (action == 289) | (action == 301) | (action == 302)
          | (action == 331))


def player_state(game):
  """Frame facts used both to label endpoints and to stratify diagnostics."""
  action = future.stack(game, 'action')
  present = jnp.stack([p.status.port != 0 for p in game[:4]], -1)
  available = jnp.stack([p.timing.available for p in game[:4]], -1)
  # Masked ledge startups are canonicalized to 255 with timing hidden.
  # They are known observations, unlike a missing fighter Post.
  known = present & (available | (action == 255))
  stun = available & jnp.stack([p.timing.hitstun > 0 for p in game[:4]], -1)
  return known, stun, captured(action)


def labels(frames, delay, skip):
  """Supervise (anchor, endpoint] on the same life, absorbing verified deaths.

  The model sees row 5, but committed inputs run through row 23. Start
  counting on row 24. At most one life contributes to a player's interval.
  No later spawn, padded frame, or controller label decides these targets.
  """
  if isinstance(frames.outcome_window, tuple):
    raise ValueError('Outcome targets require real frame bounds from the corpus reader')
  game = frames.state_action.state
  last, losers = frames.outcome_window
  action = future.stack(game, 'action')
  stocks = future.stack(game, 'stocks_left').astype(jnp.int32)
  pct = future.stack(game, 'percent').astype(jnp.float32)
  known, stun, held = player_state(game)
  size = action.shape[0]
  t = jnp.arange(size)[:, None, None]
  real = t <= last[None, :, None]
  terminal = (t == last[None, :, None]) & ((losers[:, None] >> jnp.arange(4)) & 1).astype(bool)
  live = known & real & (action >= 12) & (stocks > 0) & ~future.stack(game, 'is_dead')

  # Distinguish a donated team stock from a KO. The first recorded death
  # state counts even when the stock counter decrements a few frames later.
  change = jnp.diff(stocks, axis=0, prepend=stocks[:1])
  donated = (change < 0) & (change[..., (1, 0, 3, 2)] > 0)
  death = terminal | (real & known & ((action <= 10) | ((change < 0) & ~donated)))
  obs = jnp.arange(skip - 1, size - delay - skip, skip)
  anchor = obs + delay
  horizon = jnp.asarray(future.HORIZONS)
  end = anchor[:, None] + horizon
  # Find the first invalid post, reset or death per player without materializing
  # a full frame by decision by horizon tensor.
  reset = frames.is_resetting[..., None]
  stop = ~live | death | reset
  next_stop = jax.lax.cummin(jnp.where(stop, t, size), axis=0, reverse=True)
  ready = live[obs] & (next_stop[obs + 1] > anchor[:, None, None])
  first = next_stop[anchor + 1]
  # A reset starts a different episode and can never supply a positive label.
  def at(x, index):
    batch = jnp.arange(x.shape[1]).reshape((1, -1) + (1,) * (index.ndim - 2))
    return x[jnp.minimum(index, size - 1), batch, jnp.arange(4)]
  killed = (first < size) & at(death & ~reset, first)
  limit = first[:, :, None]
  target = end[:, None, :, None]
  died = killed[:, :, None] & (limit <= target)
  # Only train horizons within the architecture's window. For truncated
  # recordings, retain known KOs and verified match endings. Unknown
  # truncated intervals never contribute a negative example.
  final = last[None, :, None, None]
  finished = (losers[None, :, None, None] != 0) & (final < target) & (limit > final)
  complete = target < limit
  eligible = ready[:, :, None] & (target < size) & (complete | finished | died)
  endpoint = eligible & complete
  until = jnp.minimum(target, limit - 1)
  # Use positive whole-percent ticks. A death row may include a final hit,
  # but a missing terminal post or the next life's percent cannot add damage.
  gain = jnp.maximum(jnp.diff(pct, axis=0, prepend=pct[:1]), 0.)
  through = jnp.where(died & at(known, limit), limit, until)
  def interval_total(x, right):
    total = jnp.cumsum(x, axis=0)
    return at(total, right) - total[anchor][:, :, None]
  damage = interval_total(gain, through)
  fraction = interval_total(stun | held, until) / horizon[None, None, :, None]
  mask = jnp.stack((eligible, endpoint, endpoint, eligible, eligible), -1)
  value = jnp.stack((damage, at(stun, target), at(held, target), died, fraction), -1)
  return Targets(obs, jnp.where(mask, value, 0.), mask)


def predictions(raw):
  return jnp.concatenate((jnp.maximum(raw[..., :1], 0.) * DAMAGE_UNIT,
                          jax.nn.sigmoid(raw[..., 1:])), -1)


def errors(raw, truth):
  # Linear readout keeps a learning signal near zero. Clamp only for reporting.
  damage = optax.huber_loss(raw[..., :1], truth[..., :1] / DAMAGE_UNIT)
  binary = optax.sigmoid_binary_cross_entropy(raw[..., 1:], truth[..., 1:])
  return jnp.concatenate((damage, binary), -1)


class Head(nnx.Module):
  def __init__(self, width, rngs):
    self.features = future.PlayerHidden(width, rngs)
    self.out = nnx.Linear(256, len(future.HORIZONS) * len(NAMES), rngs=rngs)

  def __call__(self, hidden, query):
    z = self.out(self.features(hidden, query)).astype(jnp.float32)
    return jnp.swapaxes(z.reshape(*z.shape[:3], len(future.HORIZONS), len(NAMES)), 2, 3)

  def loss(self, network, hidden, frames, valid, delay, skip, axis):
    del network, valid  # Controller availability is independent of recorded post-frames.
    target = labels(frames, delay, skip)
    raw = self(hidden, future.player_queries(frames.state_action.state, target.obs))
    err = errors(raw, target.value)
    # Equal weight per available target, player and horizon, in that order.
    per_player = (err * target.mask).sum(-1) / jnp.maximum(target.mask.sum(-1), 1)
    players = target.mask.any(-1).sum(-1)
    mass = (players > 0).sum(-1)
    error = (per_player.sum(-1) / jnp.maximum(players, 1)).sum(-1) / jnp.maximum(mass, 1)
    stats = {name: future.average(err[..., i], target.mask[..., i], axis)
             for i, name in enumerate(NAMES)}
    return error, mass, stats
