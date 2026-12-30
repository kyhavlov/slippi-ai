"""Interval totals for learner seats in ordinary singles and doubles."""

import collections

import jax
import jax.numpy as jnp
import melee
import numpy as np

from slippi_ai.jax import embed
from slippi_ai.sim_env.observations import TEAM_IDS

MODES = ('1v1', '2v2')
NO_STOCK = embed.embed_char.size
SIZE = NO_STOCK + 1


def scenario_modes(layout):
  return tuple(MODES.index(g.scenario.type) if g.scenario.type in MODES else len(MODES)
               for g in layout.groups)


def policy_sums(modes, scenario_ids, characters, stocks, slots, teacher_kl, entropy):
  """Reduce the existing post-update per-chunk metrics to per-action sums."""
  # Ordinary matches have equal weight per eligible action. Partial chunks
  # contribute only executed actions, just as in the global KL calculation.
  skip = slots.shape[1]
  mode = jnp.asarray(modes, jnp.int32)[scenario_ids]
  # An eliminated seat can still request a stock. Absent fighters have
  # character ID zero, which would otherwise be reported as Mario.
  index = mode * SIZE + jnp.where(stocks > 0, characters.astype(jnp.int32), NO_STOCK)
  totals = jnp.stack([slots.sum(axis=1), teacher_kl * skip, entropy * skip], -1)
  # Nonmatch scenarios are assigned the sentinel mode len(MODES).
  n = len(MODES) * SIZE
  return jax.ops.segment_sum(totals.reshape(-1, 3), index.ravel(), n).reshape(len(MODES), SIZE, 3)


class CharacterMetrics:
  """Pool counts across an interval before computing any rates."""

  def __init__(self, layout):
    specs = [group.scenario for group in layout.groups]
    self.matches = {s.name: s for s in specs if s.type in MODES}
    self.sums = np.zeros((len(MODES), SIZE, 3), np.float64)
    self.results = collections.defaultdict(lambda: [0, 0., 0])

  def games(self, completed):
    for game in completed:
      spec = self.matches.get(game['scenario'])
      if spec is None:
        continue
      source = 'pool' if any(role != 'main' for role in spec.policies) else 'self'
      stocks = game['team_stocks']
      winner = game['winner_team']
      for role, team, char in zip(spec.policies, TEAM_IDS[spec.num_players],
                                   game['assigned_characters'], strict=True):
        if role != 'main':
          continue
        record = self.results[spec.type, char, source]
        record[0] += 1
        record[1] += .5 if winner not in (0, 1) else float(winner == team)
        record[2] += stocks[team] - stocks[1-team]

  def flush(self):
    out = {}
    for mode, rows in zip(MODES, self.sums, strict=True):
      count = rows[:, 0].sum()
      for char in np.flatnonzero(rows[:, 0]):
        n, kl, entropy = rows[char]
        name = 'no_stock' if char == NO_STOCK else melee.Character(int(char)).name.lower()
        out.setdefault(mode, {})[name] = dict(
            frames=int(n), exposure=float(n / count), teacher_kl=float(kl / n),
            entropy=float(entropy / n))
    for (mode, char, source), (n, wins, margin) in self.results.items():
      row = out.setdefault(mode, {}).setdefault(melee.Character(int(char)).name.lower(), {})
      row[source] = dict(seats=n, win_rate=wins / n, stock_margin=margin / n)
    self.results.clear()
    self.sums.fill(0)
    return out
