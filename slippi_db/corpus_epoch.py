"""Plan and preview a character-balanced epoch over the Arrow corpus."""

import argparse
from array import array
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field, replace
from hashlib import blake2b
import json
import math
from pathlib import Path
import sqlite3
import tomllib

import melee
import numpy as np

from slippi_ai import nametags
from slippi_db.corpus import read_only


HUMAN_GAMES = ('human_singles', 'human_doubles')
FULL_GAMES = (*HUMAN_GAMES, 'synthetic_singles', 'synthetic_doubles')
BALANCE_FIELDS = {'matchup', 'defender_policy'}
HAND_PICKED = 'hand-picked'
RANKED_MASTER = 'ranked-master'
WIDTH = 8


def nonnegative_int(value, field):
  if type(value) is not int or value < 0:
    raise ValueError(f'{field} must be a nonnegative integer')
  return value


def allocate(total, weights, limits):
  """Allocate integer draws by weight, redistributing draws above a limit."""
  draws = dict.fromkeys(weights, 0)
  active = {key: weight for key, weight in weights.items() if weight and limits[key]}
  while total and active:
    unit = total / sum(active.values())
    saturated = [key for key, weight in active.items() if weight * unit >= limits[key]]
    if saturated:
      for key in saturated:
        draws[key] = limits[key]
        total -= limits[key]
        del active[key]
      continue
    fractions = {key: unit * weight for key, weight in active.items()}
    for key, value in fractions.items():
      draws[key] = int(value)
    remaining = total - sum(draws[key] for key in active)
    order = sorted(active, key=lambda key: fractions[key] - draws[key], reverse=True)
    for key in order[:remaining]:
      draws[key] += 1
    break
  return draws


@dataclass(frozen=True)
class SamplingConfig:
  windows_per_character: int
  shares: dict
  character_shares: dict = field(default_factory=dict)
  hand_picked_scenarios: dict = field(default_factory=dict)
  max_repeats: dict = field(default_factory=dict)
  balance_on: dict = field(default_factory=dict)
  percent_weights: dict = field(default_factory=dict)
  human_singles_sources: dict = field(default_factory=dict)

  def shares_for(self, character):
    return self.shares | self.character_shares.get(character, {})

  @classmethod
  def from_dict(cls, raw, categories):
    config = cls(**raw)
    if not nonnegative_int(config.windows_per_character, 'windows_per_character'):
      raise ValueError('windows_per_character must be positive')
    def validate_shares(shares):
      if not shares or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                           for v in shares.values()):
        raise ValueError('Pool shares must be finite nonnegative numbers')
      if not math.isclose(sum(shares.values()), 100):
        raise ValueError('Pool shares must sum to 100')

    validate_shares(config.shares)
    for character, overrides in config.character_shares.items():
      if not isinstance(overrides, dict) or overrides.keys() - config.shares.keys():
        raise ValueError(f'Unknown pool in {character} share overrides')
      validate_shares(config.shares_for(character))
    if set(config.shares) & set(config.hand_picked_scenarios):
      raise ValueError('A pool cannot have both a share and scenario repeats')
    if (set(config.shares) | set(config.hand_picked_scenarios)) - categories - set(HUMAN_GAMES):
      raise ValueError('Unknown pool in sampling config')
    if config.human_singles_sources and 'human_singles' not in config.shares:
      raise ValueError('Human singles source shares require a human_singles pool')
    for char, shares in config.human_singles_sources.items():
      if (not isinstance(shares, dict) or shares.keys() != {HAND_PICKED, RANKED_MASTER}
          or any(type(share) not in (int, float) or not 0 <= share <= 1 for share in shares.values())
          or not math.isclose(sum(shares.values()), 1)):
        raise ValueError(f'{char} human singles source shares must sum to 1')
    for name, situation in config.hand_picked_scenarios.items():
      allowed = {'repeats', 'max_draws', 'max_lead_frames'}
      if 'repeats' not in situation or set(situation) - allowed:
        raise ValueError(f'{name} requires repeats and accepts an optional max_draws')
      for key, value in situation.items():
        nonnegative_int(value, f'{name}.{key}')
    if (set(config.max_repeats) | set(config.balance_on) | set(config.percent_weights)) - config.shares.keys():
      raise ValueError('Repeat caps and balance settings must refer to shared pools')
    for name, value in config.max_repeats.items():
      nonnegative_int(value, f'{name}.max_repeats')
    for name, fields in config.balance_on.items():
      if len(set(fields)) != len(fields) or set(fields) - BALANCE_FIELDS:
        raise ValueError(f'Unsupported balance field in {name}: {fields}')
    for name, weights in config.percent_weights.items():
      ranges = []
      for bucket, value in weights.items():
        limits = bucket.split('-')
        if len(limits) != 2 or any(not part.isdecimal() for part in limits) or int(limits[0]) > int(limits[1]):
          raise ValueError(f'Invalid percent bucket {bucket} in {name}')
        ranges.append(tuple(map(int, limits)))
        if not nonnegative_int(value, f'{name}.{bucket}'):
          raise ValueError('Percent weights must be positive')
      ranges.sort()
      if any(left[1] >= right[0] for left, right in zip(ranges, ranges[1:])):
        raise ValueError(f'Overlapping percent buckets in {name}')
    return config


def game_split(game_id, seed, test_ratio):
  identity = f'{seed}/{game_id}'.encode()
  score = int.from_bytes(blake2b(identity, digest_size=8).digest(), 'big')
  return score < test_ratio * (1 << 64)


def index_pools(db, dataset, config, unroll, delay, test, frame_skip=1):
  """Index the train or holdout partition without opening frame shards."""
  roster = {melee.Character[name.upper()].value: name for name in dataset['allowed_characters']}
  if not roster or len(roster) != len(dataset['allowed_characters']):
    raise ValueError('allowed_characters must contain distinct characters')
  excluded = set()
  if 'button_repairs' in dataset:
    from slippi_db import button_repairs
    excluded = button_repairs.exclusions(db, dataset['button_repairs'])
  ratio = dataset['test_ratio']
  if not 0 <= ratio < 1:
    raise ValueError('test_ratio must be in [0, 1)')

  def character_ids(names):
    if names == 'all':
      return None
    return {melee.Character[name.strip().upper()].value
            for name in (names.split(',') if isinstance(names, str) else names)}

  # The legacy global list applies to every non-focal port, including allies.
  default = dataset.get('allowed_opponents', 'all')
  default_opponents = character_ids(default)
  singles_opponents = character_ids(dataset.get('singles', {}).get('allowed_opponents', default))
  teammates = character_ids(dataset.get('doubles', {}).get('allowed_teammates', 'all'))
  filters = {mode: nametags.player_filters(dataset, mode) for mode in ('singles', 'doubles')}
  if config.character_shares.keys() - roster.values():
    raise ValueError('Character share overrides must refer to characters on the roster')
  if config.human_singles_sources.keys() - roster.values():
    raise ValueError('Human singles source shares must refer to characters on the roster')
  singles_blacklist = filters['singles']['blacklist']
  synthetic_profiles = {
      (model, opponent): set(profiles)
      for model, opponents in dataset.get('synthetic_singles', {}).get('include_profiles', {}).items()
      for opponent, profiles in opponents.items()
  }
  pools = defaultdict(lambda: defaultdict(lambda: array('q')))
  weights = {}
  percent_buckets = {
      name: [(bucket, *map(int, bucket.split('-')), weight)
             for bucket, weight in fractions.items()]
      for name, fractions in config.percent_weights.items()
  }
  # The first pass over a scenario pool starts at offset zero in every clip.
  # Bound the lead-in so the anchor can be an action target at any skip phase.
  lead_limits = {name: spec['max_lead_frames']
                 for name, spec in config.hand_picked_scenarios.items() if 'max_lead_frames' in spec}
  for name, lead in lead_limits.items():
    if not delay + 2 * frame_skip - 1 <= lead < delay + frame_skip + unroll:
      raise ValueError(f'{name}.max_lead_frames must place the anchor in the first target window')
  categories = [*config.shares, *config.hand_picked_scenarios, 'full_game']
  query = '''
    SELECT e.game_id,e.recording_id,e.event_id,e.category,e.mode,e.origin,e.start,e.stop,
           e.anchor,e.players,e.ports,r.archive,e.defender_policy,e.start_percent,
           CASE WHEN e.category='synthetic_doubles' THEN json_extract(e.evidence,'$.matchup') END
    FROM examples e JOIN recordings r ON r.id=e.recording_id
    WHERE e.category IN (SELECT value FROM json_each(?))
  '''
  for (game, recording, event, category, mode, origin, start, stop, anchor, players, ports,
       archive, defender, percent, matchup) in db.execute(query, (json.dumps(categories),)):
    if game_split(game, dataset['seed'], ratio) != test:
      continue
    if category == 'full_game':
      category = 'human_' + mode
    if category not in config.shares and category not in config.hand_picked_scenarios:
      continue
    situation = category in config.hand_picked_scenarios
    if situation and origin != 'human':
      raise ValueError(f'{category} is not a hand-picked human scenario')
    if category in lead_limits:
      start = max(start, anchor - lead_limits[category])
    stop -= delay + frame_skip
    if stop <= start:
      continue
    players = json.loads(players)
    if category in HUMAN_GAMES:
      indices = nametags.selected_main_player_indices(
          dict(players=players, raw=archive), **filters[mode])
      selected = {players[i]['port'] for i in indices}
    else:
      selected = set(json.loads(ports))
      if category == 'synthetic_singles' and synthetic_profiles:
        for player, opponent in zip(players, reversed(players)):
          allowed = synthetic_profiles.get((player.get('model'), opponent.get('model')))
          if allowed is not None and player.get('generator_conditioning_name') not in allowed:
            selected.discard(player['port'])
    values = {'matchup': matchup, 'defender_policy': defender}
    stratum = tuple(values[field] for field in config.balance_on.get(category, ()))
    weight = 1
    if category in percent_buckets:
      bucket, weight = next(((bucket, w) for bucket, lower, upper, w in percent_buckets[category]
                             if percent is not None and lower <= int(percent) <= upper), (None, 1))
      stratum += (bucket,)
    opponents = singles_opponents if mode == 'singles' else default_opponents
    for player in players:
      character_id = player['character']
      character = roster.get(character_id)
      if character is None:
        continue
      admitted = player['port'] in selected
      group = stratum
      if category == 'human_singles' and config.human_singles_sources:
        mix = config.human_singles_sources.get(character)
        netplay = player.get('netplay') or {}
        if not netplay.get('code') and netplay.get('name') == nametags.DEFAULT_NAME:
          admitted = bool(mix and mix[RANKED_MASTER]) and (
              singles_blacklist is None or nametags.DEFAULT_NAME not in
              singles_blacklist.get(character_id, singles_blacklist[None]))
          group = (RANKED_MASTER,)
        elif mix:
          admitted = admitted and bool(mix[HAND_PICKED])
          group = (HAND_PICKED,)
      if not admitted or (excluded and (recording, player['port']) in excluded):
        continue
      if mode == 'doubles' and teammates is not None:
        team = player.get('team')
        allies = [p for p in players if p['port'] != player['port'] and p.get('team') == team]
        if team is None or len(allies) != 1 or allies[0]['character'] not in teammates:
          continue
      if opponents is not None and any(
          p['character'] not in opponents for p in players if p['port'] != player['port']):
        continue
      windows = (stop - start + unroll - 1) // unroll
      weights[category, group] = weight
      pools[None if situation else character, category][group].extend(
          (game, recording, event or 0, player['port'], character_id, start, stop, windows))
  return roster, pools, weights


@dataclass
class Draws:
  rows: np.ndarray
  count: int
  situation: bool

  @property
  def capacity(self):
    return int(self.rows[:, -1].sum())

  def indices(self, rng):
    """Return perspective row and unroll indexes, cycling without replacement."""
    sizes = self.rows[:, -1]
    if not self.count:
      return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if self.situation:
      selected = []
      remaining = self.count
      while remaining:
        order = rng.permutation(len(sizes))
        for offset in range(int(sizes.max())):
          rows = order[sizes[order] > offset][:remaining]
          selected.append((rows, np.full(len(rows), offset, dtype=np.int64)))
          remaining -= len(rows)
          if not remaining:
            break
      row, window = (np.concatenate(parts) for parts in zip(*selected))
      return row, window
    upper = sizes.cumsum()
    passes, remainder = divmod(self.count, int(upper[-1]))
    indices = [rng.permutation(upper[-1]) for _ in range(passes)]
    if remainder:
      indices.append(rng.choice(upper[-1], remainder, replace=False))
    index = np.concatenate(indices)
    row = np.searchsorted(upper, index, side='right')
    return row, index - (upper[row] - sizes[row])


class Epoch:
  def __init__(self, db, run, *, test=False):
    dataset = run['dataset']
    self.unroll = nonnegative_int(run['data']['unroll_length'], 'unroll_length')
    if not self.unroll:
      raise ValueError('unroll_length must be positive')
    delay = nonnegative_int(run['policy']['delay'], 'policy.delay')
    frame_skip = nonnegative_int(run['policy'].get('frame_skip', 1), 'policy.frame_skip')
    four = (delay, frame_skip) == (19, 4) and run.get('network', {}).get('name') == 'looped'
    if not frame_skip or (delay % frame_skip and not four) or self.unroll % frame_skip:
      raise ValueError('delay and unroll_length must be multiples of positive frame_skip')
    self.seed = dataset['seed']
    self.frame_skip = frame_skip
    categories = {row[0] for row in db.execute('SELECT name FROM categories')}
    config = SamplingConfig.from_dict(run['sampling'], categories - {'full_game'})
    roster, pools, weights = index_pools(db, dataset, config, self.unroll, delay, test, frame_skip)
    ratio = dataset['test_ratio']
    scale = ratio / (1 - ratio) if test else 1.
    if test:
      config = replace(config, windows_per_character=max(1, round(config.windows_per_character * scale)))
    self.config = config
    self.roster = roster
    self.targets = {}
    self.pools = {}
    self.weights = weights
    self.shortfalls = {}

    def capacity(character, category, repeats):
      sizes = {key: sum(rows[WIDTH - 1::WIDTH]) * repeats
               for key, rows in pools[character, category].items()}
      mix = config.human_singles_sources.get(character) if category == 'human_singles' else None
      if mix and mix[HAND_PICKED]:
        picked = sizes.get((HAND_PICKED,), 0)
        ranked_limit = math.floor(picked * mix[RANKED_MASTER] / mix[HAND_PICKED])
        return picked + min(sizes.get((RANKED_MASTER,), 0), ranked_limit)
      return sum(sizes.values())

    def set_draws(character, category, target, draws, repeats, situation):
      self.targets[character, category] = target
      shards = {key: np.frombuffer(rows, dtype=np.int64).reshape(-1, WIDTH)
                for key, rows in pools[character, category].items()}
      shard_limits = {key: int(rows[:, -1].sum()) * repeats for key, rows in shards.items()}
      mix = config.human_singles_sources.get(character) if category == 'human_singles' else None
      if mix:
        ranked = min(math.floor(draws * mix[RANKED_MASTER]), shard_limits.get((RANKED_MASTER,), 0))
        counts = {(HAND_PICKED,): draws - ranked, (RANKED_MASTER,): ranked}
      else:
        strata = {key: weights[category, key] for key in shards}
        counts = allocate(draws, strata, shard_limits)
      self.pools[character, category] = {
          key: Draws(rows, counts[key], situation) for key, rows in shards.items()
      }

    budget = config.windows_per_character
    for char in roster.values():
      shares = config.shares_for(char)
      repeats = {name: config.max_repeats.get(name, budget) for name in shares}
      limits = {name: capacity(char, name, repeats[name]) for name in shares}
      targets = allocate(budget, shares, dict.fromkeys(shares, budget))
      # Preserve the target human-game share using the other human mode first.
      human = {name: shares[name] for name in HUMAN_GAMES if name in shares}
      held = allocate(sum(targets[name] for name in human), human, limits)
      remaining = {name: limit - held.get(name, 0) for name, limit in limits.items()}
      others = {name: weight for name, weight in shares.items() if name not in human}
      drawn = allocate(budget - sum(held.values()), others, remaining)
      spill = allocate(budget - sum(held.values()) - sum(drawn.values()), shares,
                       {name: remaining[name] - drawn.get(name, 0) for name in shares})
      self.shortfalls[char] = budget - sum(held.values()) - sum(drawn.values()) - sum(spill.values())
      for name in shares:
        n = held.get(name, 0) + drawn.get(name, 0) + spill[name]
        set_draws(char, name, targets[name], n, repeats[name], False)

    for category, spec in config.hand_picked_scenarios.items():
      repeats = spec['repeats']
      target = capacity(None, category, repeats)
      cap = spec.get('max_draws')
      draws = target if cap is None else min(target, max(1, round(cap * scale)) if cap else 0)
      set_draws(None, category, target, draws, repeats, True)

  def selections(self, epoch=0):
    """Yield compact schedules shared by the loader and the dry-run report."""
    rng = np.random.default_rng([self.seed, epoch])
    for (character, category), pools in self.pools.items():
      yield (character, category), [(p, *p.indices(rng)) for p in pools.values()]

  def windows(self, epoch=0, offset=0):
    """Yield character, category, game, recording, event, port, start and length."""
    # Scheduling is mixed across cells while keeping each cell's epoch budget.
    scheduled = [(key, p, rows, offsets) for key, groups in self.selections(epoch)
                 for p, rows, offsets in groups if len(rows)]
    if not scheduled:
      return
    rng = np.random.default_rng([self.seed, epoch, 1])
    order = np.repeat(np.arange(len(scheduled), dtype=np.uint16),
                      [len(rows) for _, _, rows, _ in scheduled])
    rng.shuffle(order)
    phases = None
    if self.frame_skip > 1:
      phase_rng = np.random.default_rng([self.seed, epoch, 2])
      phases = []
      for _, pool, _, _ in scheduled:
        start, stop, count = pool.rows[:, -3:].T
        # Keep one phase per replay perspective, including a partial final window.
        tail = stop - start - (count - 1) * self.unroll
        phases.append(phase_rng.integers(np.minimum(self.frame_skip, tail)))
    next_row = [0] * len(scheduled)
    if offset:
      # Recover the position within each pool without iterating past individual windows.
      counts = np.zeros(len(scheduled), dtype=np.int64)
      for i in range(0, offset, 1_000_000):
        counts += np.bincount(order[i:min(i + 1_000_000, offset)], minlength=len(scheduled))
      next_row = counts.tolist()
    for stream in order[offset:]:
      (_, category), pool, rows, windows = scheduled[stream]
      i = next_row[stream]
      next_row[stream] += 1
      game, recording, event, port, character, start, stop, _ = pool.rows[rows[i]]
      start += windows[i] * self.unroll
      if phases is not None:
        start += phases[stream][rows[i]]
      yield (self.roster[character], category, int(game), int(recording), int(event),
             int(port), int(start), int(min(self.unroll, stop - start)))

  def report(self):
    results = {name: {} for name in self.roster.values()}
    situations = {}
    balance_weights = defaultdict(dict)
    for (category, group), weight in self.weights.items():
      if group and (category != 'human_singles' or group not in {(HAND_PICKED,), (RANKED_MASTER,)}):
        balance_weights[category][group] = weight
    for (character, category), groups in self.selections():
      target = self.targets[character, category]
      cells = [(p.rows[:, 0 if category in FULL_GAMES else 2], p.rows[:, -1],
                np.bincount(rows, minlength=len(p.rows))) for p, rows, _ in groups]
      if cells:
        keys, sizes, draws = (np.concatenate(columns) for columns in zip(*cells))
        identity, inverse = np.unique(keys, return_inverse=True)
        totals = np.bincount(inverse, weights=draws)
        capacity = np.bincount(inverse, weights=sizes)
        used = totals > 0
        repeats = totals[used] / capacity[used]
        median, p95, maximum = np.quantile(repeats, [.5, .95, 1]) if len(repeats) else (0, 0, 0)
        drawn = int(draws.sum())
      else:
        identity = used = ()
        median = p95 = maximum = drawn = 0
      section = situations if character is None else results[character]
      capacities = [p.capacity for p, _, _ in groups]
      # Each stratum exhausts its windows before repeating any.
      section[category] = dict(
          target_windows=target, drawn_windows=drawn, available_windows=sum(capacities),
          distinct_windows=sum(min(size, len(rows)) for size, (_, rows, _) in zip(capacities, groups)),
          available_examples=len(identity), distinct_examples=int(np.count_nonzero(used)),
          median_passes=round(float(median), 3), p95_passes=round(float(p95), 3),
          max_passes=round(float(maximum), 3))
      source_mix = category == 'human_singles' and character in self.config.human_singles_sources
      if source_mix:
        scheduled = self.pools[character, category]
        sources = section[category]['sources'] = {}
        for source in (HAND_PICKED, RANKED_MASTER):
          pool = scheduled.get((source,))
          sources[source] = dict(available_windows=pool.capacity if pool else 0,
                                 drawn_windows=pool.count if pool else 0)
      weights = balance_weights.get(category)
      if weights and drawn and not source_mix:
        fields = self.config.balance_on.get(category, [])
        if category in self.config.percent_weights:
          fields = [*fields, 'start_percent']
        targets = allocate(drawn, weights, dict.fromkeys(weights, drawn))
        scheduled = self.pools[character, category]
        section[category]['balance_groups'] = [
            dict(group=dict(zip(fields, group, strict=True)), target_windows=target,
                 drawn_windows=scheduled[group].count if group in scheduled else 0)
            for group, target in targets.items()
        ]
    for char, pools in results.items():
      shares = self.config.shares_for(char)
      pool_draws = sum(value['drawn_windows'] for value in pools.values())
      for name, value in pools.items():
        value['configured_share'] = shares[name]
        value['target_share'] = 100 * value['target_windows'] / self.config.windows_per_character
        value['realized_share'] = 100 * value['drawn_windows'] / pool_draws if pool_draws else 0
    return dict(characters=results, hand_picked_scenarios=situations,
                unfilled_windows=self.shortfalls, windows_per_character=self.config.windows_per_character)


def summarize(report, run):
  """Compare the eligible catalog and one scheduled epoch."""
  sampling = run['sampling']
  budget = report['windows_per_character']
  characters = report['characters']
  situations = report['hand_picked_scenarios']
  cells = {(char, name): pool for char, pools in characters.items() for name, pool in pools.items()}
  eligible = sum(pool['available_windows'] for pool in cells.values())
  target = sum(pool['target_windows'] for pool in cells.values())
  base = sum(pool['drawn_windows'] for pool in cells.values())
  covered = sum(pool['distinct_windows'] for pool in cells.values())
  targeted = sum(pool['drawn_windows'] for pool in situations.values())
  total = base + targeted

  def percent(count, whole, decimals=1):
    return f'{count / whole:.{decimals}%}' if whole else '—'

  def table(headers, rows):
    lines.append('| ' + ' | '.join(headers) + ' |')
    lines.append('| ' + ' | '.join(['---'] + ['---:'] * (len(headers) - 1)) + ' |')
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    lines.append('')

  def mix_row(label, pools):
    pools = list(pools)
    available = sum(pool['available_windows'] for pool in pools)
    requested = sum(pool['target_windows'] for pool in pools)
    draws = sum(pool['drawn_windows'] for pool in pools)
    used = sum(pool['distinct_windows'] for pool in pools)
    return (label, f'{available:,}', percent(available, eligible), percent(requested, target),
            f'{draws:,}', percent(draws, base), percent(draws, total, 2), percent(used, available))

  lines = [
      '# Sampling dry run', '',
      f'- **Eligible base dataset** · {eligible:,} windows after training filters and holdout.',
      f'- **Draws in one epoch** · {base:,} base + {targeted:,} targeted = {total:,} total.',
      f'- **Base windows used in one epoch** · {covered:,} ({percent(covered, eligible)} of eligible), '
      f'plus {base - covered:,} repeat draws.',
      '',
      f"A window is up to {run['data']['unroll_length']} frames from one player perspective. "
      'Counts are per pool, so the same replay footage can appear in multiple pools.',
      '',
      '## Base dataset vs. one epoch', '',
      'Dataset share uses eligible base windows. Config share uses requested base draws. '
      'Epoch share includes hand-picked scenarios. Coverage counts eligible windows drawn at least once.',
      '',
  ]
  columns = ('Eligible windows', 'Dataset share', 'Config share', 'Draws / epoch',
             'Base draw share', 'Epoch share', 'Coverage')
  table(('Pool', *columns), (
      mix_row(f'`{name}`', (pools[name] for pools in characters.values())) for name in sampling['shares']
  ))
  table(('Character', *columns), (
      mix_row(char, pools.values()) for char, pools in characters.items()
  ))

  lines.extend([
      '## Base mix within each character', '',
      'Each row shows the share of that character’s scheduled base draws. '
      'A dash marks a pool with no eligible windows.', '',
  ])
  shares = sampling['shares']
  labels = {
      'human_singles': 'Human singles',
      'human_doubles': 'Human doubles',
      'synthetic_singles': 'Synthetic singles',
      'synthetic_doubles': 'Synthetic doubles',
      'team_combo_ko': 'Combo KO',
      'team_combo_edgeguard': 'Combo → edgeguard',
      'pure_edgeguard': 'Pure edgeguard',
      'edgeguard': 'Human edgeguard',
  }
  rows = [('Default target', *(f'{share:g}%' for share in shares.values()))]
  for char, pools in characters.items():
    draws = sum(pool['drawn_windows'] for pool in pools.values())
    rows.append((char, *(
        percent(pools[name]['drawn_windows'], max(draws, 1)) if pools[name]['available_windows'] else '—'
        for name in shares
    )))
  table(('Character', *(labels.get(name, name) for name in shares)), rows)

  source_rows = []
  for char, mix in sampling.get('human_singles_sources', {}).items():
    singles = characters[char]['human_singles']
    for source, pool in singles['sources'].items():
      available, draws = pool['available_windows'], pool['drawn_windows']
      source_rows.append((char, source, percent(mix[source], 1), f'{available:,}', f'{draws:,}',
                          percent(draws, singles['drawn_windows']),
                          f'{draws / available:.2f}×' if available else '—'))
  if source_rows:
    lines.extend(['## Human singles sources', ''])
    table(('Character', 'Source', 'Target share', 'Eligible windows', 'Draws / epoch',
           'Draw share', 'Passes'), source_rows)

  lines.extend(['## Character pools to check', ''])
  shortfalls = {char: n for char, n in report['unfilled_windows'].items() if n}
  if shortfalls:
    gaps = ', '.join(f'{char} {n:,}' for char, n in shortfalls.items())
    lines.append(f'- **Unfilled base draws.** {gaps}.')
  else:
    lines.append(f"- All characters filled their {budget:,}-draw base budget.")

  missing = defaultdict(list)
  shifts, reuse, balance_shifts = {}, {}, []
  for (char, name), pool in cells.items():
    requested, drawn = pool['target_windows'], pool['drawn_windows']
    available = pool['available_windows']
    if requested and not available:
      missing[char].append((name, requested))
    elif requested:
      gap = abs(drawn - requested)
      if 2 * gap >= requested or gap >= .02 * budget:
        shifts[char, name] = gap
      if drawn >= 1.5 * available:
        reuse[char, name] = drawn / available
    for group in pool.get('balance_groups', []):
      expected, actual = group['target_windows'], group['drawn_windows']
      if expected and 2 * abs(actual - expected) >= expected:
        values = ' / '.join('unknown' if value is None else str(value) for value in group['group'].values())
        label = f'`{char} / {name}` ({values}) {actual:,} drawn / {expected:,} requested'
        balance_shifts.append((abs(actual - expected), label))

  for char, pools in missing.items():
    names = ', '.join(f'`{name}`' for name, _ in pools)
    lines.append(f'- **{char}** has no eligible windows for {names}. '
                 f'{sum(n for _, n in pools):,} requested draws unavailable.')
  if balance_shifts:
    for _, label in sorted(balance_shifts, reverse=True)[:3]:
      lines.append(f'- **Within-pool balance shift** · {label}.')
  elif any(pool.get('balance_groups') for pool in cells.values()):
    lines.append('- No configured balance group deviated from its target by 50% or more.')
  lines.append('')

  largest_shifts = sorted(shifts, key=shifts.get, reverse=True)[:5]
  highest_reuse = sorted(reuse, key=reuse.get, reverse=True)[:4]
  rows = []
  for char, name in dict.fromkeys(largest_shifts + highest_reuse):
    pool = cells[char, name]
    requested, drawn = pool['target_windows'], pool['drawn_windows']
    available = pool['available_windows']
    delta = drawn - requested
    cap = sampling.get('max_repeats', {}).get(name)
    note = f'{delta:+,} vs. target' if delta else 'Target met'
    if cap is not None and drawn == available * cap:
      note += f' · {cap}× cap reached'
    examples = 'games' if name in FULL_GAMES else 'clips'
    units = f"{pool['distinct_examples']:,} / {pool['available_examples']:,} {examples}"
    rows.append((f'`{char} / {name}`', f'{available:,}', f'{requested:,} → {drawn:,}',
                 f'{drawn / available:.2f}×', units, note))
  if rows:
    lines.extend(['Largest target shifts and pools drawing at least 1.5 passes. '
                  'A pass is draws divided by eligible windows.', ''])
    table(('Character / pool', 'Eligible windows', 'Requested → drawn', 'Passes', 'Touched / eligible', 'Result'), rows)

  if situations:
    lines.extend([
        '## Hand-picked scenarios', '',
        f'These pools add {targeted:,} draws ({percent(targeted, total, 2)} of the full epoch) '
        'outside the character budgets. Their source windows can overlap base data.',
        '',
    ])
    rows = []
    for name, pool in situations.items():
      repeats = sampling['hand_picked_scenarios'][name]['repeats']
      drawn, available = pool['drawn_windows'], pool['available_windows']
      passes = f'{repeats}×'
      if drawn < pool['target_windows']:
        passes += f' → {drawn / available:.2f}× (capped)'
      elif repeats and not available:
        passes += ' (empty)'
      clips = f"{pool['distinct_examples']:,} / {pool['available_examples']:,}"
      rows.append((f'`{name}`', f'{available:,}', passes, f'{drawn:,}', percent(drawn, total, 2), clips))
    table(('Situation', 'Eligible windows', 'Passes', 'Draws / epoch', 'Full epoch share', 'Clips used / eligible'), rows)
  lines.append('Window counts use catalog bounds after policy delay, before controller masks are applied.')
  return '\n'.join(lines) + '\n'


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('config', type=Path)
  parser.add_argument('--output', type=Path, help='Write the summary to a file. Use .json for full detail.')
  args = parser.parse_args()
  with args.config.open('rb') as stream:
    run = tomllib.load(stream)
  with closing(sqlite3.connect(read_only(run['dataset']['catalog']), uri=True)) as db:
    report = Epoch(db, run).report()
  if args.output and args.output.suffix == '.json':
    payload = json.dumps(report, indent=2) + '\n'
  else:
    payload = summarize(report, run)
  if args.output:
    args.output.write_text(payload)
  else:
    print(payload, end='')


if __name__ == '__main__':
  main()
