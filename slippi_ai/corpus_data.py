"""Read scheduled corpus windows for JAX imitation training."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import blake2b
import itertools
import json
import math
import multiprocessing
import pickle
import sqlite3
import threading
from types import SimpleNamespace

import melee
import numpy as np
from scipy.signal import lfilter

from slippi_ai import data, nametags, observations, offline_returns, reward, types, utils
from slippi_db import arrow_frames, button_repairs, corpus_epoch, fighter_timing
from slippi_db.corpus import read_only


def discounted_targets(rewards, discount, result, finish, win_reward):
  """Return-to-go for each transition leading to a resolved result."""
  rewards = rewards[:finish].copy()
  rewards[-1] += win_reward * result
  return lfilter([1.], [1., -discount], rewards[::-1])[::-1].astype(np.float32)


def _reward_game(game, ports):
  def player(index):
    column = game.field(f'p{index}')
    return SimpleNamespace(**{
        field: column.field(field).to_numpy(zero_copy_only=False)
        for field in ('percent', 'x', 'y', 'action', 'stocks_left', 'invulnerable',
                      'on_ground', 'character')
    })

  return SimpleNamespace(
      p0=player(ports[0]), p1=player(ports[1]), p2=player(ports[2]), p3=player(ports[3]),
      stage=game.field('stage').to_numpy(),
      is_teams=game.field('is_teams').to_numpy(zero_copy_only=False))


def reward_cache_key(config):
  # Existing blocks hashed the default legacy reward setting explicitly.
  settings = {'legacy_v49': False, **config}
  return blake2b(json.dumps(settings, sort_keys=True).encode(), digest_size=16,
                 person=b'msl-rewards-v1').digest()


def ordered_ports(players, port, singles, flip):
  team = players[port].get('team')
  allies = [p for p in players if p != port and players[p].get('team') == team]
  teammate = (next(p for p in range(4) if p not in players) if singles or not allies
              else allies[0])
  opponents = tuple(p for p in range(4) if p not in (port, teammate))
  return (port, teammate, *(opponents[::-1] if flip else opponents))


def _synthetic_name_codes(run, name_map):
  """Compile explicit synthetic conditioning by category and focal character."""
  dataset = run['dataset']
  roster = dataset['allowed_characters']
  codes = {}
  game_name = dataset.get('synthetic_game_name')
  if game_name is not None:
    code = name_map.get(nametags.normalize_name(game_name))
    if code is None:
      raise ValueError('dataset.synthetic_game_name must be in name_whitelist')
    for category in ('synthetic_singles', 'synthetic_doubles'):
      codes.update({(character, category): (code,) for character in roster})

  curated = dataset.get('randomize_demo_names', False)
  if curated or dataset.get('randomize_synthetic_demo_names', False):
    categories = ['team_combo_ko', 'team_combo_edgeguard', 'pure_edgeguard']
    if curated:
      categories.extend(['edgeguard', *run['sampling']['hand_picked_scenarios']])
    whitelist = run['name_whitelist']
    if not isinstance(whitelist, dict):
      raise ValueError('Randomized synthetic demo names require a name_whitelist table')
    valid_characters = {name.lower() for name in melee.Character.__members__}
    names = {character: [] if curated else [nametags.max_name_code(name_map)] for character in roster}
    for name, characters in whitelist.items():
      if not isinstance(characters, list) or not characters or any(
          character != 'all' and character not in valid_characters for character in characters):
        raise ValueError(f'name_whitelist entry {name!r} must list characters or "all"')
      code = name_map.get(nametags.normalize_name(name))
      if code is None:
        raise ValueError(f'name_whitelist entry {name!r} is missing from the model name map')
      for character in roster:
        if 'all' in characters or character in characters:
          names[character].append(code)
    for character, eligible in names.items():
      choices = tuple(dict.fromkeys(eligible))
      if not choices:
        raise ValueError(f'No eligible demonstration profiles for {character}')
      for category in categories:
        codes[character, category] = choices
  return codes


class WindowReader:
  def __init__(self, catalog, run, name_map, observation_config, reward_config):
    repairs = run['dataset'].get('button_repairs')
    self.buttons = button_repairs.Reader(repairs) if repairs else None
    self.decoder_source = run['policy'].get('decoder_source', False)
    self.specialists = frozenset(run['dataset'].get('movement_specialists', ()))
    self.movement_weights = run['dataset'].get('doubles_movement_weights', {})
    self.outcomes = (run['policy'].get('future_objective') == 'outcomes'
                     or run['policy'].get('outcome_loss_weight', 0.) > 0.)
    self.curated = set()
    if run['dataset'].get('randomize_demo_names', False):
      self.curated = {'edgeguard', *run['sampling']['hand_picked_scenarios']}
    self.with_timing = run.get('embed', {}).get('player', {}).get('with_timing', False)
    self.timing = (fighter_timing.Reader(run['dataset']['fighter_timing'])
                   if self.with_timing and 'fighter_timing' in run['dataset'] else None)
    self.ranked_master_name = run['dataset'].get('ranked_master_name', nametags.DEFAULT_NAME)
    if ('ranked_master_name' in run['dataset']
        and nametags.normalize_name(self.ranked_master_name) not in name_map):
      raise ValueError('dataset.ranked_master_name must be in name_whitelist')
    self.db = sqlite3.connect(read_only(catalog), uri=True)
    self.ledgers = {
        source: sqlite3.connect(read_only(path), uri=True)
        for source, path in self.db.execute("SELECT id,path FROM sources WHERE kind='human'")
    }
    self.encode_name = nametags.name_encoder(name_map)
    self.teammate_name_conditioning = run['policy'].get('teammate_name_conditioning', False)
    self.filter = observations.ObservationFilter(
        observation_config, require_timing=self.with_timing,
        require_status=run.get('embed', {}).get('player', {}).get('with_status', False))
    self.swap = run['dataset']['swap']
    self.unroll = run['data']['unroll_length']
    self.skip = run['policy']['frame_skip']
    self.delay = run['policy']['delay']
    self.overlap = self.skip + self.delay
    self.attention_prefix = run.get('network', {}).get('looped', {}).get('prefix_frames', 0)
    self.discount = 0.5 ** (1 / (60 * run['learner']['reward_halflife']))
    self.reward_config = dict(reward_config)
    self.win_reward = self.reward_config.pop('win_reward')
    self.reward_key = reward_cache_key(self.reward_config)
    offline = offline_returns.Config(**run['policy'].get('offline_rl', {}))
    self.offline_labels = (offline_returns.ReplayLabels(
        offline, offline_returns.RewardWeights.from_config(reward_config), self.discount,
        run['dataset'].get('offline_return_index'),
        multi_horizon=run['policy'].get('multi_horizon_awr', False)) if offline.enabled else None)

  def read(self, window, flip, drop_name=False, synthetic_name=None, keep_condition=None):
    _, category, _, recording, event, port, start, length = window
    row = self.db.execute('''
        SELECT key, origin, mode, shard, batch, frames, players, archive, source_id
        FROM recordings WHERE id=?
    ''', (recording,)).fetchone()
    key, origin, mode, shard, batch, count, players_json, archive, source_id = row
    players = {p['port']: p for p in json.loads(players_json)}
    main = players[port]
    singles = mode == 'singles'
    team = main.get('team')
    flip = self.swap and flip
    order = ordered_ports(players, port, singles, flip)
    _, teammate, *opponents = order
    opponents = tuple(opponents)

    record = arrow_frames.open_recording(shard, batch)
    if record.num_rows != count:
      raise ValueError(f'Catalog length differs from {shard} batch {batch}')
    stop = start + length + self.overlap
    size = self.unroll + self.overlap
    prefix = max(0, start - self.attention_prefix - observations.STARTUP_FRAMES)
    window_rows = record.slice(prefix, stop - prefix)
    valid = arrow_frames.action_target_mask(
        window_rows, port, start=start - prefix, length=length, delay=self.delay, frame_skip=self.skip)
    if not valid.any():
      return None

    winner = None
    finish = count - 1
    stockout = False
    if origin == 'human':
      result = self.ledgers[source_id].execute(
          "SELECT winner, last_frame FROM replays WHERE replay_key=?", (key,)).fetchone()
      if result is not None and result[0] is not None and result[1] == count - 124:
        winner, stockout = result[0], True
    elif category in ('synthetic_singles', 'synthetic_doubles'):
      result = self.db.execute('''
          SELECT json_extract(evidence, '$.winner_team'), json_extract(evidence, '$.stockout')
          FROM labels WHERE event_id=? AND category=?
      ''', (event, category)).fetchone()
      if result is not None:
        winner, stockout = result

    ports = tuple(players)
    main_result = float(winner == (ports.index(port) if singles else team)) if winner is not None else -1.
    names = {p: player.get('name') or nametags.NAME_UNKNOWN for p, player in players.items()}
    if origin == 'human':
      names = {p: name or nametags.name_from_metadata(players[p], archive)
               for p, name in names.items()}
    meta = data.ReplayMeta(*(
        data.PlayerMeta(players[p]['character'], names[p], players[p].get('team') or 0)
        if p in players else data.PlayerMeta(0, '', 0) for p in range(4)
    ), stage=int(window_rows.column('game').field('stage')[start - prefix].as_py()),
                           slp_md5=key, is_singles=singles)
    info = data.ReplayInfo(shard, port, teammate, names[port], meta, opponents, main_result, batch)
    game = types.game_array_to_nt(window_rows.column('game'))
    if self.with_timing and not isinstance(game.p0.timing, types.FighterTiming):
      if self.timing is None:
        raise ValueError('Timing observations required on this recording')
      game = self.timing.attach(game, recording, key, count, prefix)
    elif not self.with_timing and isinstance(game.p0.timing, types.FighterTiming):
      # Old runs can encounter a mixture of pre- and post-timing recordings.
      def strip(player):
        return player._replace(timing=(), status=(), nana=player.nana._replace(timing=(), status=()))
      game = game._replace(items=types.Items(*(it._replace(motion=()) for it in game.items)))
      game = game._replace(**{k: strip(getattr(game, k)) for k in ('p0', 'p1', 'p2', 'p3')})
    if self.buttons is not None:
      game = self.buttons.attach(game, recording, key, prefix)
    raw = data.swap_players(game, info)
    if winner is not None and stockout:
      losers = [p for i, p in enumerate(ports)
                if (i if singles else players[p]['team']) != winner]
      last_alive = record.last_alive(losers)
      if last_alive < 0 or last_alive + 1 >= count:
        winner = None
      else:
        finish = last_alive + 1

    trace = None
    if self.offline_labels is not None:
      sides = offline_returns.team_sides(players, port, singles)
      if winner is not None and stockout:
        trace = self.offline_labels.complete((shard, batch), sides, finish, human=origin == 'human')

    # Keep the real continuation for the critic even if the policy window is short.
    value_targets = np.full(size - 1, np.nan, dtype=np.float32)
    value_length = min(self.unroll, stop - start - 1, max(0, finish - start))
    rewards = np.zeros(size - 1, dtype=np.float32)
    if winner is None:
      info = info._replace(outcome=-1.)
    if self.offline_labels is not None:
      if trace is None:
        value_length = 0
      else:
        dense, returns = trace
        value_targets[:value_length] = returns[start + 1:start + 1 + value_length]
        dense = dense[start + 1:start + size]
        rewards[:len(dense)] = dense
    elif winner is not None and start < finish:
      dense = record.rewards(self.reward_key, port, flip, start, finish)
      if dense is None:
        remainder = record.slice(start, finish - start + 1).column('game')
        dense = reward.compute_rewards(_reward_game(remainder, order), **self.reward_config)
      value_targets[:value_length] = discounted_targets(
          dense, self.discount, 2 * main_result - 1, finish - start, self.win_reward)[:value_length]
      rewards[:min(len(dense), len(rewards))] = dense[:len(rewards)]
    else:
      dense = reward.compute_rewards(raw, **self.reward_config)[start - prefix:]
      rewards[:len(dense)] = dense

    self.filter.reset()
    game = self.filter.filter_time(raw)
    history = ()
    if self.attention_prefix:
      # Right align to the first supervised observation block. The same
      # recording can provide real context before a curated clip's boundary.
      previous = np.arange(start - self.attention_prefix, start) - prefix
      sl = (slice(previous[0], start - prefix) if previous[0] >= 0 else np.maximum(previous, 0))
      history = utils.map_nt(lambda x: x[sl], game), previous >= 0
    # Keep full windows as views until the worker stacks them. Only a partial
    # last window needs to materialize a repeated final frame for padding.
    if length == self.unroll:
      indices = slice(start - prefix, stop - prefix)
    else:
      indices = np.minimum(np.arange(start, start + size), stop - 1) - prefix
    game = utils.map_nt(lambda x: x[indices], game)
    action_valid = np.zeros(size, dtype=bool)
    action_valid[self.overlap:self.overlap + length] = valid
    if (origin == 'generated' or category in self.curated) and synthetic_name is not None and not drop_name:
      name_code = synthetic_name
    else:
      name = names[port]
      if origin == 'human' and name == nametags.DEFAULT_NAME:
        name = self.ranked_master_name
      name_code = self.encode_name(nametags.NAME_UNKNOWN if drop_name else name)
    teammate_name_codes = ()
    if self.teammate_name_conditioning:
      teammate_name = (names.get(teammate, nametags.NAME_UNKNOWN)
                       if origin == 'human' and not singles and team is not None
                       else nametags.NAME_UNKNOWN)
      teammate_name_codes = np.full(size, self.encode_name(teammate_name), np.int32)
    offline_labels = ()
    if self.offline_labels is not None:
      prefixes = np.minimum(start + np.arange(self.skip - 1, self.unroll, self.skip), count - 1)
      offline_labels = self.offline_labels.read(
          record, window_rows, prefix, prefixes, sides, trace,
          keep_condition, action_delay=self.delay, human=origin == 'human')
    movement_weight = movement_profile = ()
    if self.movement_weights or self.specialists:
      focal = nametags.normalize_name(names[port]) if origin == 'human' and not singles else None
      if self.specialists:
        movement_profile = np.asarray([focal in self.specialists], np.int32)
      if self.movement_weights:
        movement_weight = np.asarray([self.movement_weights.get(focal, 1.)], np.float32)
    outcome_window = ()
    if self.outcomes:
      # Missing controller inputs do not imply missing post-frames. A verified
      # stockout can also have a missing final Post record for a losing port.
      terminal = winner is not None and stockout and start <= finish < stop
      bits = sum(1 << i for i, p in enumerate(order) if p in losers) if terminal else 0
      outcome_window = np.array([min(stop - 1, finish) - start, bits], np.int32)
    generated = ()
    if self.decoder_source:
      if origin not in ('generated', 'human'):
        raise ValueError(f'Unknown recording origin {origin!r}')
      generated = np.asarray([origin == 'generated'], bool)
    frames = data.Frames(
        data.StateAction(game, game.p0.controller, np.full(size, name_code, np.int32),
                         teammate_name=teammate_name_codes),
        np.arange(size) == 0, rewards, action_valid=action_valid,
        value_targets=value_targets, value_valid=np.arange(size - 1) < value_length,
        offline_returns=offline_labels, movement_profile=movement_profile,
        movement_weight=movement_weight, outcome_window=outcome_window,
        attention_history=history, generated_demo=generated)
    return data.Batch(frames, 0, data.ChunkMeta(start, stop, info))


class _WindowBuffers:
  """Numeric columns shared by the reader processes for a bounded set of tasks.

  Each task owns one slot of up to chunk rows. Only metadata, layout and the
  accepted row indices go through the pool's single result pipe. A gather
  returns private arrays, so prefetch cannot overwrite a training batch.
  """

  def __init__(self, context, slots, chunk, window):
    self.slots = slots
    self.chunk = chunk
    # V40 uses about 1.2 KiB per frame. Reserve space for optional labels,
    # short windows and column alignment. RawArray is released with the pool.
    self.storage = context.RawArray('B', slots * chunk * window * 2048)
    self.schema = None

  def bind(self, schema):
    if self.schema is not None:
      if self.schema != schema:
        raise ValueError('Unexpected change in corpus frame layout')
      return

    offset = 0

    def column(spec):
      nonlocal offset
      if spec.hasobject:
        raise TypeError('Only numeric frame data can use shared storage')
      view = np.ndarray(self.slots * self.chunk, dtype=spec, buffer=self.storage, offset=offset)
      offset += view.nbytes
      return view

    self.views = utils.map_nt(column, pickle.loads(schema))
    self.schema = schema

  def write(self, slot, batch):
    # Describe only the per-window layout. Task lengths vary after filtering.
    specs = utils.map_nt(lambda a: np.dtype((a.dtype, a.shape[1:])), batch.frames)
    self.bind(pickle.dumps(specs, protocol=5))
    offset = slot * self.chunk

    def write_column(dst, src):
      np.copyto(dst[offset:offset + len(src)], src, casting='no')

    utils.map_nt(write_column, self.views, batch.frames)
    return self.schema, batch._replace(frames=())

  def gather(self, rows):
    indices = np.asarray(rows, dtype=np.intp)
    return utils.map_nt(lambda a: a[indices], self.views)


_reader = None
_buffers = None


def _init_reader(buffers, reader_class, *args):
  global _reader, _buffers
  _reader = reader_class(*args)
  _buffers = buffers


def _read_windows(slot, requests):
  batches = []
  accepted = []
  for i, request in enumerate(requests):
    if (batch := _reader.read(*request)) is not None:
      batches.append(batch)
      accepted.append(i)
  if not batches:
    return None, accepted
  return _buffers.write(slot, utils.batch_nest_nt(batches)), accepted


class CorpusSource:
  def __init__(self, run, name_map, observation_config, reward_config, *, test, reader_class=WindowReader):
    catalog = run['dataset']['catalog']
    name_dropout = run['dataset'].get('name_dropout', 0.)
    if not 0 <= name_dropout <= 1:
      raise ValueError('dataset.name_dropout must be in [0, 1]')
    self.name_dropout = 0. if test else name_dropout
    offline = offline_returns.Config(**run['policy'].get('offline_rl', {}))
    self.return_dropout = offline.return_conditioning and not test
    specialists = run['dataset'].get('movement_specialists', [])
    if (bool(specialists) != run['policy'].get('movement_feedback', False)
        or (specialists and (not isinstance(specialists, list) or name_map
                             or run['dataset'].get('doubles_movement_weights')))):
      raise ValueError('Movement feedback needs a specialist list, uniform targets and no names')
    if weights := run['dataset'].get('doubles_movement_weights'):
      if (max(run['policy'].get('movement_loss_weight', 0),
              run['policy'].get('future_loss_weight', 0)) <= 0
          or any(not 0 < value < float('inf') for value in weights.values())):
        raise ValueError('Doubles movement weights require positive weights and movement head')
      if test:
        run = dict(run, dataset=dict(run['dataset'], doubles_movement_weights={}))
    self.synthetic_name_codes = _synthetic_name_codes(run, name_map)
    with closing(sqlite3.connect(read_only(catalog), uri=True)) as db:
      self.plan = corpus_epoch.Epoch(db, run, test=test)
    self.draws = sum(pool.count for groups in self.plan.pools.values() for pool in groups.values())
    identity = blake2b(digest_size=16)
    identity.update(repr((self.plan.seed, self.plan.unroll, self.plan.frame_skip,
                          run['policy']['delay'], run['dataset']['swap'], self.name_dropout)).encode())
    if offline.enabled:
      identity.update(repr((offline, tuple(sorted(reward_config.items())),
                            run['learner']['reward_halflife'])).encode())
    if offline.return_conditioning:
      identity.update(b'return horizon starts at action execution')
    if run.get('embed', {}).get('player', {}).get('with_timing'):
      identity.update(b'fighter timing and items v2')
    if self.synthetic_name_codes:
      identity.update(repr(self.synthetic_name_codes).encode())
    if 'button_repairs' in run['dataset']:
      identity.update(run['dataset']['button_repairs'].encode())
    if 'ranked_master_name' in run['dataset']:
      identity.update(repr(run['dataset']['ranked_master_name']).encode())
    for key, groups in self.plan.pools.items():
      for group, pool in groups.items():
        identity.update(repr((key, group, pool.count, pool.situation, len(pool.rows))).encode())
        identity.update(memoryview(pool.rows).cast('B'))
    self.schedule_id = identity.hexdigest()
    if not self.draws:
      raise ValueError(f'No {"holdout" if test else "training"} windows in the corpus')
    self.batch_size = run['data']['batch_size']
    self.workers = run['data'].get('num_workers', 1)
    if self.workers < 1:
      raise ValueError('The corpus loader needs at least one worker')
    context = multiprocessing.get_context('spawn')
    self.chunk = math.ceil(self.batch_size / self.workers)
    # While gathering one batch, keep two more in flight.
    slots = 3 * math.ceil(self.batch_size / self.chunk) + 2
    window = self.plan.unroll + self.plan.frame_skip + run['policy']['delay']
    window += run.get('network', {}).get('looped', {}).get('prefix_frames', 0)
    self.buffers = _WindowBuffers(context, slots, self.chunk, window)
    self.executor = ProcessPoolExecutor(
        self.workers, mp_context=context, initializer=_init_reader,
        initargs=(self.buffers, reader_class, catalog, run, name_map, observation_config, reward_config))
    self.pending = deque()
    self.requests = self._requests()
    self.batches = self._batches()
    self.count = 0
    self._close_lock = threading.Lock()
    self._closed = False

  def resume(self, progress, same_schedule):
    # An existing iterator may have reads in flight. Finish those writes
    # before a new iterator can issue work for the same slots.
    while self.pending:
      _, future, _ = self.pending.popleft()
      if not future.cancel():
        future.result()
    if same_schedule:
      epoch = math.floor(progress)
      offset = round((progress - epoch) * self.draws)
      if offset == self.draws:
        epoch, offset = epoch + 1, 0
    else:
      epoch, offset = math.ceil(progress), 0
    self.requests = self._requests(epoch, offset)
    self.batches = self._batches()
    return epoch + offset / self.draws

  def _requests(self, start_epoch=0, start_offset=0):
    for epoch in itertools.count(start_epoch):
      keep_condition = None
      offset = start_offset if epoch == start_epoch else 0
      for i, window in enumerate(self.plan.windows(epoch, offset), offset):
        block, j = divmod(i, 8192)
        if j == 0 or i == offset:
          rng = np.random.default_rng([self.plan.seed, epoch, 3, block])
          flip = rng.integers(2, size=8192, dtype=np.uint8).astype(bool)
          drop_name = None
          if self.name_dropout:
            rng = np.random.default_rng([self.plan.seed, epoch, 4, block])
            drop_name = rng.random(8192) < self.name_dropout
          if self.synthetic_name_codes:
            rng = np.random.default_rng([self.plan.seed, epoch, 5, block])
            name_draw = rng.random(8192)
          if self.return_dropout:
            rng = np.random.default_rng([self.plan.seed, epoch, 6, block])
            keep_condition = rng.random((8192, self.plan.unroll // self.plan.frame_skip))
            keep_condition = keep_condition >= offline_returns.RETURN_DROPOUT
        synthetic_name = None
        if self.synthetic_name_codes:
          choices = self.synthetic_name_codes.get(window[:2])
          if choices:
            synthetic_name = choices[int(name_draw[j] * len(choices))]
        request = (window, flip[j], drop_name is not None and drop_name[j], synthetic_name)
        if keep_condition is not None:
          request += (keep_condition[j],)
        yield request, epoch + (i + 1) / self.draws

  def _read_parts(self):
    def submit(slot):
      rows = list(itertools.islice(self.requests, self.chunk))
      if rows:
        requests, progress = zip(*rows)
        self.pending.append((slot, self.executor.submit(_read_windows, slot, requests), progress))

    for slot in range(self.buffers.slots):
      submit(slot)
    held, rows, parts = [], [], []
    remaining = self.batch_size
    while self.pending:
      slot, future, progress = self.pending.popleft()
      result, accepted = future.result()
      if not accepted:
        submit(slot)
        continue
      schema, samples = result
      self.buffers.bind(schema)
      start = 0
      while start < len(accepted):
        stop = min(start + remaining, len(accepted))
        offset = slot * self.chunk
        rows.extend(range(offset + start, offset + stop))
        parts.append(samples if start == 0 and stop == len(accepted)
                     else utils.map_nt(lambda x: x[start:stop], samples))
        remaining -= stop - start
        start = stop
        if stop == len(accepted):
          held.append(slot)
        # With many rejected windows, gather a partial batch to release
        # slots. Keep a split slot reserved until its final row is copied.
        if not remaining or len(held) >= self.buffers.slots // 2:
          batch = utils.concat_nest_nt(parts)._replace(frames=self.buffers.gather(rows))
          rows.clear()
          parts.clear()
          for ready in held:
            submit(ready)
          held.clear()
          # Only the last consumed draw counts towards the resume cursor.
          yield batch, progress[accepted[stop - 1]], remaining == 0
          if not remaining:
            remaining = self.batch_size

  def _batches(self):
    parts = []
    for batch, progress, complete in self._read_parts():
      parts.append(batch)
      if complete:
        yield (parts[0] if len(parts) == 1 else utils.concat_nest_nt(parts)), progress
        parts.clear()

  def __next__(self):
    batch, progress = next(self.batches)
    result = batch._replace(count=self.count)
    self.count += 1
    return result, progress

  def close(self):
    with self._close_lock:
      if not self._closed:
        self._closed = True
        self.executor.shutdown(wait=True, cancel_futures=True)
