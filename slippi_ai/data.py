import atexit
import collections
import dataclasses
import itertools
import logging
import multiprocessing as mp
import os
import queue
import random
import threading
import time
import types
from concurrent import futures
from typing import (
    Any, Callable, Iterable, List, Optional, Set, Tuple, Iterator, NamedTuple,
    Union, Generic, Sequence, TypeVar,
)
import zlib

import numpy as np
import pyarrow
import pyarrow.parquet as pq

import melee

from slippi_ai import utils, nametags, paths, observations
from slippi_db import arrow_frames, file_layout, metadata_db
from slippi_ai.types import Game, game_array_to_nt, Controller, NAME_DTYPE as NAME_DTYPE, Rank2

class PlayerMeta(NamedTuple):
  character: int
  name: str
  team: int

  @classmethod
  def from_metadata(cls, player_meta: dict, raw: str) -> 'PlayerMeta':
    team = 0 if 'team' not in player_meta else player_meta['team']

    return cls(
        character=player_meta['character'],
        name=nametags.name_from_metadata(player_meta, raw=raw),
        team=team,
    )

class ReplayMeta(NamedTuple):
  p0: PlayerMeta
  p1: PlayerMeta
  p2: PlayerMeta
  p3: PlayerMeta
  stage: int
  slp_md5: str
  is_singles: bool = False

  @classmethod
  def from_metadata(cls, metadata: dict) -> 'ReplayMeta':
    raw = metadata['raw']
    p0=PlayerMeta.from_metadata(metadata['players'][0], raw)
    p1=PlayerMeta.from_metadata(metadata['players'][1], raw)
    if len(metadata['players']) == 4:
      p2=PlayerMeta.from_metadata(metadata['players'][2], raw)
      p3=PlayerMeta.from_metadata(metadata['players'][3], raw)
      is_singles = False
    else:
      p2 = PlayerMeta(character=0, name='', team=0)
      p3 = PlayerMeta(character=0, name='', team=0)
      is_singles = True

    return cls(
        p0=p0,
        p1=p1,
        p2=p2,
        p3=p3,
        stage=metadata['stage'],
        slp_md5=metadata['slp_md5'],
        is_singles=is_singles)

class ReplayInfo(NamedTuple):
  path: str
  # We use empty tuple instead of None to play nicely with Tensorflow.
  main_player_index: int
  teammate_index: int
  main_player_name: str
  meta: Union[ReplayMeta, Tuple[()]] = ()
  opponent_order: Tuple[int, int] = (2, 3)
  outcome: float = -1.0  # Team win/loss from this perspective; -1 means unknown.
  arrow_batch: int = -1

  @property
  def main_player(self) -> PlayerMeta:
    if self.main_player_index == 0:
      return self.meta.p0
    elif self.main_player_index == 1:
      return self.meta.p1
    elif self.main_player_index == 2:
      return self.meta.p2
    return self.meta.p3

class ChunkMeta(NamedTuple):
  start: int
  end: int
  info: ReplayInfo

class Chunk(NamedTuple):
  states: Game
  meta: ChunkMeta
  action_valid: Any = ()
  needs_reset: bool = False

S = TypeVar('S', bound=tuple[int, ...])
ActionT = TypeVar('ActionT')
Action = Controller

class StateAction(NamedTuple, Generic[S, ActionT]):
  state: Game
  # The action could actually be an "encoded" action type,
  # which might discretize certain components of the controller
  # such as the sticks and shoulder. Unfortunately NamedTuples can't be
  # generic. We could use a dataclass instead, but TF can't trace them.
  # Note that this is the action taken on the _previous_ frame.
  action: ActionT

  # Encoded name
  name: int
  teammate_name: int | tuple = ()

class Frames(NamedTuple, Generic[S, ActionT]):
  state_action: StateAction[S, ActionT]
  is_resetting: bool
  # The reward will have length one less than the states and actions.
  reward: np.float32
  outcome: Any = ()  # Optional IL labels; never part of StateAction.
  action_valid: Any = ()
  value_targets: Any = ()  # Recorded returns where the result is known.
  value_valid: Any = ()
  offline_returns: Any = ()
  movement_weight: Any = ()  # Optional auxiliary supervision only, outside StateAction.
  movement_profile: Any = ()  # Focal strategy, never part of the recurrent input.
  outcome_window: Any = ()  # Last real post-frame and terminal loser mask, for IL labels only.
  attention_history: Any = ()  # Earlier filtered observations and availability, no scored targets.
  generated_demo: Any = ()  # Optional recording origin, separate from every actor input.

class Batch(NamedTuple, Generic[S]):
  frames: Frames
  count: int  # For reproducing batches
  meta: ChunkMeta


class AbstractDataSource(Iterator[tuple[Batch[Rank2], float]]):
  batch_size: int


class ReplayTask(NamedTuple):
  replay: ReplayInfo
  epoch_progress: float


def _split_replays_by_mode(replays: Iterable[ReplayInfo]) -> Tuple[list[ReplayInfo], list[ReplayInfo], list[ReplayInfo]]:
  singles: list[ReplayInfo] = []
  doubles: list[ReplayInfo] = []
  unknown: list[ReplayInfo] = []

  for replay in replays:
    meta = getattr(replay, 'meta', ())
    is_singles = getattr(meta, 'is_singles', None)
    if is_singles is None:
      unknown.append(replay)
    elif is_singles:
      singles.append(replay)
    else:
      doubles.append(replay)

  return singles, doubles, unknown


def _cycle_items(items: Iterable[ReplayInfo]) -> Optional[Iterator[ReplayInfo]]:
  items = tuple(items)
  if not items:
    return None
  return itertools.cycle(items)


def _round_robin_iterators(*iterables: Iterable[ReplayInfo]) -> Optional[Iterator[ReplayInfo]]:
  non_empty = [it for it in iterables if it is not None]
  if not non_empty:
    return None
  return utils.interleave(*non_empty)


def _distribute_unknown_between_modes(
    singles: Iterable[ReplayInfo],
    doubles: Iterable[ReplayInfo],
    unknown: Iterable[ReplayInfo],
) -> Tuple[list[ReplayInfo], list[ReplayInfo]]:
  singles_list = list(singles)
  doubles_list = list(doubles)
  unknown_list = list(unknown)

  for idx, replay in enumerate(unknown_list):
    if len(singles_list) <= len(doubles_list):
      singles_list.append(replay)
    else:
      doubles_list.append(replay)

  return singles_list, doubles_list


def _character_cycle(replays: Iterable[ReplayInfo]) -> Optional[Iterator[ReplayInfo]]:
  groups: dict[int, list[ReplayInfo]] = collections.defaultdict(list)

  for replay in replays:
    try:
      character = int(replay.main_player.character)
    except Exception:
      continue
    groups[character].append(replay)

  valid_groups = [tuple(entries) for entries in groups.values() if entries]
  if len(valid_groups) <= 1:
    return None

  iterables = [itertools.cycle(group) for group in valid_groups]
  return utils.interleave(*iterables)


def _character_counts_for_logging(replays: Iterable[ReplayInfo]) -> dict[str, int]:
  counts: collections.Counter = collections.Counter()

  for replay in replays:
    try:
      character = int(replay.main_player.character)
    except Exception:
      continue
    try:
      name = melee.Character(character).name.lower()
    except ValueError:
      name = str(character)
    counts[name] += 1

  return dict(counts)


class _ModeSampler:
  def __init__(
      self,
      replays: Iterable[ReplayInfo],
      *,
      label: str,
      balance_ratio: float,
  ):
    self.replays: Tuple[ReplayInfo, ...] = tuple(replays)
    self.available = bool(self.replays)
    self._raw_iter = _cycle_items(self.replays)
    self._balanced_iter = _character_cycle(self.replays) if self.replays else None
    self.has_balanced = self._balanced_iter is not None
    self._balance_ratio = max(0.0, min(balance_ratio, 1.0))
    self._balance_budget = 0.0
    if self.has_balanced and label != 'global' and self._balance_ratio > 0:
      logging.info('Character balance counts [%s]: %s',
                   label, _character_counts_for_logging(self.replays))
    self._toggle = False

  def next(self, use_balanced: bool) -> ReplayInfo:
    if self._raw_iter is None:
      raise RuntimeError('No replays available for sampling.')

    if (use_balanced and self._balanced_iter is not None and
        self._balance_ratio > 0):
      if self._balance_ratio >= 1.0:
        return next(self._balanced_iter)

      self._balance_budget += self._balance_ratio
      if self._balance_budget >= 1.0:
        self._balance_budget -= 1.0
        return next(self._balanced_iter)

    return next(self._raw_iter)

class _ReplaySampler:
  """Generates replay sequences with optional balancing constraints."""

  def __init__(
      self,
      replays: Iterable[ReplayInfo],
      *,
      balance_characters: bool = False,
      balance_singles_doubles: bool = False,
      character_balance_ratio: float = 0.5,
  ):
    replays = tuple(replays)
    if not replays:
      raise ValueError('ReplaySampler requires at least one replay.')

    self._replays = replays
    self._balance_characters = balance_characters
    self._balance_singles_doubles = balance_singles_doubles
    self._character_balance_ratio = (
        max(0.0, min(character_balance_ratio, 1.0))
        if balance_characters else 0.0)

    singles, doubles, unknown = _split_replays_by_mode(replays)
    self._singles = singles
    self._doubles = doubles
    self._unknown = unknown

    singles_ext, doubles_ext = _distribute_unknown_between_modes(
        self._singles, self._doubles, self._unknown)
    self._singles_sampler = _ModeSampler(
        singles_ext,
        label='singles',
        balance_ratio=self._character_balance_ratio)
    self._doubles_sampler = _ModeSampler(
        doubles_ext,
        label='doubles',
        balance_ratio=self._character_balance_ratio)

    self._mode_toggle = False
    self._mode_balance_available = (
        self._balance_singles_doubles
        and self._singles_sampler.available
        and self._doubles_sampler.available)
    self._warned_mode_balance = False

    self._global_sampler = _ModeSampler(
        self._replays,
        label='global',
        balance_ratio=self._character_balance_ratio)

  def next(self) -> ReplayInfo:
    if self._mode_balance_available:
      sampler = (self._singles_sampler if not self._mode_toggle
                 else self._doubles_sampler)
      self._mode_toggle = not self._mode_toggle
      return sampler.next(self._balance_characters)

    if self._balance_singles_doubles and not self._warned_mode_balance:
      logging.info(
          'Falling back to dataset distribution; unable to balance '
          'singles/doubles (singles=%d, doubles=%d).',
          len(self._singles_sampler.replays), len(self._doubles_sampler.replays))
      self._warned_mode_balance = True

    if self._balance_characters and self._global_sampler.has_balanced:
      replay = self._global_sampler.next(True)
    else:
      replay = self._global_sampler.next(False)
    return replay

  def iterator(self) -> Iterator[ReplayInfo]:
    while True:
      yield self.next()


def replay_stream(
    replays: Iterable[ReplayInfo],
    *,
    balance_characters: bool = False,
    balance_singles_doubles: bool = False,
    character_balance_ratio: float = 0.5,
) -> Iterator[ReplayInfo]:
  """Return an infinite iterator over replays respecting balancing options."""
  sampler = _ReplaySampler(
      list(replays),
      balance_characters=balance_characters,
      balance_singles_doubles=balance_singles_doubles,
      character_balance_ratio=character_balance_ratio,
  )
  return sampler.iterator()

def _charset(chars: Optional[Iterable[melee.Character]]) -> Set[int]:
  if chars is None:
    chars = list(melee.Character)
  return set(c.value for c in chars)


@dataclasses.dataclass
class DatasetConfig:
  data_dir: Optional[str] = None  # required
  meta_path: Optional[str] = None
  test_ratio: float = 0.1
  # comma-separated lists of characters, or "all"
  allowed_characters: str = 'all'
  allowed_opponents: str = 'all'
  swap: bool = True  # yield both p2/p3 opponent permutations
  seed: int = 0
  include2v2: bool = True
  singles_blacklist: Optional[Union[str, list[str], dict[str, list[str]]]] = dataclasses.field(
      default=None, metadata={'cli_type': str})
  doubles_whitelist: Optional[Union[str, dict[str, list[str]]]] = dataclasses.field(
      default=None, metadata={'cli_type': str})

is_supported_replay_layout = metadata_db.is_supported_replay_layout


def replays_from_meta(config: DatasetConfig) -> List[ReplayInfo]:
  replays = []

  meta_rows = metadata_db.read_training_metadata(config.meta_path)

  allowed_characters = _charset(chars_from_string(config.allowed_characters))
  allowed_opponents = _charset(chars_from_string(config.allowed_opponents))
  singles_blacklist = nametags.load_blacklist(config.singles_blacklist)
  doubles_whitelist = nametags.load_whitelist(config.doubles_whitelist)

  invalid_team_id_count = 0

  for row in meta_rows:
    if not is_supported_replay_layout(row):
      continue
    replay_meta = ReplayMeta.from_metadata(row)
    arrow_batch = row.get('arrow_batch', -1)
    replay_path = (os.path.join(config.data_dir, row['arrow_shard']) if arrow_batch >= 0
                   else file_layout.resolve_parquet_path(config.data_dir, replay_meta.slp_md5))
    allowed_main_player_indices = set(nametags.selected_main_player_indices(
        row,
        whitelist=doubles_whitelist if row.get('is_teams') else None,
        blacklist=singles_blacklist if not row.get('is_teams') else None))

    # for singles games, generate two replays (one for each player). 
    # each replay will have the self player as p0 and the opponent randomized
    # as either p2 or p3 seeded by the replay_meta.slp_md5 value
    if replay_meta.is_singles:
      players = [replay_meta.p0, replay_meta.p1]
      ports = row['ports'] if arrow_batch >= 0 else (0, 2)
      empty_player = PlayerMeta(character=0, name='', team=0)
      slots = [empty_player] * 4
      for port, player in zip(ports, players, strict=True):
        slots[port] = player
      meta = replay_meta._replace(p0=slots[0], p1=slots[1], p2=slots[2], p3=slots[3])
      teammate_index = next(i for i in range(4) if i not in ports)

      # Promote each player to the p0 slot while keeping teammate empty (p1) and
      # the opponent in the remaining visible slot after swapping.
      for player_index, player in enumerate(players):
        if player_index not in allowed_main_player_indices:
          continue

        opponent = players[1 - player_index]

        if player.character not in allowed_characters:
          continue

        if opponent.character not in allowed_opponents:
          continue

        main_index = ports[player_index]
        other_ports = [i for i in range(4) if i not in (main_index, teammate_index)]
        assert len(other_ports) == 2

        hash_val = int(replay_meta.slp_md5[-1], 16)
        opponent_order = tuple(other_ports if hash_val % 2 == 0 else reversed(other_ports))
        opponent_orders = [opponent_order]
        if config.swap:
          swapped = tuple(reversed(opponent_order))
          if swapped != opponent_order:
            opponent_orders.append(swapped)

        for order in opponent_orders:
          replays.append(ReplayInfo(
              replay_path,
              main_player_index=main_index,
              teammate_index=teammate_index,
              main_player_name=player.name,
              meta=meta,
              opponent_order=order,
              outcome=(-1.0 if row.get('winner') is None else float(row['winner'] == player_index)),
              arrow_batch=arrow_batch,
          ))

      continue

    # append a replay for each player index
    for player_index in range(4):
      if player_index not in allowed_main_player_indices:
        continue

      players = [replay_meta.p0, replay_meta.p1, replay_meta.p2, replay_meta.p3]

      if players[player_index].character not in allowed_characters:
        continue

      # check whether any of the other characters are not allowed
      if any(p.character not in allowed_opponents for i, p in enumerate(players) if i != player_index):
        continue

      team_id = players[player_index].team
      # find teammate index
      teammate_index = next((i for i, p in enumerate(players) if p.team == team_id and i != player_index), -1)

      if teammate_index != -1:
        other_ports = tuple(i for i in range(4) if i not in (player_index, teammate_index))
        assert len(other_ports) == 2
        info = ReplayInfo(
            replay_path,
            player_index,
            teammate_index,
            players[player_index].name,
            replay_meta,
            other_ports,
            outcome=(-1.0 if row.get('winner') is None else float(row['winner'] == team_id)),
            arrow_batch=arrow_batch,
        )
        replays.append(info)
        if config.swap:
          swapped = tuple(reversed(other_ports))
          if swapped != other_ports:
            replays.append(info._replace(opponent_order=swapped))
      else:
        invalid_team_id_count += 1

      #print("added replay", row['name'], player_index, players[player_index].name, players[player_index].character, teammate_index)

  #print("invalid team id game count (3v1?): ", invalid_team_id_count)

  return replays

def train_test_split(
    config: DatasetConfig,
) -> Tuple[List[ReplayInfo], List[ReplayInfo]]:
  replays: list[ReplayInfo] = []

  if config.meta_path is not None:
    replays = replays_from_meta(config)

    # Ensure every replay referenced in metadata exists on disk.
    missing = [path for path in {info.path for info in replays} if not os.path.exists(path)]
    if missing:
      raise FileNotFoundError(
          f"Missing {len(missing)} replay files referenced in metadata. "
          f"sample: {missing[:3]}")
  else:
    raise ValueError("Please provide a metadata file.")

  if not 0 <= config.test_ratio < 1:
    raise ValueError('test_ratio must be in [0, 1)')
  if not replays:
    raise ValueError('No replays match the dataset filters')
  if config.test_ratio == 0:
    return replays, []

  replay_keys = sorted({info.meta.slp_md5 for info in replays})
  if len(replay_keys) < 2:
    raise ValueError(
        f"Need at least two distinct replays for train/test splitting (found {len(replay_keys)}).")

  rng = random.Random(config.seed)
  rng.shuffle(replay_keys)
  num_test = max(1, min(int(len(replay_keys) * config.test_ratio), len(replay_keys) - 1))
  test_keys = set(replay_keys[:num_test])
  train, test = [], []
  for info in replays:
    (test if info.meta.slp_md5 in test_keys else train).append(info)
  rng.shuffle(train)
  rng.shuffle(test)
  return train, test

name_to_character = {c.name.lower(): c for c in melee.Character}

def chars_from_string(chars: str | Sequence[str]) -> Optional[List[melee.Character]]:
  if isinstance(chars, str):
    if chars == 'all':
      return None
    chars = chars.split(',')
  return [name_to_character[c] for c in chars]


def game_len(game: Game):
  return len(game.stage)

class TrajectoryManager:
  # TODO: manage recurrent state? can also do it in the learner

  def __init__(
      self,
      source: Iterator[ReplayInfo],
      unroll_length: int,
      overlap: int = 1,
      compressed: bool = True,
      game_filter: Optional[Callable[[Game], bool]] = None,
      observation_config: Optional[observations.ObservationConfig] = None,
      require_action_targets: bool = True,
      random_offset: int = 0,
  ):
    self.source = source
    self.random_offset = random_offset
    self.first_game = True
    self.require_action_targets = require_action_targets
    self.compressed = compressed
    self.unroll_length = unroll_length
    self.overlap = overlap
    self.game_filter = game_filter or (lambda _: True)
    self.observation_filter = observations.build_observation_filter(
        observation_config or observations.NULL_OBSERVATION_CONFIG)

    self.game: Game = None
    self.frame: int = None
    self.info: ReplayInfo = None
    self.action_valid = None

  def load_game(self, info: ReplayInfo) -> Game:
    if info.arrow_batch >= 0:
      record = arrow_frames.read_batch(info.path, info.arrow_batch)
      game = game_array_to_nt(record.column(0))
      self.action_valid = (record.column(2).to_numpy() & (1 << info.main_player_index)) != 0
    else:
      game = read_table(info.path, compressed=self.compressed)
      self.action_valid = np.ones(game_len(game), dtype=bool)
    # print('pre-swap: ', id(game.p0), id(game.p1), id(game.p2), id(game.p3), info.main_player_index, info.teammate_index)
    game = swap_players(game, info)
    # print('post-swap: ', id(game.p0), id(game.p1), id(game.p2), id(game.p3))

    # check for nans in any player data
    '''for i, player in enumerate([game.p0, game.p1, game.p2, game.p3]):
      fields = [player.percent, player.facing, player.x, player.y, player.action,
                player.invulnerable, player.character, player.jumps_left,
                player.shield_strength, player.on_ground, player.controller.main_stick.x,
                player.controller.main_stick.y, player.controller.c_stick.x, player.controller.c_stick.y,
                player.controller.shoulder, player.controller.buttons.A, player.controller.buttons.B,
                player.controller.buttons.X, player.controller.buttons.Y, player.controller.buttons.Z,
                player.controller.buttons.L, player.controller.buttons.R, player.controller.buttons.D_UP]

      was_nan = False
      for j, field in enumerate(fields):
        nan_present = np.any(np.isnan(field))
        if nan_present:
          nan_locs = np.argwhere(np.isnan(field)).flatten()
          print(f'NAN in field {j} for player {i} in {info.path}: ', nan_locs)
          was_nan = True

      assert not was_nan'''

    self.observation_filter.reset()
    return self.observation_filter.filter_time(game)

  def find_game(self):
    while True:
      info = next(self.source)
      game = self.load_game(info)
      if game_len(game) < self.unroll_length:
        continue
      if not self.game_filter(game):
        continue
      break
    self.game = game
    self.frame = 0
    if self.random_offset:
      available = game_len(game) - self.unroll_length + 1
      # Stagger the first chunks, then vary the decision phase once per replay.
      choices = available if self.first_game else min(self.random_offset, available)
      self.frame = random.randrange(choices)
      self.first_game = False
    self.info = info

  def grab_chunk(self) -> Chunk:
    """Grabs a chunk from a trajectory."""
    # TODO: write a unit test for this

    needs_reset = False
    while True:
      if self.game is None or self.frame + self.unroll_length > game_len(self.game):
        self.find_game()
        needs_reset = True

      start = self.frame
      end = start + self.unroll_length
      valid = self.action_valid[start:end]
      self.frame = end - self.overlap
      if not self.require_action_targets or valid[self.overlap:].any():
        break

      # The overlap rows are context. If the next target segment is empty,
      # resume with fresh recurrent state or move on when the port is done.
      needs_reset = True
      if not self.action_valid[end:].any():
        self.game = None
    states = utils.map_nt(lambda a: a[start:end], self.game)
    return Chunk(states, ChunkMeta(start, end, self.info), valid, needs_reset)

# swap players to the ports specified by the given ReplayInfo
def swap_players(game: Game, info: ReplayInfo) -> Game:
  # make a list of the ports specified for opponents
  if info.opponent_order is not None:
    opponent_ports = info.opponent_order
  else:
    opponent_ports = tuple(i for i in range(4)
                           if i not in (info.main_player_index, info.teammate_index))

  p0 = getattr(game, f'p{info.main_player_index}')
  p1 = getattr(game, f'p{info.teammate_index}')
  p2 = getattr(game, f'p{opponent_ports[0]}')
  p3 = getattr(game, f'p{opponent_ports[1]}')
  return game._replace(p0=p0, p1=p1, p2=p2, p3=p3, stage=game.stage)

def read_table(path: str, compressed: bool) -> Game:
  if compressed:
    with open(path, 'rb') as f:
      contents = f.read()
    contents = zlib.decompress(contents)
    reader = pyarrow.BufferReader(contents)
    table = pq.read_table(reader)
  else:
    table = pq.read_table(path)

  game_struct = table['root'].combine_chunks()
  return game_array_to_nt(game_struct)

class DataSource:
  def __init__(
      self,
      replays: List[ReplayInfo],
      compressed: bool = True,
      batch_size: int = 64,
      unroll_length: int = 64,
      extra_frames: int = 1,
      damage_ratio: float = 0.01,
      # None means all allowed.
      allowed_characters: Optional[list[melee.Character]] = None,
      allowed_opponents: Optional[list[melee.Character]] = None,
      balance_characters: bool = False,
      balance_singles_doubles: bool = False,
      character_balance_ratio: float = 0.5,
      name_map: Optional[dict[str, int]] = None,
      num_workers: int = 1,
      replay_queue: Optional[queue.Queue] = None,
      observation_config: Optional[observations.ObservationConfig] = None,
      require_action_targets: bool = True,
      random_offset: int = 0,
  ):
    self.replays = replays
    self.batch_size = batch_size
    self.unroll_length = unroll_length
    self.chunk_size = unroll_length + extra_frames
    self.damage_ratio = damage_ratio
    self.compressed = compressed
    self.batch_counter = 0
    self.balance_characters = balance_characters
    self.balance_singles_doubles = balance_singles_doubles
    self.character_balance_ratio = max(0.0, min(character_balance_ratio, 1.0))

    self._executor: Optional[futures.ThreadPoolExecutor] = None
    self._num_workers = max(1, num_workers)

    self.replay_counter = 0
    self._latest_epoch = 0.0
    self._using_queue = replay_queue is not None
    if replay_queue is not None:
      replays_iter: Iterator[ReplayInfo] = _QueueReplayIterator(self, replay_queue)
    else:
      replays_iter = self.iter_replays()
    if self._num_workers > 1:
      replays_iter = _ThreadSafeIterator(replays_iter)
      self._executor = futures.ThreadPoolExecutor(max_workers=self._num_workers)
    self.managers = [
        TrajectoryManager(
            replays_iter,
            unroll_length=self.chunk_size,
            overlap=extra_frames,
            compressed=compressed,
            game_filter=self.is_allowed,
            observation_config=observation_config,
            require_action_targets=require_action_targets,
            random_offset=random_offset)
        for _ in range(batch_size)]

    self.allowed_characters = _charset(allowed_characters)
    self.allowed_opponents = _charset(allowed_opponents)
    self.name_map = name_map or {}
    self.encode_name = nametags.name_encoder(self.name_map)

    self._replay_sampler: Optional[_ReplaySampler] = None
    if replay_queue is None:
      self._ensure_sampler()

  def _ensure_sampler(self):
    if getattr(self, '_replay_sampler', None) is None:
      balance_characters = getattr(self, 'balance_characters', False)
      balance_modes = getattr(self, 'balance_singles_doubles', False)
      balance_ratio = getattr(self, 'character_balance_ratio', 0.5)
      self._replay_sampler = _ReplaySampler(
          getattr(self, 'replays', []),
          balance_characters=balance_characters,
          balance_singles_doubles=balance_modes,
          character_balance_ratio=balance_ratio,
      )

  def iter_replays(self) -> Iterator[ReplayInfo]:
    self._ensure_sampler()
    assert self._replay_sampler is not None
    sampler_iter = self._replay_sampler.iterator()
    for replay in sampler_iter:
      self.replay_counter += 1
      yield replay

  def is_allowed(self, game: Game) -> bool:
    # TODO: handle Zelda/Sheik transformation
    return True
    return (
        game.p0.character[0] in self.allowed_characters
        and
        game.p1.character[0] in self.allowed_opponents)

  def process_game(
      self, game: Game, name_code: int, needs_reset: bool, action_valid=()) -> Frames:
    game_length = game_len(game)
    assert game_length == self.chunk_size
    # Live Dolphin agents also import the data types, without the training simulator.
    from slippi_ai import reward
    rewards = reward.compute_rewards(game, damage_ratio=self.damage_ratio)
    name_codes = np.full([game_length], name_code, np.int32)
    state_action = StateAction(game, game.p0.controller, name_codes)
    is_resetting = np.full([game_length], False)
    is_resetting[0] = needs_reset
    return Frames(
        state_action=state_action, reward=rewards, is_resetting=is_resetting,
        action_valid=action_valid)

  def process_batch(self, chunks: list[Chunk]) -> Batch:
    batches: List[Batch] = []

    for chunk in chunks:
      name_code = self.encode_name(chunk.meta.info.main_player.name)
      needs_reset = chunk.needs_reset
      batches.append(Batch(
          frames=self.process_game(chunk.states, name_code, needs_reset, chunk.action_valid),
          count=self.batch_counter,
          meta=chunk.meta))

    return utils.batch_nest_nt(batches)

  def __next__(self) -> Tuple[Batch, float]:
    if self._executor is None:
      chunks = [m.grab_chunk() for m in self.managers]
    else:
      futures_list = [self._executor.submit(m.grab_chunk) for m in self.managers]
      chunks = [future.result() for future in futures_list]
    batch: Batch = self.process_batch(chunks)
    if self._using_queue:
      epoch = self._latest_epoch
    else:
      epoch = self.replay_counter / max(1, len(self.replays))
    self.batch_counter += 1
    assert batch.frames.state_action.state.stage.shape[-1] == self.chunk_size
    assert batch.frames.reward.shape[-1] == self.chunk_size - 1
    return batch, epoch

  def close(self):
    if self._executor is not None:
      self._executor.shutdown(wait=True)
      self._executor = None

  def __del__(self):
    try:
      self.close()
    except Exception:
      pass

def produce_batches(
    process_id: int,
    data_source_kwargs,
    batch_queue,
    task_queue,
):
  data_source = None
  try:
    data_source = DataSource(replay_queue=task_queue, **data_source_kwargs)
    while True:
      batch_epoch = next(data_source)
      batch_queue.put((process_id, *batch_epoch))
  except StopIteration:
    pass
  finally:
    if data_source is not None:
      data_source.close()
    batch_queue.put((process_id, None, None))


def _split_batch_sizes(total: int, num_shards: int) -> list[int]:
  if num_shards <= 0:
    return []
  num_shards = min(total, num_shards)
  base = total // num_shards
  rem = total % num_shards
  sizes = []
  for idx in range(num_shards):
    shard = base + (1 if idx < rem else 0)
    if shard <= 0:
      continue
    sizes.append(shard)
  return sizes

class DataSourceMP:
  def __init__(self, buffer=2, num_processes: int = 1, **kwargs):
    if 'batch_size' not in kwargs:
      raise ValueError('batch_size must be provided to DataSourceMP.')
    for k, v in kwargs.items():
      setattr(self, k, v)

    self.batch_size = kwargs['batch_size']
    requested_processes = max(1, num_processes)
    shard_sizes = _split_batch_sizes(self.batch_size, requested_processes)

    self._all_replays: list[ReplayInfo] = list(kwargs.get('replays', []) or [])
    if not self._all_replays:
      raise ValueError('DataSourceMP requires a non-empty replay list.')

    context = mp.get_context('spawn')
    self._batch_queues = []
    task_buffer = max(1, buffer * len(shard_sizes) * 2)
    self.task_queue = context.Queue(task_buffer)
    self._processes: list[mp.Process] = []
    self._process_sizes: dict[int, int] = {}
    self._closed = False
    self._global_batch_counter = 0
    self._scheduler_stop = threading.Event()
    self._balance_characters = kwargs.get('balance_characters', False)
    self._balance_singles_doubles = kwargs.get('balance_singles_doubles', False)
    self._character_balance_ratio = max(
        0.0, min(kwargs.get('character_balance_ratio', 0.5), 1.0))
    self._total_replays = len(self._all_replays)
    self._replay_sampler = _ReplaySampler(
        self._all_replays,
        balance_characters=self._balance_characters,
        balance_singles_doubles=self._balance_singles_doubles,
        character_balance_ratio=self._character_balance_ratio,
    )
    self._scheduler_iter = self._replay_sampler.iterator()

    logging.info('Starting %d replay workers; retaining %d replay views in the parent',
                 len(shard_sizes), self._total_replays)
    spawn_start = time.perf_counter()
    for idx, shard_size in enumerate(shard_sizes):
      proc_kwargs = dict(kwargs)
      proc_kwargs['batch_size'] = shard_size
      # Queue-fed workers need only their assigned tasks, never the catalog.
      proc_kwargs['replays'] = []
      batch_queue = context.Queue(buffer)
      self._batch_queues.append(batch_queue)
      process = context.Process(
          target=produce_batches,
          args=(idx, proc_kwargs, batch_queue, self.task_queue))
      process.start()
      self._processes.append(process)
      self._process_sizes[idx] = shard_size

    logging.info('Spawned %d replay workers in %.2fs',
                 len(self._processes), time.perf_counter() - spawn_start)

    if not self._processes:
      raise ValueError('Failed to start any data loader processes.')

    if sum(self._process_sizes.values()) != self.batch_size:
      raise ValueError('Loader shard sizes do not sum to batch size.')

    self._scheduler_thread = threading.Thread(
        target=self._scheduler_loop, name='replay-scheduler', daemon=True)
    self._scheduler_thread.start()

    atexit.register(self.close)

  def __next__(self) -> Tuple[Batch, float]:
    micro_batches: list[Batch] = []
    weighted_epochs = 0.0
    # A worker owns the same recurrent-state lanes for its entire lifetime.
    for proc_id, shard_size in self._process_sizes.items():
      while True:
        try:
          result_id, batch, epoch = self._batch_queues[proc_id].get(timeout=0.5)
          break
        except queue.Empty:
          if self._closed or not self._processes[proc_id].is_alive():
            raise RuntimeError(f'Data loader worker {proc_id} stopped before producing a batch')
      if result_id != proc_id or batch is None:
        raise RuntimeError(f'Data loader worker {proc_id} stopped or returned an invalid batch')
      if batch.frames.state_action.state.stage.shape[0] != shard_size:
        raise ValueError('Unexpected micro batch size from loader process.')
      micro_batches.append(batch)
      weighted_epochs += epoch * shard_size

    combined_batch: Batch = utils.concat_nest_nt(micro_batches)
    self._global_batch_counter += 1
    if isinstance(combined_batch.count, np.ndarray):
      combined_batch.count.fill(self._global_batch_counter)

    combined_epoch = weighted_epochs / float(self.batch_size)
    return combined_batch, combined_epoch

  def _scheduler_loop(self):
    for index in itertools.count(1):
      if self._scheduler_stop.is_set():
        return
      task = ReplayTask(next(self._scheduler_iter), index / self._total_replays)
      while not self._scheduler_stop.is_set():
        try:
          self.task_queue.put(task, timeout=0.1)
          break
        except queue.Full:
          continue

  def close(self):
    if self._closed:
      return
    self._closed = True
    self._scheduler_stop.set()
    if hasattr(self, '_scheduler_thread') and self._scheduler_thread.is_alive():
      self._scheduler_thread.join(timeout=0.1)
    for process in self._processes:
      if process.is_alive():
        process.terminate()
      process.join()
    for pending_queue in [*self._batch_queues, self.task_queue]:
      pending_queue.cancel_join_thread()
      pending_queue.close()
    atexit.unregister(self.close)

  def __del__(self):
    try:
      self.close()
    except Exception:
      pass

@dataclasses.dataclass
class DataConfig:
  batch_size: int = 32
  unroll_length: int = 64
  damage_ratio: float = 0.01
  compressed: bool = True
  in_parallel: bool = True
  balance_characters: bool = False
  balance_singles_doubles: bool = False
  character_balance_ratio: float = 0.5
  num_workers: int = 1
  prefetch_buffer: int = 0
  loader_processes: int = 1

def make_source(
    in_parallel: bool,
    **kwargs):
  prefetch_buffer = kwargs.pop('prefetch_buffer', 0)
  loader_processes = kwargs.pop('loader_processes', 1)
  constructor = DataSourceMP if in_parallel else DataSource
  if constructor is DataSourceMP:
    source = constructor(num_processes=loader_processes, **kwargs)
  else:
    source = constructor(**kwargs)
  if prefetch_buffer:
    source = PrefetchDataIterator(source, maxsize=prefetch_buffer)
  return source

def build_sources(
    dataset_config, train_data_config, test_data_config, max_names,
    extra_frames, observation_config, name_map=None, name_whitelist='',
    require_action_targets=True, random_offset=0,
):
  train, test = train_test_split(dataset_config)
  if not test:
    raise ValueError('Imitation training requires a nonempty validation split')
  if name_map is None:
    name_map = nametags.create_name_map(
        (info.main_player_name for info in train), max_names, name_whitelist)
  kwargs = dict(name_map=name_map, extra_frames=extra_frames,
                observation_config=observation_config, require_action_targets=require_action_targets,
                random_offset=random_offset)
  train_source = make_source(replays=train, **dataclasses.asdict(train_data_config), **kwargs)
  try:
    test_source = make_source(replays=test, **dataclasses.asdict(test_data_config), **kwargs)
  except BaseException:
    train_source.close()
    raise
  return train_source, test_source, name_map


def toy_data_source(**kwargs) -> DataSource:
  dataset_config = DatasetConfig(
      data_dir=paths.TOY_DATA_DIR,
      meta_path=paths.TOY_META_PATH,
  )
  return DataSource(
      replays=replays_from_meta(dataset_config),
      compressed=True,
      **kwargs,
  )


class _ThreadSafeIterator:

  def __init__(self, iterator: Iterator[ReplayInfo]):
    self._iterator = iterator
    self._lock = threading.Lock()

  def __iter__(self) -> '_ThreadSafeIterator':
    return self

  def __next__(self) -> ReplayInfo:
    with self._lock:
      return next(self._iterator)


class _QueueReplayIterator:

  def __init__(self, data_source: 'DataSource', replay_queue: queue.Queue):
    self._data_source = data_source
    self._queue = replay_queue

  def __iter__(self) -> '_QueueReplayIterator':
    return self

  def __next__(self) -> ReplayInfo:
    task = self._queue.get()
    if task is None:
      raise StopIteration
    replay, epoch_progress = task
    if replay is None:
      raise StopIteration
    self._data_source.replay_counter += 1
    self._data_source._latest_epoch = epoch_progress
    return replay


class PrefetchDataIterator:

  def __init__(self, iterator, maxsize: int = 1):
    self._iterator = iterator
    self._queue: queue.Queue = queue.Queue(maxsize)
    self._sentinel = object()
    self._stop_event = threading.Event()
    self._error = None
    self._worker = threading.Thread(
        target=self._run, name='prefetch-data', daemon=True)
    self._worker.start()

  def _put(self, item):
    while not self._stop_event.is_set():
      try:
        self._queue.put(item, timeout=0.1)
        return
      except queue.Full:
        continue

  def _run(self):
    try:
      while not self._stop_event.is_set():
        self._put(next(self._iterator))
    except StopIteration:
      self._put(self._sentinel)
    except Exception as exc:
      self._error = exc
      self._put(self._sentinel)
    finally:
      if hasattr(self._iterator, 'close'):
        self._iterator.close()

  def __iter__(self):
    return self

  def __next__(self):
    item = self._queue.get()
    if item is self._sentinel:
      if self._error is not None:
        raise self._error
      raise StopIteration
    return item

  def __getattr__(self, name):
    return getattr(self._iterator, name)

  def close(self):
    self._stop_event.set()
    try:
      self._queue.put_nowait(self._sentinel)
    except queue.Full:
      pass
    # Closing a source unblocks a pending read. A generator must instead be
    # closed by its owning thread after next() returns.
    if not isinstance(self._iterator, types.GeneratorType) and hasattr(self._iterator, 'close'):
      self._iterator.close()
    if self._worker.is_alive():
      self._worker.join(timeout=1)

  def __del__(self):
    try:
      self.close()
    except Exception:
      pass
