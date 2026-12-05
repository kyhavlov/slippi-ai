"""Preprocessing of .slp files."""

from typing import List, Optional
import typing

import numpy as np
import tree

from melee import enums, Character
import peppi_py
from peppi_py.game import EndMethod

from slippi_db.metadata_db import is_supported_replay_layout
from slippi_db import parse_libmelee
from slippi_db import parse_peppi
from slippi_ai import types

def assert_same_parse(game_path: str):
  peppi_game_raw = peppi_py.read_slippi(game_path)
  peppi_game = parse_peppi.from_peppi(peppi_game_raw)
  peppi_game = types.array_to_nest(peppi_game)

  libmelee_game = parse_libmelee.get_slp(game_path)
  libmelee_game = types.array_to_nest(libmelee_game)

  # def assert_equal(path, pv):
  #   lv = libmelee_game
  #   for p in path:
  #     lv = lv[p]
  #   path_str = '.'.join(map(str, path))
  #   neq = lv != pv
  #   if np.any(neq):
  #     game = peppi_py.game(game_path)
  #     lv_neq = lv[neq]
  #     pv_neq = pv[neq]
  #     print(path_str, lv_neq[:5], pv_neq[:5])
  #     raise AssertionError(path_str)

  # tree.map_structure_with_path(assert_equal, peppi_game)

  def assert_equal(path, x, y):
    try:
      np.testing.assert_equal(x, y)
    except AssertionError as e:
      raise AssertionError(path) from e

  tree.map_structure_with_path(assert_equal, peppi_game, libmelee_game)

class PlayerMeta(typing.NamedTuple):
  name_tag: str
  # most played character
  character: int
  # 1-indexed
  port: int
  # 0 is human, 1 is cpu
  type: int
  # netplay info
  netplay: dict
  # team id
  team: int = -1

class Metadata(typing.NamedTuple):
  lastFrame: int
  slippi_version: List[int]
  num_players: int
  players: List[PlayerMeta]
  stage: int
  timer: int
  is_teams: bool
  # Singles: player-array index (not port). Teams: team color. None: unresolved.
  winner: Optional[int]

  # These are missing from ranked-anonymized replays
  startAt: Optional[str] = None
  playedOn: Optional[str] = None

  # Game hash
  key: Optional[str] = None

  @staticmethod
  def from_dict(d: dict) -> 'Metadata':
    players = [PlayerMeta(**p) for p in d['players']]
    kwargs = dict(d, players=players)
    return Metadata(**kwargs)

def mode(xs: np.ndarray):
  unique, counts = np.unique(xs, return_counts=True)
  i = np.argmax(counts)
  return unique[i]

def port_to_int(port) -> int:
  if isinstance(port, str):
    assert port.startswith('P')
    return int(port[1])
  return int(port.value)

def compute_winner(game: peppi_py.Game) -> Optional[int]:
  # Incomplete recordings and LRAS quits are not observed natural eliminations.
  if game.end is None or game.end.method not in (EndMethod.GAME, EndMethod.RESOLVED):
    return None
  ports = list(game.frames.ports)
  players = list(game.start.players)
  if len(ports) != len(players):
    return None
  player_stocks = []
  for port in ports:
    stock_array = port.leader.post.stocks
    stocks = stock_array.to_numpy(zero_copy_only=False)
    if not len(stocks):
      return None
    last_stock = stocks[-1]
    if last_stock is None or not np.isfinite(last_stock):
      # Eliminated ports stop emitting frames. Require an observed zero before
      # that disappearance; an absent final frame alone is not an elimination.
      observed = stock_array.drop_null()
      if not len(observed) or observed[-1].as_py() != 0:
        return None
      last_stock = 0
    player_stocks.append(last_stock)

  if game.start.is_teams:
    if len(players) != 4 or any(player.team is None for player in players):
      return None
    teams = [int(player.team.color) for player in players]
    if len(set(teams)) != 2 or any(teams.count(team) != 2 for team in set(teams)):
      return None
    remaining_teams = set()
    for team, stocks in zip(teams, player_stocks):
      if stocks > 0:
        remaining_teams.add(team)

    if len(remaining_teams) == 1:
      return remaining_teams.pop()
    return None

  if len(players) == 2:
    if player_stocks[0] > 0 and player_stocks[1] == 0:
      return 0
    if player_stocks[1] > 0 and player_stocks[0] == 0:
      return 1

  return None

def replay_identity(start):
  """Physical port lineup uses the Game Start character, including Zelda/Sheik."""
  lineup = bytearray(b'\xff' * 16)
  for player in start.players:
    offset = player.port.value * 4
    lineup[offset:offset + 4] = bytes((
        player.character, player.type.value, player.stocks,
        player.team.color if start.is_teams else 0))
  match = start.match
  return dict(match_id=(match.id or None) if match else None,
              game_number=match.game if match else None,
              tiebreaker=match.tiebreaker if match else None,
              stage=start.stage, seed=start.random_seed, teams=int(start.is_teams),
              lineup=lineup.hex())


def get_metadata(game: peppi_py.Game) -> dict:
  result = {}

  # Metadata section may be empty for ranked-anonymized replays.
  metadata = game.metadata
  for key in ['startAt', 'playedOn']:
    if key in metadata:
      result[key] = metadata[key]
  del metadata

  frame_ids = game.frames.id.to_numpy(zero_copy_only=False)
  result['lastFrame'] = int(frame_ids[-1])

  start = game.start
  result['slippi_version'] = list(start.slippi.version)

  players = list(start.players)
  player_metas = []

  for player, port in zip(players, game.frames.ports):
    if len(players) == 2:
      chars = port.leader.post.character.to_numpy(zero_copy_only=False)
      character = int(mode(chars))
    else:
      character = int(port.leader.post.character[0].as_py())

    meta = dict(
        port=port_to_int(player.port),
        character=character,
        type=0 if player.type.value == 0 else 1,
        name_tag=player.name_tag,
        netplay=dict(
            name=player.netplay.name,
            code=player.netplay.code,
            suid=player.netplay.suid,
        ) if player.netplay is not None else None,
    )

    if player.team is not None:
      meta['team'] = player.team.color

    player_metas.append(meta)

  result.update(
      num_players=len(player_metas),
      players=player_metas,
  )

  result['stage'] = start.stage
  result['timer'] = start.timer
  result['is_teams'] = start.is_teams

  # compute winner
  result['winner'] = compute_winner(game)

  # print("winner: {winner}, player count: {player_count}".format(winner=result['winner'], player_count=len(players)))

  return result

def get_metadata_safe(path: str) -> dict:
  try:
    game = peppi_py.read_slippi(path)
    return get_metadata(game)
  except BaseException as e:
    return dict(
        invalid=True,
        reason=str(e),
    )
  except:  # should be a catch-all
    return dict(invalid=True, reason='uncaught exception')

# def get_metadata(game: data.Game) -> Metadata:
#   return Metadata(
#       characters={port: xs['character'][0] for port, xs in game['players'].items()},
#       stage=game['stage'][0],
#       num_frames=len(game['stage']),
#   )


BANNED_CHARACTERS = set([
    Character.UNKNOWN_CHARACTER,
])

ALLOWED_CHARACTERS = set(Character) - BANNED_CHARACTERS
ALLOWED_CHARACTER_VALUES = set(c.value for c in ALLOWED_CHARACTERS)

MIN_SLP_VERSION = [2, 1, 0]

MIN_FRAMES = 60 * 60  # one minute
GAME_TIME = 60 * 8  # eight minutes

def is_training_replay(meta_dict: dict) -> tuple[bool, str]:
  if meta_dict.get('invalid') or meta_dict.get('failed'):
    return False, meta_dict.get('reason', 'invalid or failed')

  # del meta_dict['_id']
  meta = Metadata.from_dict(meta_dict)

  if meta.slippi_version < MIN_SLP_VERSION:
    return False, 'slippi version too low'
  if not is_supported_replay_layout(meta_dict):
    return False, 'unsupported player or team layout'
  if meta.lastFrame < MIN_FRAMES:
    return False, 'game length too short'
  if meta.timer != GAME_TIME:
    return False, 'timer not set to 8 minutes'
  if enums.to_internal_stage(meta.stage) == enums.Stage.NO_STAGE:
    return False, 'invalid stage'

  for player in meta.players:
    if player.type != 0:
      # import ipdb; ipdb.set_trace()
      return False, 'not human'
    if player.character not in ALLOWED_CHARACTER_VALUES:
      return False, 'invalid character'

  return True, ''
