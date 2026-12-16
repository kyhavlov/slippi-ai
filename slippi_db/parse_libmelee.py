from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa

import melee

from slippi_ai import utils
from slippi_ai.match_rules import MatchRulesTracker, MATCH_FRAMES, LEDGE_LIMIT
from slippi_ai.types import (
  FIGHTER_SPEED_FIELDS,
  FighterTiming, FighterStatus, FoDPlatforms, ItemMotion,
  GAME_TYPE,
  LIBMELEE_BUTTONS,
  Buttons,
  Controller,
  Game,
  InvalidGameError,
  Item,
  Items,
  Nana,
  Player,
  Randall,
  Stick,
  StoredFighterState,
  nt_to_nest,
)

def get_stick(stick: Tuple[float]) -> Stick:
  return Stick(*map(np.float32, stick))

def get_buttons(button: Dict[melee.Button, bool]) -> Buttons:
  return Buttons(**{
      name: button[lm_button]
      for name, lm_button in LIBMELEE_BUTTONS.items()
  })

def get_controller(cs: melee.ControllerState) -> Controller:
  return Controller(
      main_stick=get_stick(cs.main_stick),
      c_stick=get_stick(cs.c_stick),
      shoulder=cs.l_shoulder,
      buttons=get_buttons(cs.button),
  )

_EMPTY_CONTROLLER = Controller(
    main_stick=Stick(np.float32(0.5), np.float32(0.5)),
    c_stick=Stick(np.float32(0.5), np.float32(0.5)),
    shoulder=np.float32(0.0),
    buttons=Buttons(
        A=False,
        B=False,
        X=False,
        Y=False,
        Z=False,
        L=False,
        R=False,
        D_UP=False,
    ),
)

_UNAVAILABLE_STORED = utils.map_nt(lambda t: t(0), utils.reify_tuple_type(StoredFighterState))


def _get_status(player, port):
  flags = getattr(player, 'state_flags', None)
  if flags is None:
    return FighterStatus(np.uint32(0), np.uint8(0), np.uint16(0), np.uint8(0), np.uint8(0))
  return FighterStatus(np.uint32(int.from_bytes(flags[:4], 'little')), np.uint8(flags[4]),
                       np.uint16(player.ground_id), np.uint8(player.hurtbox_state), np.uint8(port))


def _get_timing(player):
  raw = getattr(player, 'raw_action_frame', None)
  if raw is None or not np.isfinite(raw):
    return FighterTiming(np.float32(0), np.uint16(0), np.uint16(0), np.bool_(False))
  stun = player.hitstun_frames_left if player.in_hitstun else 0
  return FighterTiming(np.float32(raw), np.uint16(max(player.hitlag_left, 0)),
                       np.uint16(min(65535, max(stun, 0))), np.bool_(True))


def _get_stored(player: melee.PlayerState) -> StoredFighterState:
    stored = getattr(player, 'stored', None)
    if stored is None:
        return _UNAVAILABLE_STORED
    return StoredFighterState(
        available=np.bool_(True),
        charge=np.uint8(stored.charge),
        spent=np.uint8(stored.spent_flags),
        wall_jumps=np.uint8(stored.wall_jumps_used),
        character_byte=np.uint8(stored.character_byte),
        character_value_bits=np.uint32(stored.character_value_bits),
    )

_EMPTY_NANA = utils.map_nt(
    lambda t: t(0),
    utils.reify_tuple_type(Nana),
)

_EMPTY_ITEM = utils.map_nt(
    lambda t: t(0),
    utils.reify_tuple_type(Item),
)

_CHARACTER_EMBEDDING_SIZE = (
    max(c.value for c in melee.Character if c != melee.Character.UNKNOWN_CHARACTER) + 1)
_ACTION_EMBEDDING_SIZE = max(a.value for a in melee.Action) + 1
_ITEM_EMBEDDING_SIZE = 0xEC + 1
_ITEM_STATE_EMBEDDING_SIZE = 11 + 1

def _valid_embedding_id(value: int, size: int) -> int:
  return value if 0 <= value < size else 0

def get_items(game: melee.GameState) -> Items:
  items = {}
  projectiles = []
  for order, projectile in enumerate(game.projectiles):
    item_type = _valid_embedding_id(projectile.type.value, _ITEM_EMBEDDING_SIZE)
    item_state = _valid_embedding_id(int(projectile.subtype), _ITEM_STATE_EMBEDDING_SIZE)
    projectiles.append((item_type, order, item_state, projectile))
  projectiles.sort(key=lambda item: (-item[0], item[1]))
  for i, (item_type, _, item_state, projectile) in enumerate(projectiles[:len(Items._fields)]):
    items[f'item_{i}'] = Item(
        exists=np.bool_(True),
        type=np.uint16(item_type),
        state=np.uint8(item_state),
        x=np.float32(projectile.position.x),
        y=np.float32(projectile.position.y),
        motion=ItemMotion(
            np.float32(projectile.speed.x), np.float32(projectile.speed.y),
            np.uint32(projectile.spawn_id),
            np.uint8(projectile.owner if 1 <= projectile.owner <= 4 else 0),
            np.uint8(getattr(projectile, 'turnip_face', 0) if item_type == 99 else 0),
        ),
    )
  for i in range(len(items), len(Items._fields)):
    items[f'item_{i}'] = _EMPTY_ITEM
  return Items(**items)

def get_randall(game: melee.GameState) -> Randall:
  if game.stage is not melee.Stage.YOSHIS_STORY:
    return Randall(x=np.float32(0.0), y=np.float32(0.0))
  y, x_left, x_right = melee.randall_position(game.frame)
  return Randall(
      x=np.float32((x_left + x_right) * 0.5),
      y=np.float32(y),
  )

def get_player(
    player: melee.PlayerState,
    clamp_embedding_ids: bool = False,
    port: int = 0,
) -> Player:
  character = player.character.value
  action = player.action.value
  if clamp_embedding_ids:
    character = _valid_embedding_id(character, _CHARACTER_EMBEDDING_SIZE)
    action = _valid_embedding_id(action, _ACTION_EMBEDDING_SIZE)
  base = dict(
      percent=np.uint16(player.percent),
      facing=np.bool_(player.facing),
      x=np.float32(player.position.x),
      y=np.float32(player.position.y),
      action=np.uint16(action),
      invulnerable=np.bool_(player.invulnerable),
      character=np.uint8(character),
      jumps_left=np.uint8(player.jumps_left),
      shield_strength=np.float32(player.shield_strength),
      on_ground=np.bool_(player.on_ground),
      is_dead=np.bool_(player.stock == 0),
      stocks_left=np.uint8(player.stock),
      controller=_EMPTY_CONTROLLER,
      ledge_remaining=np.float32(0),
      ledge_exceeded=np.bool_(False),
      **{name: np.float32(getattr(player, name)) for name in FIGHTER_SPEED_FIELDS},
  )

  if player.nana is not None:
    nana_state = player.nana
    nana_character = nana_state.character.value
    nana_action = nana_state.action.value
    if clamp_embedding_ids:
      nana_character = _valid_embedding_id(
          nana_character, _CHARACTER_EMBEDDING_SIZE)
      nana_action = _valid_embedding_id(
          nana_action, _ACTION_EMBEDDING_SIZE)
    nana = Nana(
        exists=np.bool_(True),
        percent=np.uint16(nana_state.percent),
        facing=np.bool_(nana_state.facing),
        x=np.float32(nana_state.position.x),
        y=np.float32(nana_state.position.y),
        action=np.uint16(nana_action),
        invulnerable=np.bool_(nana_state.invulnerable),
        character=np.uint8(nana_character),
        jumps_left=np.uint8(nana_state.jumps_left),
        shield_strength=np.float32(nana_state.shield_strength),
        on_ground=np.bool_(nana_state.on_ground),
        stored=_get_stored(nana_state),
        timing=_get_timing(nana_state),
        status=_get_status(nana_state, port),
        **{name: np.float32(getattr(nana_state, name)) for name in FIGHTER_SPEED_FIELDS},
    )
  else:
    nana = _EMPTY_NANA

  return Player(
      nana=nana,
      stored=_get_stored(player),
      timing=_get_timing(player),
      status=_get_status(player, port),
      **base,
  )

def get_game(
    game: melee.GameState,
    ports: Optional[Sequence[int]] = None,
    singles_opponent_port: int = 2,
    include_controller_state: bool = True,
    legacy_observation_compat: bool = True,
) -> Game:
  ports = ports or sorted(game.players)
  
  assert singles_opponent_port == 2 or singles_opponent_port == 3, \
      f"Invalid singles_opponent_port: {singles_opponent_port}. Must be 2 or 3."

  # Debug logging for singles mode
  '''if len(ports) == 2:
    print(f"get_game for singles mode - ports: {ports}, singles_opponent_port: {singles_opponent_port}")
    print(f"Players in game: {list(game.players.keys())}")'''

  players = {}
  for i, p in enumerate(ports):
    if p in game.players:
      player = get_player(
          game.players[p], port=p,
          clamp_embedding_ids=not legacy_observation_compat,
      )
      if include_controller_state:
        player = player._replace(controller=get_controller(game.players[p].controller_state))
      ledges = game.custom.get('ledge_grabs', np.zeros(4, np.uint32))[p - 1]
      player = player._replace(
          ledge_remaining=np.float32(max(LEDGE_LIMIT - int(ledges), 0) / LEDGE_LIMIT),
          ledge_exceeded=np.bool_(ledges > LEDGE_LIMIT))
      players[f'p{i}'] = player
    else:
      state = melee.PlayerState()
      state.action = melee.Action.DEAD_DOWN
      player = get_player(
          state,
          clamp_embedding_ids=not legacy_observation_compat,
      )
      ledges = game.custom.get('ledge_grabs', np.zeros(4, np.uint32))[p - 1]
      players[f'p{i}'] = player._replace(is_dead=True,
          ledge_remaining=np.float32(max(LEDGE_LIMIT - int(ledges), 0) / LEDGE_LIMIT),
          ledge_exceeded=np.bool_(ledges > LEDGE_LIMIT))

  if len(game.players) == 0:
    print("================== NO PLAYERS LEFT IN GAME ====================")

  # For singles mode, create a proper 4-player structure
  is_singles = len(ports) == 2

  if is_singles:
    #print(f"Creating dummy players for singles mode - current players: {list(players.keys())}")
    
    # Create a dead player for empty slots
    state = melee.PlayerState()
    state.action = melee.Action.DEAD_DOWN
    empty_player = get_player(
        state,
        clamp_embedding_ids=not legacy_observation_compat,
    )._replace(is_dead=True)
    
    # Save the original players
    p0 = players['p0']
    p1 = players['p1']
    
    # Clear and rebuild the players dictionary with the correct mapping
    players = {
        'p0': p0,                                # Self (port 1)
        'p1': empty_player,                      # Teammate (empty in singles)
        'p2': p1 if singles_opponent_port == 2 else empty_player,  # Opponent 1
        'p3': p1 if singles_opponent_port == 3 else empty_player,  # Opponent 2
    }
    
    #print(f"Final players after singles mode processing: {list(players.keys())}")

  # Snapshot the mutable libmelee object before advancing the stream.
  fod = game.fod_platforms if game.stage is melee.Stage.FOUNTAIN_OF_DREAMS else None
  return Game(
      fod_platforms=FoDPlatforms(np.float32(fod.left if fod else 0),
                                 np.float32(fod.right if fod else 0)),
      stage=np.uint8(game.stage.value),
      randall_phase=np.float32(game.frame % 1200),
      randall=(
          Randall(x=np.float32(0.0), y=np.float32(0.0))
          if legacy_observation_compat
          else get_randall(game)
      ),
      items=(
          Items(**{f'item_{i}': _EMPTY_ITEM for i in range(len(Items._fields))})
          if legacy_observation_compat
          else get_items(game)
      ),
      is_teams=not is_singles,
      match_time=np.float32(game.custom.get('match_time', min(max(game.frame, 0) / MATCH_FRAMES, 1.))),
      **players,
  )

def get_slp(path: str) -> pa.StructArray:
  """Processes a slippi replay file."""
  console = melee.Console(is_dolphin=False,
                          allow_old_version=True,
                          path=path)
  console.connect()

  gamestate = console.step()
  ports = sorted(gamestate.players)
  if len(ports) != 2:
    raise InvalidGameError('Not a 2-player game.')

  frames = []
  match_rules = MatchRulesTracker()

  while gamestate:
    match_rules.update(gamestate)
    if sorted(gamestate.player) != ports:
      raise InvalidGameError(f'Ports changed on frame {len(frames)}')
    game = get_game(gamestate)
    frames.append(nt_to_nest(game))
    gamestate = console.step()

  return pa.array(frames, type=GAME_TYPE)
