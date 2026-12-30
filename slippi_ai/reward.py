"""C reward integration and descriptive gameplay statistics."""

import dataclasses
from typing import Optional, Sequence

import numpy as np

import melee
from slippi_ai.msl import reward as native_reward
from slippi_ai.types import Game, Player

def is_dying(player_action: np.ndarray) -> np.ndarray:
  # See https://docs.google.com/spreadsheets/d/1JX2w-r2fuvWuNgGb6D3Cs4wHQKLFegZe2jhbBuIhCG8/edit#gid=13
  return player_action <= 0xA

def process_deaths(
    player_action: np.ndarray,
    percent: np.ndarray | None = None,
    weight_by_percent: bool = False,
) -> np.ndarray:
  """Detect death frames and optionally scale them by percent taken."""

  actions = np.asarray(player_action)
  deaths = is_dying(actions)

  # Players are in a dead action state for many consecutive frames; only keep
  # the rising edge where death first registers.
  death_frames = np.diff(deaths.astype(np.int8), axis=0) > 0
  death_frames = death_frames.astype(np.float32)

  if weight_by_percent and percent is not None:
    percents = np.asarray(percent, dtype=np.float32)
    weights = 100.0 / (100.0 + percents[1:])
    death_frames *= weights

  return death_frames


def process_damages(damages: np.ndarray) -> np.ndarray:
  damages = np.asarray(damages, dtype=np.float32)
  return np.maximum(np.diff(damages, axis=0), 0.0)

def grabbed_ledge(player_action: np.ndarray) -> np.ndarray:
  is_ledge_grab = player_action == melee.Action.EDGE_CATCHING.value
  return np.logical_and(np.logical_not(is_ledge_grab[:-1]), is_ledge_grab[1:])

def _get_bad_ledge_grabs_multi(
    player: Player, opponents: Sequence[Player]) -> np.ndarray:
  ledge_grabs = grabbed_ledge(player.action)

  if not opponents:
    return np.zeros_like(ledge_grabs, dtype=bool)

  active = (player.stocks_left > 0) & ~is_dying(player.action)
  towards_center = np.ones_like(active)
  has_opponent = np.zeros_like(active)
  invulnerable = np.zeros_like(active)
  for opponent in opponents:
    opponent_active = (opponent.stocks_left > 0) & ~is_dying(opponent.action)
    has_opponent |= opponent_active
    towards_center &= ~opponent_active | ((player.x < opponent.x) == (player.x < 0))
    invulnerable |= opponent_active & opponent.invulnerable
  return (ledge_grabs & active[:-1] & active[1:] & has_opponent[:-1]
          & towards_center[:-1] & ~invulnerable[:-1])


def get_bad_ledge_grabs(player: Player, opponent: Player) -> np.ndarray:
  return _get_bad_ledge_grabs_multi(player, [opponent])


def get_bad_ledge_grabs_team(player: Player, opponents: Sequence[Player]) -> np.ndarray:
  return _get_bad_ledge_grabs_multi(player, opponents)

def _compute_approach_core(
    player: Player,
    opponent_xy: np.ndarray,
) -> np.ndarray:
  dx = opponent_xy[..., 0] - player.x
  dy = opponent_xy[..., 1] - player.y
  distance = np.sqrt(np.square(dx) + np.square(dy)) + 1e-6
  approach_factor = (
      np.diff(player.x, axis=0) * (dx / distance)[:-1]
      + np.diff(player.y, axis=0) * (dy / distance)[:-1])

  # Player teleports when respawning.
  dying = is_dying(player.action)
  respawning = np.logical_and(dying[:-1], np.logical_not(dying[1:]))
  approach_factor = np.where(respawning, 0, approach_factor)

  return approach_factor.astype(np.float32)


def compute_approaching_factor(
    player: Player, opponent: Player) -> np.ndarray:
  """Measures how much we are approaching a single opponent on each frame."""
  opp_xy = np.stack([opponent.x, opponent.y], axis=-1)
  active = (player.stocks_left > 0) & ~is_dying(player.action)
  opponent_active = (opponent.stocks_left > 0) & ~is_dying(opponent.action)
  return np.where(active[:-1] & active[1:] & opponent_active[:-1],
                  _compute_approach_core(player, opp_xy), 0)


stage_to_edge_x = {
    stage.value: x for stage, x in melee.stages.EDGE_POSITION.items()
}
get_edge_x = np.vectorize(lambda x: stage_to_edge_x.get(x, 100))
_STAGE_EDGE_X = np.array([stage_to_edge_x.get(stage, 100) for stage in range(256)],
                         dtype=np.float32)

# Above this height is considered offstage for the purposes of stalling.
# The highest top platform is at 54.4 on Battlefield.
MAX_STALLING_Y = 60
DEFAULT_STALLING_THRESHOLD = 20

def amount_offstage(player: Player, stage: np.ndarray) -> np.ndarray:
  stage_xs = get_edge_x(stage)
  dx = np.maximum(np.abs(player.x) - stage_xs, 0)

  below = -np.minimum(player.y, 0)
  above = np.maximum(player.y - MAX_STALLING_Y, 0)
  dy = np.maximum(below, above)

  return np.sqrt(np.square(dx) + np.square(dy))

def is_stalling_offstage(
    player: Player,
    stage: np.ndarray,
    threshold: float = DEFAULT_STALLING_THRESHOLD,
) -> np.ndarray:
  return ((amount_offstage(player, stage) > threshold)
          & (player.stocks_left > 0) & ~is_dying(player.action))

def is_aerial_shine(player: Player):
  is_fox = player.character == melee.Character.FOX.value
  is_falco = player.character == melee.Character.FALCO.value
  is_spacie = np.logical_or(is_fox, is_falco)

  # We only care about aerial shines.
  is_shine = player.action == melee.Action.DOWN_B_AIR

  return np.logical_and(is_spacie, is_shine)

def find_offstage_shine_stalls(player: Player, stage: np.ndarray):
  return np.logical_and(
      is_stalling_offstage(player, stage),
      is_aerial_shine(player))

@dataclasses.dataclass
class RewardConfig:
  damage_ratio: float = 0.01
  ledge_grab_penalty: float = 0
  approaching_factor: float = 0
  stalling_penalty: float = 0  # per second
  stalling_threshold: float = DEFAULT_STALLING_THRESHOLD
  zelda_penalty: float = 0  # per frame
  team_size_normalization: bool = True
  singles_scale: float | None = None
  doubles_scale: float | None = None
  handoff_damage_ratio: Optional[float] = None
  teammate_hit_discount: float = 0  # damage units credited to a qualifying helper
  stock_scale: float = 1
  win_reward: float = 0
  # Paid +/- by team when practice player zero escapes (e.g. a teammate saved).
  escape_reward: float = 0
  coordination_per_second: float = 0  # Maximum zero-sum positioning reward in doubles.

  peach_downsmash_penalty: float = 0  # Fraction of a team stock, once per entry.
  marth_fsmash_penalty: float = 0
  needle_support_bonus: float = 0  # Shared stocks per volley near a floating Peach.
  respawn_idle_penalty: float = 0  # Focal stocks/sec after a timed-out respawn and idle landing.

  def __post_init__(self):
    if not all(np.isfinite(x) and x >= 0 for x in (
        self.stock_scale, self.win_reward, self.escape_reward, self.coordination_per_second,
        self.peach_downsmash_penalty, self.marth_fsmash_penalty, self.needle_support_bonus,
        self.respawn_idle_penalty)):
      raise ValueError('Reward weights must be finite and nonnegative')


def reward_frames(game: Game, is_resetting=None) -> np.ndarray:
  """Pack recorded/model states for the same C kernel used by native rollouts."""
  shape = np.asarray(game.p0.percent).shape
  frames = np.zeros(shape, dtype=native_reward.FRAME_DTYPE)
  stage = np.broadcast_to(np.asarray(game.stage), shape)
  frames['edge_x'] = (_STAGE_EDGE_X[stage] if stage.dtype == np.uint8 else get_edge_x(stage))
  frames['is_teams'] = np.broadcast_to(np.asarray(game.is_teams), shape)
  if is_resetting is not None:
    frames['is_resetting'] = is_resetting
  for i, player in enumerate((game.p0, game.p1, game.p2, game.p3)):
    dst = frames['players'][..., i]
    for source, target in (('percent', 'percent'), ('x', 'x'), ('y', 'y'),
                           ('action', 'action'), ('stocks_left', 'stocks'),
                           ('invulnerable', 'invulnerable'), ('on_ground', 'on_ground')):
      dst[target] = getattr(player, source)
    dst['team'] = i // 2
    dst['character'] = player.character
    dst['present'] = 1
  return frames


def compute_rewards(
    game: Game,
    damage_ratio: float = 0.01,
    ledge_grab_penalty: float = 0,
    approaching_factor: float = 0,
    stalling_penalty: float = 0,
    stalling_threshold: float = DEFAULT_STALLING_THRESHOLD,
    zelda_penalty: float = 0,
    team_size_normalization: bool = True,
    singles_scale: float | None = None,
    doubles_scale: float | None = None,
    handoff_damage_ratio: float | None = None,
    teammate_hit_discount: float = 0,
    *,
    stock_scale: float = 1,
    win_reward: float = 0,
    escape_reward: float = 0,
    coordination_per_second: float = 0,
    peach_downsmash_penalty: float = 0,
    marth_fsmash_penalty: float = 0,
    needle_support_bonus: float = 0, respawn_idle_penalty: float = 0,
    results=None,
    terminal=None,
    is_resetting=None,
    components: bool = False,
):
  """C reward for ports 0/1 versus 2/3, with fixed stock values by game mode.

  Native rollouts carry separate reward frames with full-precision percent and
  exact accepted-hit events. Replay/model states without those events have no
  inferred handoff or teammate-hit credit. Their available percent
  precision is preserved when packing.
  """
  return native_reward.compute(
      reward_frames(game, is_resetting), damage_ratio=damage_ratio,
      ledge_grab_penalty=ledge_grab_penalty, approaching_factor=approaching_factor,
      stalling_penalty=stalling_penalty, stalling_threshold=stalling_threshold,
      zelda_penalty=zelda_penalty, team_size_normalization=team_size_normalization,
      singles_scale=singles_scale, doubles_scale=doubles_scale,
      handoff_damage_ratio=handoff_damage_ratio, teammate_hit_discount=teammate_hit_discount,
      stock_scale=stock_scale, win_reward=win_reward, escape_reward=escape_reward,
      coordination_per_second=coordination_per_second, needle_support_bonus=needle_support_bonus,
      peach_downsmash_penalty=peach_downsmash_penalty, marth_fsmash_penalty=marth_fsmash_penalty,
      respawn_idle_penalty=respawn_idle_penalty, results=results, terminal=terminal,
      components=components)

def ko_diff(game: Game) -> np.ndarray:
  """Team-normalized KO difference without shaping or percent weighting."""
  deaths = [process_deaths(player.action) for player in
            (game.p0, game.p1, game.p2, game.p3)]
  return (deaths[2] + deaths[3] - deaths[0] - deaths[1]) / np.where(
      np.asarray(game.is_teams)[1:], 2, 1)


def player_stats(
    player: Player,
    opponent: Player,
    stage: np.ndarray,
    stalling_threshold: float = DEFAULT_STALLING_THRESHOLD,
) -> dict:
  FPM = 60 * 60
  return dict(
      deaths=process_deaths(
          player.action, player.percent, weight_by_percent=True).mean() * FPM,
      damages=process_damages(player.percent).mean() * FPM,
      ledge_grabs=get_bad_ledge_grabs(player, opponent).mean() * FPM,
      approaching_factor=compute_approaching_factor(player, opponent).mean(),
      stalling=is_stalling_offstage(player, stage, stalling_threshold).mean(),
  )

def team_stats(team: list[Player], opponents: list[Player], stage: np.ndarray) -> dict:
  FPM = 60 * 60
  deaths = process_deaths(
      team[0].action, team[0].percent, weight_by_percent=True)
  deaths += process_deaths(
      team[1].action, team[1].percent, weight_by_percent=True)
  damages = process_damages(team[0].percent) + process_damages(team[1].percent)
  ledge_grabs = get_bad_ledge_grabs_team(team[0], opponents).astype(np.int32) + get_bad_ledge_grabs_team(team[1], opponents).astype(np.int32)

  return dict(
      deaths=deaths.mean() * FPM,
      damages=damages.mean() * FPM,
      ledge_grabs=ledge_grabs.mean() * FPM,
  )

def player_stats_from_game(game: Game, swap: bool = False) -> dict:
  p0, p1 = (game.p1, game.p0) if swap else (game.p0, game.p1)
  return player_stats(p0, p1, game.stage)

def player_team_stats_from_game(game: Game, player_index: int, teammate_index: int) -> dict:
  opponent_ports = [i for i in range(4) if i not in [player_index, teammate_index]]
  team = [getattr(game, f'p{player_index}'), getattr(game, f'p{teammate_index}')]
  opponents = [getattr(game, f'p{opponent_ports[0]}'), getattr(game, f'p{opponent_ports[1]}')]

  return team_stats(team, opponents, game.stage)
