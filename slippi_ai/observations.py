"""Checkpoint-defined observation transforms shared by replay and live inputs."""

import dataclasses
import functools

import numpy as np
from melee.enums import Action

from slippi_ai import flag_utils, types


TECH_ACTIONS = tuple(a.value for a in (
    Action.TECH_MISS_UP, Action.TECH_MISS_DOWN,
    Action.NEUTRAL_TECH, Action.FORWARD_TECH, Action.BACKWARD_TECH,
    Action.WALL_TECH, Action.WALL_TECH_JUMP, Action.CEILING_TECH,
))
GETUP_ACTIONS = tuple(a.value for a in (
    Action.GROUND_GETUP, Action.GROUND_ATTACK_UP,
    Action.GROUND_ROLL_FORWARD_UP, Action.GROUND_ROLL_BACKWARD_UP,
    Action.NEUTRAL_GETUP, Action.GETUP_ATTACK,
    Action.GROUND_ROLL_FORWARD_DOWN, Action.GROUND_ROLL_BACKWARD_DOWN,
))
LEDGE_ACTIONS = tuple(a.value for a in (
    Action.EDGE_GETUP_SLOW, Action.EDGE_GETUP_QUICK,
    Action.EDGE_ATTACK_SLOW, Action.EDGE_ATTACK_QUICK,
    Action.EDGE_ROLL_SLOW, Action.EDGE_ROLL_QUICK,
    Action.EDGE_JUMP_1_SLOW, Action.EDGE_JUMP_2_SLOW,
    Action.EDGE_JUMP_1_QUICK, Action.EDGE_JUMP_2_QUICK,
))
STARTUP_FRAMES = 4
CONTINUATIONS = (
    (Action.EDGE_JUMP_2_SLOW.value, Action.EDGE_JUMP_1_SLOW.value),
    (Action.EDGE_JUMP_2_QUICK.value, Action.EDGE_JUMP_1_QUICK.value),
)


@dataclasses.dataclass
class AnimationConfig:
  mask: bool = True
  # Tech and missed-tech getup options share a visibility rule.
  mask_tech_chase: bool = True
  mask_ledge: bool = True


@dataclasses.dataclass
class FrameSkipConfig:
  skip: int = 0


@dataclasses.dataclass
class ObservationConfig:
  animation: AnimationConfig = dataclasses.field(default_factory=AnimationConfig)
  frame_skip: FrameSkipConfig = dataclasses.field(default_factory=FrameSkipConfig)
  version: int = 1


NULL_OBSERVATION_CONFIG = ObservationConfig(animation=AnimationConfig(mask=False))


def config_from_checkpoint(config: dict) -> ObservationConfig:
  observation = config.get('observation', {})
  # Earlier fork checkpoints saved upstream flags without applying the filter.
  if not observation.get('version'):
    return dataclasses.replace(NULL_OBSERVATION_CONFIG)
  return flag_utils.dataclass_from_dict(ObservationConfig, observation)


@functools.lru_cache(maxsize=4)
def animation_targets(tech_chase, ledge):
  # Action IDs are uint16. Zero means the action needs no startup mask.
  table = np.zeros(1 << 16, dtype=np.uint16)
  if tech_chase:
    table[list(TECH_ACTIONS)] = Action.NEUTRAL_TECH.value
    table[list(GETUP_ACTIONS)] = Action.NEUTRAL_GETUP.value
  if ledge:
    table[list(LEDGE_ACTIONS)] = Action.EDGE_GETUP_QUICK.value
  table.flags.writeable = False
  return table


class ObservationFilter:
  def __init__(self, config: ObservationConfig, *, require_timing=False, require_status=False):
    self.require_status = require_status
    self.require_timing = require_timing
    if config.version != 1:
      raise ValueError(f'Unsupported observation version: {config.version}')
    if config.frame_skip.skip > 1:
      raise ValueError('Frameskip is not supported by the delayed doubles pipeline')
    self.config = config
    self.reset()

  def reset(self):
    self._state = {}

  def _actions(self, player, key, resets, time_major, advance):
    actions = np.asarray(player.action)
    active = (np.asarray(player.exists) if isinstance(player, types.Nana)
              else (~np.asarray(player.is_dead) & (np.asarray(player.stocks_left) > 0)))
    actions = actions if time_major else actions[None]
    active = active if time_major else active[None]
    config = self.config.animation
    targets = animation_targets(config.mask_tech_chase, config.mask_ledge)
    canonical = targets[actions]
    # No masked action can continue across an inactive or unmasked
    # interval. The borrowed bootstrap must not clear the actual history.
    if not np.any(active & (canonical != 0)):
      if advance and len(actions):
        self._state.pop(key, None)
      return {}
    resets = np.broadcast_to(resets, actions.shape)
    # Ledge jump's second action state continues the same startup window.
    animation = actions
    for second, first in CONTINUATIONS:
      animation = np.where(animation == second, first, animation)
    animation = np.where(active, animation, -1)
    previous, count = self._state.get(key, (np.full(actions.shape[1:], -1),
                                          np.zeros(actions.shape[1:], dtype=np.int64)))
    same = animation == np.concatenate([previous[None], animation[:-1]], axis=0)
    same &= ~resets & active
    indices = np.arange(len(actions)).reshape((-1,) + (1,) * (actions.ndim - 1))
    starts = np.maximum.accumulate(np.where(same, -count - 1, indices), axis=0)
    age = indices - starts
    hidden = active & (canonical != 0) & (age < STARTUP_FRAMES)
    masked = np.where(hidden, canonical, actions).astype(actions.dtype, copy=False)
    if advance and len(actions):
      self._state[key] = (animation[-1].copy(), age[-1].copy())
    fields = dict(action=masked if time_major else masked[0])
    if isinstance(player.timing, types.FighterTiming):
      # Also hide the canonical option itself, or its timing would identify it.
      fields['timing'] = player.timing._replace(
          available=player.timing.available & ~(hidden if time_major else hidden[0]))
    return fields

  def _filter(self, game, resets, time_major, advance):
    if self.require_timing:
      for player in (game.p0, game.p1, game.p2, game.p3):
        active = ~np.asarray(player.is_dead, bool) & (np.asarray(player.stocks_left) > 0)
        if not isinstance(player.timing, types.FighterTiming) or np.any(active & ~player.timing.available):
          raise ValueError('Missing fighter timing on an active port. Check the data bank or live parser.')
        if self.require_status and (not isinstance(player.status, types.FighterStatus)
                                    or np.any(active & (player.status.port == 0))):
          raise ValueError('Missing fighter status on an active port. Check the data bank or live parser.')
    if not self.config.animation.mask or (time_major and len(game.stage) == 0):
      return game
    players = {}
    # Keep self-state and action targets intact; all other player slots are masked.
    for slot in ('p1', 'p2', 'p3'):
      player = getattr(game, slot)
      fields = self._actions(player, slot, resets, time_major, advance)
      if isinstance(player.nana, types.Nana):
        fields['nana'] = player.nana._replace(**self._actions(
            player.nana, slot + '.nana', resets, time_major, advance))
      players[slot] = player._replace(**fields)
    return game._replace(**players)

  def filter(self, game, needs_reset=False, *, advance=True):
    return self._filter(game, np.asarray(needs_reset, dtype=bool)[None], False, advance)

  def filter_time(self, game, needs_reset=False, *, advance=True):
    return self._filter(game, np.asarray(needs_reset, dtype=bool), True, advance)


def build_observation_filter(config: ObservationConfig) -> ObservationFilter:
  return ObservationFilter(config)


def copy_filtered_actions(destination, source, index):
  """Copy only transformed leaves into an owned rollout buffer."""
  for slot in ('p1', 'p2', 'p3'):
    dst, src = getattr(destination, slot), getattr(source, slot)
    dst.action[index] = src.action
    if isinstance(src.timing, types.FighterTiming):
      dst.timing.available[index] = src.timing.available
    if isinstance(src.nana, types.Nana):
      dst.nana.action[index] = src.nana.action
      if isinstance(src.nana.timing, types.FighterTiming):
        dst.nana.timing.available[index] = src.nana.timing.available
