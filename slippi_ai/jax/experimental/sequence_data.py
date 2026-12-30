"""Controller-code preprocessing. No training-time policy inputs come from this reader."""

import json
from typing import NamedTuple

import numpy as np

from slippi_ai import corpus_data, data, observations, types, utils
from slippi_db import arrow_frames


class Recording(NamedTuple):
  slp_md5: str


class Window(NamedTuple):
  action_valid: np.ndarray  # Identical to the regular per-window ticket.
  controls: np.ndarray
  complete: np.ndarray
  players: np.ndarray
  stage: np.ndarray
  game: np.ndarray
  source: np.ndarray


def physical(controller):
  """13 fields. The order of the first eight is types.Buttons._fields."""
  sticks = (*controller.main_stick, *controller.c_stick)
  fields = [*controller.buttons, *(2. * x - 1. for x in sticks), controller.shoulder]
  return np.clip(np.stack(fields, -1), -1., 1.).astype(np.float32)


def sequence_mask(valid):
  # valid covers action targets 24..118, including the optional continuation.
  return np.lib.stride_tricks.sliding_window_view(valid, 12, axis=-1).all(-1)


def context(game):
  """Latest visible positions, character, action, timing and movement by role."""
  def features(p):
    timing = p.timing
    return np.stack([
        p.character, p.action, p.stocks_left, p.is_dead, p.x, p.y, p.percent, p.on_ground,
        p.jumps_left, p.facing, p.shield_strength, p.invulnerable,
        p.speed_air_x_self, p.speed_ground_x_self, p.speed_y_self,
        p.speed_x_attack, p.speed_y_attack, timing.available,
        np.where(timing.available, timing.animation, 0.),
        np.where(timing.available, timing.hitlag, 0.),
        np.where(timing.available, timing.hitstun, 0.),
    ], -1)
  return np.stack([features(p) for p in game[:4]], axis=-2).astype(np.float32)


class Reader(corpus_data.WindowReader):
  """Replay the production schedule, decoding extra controls only in this job."""

  def read(self, window, flip, *unused):
    _, category, game_id, recording, event, port, start, length = window
    if (self.overlap, self.skip, self.unroll) != (24, 6, 84):
      raise ValueError('Sequence references require 18/6/84 alignment')
    key, mode, path, batch, count, raw_players, origin = self.db.execute(
        'SELECT key,mode,shard,batch,frames,players,origin FROM recordings WHERE id=?',
        (recording,)).fetchone()
    end = start + 24 + length
    limit = count
    if event:
      limit, = self.db.execute(
          'SELECT stop FROM labels WHERE event_id=? AND category=?', (event, category)).fetchone()
    if not end <= limit <= count:
      raise ValueError('Action window exceeds its recording or label')
    prefix = max(0, start - observations.STARTUP_FRAMES)
    stop = min(limit, end + 11)
    record = arrow_frames.open_recording(path, batch)
    rows = record.slice(prefix, stop - prefix)
    valid = arrow_frames.action_target_mask(
        rows, port, start=start-prefix, length=95, delay=18, frame_skip=6)
    if not valid[:length].any():
      return None
    mask = np.zeros(108, bool)
    mask[24:24+length] = valid[:length]
    complete = sequence_mask(valid)
    complete[length:] = False
    players = {p['port']:p for p in json.loads(raw_players)}
    singles = mode == 'singles'
    _, mate, *others = corpus_data.ordered_ports(players, port, singles, flip and self.swap)
    info = data.ReplayInfo(path, port, mate, '', Recording(key),
                           tuple(others), arrow_batch=batch)
    # Select only the controller column beyond the observation prefix.
    game = rows.column('game')
    ctrl = types.array_to_nt(types.Controller, game.field(f'p{port}').field('controller')
                             .slice(start-prefix, stop-start))
    if self.buttons and recording in self.buttons.recordings:
      for repaired, buttons in self.buttons.repaired_buttons(recording, key, start, stop):
        if repaired == port:
          if any(x.any() for x in ctrl.buttons):
            raise ValueError('Unexpected physical inputs under a repair')
          ctrl = ctrl._replace(buttons=buttons)
    controls = np.zeros((119, 13), np.float32)
    controls[:stop-start] = physical(ctrl)
    past = types.game_array_to_nt(game.slice(0, min(end, start+84)-prefix))
    if not isinstance(past.p0.timing, types.FighterTiming):
      past = self.timing.attach(past, recording, key, count, prefix)
    self.filter.reset()
    pov = self.filter.filter_time(data.swap_players(past, info))
    idx = np.minimum(start-prefix + np.arange(5, 84, 6), len(pov.stage)-1)
    # Filter out the unobserved raw rows before computing numeric features.
    observed = utils.map_nt(lambda x: x[idx], pov)
    # Separate full games and demos for the weight audit.
    if origin == 'human':
      source = (0 if singles else 1) + 2 * int(bool(event))
    else:
      source = 4 if singles else (5 if mode == 'doubles' else 6)
    value = Window(mask, controls, complete, context(observed),
                   np.asarray(pov.stage[idx[0]]), np.asarray(game_id, np.int64), np.asarray(source, np.int8))
    return data.Batch(value, 0, data.ChunkMeta(start, end, info))
