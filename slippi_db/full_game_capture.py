"""Capture native doubles games in simulator workers and export packed Arrow."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

import numpy as np

from slippi_ai.sim_env.observations import TEAM_IDS
from slippi_db import arrow_frames, demo_clips


@dataclass(frozen=True)
class CaptureConfig:
  output: str
  games: int
  lanes: int
  max_frame: int
  teacher_teams: tuple[int, ...]
  names: tuple[tuple[str, ...], ...]
  shard_games: int = 8


def action_mask(frames, team):
  """Select living actor ports, including when they lose or steal a stock. Team -1 selects both sides."""
  mask = np.zeros(len(frames) - 1, dtype=np.uint8)
  gameplay = frames['frame_id'][:-1] >= 0
  for port, port_team in enumerate(TEAM_IDS[4]):
    if team >= 0 and port_team != team:
      continue
    slots = frames['slots']
    active = np.any((slots['source_player'] == port) & slots['present'].astype(bool) &
                    (slots['stocks'] > 0), axis=1)
    mask |= (gameplay & (active[:-1] | active[1:])).astype(np.uint8) << port
  return mask


class GameCapture:
  def __init__(self, config, worker, offset, initial, actions):
    self.config, self.worker, self.offset = config, worker, offset
    self.lanes = np.arange(len(initial))
    self.ids = self.lanes + offset
    self.active = self.ids < config.games
    self.case = self.ids.copy()
    self.lengths = np.ones(len(initial), dtype=np.int32)
    # Allocate by lane so an individual completed game is contiguous. Pages
    # are touched only as an active game grows, and reused on the next start.
    shape = (len(initial), config.max_frame - min(0, int(initial['frame_id'].min())) + 3)
    self.frames = np.empty(shape, dtype=initial.dtype)
    self.actions = np.empty((shape[0], shape[1] - 1), dtype=actions.dtype)
    self.frames[:, 0] = initial
    self.pending = []
    self.pool = ThreadPoolExecutor(max_workers=1)
    self.future = None
    self.root = Path(config.output)
    self.output = self.root / 'manifests' / f'{worker:03d}.jsonl'
    self.seconds = 0.0
    self.written = 0

  def step(self, frame, executed, reset, completed):
    if not self.active.any():
      return
    if reset.any():
      self.case[reset] += self.config.lanes
      self.active[reset] = self.case[reset] < self.config.games
      self.lengths[reset] = 0
    lanes = self.lanes[self.active]
    at = self.lengths[lanes]
    advanced = ~reset[lanes]
    self.actions[lanes[advanced], at[advanced] - 1] = executed[lanes[advanced]]
    self.frames[lanes, at] = frame[lanes]
    self.lengths[lanes] += 1

    for game in completed:
      lane = game['env_id']
      if not self.active[lane]:
        continue
      case = int(self.case[lane])
      if case != int(self.ids[lane]) + self.config.lanes * game['episode_id']:
        raise ValueError(f'Capture disagrees with native episode identity for case {case}')
      teacher = self.config.teacher_teams[self.ids[lane]]
      length = int(self.lengths[lane])
      record = dict(game, env_id=int(self.ids[lane]), case_id=case,
                    teacher_team=int(teacher), names=self.config.names[self.ids[lane]],
                    arrow_frames=length)
      self.pending.append((record, self.frames[lane, :length].copy(),
                           self.actions[lane, :length - 1].copy()))
      if len(self.pending) >= self.config.shard_games:
        self.submit()

  def write(self, pending):
    began = monotonic()
    records = []
    with arrow_frames.write_shard(self.root / 'arrow') as shard:
      for row, frames, actions in pending:
        team = row['teacher_team']
        mask = action_mask(frames, team)
        if row['frame_id'] != int(frames['frame_id'][-1]) or row['frames'] + 1 != len(frames):
          raise ValueError(f'Incomplete native trajectory for case {row["case_id"]}')
        targets = [int(np.count_nonzero(mask & (1 << port))) for port in range(4)]
        ports = [p for p, n in enumerate(targets) if n]
        if ports != [p for p, port_team in enumerate(TEAM_IDS[4])
                     if team < 0 or team == port_team]:
          raise ValueError(f'Missing policy inputs for case {row["case_id"]}')
        location = demo_clips.add_native_clip(shard, frames, actions, mask)
        records.append(dict(row, arrow=location._asdict(), target_counts=targets,
                            training_ports=ports))
    with self.output.open('a') as stream:
      for record in records:
        stream.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
    return len(records), monotonic() - began

  def wait(self):
    if self.future is not None:
      written, seconds = self.future.result()
      self.written += written
      self.seconds += seconds
      self.future = None

  def submit(self):
    self.wait()
    self.future = self.pool.submit(self.write, self.pending)
    self.pending = []

  def close(self):
    try:
      if self.pending:
        self.submit()
      self.wait()
      self.output.with_suffix('.stats').write_text(json.dumps({
          'written': self.written, 'arrow_worker_seconds': self.seconds}) + '\n')
    finally:
      self.pool.shutdown()
