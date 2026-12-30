"""2v2 target selection. Score the opening separately from the match reward."""

import numpy as np

from slippi_ai.sim_env.replay_runtime import ReplayPractice
from slippi_ai.sim_env.target_selection import JOIN_BY, score_opening

LIVE_FRAMES = 360

# Index players as X (previous opponent), A (decider), B (ally), Y (target).
# Save only the fields used by the offline and live decision scorer.
TRACK = np.dtype([
  ('action_id', np.uint16), ('pos_x', np.float32),
  ('pos_y', np.float32), ('hitstun', np.uint16),
])


class TargetSwitch(ReplayPractice):
  """Restore a human replay branch, observe the lead-in, then play all four seats."""

  def configure_scores(self):
    self.openings = np.empty((self.n, JOIN_BY + 1, 4), dtype=TRACK)
    self.age = np.zeros(self.n, int)
    self.ended = np.zeros(self.n, bool)
    for r in self.bank.starts:
      if (
        r['name'] != 'target_switch'
        or sorted(r['order']) != [0, 1, 2, 3]
        or sorted(r['slots']) != [0, 1, 2, 3]
        or not r.get('tape')
        or r.get('roles', [0, 1, 2, 3]) != [0, 1, 2, 3]
      ):
        raise ValueError('Expected mined replay tapes in X/A/B/Y order')

  def reset_scores(self, ids, live):
    self.ended[ids] = False
    self.age[ids] = 0
    for field in TRACK.names:
      self.openings[field][ids, 0] = live[field][ids]

  def finish_step(self, is_resetting, terminal):
    active = ~is_resetting & ~self.hold & ~self.ended
    self.age[active] += 1
    env = self.owner._env
    ids = np.flatnonzero(active & (self.age <= JOIN_BY))
    if ids.size:
      slots = env.current_frame['slots']
      for field in TRACK.names:
        self.openings[field][ids, self.age[ids]] = slots[field][ids[:, None], self.slots[ids]]
    native = terminal['done'].astype(bool)
    end = active & (native | (self.age >= LIVE_FRAMES))
    if not end.any():
      return
    if not self.owner._stop_after_game and (end & ~native).any():
      env.truncate(np.flatnonzero(end & ~native))
    terminal['done'][end] = True
    self.ended |= end
    for i in np.flatnonzero(end):
      r = self.rows[i]
      opening = self.openings[i, :self.age[i] + 1]
      decision = score_opening(opening, stage=r['stage'])
      x = opening['pos_x']
      side = np.sign(x[0, 3] - x[0, 1])
      self.owner._completed_games.append(
        dict(
          mode='target_switch',
          scenario=self.spec.name,
          env_id=int(i),
          episode_id=int(self.owner._episode_ids[i]),
          case=r['id'],
          local=r['local'],
          partner=r['partner'],
          frames=int(self.age[i]),
          focal_port=2,  # A in the logical X/A/B/Y order.
          inward_x36=float(side * (x[36, 1] - x[0, 1])) if len(x) > 36 else 0.,
          decision=decision.label,
          motion=decision.approach,
          commitment=decision.commitment,
          access=decision.joined,
          coverage=decision.coverage,
          success=bool(decision.joined),
        )
      )
