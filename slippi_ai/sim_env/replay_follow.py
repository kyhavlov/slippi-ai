"""Live follow-through after a replay drill. Technique scores are diagnostics."""

import numpy as np

from slippi_ai.sim_env.replay_scores import recovery_safe, MAX_FRAMES
from slippi_db.replay_situations import HELD, HOLDING, SHIELD_BREAK, PUFF_REST

AFTERMATH = 60
TIMEOUT = 360
TRIGGER_LIMIT = 240
# Leave up to four seconds to establish the key event, then six for follow-up.
MAX_LIVE = max(MAX_FRAMES, TRIGGER_LIMIT + TIMEOUT + AFTERMATH)


class FollowThrough:
  """Each clock starts at the first live action, independent of the input prefix."""

  def __init__(self, scores):
    self.scores = scores
    self.frames, self.trigger, self.safe, self.death, self.ground, self.center = (
      np.zeros(scores.n, np.int32) for _ in range(6)
    )
    self.stock = np.zeros(scores.n, np.int32)
    self.done = np.zeros(scores.n, bool)

  def reset(self, ids, slots):
    for x in (
      self.frames,
      self.trigger,
      self.safe,
      self.death,
      self.ground,
      self.center,
      self.done,
    ):
      x[ids] = 0
    self.stock[ids] = slots[ids, self.scores.target[ids]]['stocks']

  def safe_steps(self, live):
    """Number of inputs until the earliest possible scripted stop.

    Only drills that use the aftermath clock have a guaranteed interval.
    An unknown trigger, safety or death cannot predate the next frame.
    """
    if not np.isin(self.scores.kind[live], (
        'grab_break_ko', 'rest', 'shield_break', 'teammate_save_candidate',
        'fox_shine_gimp', 'armada_shine')).all():
      return 1
    t = self.frames
    trigger = np.minimum(np.where(self.trigger > 0, self.trigger, t + 1), TRIGGER_LIMIT)
    death = np.where(self.death > 0, self.death, t + 1)
    safe = np.where(self.safe > 0, self.safe, t + 1)
    deadline = np.minimum(trigger + TIMEOUT, np.minimum(death, safe) + AFTERMATH)
    return max(1, int(np.min((deadline - t)[live])))

  def advance(self, slots, active):
    end, _ = self._advance(slots, active)
    return end

  def _advance(self, slots, active):
    """Return the normal boundary and current safety, distinct from first safety."""
    scores = self.scores
    t = self.frames
    t[active] += 1
    target = slots[scores.rows, scores.target]
    state = target['action_id']
    dead = (state <= 10) | (target['stocks'] < self.stock)

    def mark(timer, mask):
      use = active & mask & (timer == 0)
      timer[use] = t[use]

    mark(self.death, dead)
    kind = scores.kind
    grab = kind == 'grab_break_ko'
    shine = (kind == 'fox_shine_gimp') | (kind == 'armada_shine')
    save = kind == 'teammate_save_candidate'
    wake = (kind == 'rest') | (kind == 'shield_break')
    # A throw, mash-out, partner hit or other release starts the clock.
    # Neither the choice of technique nor who made contact ends training.
    held = np.isin(state, HELD) & np.isin(slots[:, 1]['action_id'], HOLDING)
    disabled = np.isin(state, SHIELD_BREAK) | (
      (target['char_id'] == 15) & np.isin(state, PUFF_REST)
    )
    mark(
      self.trigger,
      (grab & ~held)
      | (wake & ~disabled)
      | (save & ((scores.events['contact'] > 0) | (t >= 42)))
      | (shine & ((scores.events['hit'] > 0) | (t >= 120))),
    )
    safe = recovery_safe(target, dead, active, scores.edge, scores.floor, self.ground, self.center)
    safe &= (self.death == 0) & (shine | save | (wake & ~disabled))
    mark(self.safe, safe)
    # A stock loss during the recovery tail takes precedence over earlier safety.
    deadline = np.minimum(np.where(self.trigger > 0, self.trigger, TRIGGER_LIMIT), TRIGGER_LIMIT) + TIMEOUT
    end = np.where(
      self.death > 0,
      t >= self.death + AFTERMATH,
      np.where(self.safe > 0, t >= self.safe + AFTERMATH, t >= deadline),
    )
    return active & np.where(grab | wake | save | shine, end, scores.done), safe

  def result(self, i):
    return dict(
      frames=int(self.frames[i]),
      trigger_frame=int(self.trigger[i]),
      safe_frame=int(self.safe[i]),
      target_death=int(self.death[i]),
    )
