"""Sample Marth saves in the single fixed, validated Fox roll opening.

From the repo root, source scripts/msl_env.sh and run this script with an
output directory and one or more 18/6 checkpoints. The seed is shared across
checkpoints. Each tag gets its own independent batch of sampled actions.
"""

import argparse
import csv
from pathlib import Path

import jax
import melee
from slippi_ai import msl
from slippi_ai.msl import _native, dtypes, replay
import numpy as np

import ledge_save as case
from scripts.eval_replay_practice import load, make_agent
from slippi_ai import controller_nerfs, jax_cache
from slippi_ai.jax.jax_utils import slice_map
from slippi_ai.sim_env.endgames import REPLAY_DTYPE, replay_inputs
from slippi_ai.sim_env.env import neutral_controllers
from slippi_ai.sim_env.observations import GameBatchBuffer

TAGS = ('Mixed', 'Dragunov', 'Zain')
DELAY = 18
HANDOFF = case.SHINE + DELAY  # First live input responds to the shine.
STOP = case.SHINE + 420
LIP = 85.5657
FOX, SHEIK, MARTH = range(3)


def opening():
  with msl.EnvBatch(4, length=case.END, num_players=3, action_format='raw') as env:
    case.configure(env)
    case.controllers(env.action_view)
    for _ in range(case.START):
      env.step()
    state = env.save(case.ROLL)
    for _ in range(case.START, case.END):
      env.step()
    case.verify(env.gamestate_view, env.action_view)
    return state, env.action_view.copy(), env.gamestate_view.copy()


def lead_in(agent, actions, n):
  """Feed the actual six preceding commands at every warmup decision."""
  blocks = {}
  for t in range(case.START, HANDOFF - DELAY + 1, 6):
    src = actions['players'][t + DELAY - 6 : t + DELAY, MARTH]
    # This fixture only uses cardinal sticks and X on Marth in the prefix.
    np.testing.assert_array_equal(src['buttons'] & ~np.uint16(msl.BUTTON_X), 0)
    a = np.zeros((6, n), REPLAY_DTYPE)
    for axis, key in zip(
      ('main_x', 'main_y', 'c_x', 'c_y'), ('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y')
    ):
      a['future'][key] = 0.5 + src[axis][:, None] / 160.0
    a['future']['buttons']['X'] = src['buttons'][:, None] == msl.BUTTON_X
    encoded = agent.embed_controller.from_state(replay_inputs(a).future)
    blocks[t] = encoded, np.ones(a.shape, bool)
  return blocks


class Recovery:
  """Script the same retry as the jab control, relative to the actual hit."""

  def __init__(self, n):
    self.pending = np.zeros(n, bool)
    self.ready = np.zeros(n, bool)
    self.timer = np.full(n, -1)
    self.far = np.zeros(n, bool)
    self.touched = np.zeros(n, bool)

  def apply(self, action, sheik, hit):
    self.touched |= hit
    self.pending |= hit
    self.timer[hit] = -1
    grounded = (sheik['on_ground'] != 0) | np.isin(sheik['action_id'], (252, 253))
    self.pending &= ~grounded
    ready = self.pending & (sheik['hitstun'] == 0) & (sheik['hitlag'] == 0)
    # A strong outward hit can leave Sheik 70 units out and above stage.
    # Drift toward stage, then travel horizontally to cover the distance.
    # A subsequent hit above solid ground needs no further up-B.
    above = self.touched & (abs(sheik['pos_x']) < LIP - 6) & (sheik['pos_y'] >= 0)
    far = sheik['pos_x'] > LIP + 45
    attempt = ready & self.ready & ~hit & ~above & (~far | (sheik['pos_y'] <= -20))
    self.far[attempt] = far[attempt]
    self.ready = ready
    self.pending[attempt] = False
    self.timer[attempt] = 0
    steer = (self.timer >= 0) & (self.timer < 38)
    action['buttons'][attempt] = msl.BUTTON_B
    action['main_x'][above & self.pending] = 0
    action['main_x'][steer] = -55
    action['main_y'][steer] = 55
    action['main_x'][(self.timer >= 38) | grounded] = 0
    # Use the full horizontal range for distant returns, including drift
    # on either side of the Vanish angle sample (34 frames after B).
    inward = self.far & (self.timer > 0) & ~grounded & ~above
    action['main_x'][inward] = -80
    action['main_y'][inward] = 0
    self.timer[self.timer >= 0] += 1


def rollouts(agent, n, state, scripts, reference):
  """The four scripted lanes also run through the live scoring and retry paths."""
  with msl.EnvBatch(n, length=STOP - case.START, num_players=3, action_format='raw') as env:
    case.configure(env)
    for i in range(n):
      env.restore(i, state)
    env.observe()
    actions = env.action_view
    actions.fill(0)
    actions[: case.END - case.START] = scripts[case.START :, case.ROLL, None]
    if agent is None:
      for port in (FOX, MARTH):
        actions['players'][: case.END - case.START, :, port] = scripts['players'][
          case.START :, :, port
        ]
    else:
      assert agent.delay == DELAY
      blocks = lead_in(agent, scripts[:, case.ROLL], n)
      buffer = GameBatchBuffer.from_frame(env.current_frame, np.ones(n, bool), num_players=3)
      ix = slice(MARTH * n, (MARTH + 1) * n)
      game = slice_map(ix, buffer.game)
      for player, char in zip(game[:3], (18, 7, 1)):
        np.testing.assert_array_equal(player.character, char)
      np.testing.assert_array_equal(game.p3.stocks_left, 0)
      processed = np.zeros(n, dtypes.controller_input_dtype())
      raw = np.zeros(n, dtypes.input_dtype())
      sdi = controller_nerfs.Config(
        enabled=True, shared_delay_probability=0, independent_delay_probability=0, placement_units=0
      )
      writer = controller_nerfs.NativeWriter(
        [1],
        {1: neutral_controllers(n)},
        controller_nerfs.Controllers.build({1: sdi}, n),
        n,
        processed.dtype,
      )
    recovery = Recovery(n)
    owners = np.full((len(actions) + 1, n, 3), 255, np.uint8)
    active = np.ones(n, bool)
    for j, t in enumerate(range(case.START, STOP)):
      slot = env.current_frame['slots']
      if agent is not None:
        reset = np.full(n, j == 0)
        buffer.fill(env.current_frame, reset)
        agent.push(slice_map(ix, buffer.game), reset, replay_block=blocks.get(t))
        pred = agent.pop()
        if t >= HANDOFF:
          pad = agent.embed_controller.decode(jax.device_get(pred.controller_state))
          writer.write(processed, {1: pad}, active)
          if _native.library().msl_python_controller_inputs(
            _native.pointer(processed),
            processed.strides[0],
            _native.pointer(raw),
            raw.strides[0],
            n,
          ):
            raise RuntimeError('Could not encode Marth inputs')
          actions['players'][j, :, MARTH] = raw['players'][:, 0]
      recovery.apply(actions['players'][j, :, SHEIK], slot[:, SHEIK], owners[j, :, SHEIK] == MARTH)
      before = slot[:, :3]['percent']
      env.step()
      after = env.current_frame['slots'][:, :3]['percent']
      if (after > before).any():
        owners[j + 1] = np.where(after > before, replay.contacts(env)[0][:, :3], 255)
    frames = env.gamestate_view.copy()
    if agent is not None:
      for i in range(n):
        np.testing.assert_array_equal(
          frames[: HANDOFF - case.START + 1, i], reference[case.START : HANDOFF + 1, case.ROLL]
        )
    return frames, actions.copy(), owners


def score(slots, owner):
  fox, ally, focal = (slots[:, i] for i in range(3))
  time = np.arange(len(ally)) + case.START - case.SHINE

  def first(mask):
    return int(time[mask][0]) if mask.any() else None

  catch = np.isin(ally['action_id'], (252, 253))
  ground = (ally['on_ground'] == 1) & (ally['hitstun'] == 0) & (ally['hitlag'] == 0)
  back = (catch | ground) & (ally['stocks'] > 0) & (time > 0)
  safe = first(back)
  cutoff = time <= (safe if safe is not None else time[-1])
  touch = first((owner[:, SHEIK] == MARTH) & cutoff)
  fox_hit = first((owner[:, FOX] == MARTH) & cutoff & (time <= 115))
  # Grab damage can be much later than the actual rescue. The only
  # possible grabber here is Marth while Fox is occupied at the ledge.
  grab = first(
    np.isin(ally['action_id'], (223, 224)) & cutoff & np.isin(focal['action_id'], (213, 215, 216, 217))
  )
  contact = min((t for t in (grab, touch, fox_hit) if t is not None), default=None)
  move = None
  if contact is not None:
    move = melee.Action(int(focal['action_id'][time == contact][0])).name
  died = first(ally['stocks'] == 0)
  live = (ally['stocks'] > 0) & (focal['stocks'] > 0)
  save = safe is not None and bool(live[time == safe][0])
  if save and contact is None:
    raise ValueError('Unexpected unassisted recovery')
  fox_out = first(fox['stocks'] == 0)
  before_return = fox_out is not None and safe is None and died is None
  return dict(
    save=save,
    first_contact=contact,
    move=move,
    grab=grab,
    hit_ally=touch,
    hit_fox=fox_hit,
    back=safe,
    death=died,
    fox_out_first=before_return,
    fox_death=fox_out,
    ledge=bool(safe is not None and catch[time == safe][0]),
    both_alive_end=bool(live[-1]),
    up_b_again=first((ally['action_id'] == 358) & (time > 91)),
    marth_max_x=round(float(focal['pos_x'][(time >= 18) & (time <= 115)].max()), 2),
    marth_at_exit=round(float(focal['pos_x'][time == 91][0]), 2),
  )


def check(state, scripts, reference):
  frames, _, owners = rollouts(None, 4, state, scripts, reference)
  np.testing.assert_array_equal(
    frames[: case.END - case.START + 1]['slots'], reference[case.START :]['slots']
  )
  for lane in (case.ROLL, case.RESCUE, case.HOLD):
    row = score(frames['slots'][:, lane], owners[:, lane])
    assert row['save'] == (lane == case.RESCUE), row
    if lane == case.RESCUE:
      assert (row['hit_ally'], row['up_b_again'], row['back']) == (105, 122, 221), row
  print('Native controls matched including jab, retry, and safe landing.')


def evaluate(path, output, trials, seed, fixture):
  tags = np.repeat(TAGS, trials)
  agent = make_agent(load(path), tags, seed)
  print(path.name, 'tag codes', np.asarray(agent.name_code)[::trials])
  frames, actions, owners = rollouts(agent, len(tags), *fixture)
  rows = []
  for i, tag in enumerate(tags):
    record = score(frames['slots'][:, i], owners[:, i])
    rows.append(dict(checkpoint=path.stem, tag=tag, attempt=1 + i % trials, seed=seed, **record))
  output.mkdir(parents=True, exist_ok=True)
  with (output / f'{path.stem}.csv').open('w', newline='') as out:
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  np.savez_compressed(output / f'{path.stem}.npz', frames=frames, actions=actions, owners=owners)
  for j, tag in enumerate(TAGS):
    group = rows[j * trials : (j + 1) * trials]
    paths = actions['players'][
      HANDOFF - case.START : 325 - case.START, j * trials : (j + 1) * trials, MARTH
    ]
    print(
      tag,
      'saves',
      sum(r['save'] for r in group),
      'hits',
      sum(r['hit_ally'] is not None for r in group),
      'Fox hits',
      sum(r['hit_fox'] is not None for r in group),
      'unique inputs',
      len({a.tobytes() for a in paths.T}),
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('output', type=Path)
  parser.add_argument('models', type=Path, nargs='*')
  parser.add_argument('--trials', type=int, default=64)
  parser.add_argument('--seed', type=int, default=27914)
  args = parser.parse_args()
  if args.trials <= 0:
    parser.error('Trials must be positive')
  jax_cache.configure()
  fixture = opening()
  check(*fixture)
  for path in args.models:
    evaluate(path, args.output, args.trials, args.seed, fixture)


if __name__ == '__main__':
  main()
