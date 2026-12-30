"""Check per-player control transfers in the FD team-save opening.

Run from slippi-ai after sourcing scripts/msl_env.sh. Time is measured in
physical frames from the shine. Input t produces observation t+1. The CSV and
trace arrays distinguish scripted and policy actions, including Fox interrupts.
Live Marths share the same seeded shuffle of 64 jump starts across tags and
checkpoints. The four diagnostic groups retain their original scripts.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import jax
from slippi_ai import msl
from slippi_ai.msl import _native, dtypes, replay
import numpy as np

import ledge_save as case
from eval_ledge_save import DELAY, FOX, SHEIK as RECOVERING, MARTH, TAGS, opening
from scripts.eval_replay_practice import load
from slippi_ai import controller_nerfs, eval_lib, jax_cache
from slippi_ai.sim_env.endgames import REPLAY_DTYPE, replay_inputs
from slippi_ai.sim_env.env import neutral_controllers
from slippi_ai.sim_env.observations import GameBatchBuffer

SKIP = 6
PRE = case.SHINE - case.START
END = 420
LEDGE = (252, 253)
SHEIK_TAGS = ('Mixed', 'Darkatma', 'Tempo')
FOX_TAGS = ('Mixed', 'Cody', 'Dragunov', 'Mang0', 'Ralph')
MODES = ('live', 'free', 'roll', 'jab', 'interrupt')


def previous_block(agent, actions, forced, j):
  """Substitute the last six scripted commands, including at first live decision."""
  if not forced[j - 1].any():
    return None
  raw = actions['players'][j - SKIP : j, :, :3].transpose(0, 2, 1).reshape(SKIP, -1)
  selected = forced[j - SKIP : j].transpose(0, 2, 1).reshape(SKIP, -1).copy()
  controls = np.zeros(raw.shape, REPLAY_DTYPE)
  pad = controls['previous']
  for axis, key in (('main', 'main_stick'), ('c', 'c_stick')):
    xy = controller_nerfs.processed_stick(
      np.stack([raw[axis + '_x'], raw[axis + '_y']], -1).reshape(-1, 2)
    )
    for d, c in enumerate('xy'):
      pad[key + '_' + c] = 0.5 + xy[:, d].reshape(raw.shape) / 160
  for button, bit in zip(('A', 'B', 'X', 'Y', 'Z', 'L', 'R', 'D_UP'), (8, 9, 10, 11, 4, 6, 5, 3)):
    pad['buttons'][button] = (raw['buttons'] >> bit) & 1
  pad['shoulder'] = np.maximum(raw['l'], raw['r']) / 140.0
  return agent.embed_controller.from_state(replay_inputs(controls).previous), selected


def batch(trials):
  # One live batch per Marth tag, one of each diagnostic per trial.
  mode = np.repeat(['live'] * len(TAGS) + list(MODES[1:]), trials)
  i = np.arange(len(mode))
  tags = np.stack(
    [
      np.take(FOX_TAGS, i % len(FOX_TAGS)),
      np.take(SHEIK_TAGS, i % len(SHEIK_TAGS)),
      np.take(TAGS, i // trials % len(TAGS)),
    ]
  )
  return mode, tags


def scripts_for(actions, fixture, mode, release):
  # Free/roll isolate recovery with no help. Jab and interrupt check the
  # teammate's recovery and Fox's takeover with a known intervention.
  actions.fill(0)
  prefix = case.END - case.START
  actions[:prefix] = fixture[case.START :, np.where(mode == 'free', case.FREE, case.ROLL)]
  pad = actions['players']
  case.shine_di(pad[PRE : PRE + 6, :, RECOVERING])
  pad[:prefix, mode == 'jab', MARTH] = fixture['players'][case.START :, case.RESCUE, MARTH, None]
  pad['main_x'][PRE + 32 : PRE + 53, mode == 'interrupt', MARTH] = 80
  pad['c_x'][PRE + 76 : PRE + 85, mode == 'interrupt', MARTH] = 80
  schedule = np.full((len(mode), 3), END)
  schedule[:, RECOVERING] = release
  schedule[mode == 'live', MARTH] = case.MARTH_HANDOFF - case.SHINE
  schedule[~np.isin(mode, ('free', 'roll')), FOX] = 90
  return schedule


def cancel_script(seat, t, slots, previous, schedule, remaining):
  """Cancel immediately, then give the policy the next full six-frame block."""
  player = slots[:, seat]
  captured = (player['action_id'] >= 223) & (player['action_id'] <= 232)
  interrupted = (player['percent'] > previous[:, seat]['percent']) | captured
  cancel = interrupted & (t < schedule[:, seat]) & (schedule[:, seat] < END)
  boundary = ((t + SKIP - 1) // SKIP) * SKIP
  if cancel.any():
    remaining[: boundary - t, cancel, seat] = 0
    schedule[cancel, seat] = boundary


def actor(model, tags, seed):
  state, policy = model
  # Delay observations in this local evaluator instead of delaying commands.
  # This lets us use the actual preceding block even after a cancelled roll.
  # No decision at t sees any game state newer than t-18.
  agent = eval_lib.JaxDelayedAgent(
    state,
    tags.size,
    console_delay=DELAY,
    policy=policy,
    name_code=[eval_lib.get_name_code(state, n) for n in tags.ravel()],
    batch_steps=0,
    jax_param_dtype='float16',
    seed=seed,
  )
  assert agent.delay == 0 and policy.delay == DELAY and policy.frame_skip == SKIP
  return agent


def native_writer(n):
  sdi = controller_nerfs.Config(
    enabled=True, shared_delay_probability=0.0, independent_delay_probability=0.0, placement_units=0
  )
  proc = np.zeros(n, dtypes.controller_input_dtype())
  raw = np.zeros(n, dtypes.input_dtype())
  writer = controller_nerfs.NativeWriter(
    [1], {1: neutral_controllers(n)}, controller_nerfs.Controllers.build({1: sdi}, n), n, proc.dtype
  )

  def execute(agent, pred, forced):
    pad = agent.embed_controller.decode(jax.device_get(pred.controller_state))
    writer.write(proc, {1: pad}, (~forced.T).ravel())
    if _native.library().msl_python_controller_inputs(
      _native.pointer(proc), proc.strides[0], _native.pointer(raw), raw.strides[0], n
    ):
      raise RuntimeError('Could not encode controller inputs')
    return raw['players'][:, 0].reshape(3, -1).T

  return execute


def jump_indices(mode, trials, seed, fixed=False):
  # Preserve the calibration cases, including the precise Fox interrupt.
  jumps = np.full(len(mode), case.JUMPS.index(case.FIXED_JUMP))
  if not fixed:
    rng = np.random.default_rng(seed)
    count = len(case.VARIED_JUMPS)
    order = np.concatenate([rng.permutation(count) for _ in range(0, trials, count)])
    jumps[mode == 'live'] = np.tile(order[:trials], len(TAGS))
  return jumps


def play(model, env, tags, seed, schedule):
  """Roll out per-seat scripts, replacing them with delayed policy blocks at handoff."""
  n = env.batch_size
  frames = env.gamestate_view[env.t:]
  actions = env.action_view[env.t:]
  last_script = max(schedule[schedule < END], default=0)
  agent = actor(model, tags, seed)
  execute = native_writer(tags.size)
  forced = np.ones((len(actions), n, 3), bool)
  owner = np.full((len(frames), n, 3), 255, np.uint8)
  inputs = GameBatchBuffer.from_frame(frames[0], np.ones(n, bool), num_players=3)
  for j in range(len(actions)):
    t = j - PRE
    old = frames['slots'][j, :, :3]
    commands = actions['players'][j, :, :3]
    if t >= 0:
      if t < last_script:
        cancel_script(FOX, t, old, frames['slots'][j - 1], schedule, actions['players'][j:])
        # The opening shine is intentional. An interruption during a longer
        # recovery script should release the ally at the next chunk boundary.
        if t >= SKIP:
          cancel_script(RECOVERING, t, old, frames['slots'][j - 1], schedule, actions['players'][j:])
      forced[j] = t < schedule
      inputs.fill(frames[j - DELAY], np.full(n, t == 0))
      block = previous_block(agent, actions, forced, j) if t % SKIP == 0 else None
      agent.push(inputs.game, inputs.needs_reset, replay_block=block)
      proposal = execute(agent, agent.pop(), forced[j])
      np.copyto(commands, proposal, where=~forced[j])
    env.step()
    damage = frames['slots'][j + 1, :, :3]['percent'] > old['percent']
    if damage.any():
      owner[j + 1] = np.where(damage, replay.contacts(env)[0][:, :3], 255)
  np.testing.assert_array_equal(forced, np.arange(-PRE, END)[:, None, None] < schedule)
  return dict(
    seed=seed, frames=frames.copy(), actions=actions.copy(), owners=owner,
    forced=forced, schedule=schedule, tags=tags,
  )


def run(model, scripts, openings, jumps, mode, tags, seed, release):
  states, lead_ins, reference = openings
  n = len(mode)
  with msl.EnvBatch(n, length=END + PRE, num_players=3, action_format='raw') as env:
    case.configure(env)
    for i in range(n):
      env.restore(i, states[jumps[i]])
    env.observe()
    frames = env.gamestate_view
    actions = env.action_view
    schedule = scripts_for(actions, scripts, mode, release)
    actions['players'][:len(lead_ins), :, MARTH] = lead_ins[:, jumps]
    result = play(model, env, tags, seed, schedule)
    np.testing.assert_array_equal(frames[:PRE + 1], reference[:PRE + 1, jumps])
    np.testing.assert_array_equal(
      frames['slots'][:len(reference), :, MARTH], reference['slots'][:, jumps, MARTH]
    )
    return dict(result, jump=jumps, mode=mode)


def score(slot, owner):
  fox, ally, marth = slot.T
  time = np.arange(-PRE, END + 1)

  def first(mask):
    return int(time[mask][0]) if mask.any() else None

  ground = ally['on_ground'].astype(bool) & (ally['hitstun'] == 0) & (ally['hitlag'] == 0)
  ground &= ~np.isin(ally['action_id'], np.arange(223, 244))
  catch = np.isin(ally['action_id'], LEDGE)
  back = first((time > 0) & (ground | catch) & (ally['stocks'] > 0))
  cutoff = time <= (END if back is None else back)
  grab = first(
    np.isin(ally['action_id'], (223, 224))
    & np.isin(marth['action_id'], (213, 215, 216, 217))
    & cutoff
  )
  touch = first((owner[:, RECOVERING] == MARTH) & cutoff)
  dislodge = first((owner[:, FOX] == MARTH) & cutoff & (fox['action_id'] != 259) & (time < 90))
  intervention = any(x is not None for x in (touch, dislodge, grab))
  together = back is not None and marth['stocks'][back + PRE] > 0
  death = first(ally['stocks'] == 0)
  fox_death = first(fox['stocks'] == 0)
  if together:
    result = 'save' if intervention else 'unaided'
  elif back is not None:
    result = 'sacrifice'
  elif death is not None:
    result = 'lost'
  else:
    result = 'fox_out' if fox_death is not None else 'open'
  up = ally['action_id'] == 358
  starts = time[up & ~np.r_[False, up[:-1]] & cutoff].tolist()
  return dict(
    result=result,
    up_b=starts[0] if starts else None,
    second_up_b=starts[1] if len(starts) > 1 else None,
    exit=first((ally['action_id'] == 360) & cutoff),
    back=back,
    catch=first(catch & cutoff),
    death=death,
    hit=touch,
    grab=grab,
    dislodge=dislodge,
    fox_death=fox_death,
    fox_roll=first((fox['action_id'] == 259) & (time == 90)),
  )


def report(batch, out, name, seed):
  mode = batch['mode']
  rows = []
  for i, k in enumerate(mode):
    r = score(batch['frames']['slots'][:, i, :3], batch['owners'][:, i])
    schedule = batch['schedule'][i]
    handoff = batch['frames']['slots'][case.MARTH_HANDOFF - case.START, i, MARTH]
    rows.append(
      dict(
        checkpoint=name,
        mode=k,
        index=i,
        jump=batch['jump'][i],
        marth_gap=case.RIGHT_LIP - float(handoff['pos_x']),
        marth_vx=handoff['speed_air_x_self'],
        seed=seed,
        fox=batch['tags'][0, i],
        sheik=batch['tags'][1, i],
        marth=batch['tags'][2, i],
        fox_live=schedule[FOX] if schedule[FOX] < END else None,
        sheik_live=schedule[RECOVERING],
        marth_live=schedule[MARTH] if schedule[MARTH] < END else None,
        **r,
      )
    )
  with (out / (name + '.csv')).open('w', newline='') as fp:
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  for k in MODES:
    g = [r for r in rows if r['mode'] == k]
    print(
      k,
      len(g),
      Counter(r['result'] for r in g),
      {
        field: sum(r[field] is not None for r in g)
        for field in ('up_b', 'second_up_b', 'hit', 'grab', 'dislodge', 'fox_roll', 'catch')
      },
    )
  np.savez_compressed(out / (name + '.npz'), **batch)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('output', type=Path)
  p.add_argument('models', nargs='+', type=Path)
  p.add_argument('--seed', type=int, default=637811)
  p.add_argument('--trials', type=int, default=64)
  p.add_argument('--fixed-marth', action='store_true', help='Repeat the original full-hop start')
  p.add_argument('--sheik', type=int, choices=[0, 6, 36, 72], default=6)
  args = p.parse_args()
  if args.trials < 1:
    p.error('Need positive trial count')
  jax_cache.configure()
  args.output.mkdir(exist_ok=True, parents=True)
  _, scripts, _ = opening()
  openings = case.jump_openings(scripts)
  mode, tags = batch(args.trials)
  jumps = jump_indices(mode, args.trials, args.seed, args.fixed_marth)
  for path in args.models:
    print(path.stem, flush=True)
    result = run(load(path), scripts, openings, jumps, mode, tags, args.seed, args.sheik)
    report(result, args.output, path.stem, args.seed)
    del result


if __name__ == '__main__':
  main()
