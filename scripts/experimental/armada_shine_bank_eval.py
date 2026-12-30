"""Evaluate a Fox policy or recorded Fox inputs on a replay-derived Armada bank."""

from collections import Counter
import json
import random
from zipfile import ZipFile

import jax
import melee
from slippi_ai.msl import EnvBatch, dtypes, replay, trace
from melee_sim import _native
import numpy as np
import zstandard

from slippi_ai import controller_nerfs, eval_lib, utils
from slippi_ai.jax import tf_checkpoint
from slippi_ai.sim_env.env import neutral_controllers
from slippi_ai.sim_env.observations import (
  GameBatchBuffer,
  _SIM_TO_MELEE_STAGE,
  reorder_replay_players,
  validate_checkpoint_observations,
)


HORIZON = 360
CHARGE = 354
SHINE = (360, 365)
WALL_TECH = (202, 203)
LEDGE = (252, 253)


def load_batch(bank, entries, decoder):
  def read(index, kind):
    return decoder.decompress(bank.read(f'{index}/{kind}.zst'))

  n = len(entries)
  states, reference = [], []
  tape = np.zeros((HORIZON, n, replay.FRAME_BYTES), np.uint8)
  for lane, (index, row) in enumerate(entries):
    states.append(read(index, 'state'))
    saved = np.frombuffer(read(index, 'reference'), dtypes.gamestate_dtype())
    reference.append(saved)
    inputs = np.frombuffer(read(index, 'inputs'), np.uint8).reshape(-1, replay.FRAME_BYTES)
    if len(inputs) != len(saved) - row['decision_frame'] - 1:
      raise ValueError(f'Case {index} has mismatched input and observation counts')
    tape[: len(inputs), lane] = inputs
  return states, tape, reference


def evaluate_batch(bank, entries, agent, execution, clip_ids, directory):
  n = len(entries)
  states, tape, references = load_batch(bank, entries, zstandard.ZstdDecompressor())
  lanes = np.arange(n)
  attacker = np.asarray([row['attacker'] for _, row in entries])
  defender = 1 - attacker
  edge = np.asarray(
    [
      melee.stages.EDGE_GROUND_POSITION[melee.Stage(_SIM_TO_MELEE_STAGE[row['stage']])]
      for _, row in entries
    ]
  )
  ledge_y = np.asarray([-3.5 if row['stage'] == 8 else 0.0 for _, row in entries])
  offsets = np.asarray([row['decision_frame'] for _, row in entries])
  first_shine = np.asarray([row['shine_frame'] for _, row in entries]) - offsets
  first_charge = np.asarray([row['charge_frame'] for _, row in entries]) - offsets
  delay = agent.delay if agent is not None else 18
  active = np.ones(n, bool)
  attempted = np.zeros(n, bool)
  shine_during_charge = np.zeros(n, bool)
  contact = np.zeros(n, bool)
  watch_hit = np.full(n, -HORIZON, int)
  wall_tech = np.zeros(n, bool)
  tech_pressed = np.zeros(n, bool)
  react = np.zeros(n, bool)
  up_b_started = np.zeros(n, bool)
  offstage = np.zeros(n, bool)
  charged_offstage = np.zeros(n, bool)
  closest_charge_distance = np.full(n, np.inf, dtype=np.float32)
  finish = np.full(n, HORIZON, int)
  outcome = np.full(n, 'timeout', dtype='<U20')
  neutral = neutral_controllers(n)
  execution = (
    controller_nerfs.Controllers.build({1: execution}, n) if execution is not None else None
  )
  model_input = np.empty(n, dtypes.controller_input_dtype())
  writer = controller_nerfs.NativeWriter([1], {1: neutral}, execution, n, model_input.dtype)
  model_raw = np.zeros(n, dtypes.input_dtype())

  with EnvBatch(n, length=HORIZON, action_format='raw') as env:
    for i, state in enumerate(states):
      env.restore(i, state)
    env.observe()
    expected = np.asarray([ref[offset] for ref, offset in zip(references, offsets)])
    fields = ['frame_id', 'stage_id', 'slots']
    np.testing.assert_array_equal(env.current_frame[fields], expected[fields])
    buffer = GameBatchBuffer.from_frame(env.current_frame, active)
    policy_view = attacker * n + lanes
    start = env.current_frame['slots'].copy()

    for t in range(HORIZON):
      previous = env.current_frame['slots']
      victim = previous[lanes, defender]
      side = np.where(victim['pos_x'] < 0, -1, 1)
      wire = tape[t].copy()
      full_pad = replay.pads(wire)
      if agent is not None:
        buffer.fill(env.current_frame, np.full(n, t == 0))
        game = utils.map_nt(lambda value: value[policy_view], buffer.game)
        prediction = agent.step(game, np.full(n, t == 0))
        action = agent.embed_controller.decode(jax.device_get(prediction.controller_state))
        if t >= delay:
          writer.write(model_input, {1: action}, active)
          if _native.library().msl_python_controller_inputs(
            _native.pointer(model_input),
            model_input.strides[0],
            _native.pointer(model_raw),
            model_raw.strides[0],
            n,
          ):
            raise RuntimeError('Could not encode policy actions')
          full_pad[lanes, attacker, :8] = model_raw.view(np.uint8).reshape(n, 4, 8)[:, 0]
          full_pad[lanes, attacker, 12] = 0
      if t < delay:
        replay.step(env, wire, active, replay_authority=True)
        expected = np.asarray([ref[offset + t + 1] for ref, offset in zip(references, offsets)])
        np.testing.assert_array_equal(env.current_frame[fields], expected[fields])
        continue
      if t == delay:
        for i in range(n):
          replay.branch(env, i)

      # Preserve the recorded launch, DI, and recovery approach until the play
      # branches. After contact, take the first native tech input opportunity
      # and try another recovery if the defender survives.
      far = (np.abs(victim['pos_x']) > edge) | (victim['pos_y'] < ledge_y)
      react |= active & (t >= first_shine) & far & ~victim['on_ground'].astype(bool)
      script = active & react
      steering = full_pad[lanes, defender, :8].copy().view(dtypes.input_player_dtype()).reshape(n)
      steering[script] = 0
      steering['main_x'][script] = -80 * side[script]
      charge = script & (victim['action_id'] == CHARGE)
      dx = (edge - 9) * side - victim['pos_x']
      dy = ledge_y + 15 - victim['pos_y']
      scale = 80 / np.maximum(1, np.maximum(np.abs(dx), np.abs(dy)))
      steering['main_x'][charge] = (dx * scale)[charge]
      steering['main_y'][charge] = (dy * scale)[charge]
      can_up_b = (
        np.isin(victim['action_id'], (29, 30, 31, 32, 33, 34, 38, 87, 88, 89, 90, 91))
        & (victim['hitstun'] == 0)
        & (victim['hitlag'] == 0)
      )
      up_b = script & far & can_up_b & ~up_b_started
      steering['buttons'][up_b] = 0x0200
      steering['main_x'][up_b] = 0
      steering['main_y'][up_b] = 80
      up_b_started |= up_b
      tech = script & (watch_hit >= 0) & ~tech_pressed & (victim['hitlag'] <= 1)
      steering['buttons'][tech] |= 0x0040
      tech_pressed |= tech
      full_pad[lanes, defender, :8] = steering.view(np.uint8).reshape(n, 8)
      full_pad[script, defender[script], 12] = 0
      replay.step(env, wire, active, replay_authority=False)

      slots = env.current_frame['slots']
      fox, target = slots[lanes, attacker], slots[lanes, defender]
      move = np.isin(fox['action_id'], SHINE)
      attempted |= active & move
      hit = active & (target['percent'] - victim['percent'] >= 0.5) & (target['hitlag'] > 0)
      charging = active & (victim['action_id'] == CHARGE) & far
      charged_offstage |= charging
      before = previous[lanes, attacker]
      separation = np.hypot(before['pos_x'] - victim['pos_x'], before['pos_y'] - victim['pos_y'])
      np.minimum(closest_charge_distance, separation, out=closest_charge_distance, where=charging)
      shine_during_charge |= charging & move
      shine = hit & move & (fox['hitlag'] > 0) & charging
      contact |= shine
      watch_hit[hit] = -HORIZON
      watch_hit[shine] = t + 1
      tech_pressed[shine] = False
      react |= hit & far & (victim['action_id'] == CHARGE)
      teched = active & np.isin(target['action_id'], WALL_TECH)
      wall_tech |= teched & (watch_hit >= 0)
      watch_hit[teched] = -HORIZON
      up_b_started[hit | teched] = False

      attacker_dead = active & (
        (fox['stocks'] < start[lanes, attacker]['stocks'])
        | ((fox['action_id'] <= 10) & (previous[lanes, attacker]['action_id'] > 10))
      )
      defender_dead = active & (
        (target['stocks'] < start[lanes, defender]['stocks'])
        | ((target['action_id'] <= 10) & (victim['action_id'] > 10))
      )
      offstage |= active & far
      recovered = (
        np.isin(target['action_id'], LEDGE)
        | (target['on_ground'].astype(bool) & (target['hitstun'] == 0))
      ) & ((offstage & (t >= first_charge)) | (t >= first_shine))
      success = defender_dead & ~attacker_dead & (t + 1 - watch_hit <= 90)
      done = active & (defender_dead | attacker_dead | recovered)
      outcome[active & recovered] = 'recovered'
      outcome[defender_dead] = 'other_ko'
      outcome[attacker_dead] = 'attacker_death'
      outcome[success] = 'shine_ko'
      finish[done] = t + 1
      active &= ~done
      if not active.any():
        break

    result = []
    for lane, (index, entry) in enumerate(entries):
      row = dict(
        case=index,
        source_case=entry.get('source_case', index),
        stage=entry['stage'],
        defender=entry['defender_character'],
        setup=entry['setup'],
        decision_frame=int(offsets[lane]),
        first_policy_frame=int(offsets[lane]) + delay + 1,
        frames=int(finish[lane]),
        attempted_shine=bool(attempted[lane]),
        shine_during_charge=bool(shine_during_charge[lane]),
        shine_hit=bool(contact[lane]),
        wall_tech=bool(wall_tech[lane]),
        charged_offstage=bool(charged_offstage[lane]),
        closest_charge_distance=(
          float(closest_charge_distance[lane]) if charged_offstage[lane] else None
        ),
        outcome=str(outcome[lane]),
      )
      if index in clip_ids:
        path = directory / f'case-{index:04d}.msltrace.json'
        frames = np.concatenate(
          (references[lane][: offsets[lane]], env.gamestate_view[: finish[lane] + 1, lane])
        )
        if entry['attacker'] == 0:
          # The viewer colors P1 as the defender. Change item owners with the fighters.
          sources = np.broadcast_to([1, 0], (len(frames), 2))
          slots = np.argsort(frames['slots']['source_player'], axis=1)[:, 1::-1]
          reorder_replay_players(frames, slots, sources)
        trace.write(path, frames, metadata=row)
      result.append(row)
    return result


def evaluate(checkpoint, name, bank_path, output, batch_size, limit, clips, seed):
  if checkpoint is None:
    state = policy = execution = None
  else:
    state = eval_lib.load_state(path=str(checkpoint))
    validate_checkpoint_observations(state['config'])
    policy = tf_checkpoint.load_policy_from_tf_state(state, param_dtype='float16')
    execution = controller_nerfs.config_from_checkpoint(state['config'])
    code = eval_lib.get_name_code(state, name)
  output.mkdir(parents=True, exist_ok=False)
  report = []
  with ZipFile(bank_path) as bank:
    manifest = json.loads(bank.read('manifest.json'))
    if manifest['version'] != 3:
      raise ValueError('Expected a replay bank with post-setup handoffs')
    if policy is not None and policy.delay != manifest['action_delay']:
      raise ValueError('Checkpoint delay does not match the bank handoff')
    starts = manifest['starts'][:limit]
    if not starts or batch_size < 1 or clips < 0:
      raise ValueError('Expected starts, a positive batch size, and a nonnegative clip count')
    clip_ids = set(random.Random(seed).sample(range(len(starts)), min(clips, len(starts))))
    for first in range(0, len(starts), batch_size):
      entries = list(enumerate(starts[first : first + batch_size], start=first))
      n = len(entries)
      agent = (
        None
        if policy is None
        else eval_lib.JaxDelayedAgent(
          state, n, policy=policy, name_code=code, jax_param_dtype='float16', seed=seed + first
        )
      )
      report.extend(evaluate_batch(bank, entries, agent, execution, clip_ids, output))
      print(f'{len(report)}/{len(starts)} starts', flush=True)
  summary = dict(
    checkpoint=str(checkpoint),
    name=name,
    cases=len(report),
    attempted_shine=sum(r['attempted_shine'] for r in report),
    shine_hit=sum(r['shine_hit'] for r in report),
    wall_tech=sum(r['wall_tech'] for r in report),
    charged_offstage=sum(r['charged_offstage'] for r in report),
    shine_during_charge=sum(r['shine_during_charge'] for r in report),
    outcomes=dict(Counter(r['outcome'] for r in report)),
  )
  (output / 'attempts.json').write_text(json.dumps(report, indent=2) + '\n')
  (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
  return summary
