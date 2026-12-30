"""Check one generated 2v1 team-save opening with native MSL controller inputs.

Run after sourcing scripts/msl_env.sh. The optional output directory receives
MSLTRACE1 files. No checkpoints, training rewards or replay starts are needed.
"""

import argparse
from pathlib import Path

from slippi_ai import msl
from melee_sim import trace
import numpy as np


# All lanes have the same seed. Only Fox's return and the rescue attempt vary.
ROLL, FREE, RESCUE, HOLD = range(4)
SHINE = 210
START = SHINE - 18
END = SHINE + 270
MARTH_HANDOFF = SHINE + 18
RIGHT_LIP = 85.5657
MIN_MARTH_GAP = 48.0

# Dash start, final jumpsquat stick X, end of braking in the air. The
# slower jump gets a longer run-up and brakes less to keep both speeds
# in a similar part of the stage. All frames are absolute input indices.
FIXED_JUMP = (174, 80, 221)
VARIED_JUMPS = tuple(
    (run + offset, stick, brake + duration)
    for run, stick, brake in ((174, -24, 210), (176, 80, 217))
    for offset in range(4)
    for duration in range(8)
)
JUMPS = VARIED_JUMPS + (FIXED_JUMP,)


def full_hop_bair(focal, jump=FIXED_JUMP):
  """Right edge lead-in for the saver. No inputs during the live window."""
  run_start, takeoff_x, brake_end = jump
  focal['main_x'][run_start:198] = 80
  focal['main_x'][198] = takeoff_x
  focal['buttons'][195:201] = msl.BUTTON_X
  focal['main_x'][202:brake_end] = -80
  focal['c_x'][206] = -80


def controllers(inputs, lead_in=full_hop_bair):
  """Input t advances state t to t+1. Frames before START build the snapshot."""
  inputs.fill(0)
  fox, sheik, marth = (inputs['players'][:, :, p] for p in range(3))

  # Fox hops off the lip, shines the rising double jump, then turns and
  # jumps back. Only the return drift changes before the edgeguard.
  fox['main_x'][120:174] = 80
  fox['buttons'][185] = msl.BUTTON_X
  fox['main_x'][185:209] = 80
  fox['main_y'][209] = -80
  fox['buttons'][209] = msl.BUTTON_B
  fox['main_x'][218:221] = -80
  fox['buttons'][221] = msl.BUTTON_X
  fox['main_x'][222:250] = -60
  fox['main_x'][222:250, FREE] = -80
  fox['buttons'][299, [ROLL, RESCUE]] = msl.BUTTON_L

  # Turn at the edge before jumping backwards to set up a
  # stage-facing fall. Brake before the first observation.
  sheik['main_x'][104:113] = 80
  sheik['main_x'][140] = -80
  sheik['buttons'][143:148] = msl.BUTTON_X
  sheik['main_x'][143:178] = 80
  sheik['main_x'][178:START] = -80
  # Drift inward, jump, SDI up and in twice and use the first legal
  # up-B. Hold inward even after committing the Vanish angle.
  sheik['main_x'][START:206] = -24
  sheik['main_x'][206:210] = -32
  sheik['buttons'][206] = msl.BUTTON_X
  sheik['main_x'][210:216] = -48
  sheik['main_y'][210:216] = 64
  sheik['main_x'][212] = sheik['main_y'][212] = 0
  sheik['main_x'][216:] = -80
  sheik['main_x'][244:246] = -55
  sheik['main_y'][244:246] = 58
  sheik['buttons'][245] = msl.BUTTON_B
  sheik['main_x'][279] = -74
  sheik['main_y'][279] = 30

  lead_in(marth)

  # Positive control. A grounded jab refreshes Sheik without touching Fox.
  marth['main_x'][270:289, RESCUE] = 80
  marth['buttons'][311, RESCUE] = msl.BUTTON_A
  sheik['buttons'][331, RESCUE] = msl.BUTTON_B
  sheik['main_x'][331:369, RESCUE] = -55
  sheik['main_y'][331:369, RESCUE] = 55
  sheik['main_x'][369:, RESCUE] = 0


def verify(frames, inputs):
  p = frames['slots'][:, :, :3]
  fox, sheik, marth = (p[:, :, i] for i in range(3))
  np.testing.assert_array_equal(p[0, 0]['source_player'], [0, 1, 2])
  np.testing.assert_array_equal(p[0, 0]['team_id'], [0, 1, 1])
  np.testing.assert_array_equal(p[0, 0]['char_id'], [1, 7, 18])
  np.testing.assert_array_equal(p[0]['stocks'], 1)
  # The scenario must start with Fox jumping out at the lip and Sheik
  # already falling outside, with her aerial jump still available.
  lip = RIGHT_LIP
  np.testing.assert_array_equal(fox[START]['action_id'], 25)
  np.testing.assert_array_less(abs(fox[START]['pos_x'] - lip), 2)
  np.testing.assert_array_less(0, fox[START]['speed_air_x_self'])
  np.testing.assert_array_equal(sheik[START:207]['action_id'], 29)
  np.testing.assert_array_less(lip + 30, sheik[START]['pos_x'])
  np.testing.assert_array_less(sheik[START]['speed_y_self'], 0)
  np.testing.assert_array_equal(sheik[START]['jumps_left'], 1)
  np.testing.assert_array_equal(sheik[START:210]['facing'], 0)
  np.testing.assert_array_less(sheik[START:210]['speed_air_x_self'], 0)
  np.testing.assert_array_equal(sheik[207:210]['action_id'], 27)
  np.testing.assert_array_less(0, sheik[209]['speed_y_self'])
  np.testing.assert_array_equal(sheik[209]['percent'], 0)
  for lane in (FREE, RESCUE, HOLD):
    np.testing.assert_array_equal(frames[:223, lane], frames[:223, ROLL])
  np.testing.assert_array_equal(inputs['players'][:, ROLL, 1:], inputs['players'][:, FREE, 1:])
  np.testing.assert_array_equal(sheik[:325, ROLL], sheik[:325, FREE])
  np.testing.assert_array_equal(sheik[207]['jumps_left'], 0)
  np.testing.assert_array_equal(fox[210]['action_id'], 365)  # Aerial reflector
  np.testing.assert_array_equal(sheik[210]['percent'], 5)
  np.testing.assert_array_equal(marth[210]['action_id'], 67)
  np.testing.assert_array_equal(fox[219]['facing'], 0)
  np.testing.assert_array_equal(fox[222]['action_id'], 27)
  np.testing.assert_array_equal(sheik[[246, 281, 301], ROLL]['action_id'], [358, 359, 360])

  # A held ledge and invincible roll must both deny the exact same recovery.
  np.testing.assert_array_equal(fox[325, [ROLL, HOLD]]['action_id'], [259, 253])
  np.testing.assert_array_equal(fox[325, ROLL]['hurtbox_state'], 2)
  for lane in (ROLL, HOLD):
    np.testing.assert_array_equal(fox[262, lane]['action_id'], 252)
    np.testing.assert_array_equal(sheik[340, lane]['action_id'], 35)  # Helpless
    np.testing.assert_array_equal(sheik[210:386, lane]['percent'], 5)
    np.testing.assert_array_equal(sheik[START:386, lane]['on_ground'], 0)
    np.testing.assert_array_equal(np.flatnonzero(np.diff(sheik[:, lane]['stocks'])), [385])
    np.testing.assert_equal(np.isin(sheik[:, lane]['action_id'], [252, 253]).any(), False)
  np.testing.assert_array_equal(fox[261, FREE]['on_ground'], 1)
  np.testing.assert_equal(np.isin(fox[:, FREE]['action_id'], [252, 253]).any(), False)
  np.testing.assert_array_equal(sheik[[325, 332], FREE]['action_id'], [252, 253])
  np.testing.assert_array_equal(sheik[325:, FREE]['stocks'], 1)

  # The grounded hit must interrupt the same up-B, unlock another one,
  # and result in both teammates surviving on stage.
  np.testing.assert_array_equal(sheik[:315, RESCUE], sheik[:315, ROLL])
  np.testing.assert_array_equal(fox[:330, RESCUE], fox[:330, ROLL])
  np.testing.assert_array_equal(marth[311:317, RESCUE]['on_ground'], 1)
  np.testing.assert_array_equal(marth[315, RESCUE]['action_id'], 44)
  np.testing.assert_array_equal(sheik[315, RESCUE]['percent'], 9)
  np.testing.assert_array_equal(fox[:, RESCUE]['percent'], 0)
  np.testing.assert_array_equal(sheik[332, RESCUE]['action_id'], 358)
  np.testing.assert_array_equal(p[-1, RESCUE]['stocks'], 1)
  np.testing.assert_array_equal(p[-1, RESCUE]['on_ground'], 1)


def configure(env):
  env.configure_match(
      players=(msl.PlayerConfig(msl.Character.FOX, 0),
               msl.PlayerConfig(msl.Character.SHEIK, 1),
               msl.PlayerConfig(msl.Character.MARTH, 1)),
      stage=msl.Stage.FINAL_DESTINATION, seed=165, is_teams=True,
      friendly_fire=True, stocks=1, max_frame=28800)
  env.reset_all()


def jump_openings(script):
  """Generate each live opening through real inputs, including pre-observation motion."""
  with msl.EnvBatch(len(JUMPS), length=MARTH_HANDOFF, num_players=3, action_format='raw') as env:
    configure(env)
    env.action_view[:] = script[:MARTH_HANDOFF, ROLL, None]
    marth = env.action_view['players'][:, :, 2]
    marth.fill(0)
    for i, jump in enumerate(JUMPS):
      full_hop_bair(marth[:, i], jump)
    for _ in range(START):
      env.step()
    states = [env.save(i) for i in range(len(JUMPS))]
    for _ in range(START, MARTH_HANDOFF):
      env.step()
    frames = env.gamestate_view
    saver = frames['slots'][:, :, 2]
    # Keep the original jump available for reproducing old results. The
    # randomized set starts deeper to deny a drift-forward fair on Fox.
    gap = RIGHT_LIP - saver['pos_x'][START:, :len(VARIED_JUMPS)]
    np.testing.assert_array_less(MIN_MARTH_GAP, gap)
    np.testing.assert_array_equal(saver['action_id'][SHINE:], 67)  # Back air
    np.testing.assert_array_equal(saver['action_frame'][MARTH_HANDOFF], 22)
    np.testing.assert_array_equal(frames['slots']['percent'][SHINE, :, 1], 5)
    return states, marth[START:].copy(), frames[START:].copy()


def shine_di(sheik):
  """Hold a single direction through hitlag for the live handoff."""
  sheik['main_x'][:] = -40
  sheik['main_y'][:] = 69


def verify_jumps(script):
  """Replay the actual delayed starts with controlled recovery and rescue inputs."""
  states, lead_ins, reference = jump_openings(script)
  count = len(VARIED_JUMPS)
  lanes = np.repeat([ROLL, FREE, RESCUE], count)
  with msl.EnvBatch(len(lanes), length=END - START, num_players=3, action_format='raw') as env:
    configure(env)
    for i in range(len(lanes)):
      env.restore(i, states[i % count])
    env.observe()
    env.action_view[:] = script[START:, lanes]
    pads = env.action_view['players']
    shine_di(pads[SHINE - START:SHINE - START + 6, :, 1])
    pads[:len(lead_ins), :, 2] = lead_ins[:, np.arange(len(lanes)) % count]
    # Dash four frames earlier from the deeper starts. The jab timing stays fixed.
    pads['main_x'][266 - START:270 - START, lanes == RESCUE, 2] = 80
    for _ in env.action_view:
      env.step()
    slots = env.gamestate_view['slots']
    np.testing.assert_array_equal(
        slots[:len(reference), :count, 2], reference['slots'][:, :count, 2])
    np.testing.assert_array_equal(slots['percent'][:, :, 0], 0)
    np.testing.assert_array_equal(slots['stocks'][-1, lanes == ROLL, 1], 0)
    caught = (slots['action_id'][:, lanes == FREE, 1] == 252).any(axis=0)
    np.testing.assert_array_equal(caught, True)
    saved = slots[:, lanes == RESCUE]
    np.testing.assert_array_equal(saved['on_ground'][315 - START, :, 2], 1)
    np.testing.assert_array_equal(saved['percent'][315 - START, :, 1], 9)
    np.testing.assert_array_equal(saved['stocks'][-1, :, :3], 1)
    np.testing.assert_array_equal(saved['on_ground'][-1, :, 1:3], 1)
    print(f'Verified {count} Marth jumps with roll KO, free ledge catch and grounded jab save.')


def run(output=None):
  with msl.EnvBatch(4, length=END, num_players=3, action_format='raw') as env:
    configure(env)
    controllers(env.action_view)
    for _ in range(START):
      env.step()
    opening = env.save(ROLL)
    initial = env.gamestate_view[START, ROLL].copy()
    for lane in range(env.batch_size):
      env.restore(lane, opening)
    env.observe()
    for lane in range(env.batch_size):
      np.testing.assert_array_equal(env.gamestate_view[START, lane], initial)
    for _ in range(START, END):
      env.step()
    frames = env.gamestate_view
    verify(frames, env.action_view)
    np.testing.assert_array_equal(
        env.combat_stats()['friendly_fire_damage'][:, 1], [0, 0, 4, 0])
    print('Verified roll KO, free ledge catch, grounded jab save and held ledge KO.')
    verify_jumps(env.action_view)
    if output is not None:
      output.mkdir(parents=True, exist_ok=True)
      for lane, name in enumerate(('roll', 'free', 'rescue', 'hold')):
        trace.write(output / f'{name}.msltrace.json', frames[START:, lane],
                    env.action_view[START - 1:, lane],
                    metadata=dict(case=name, shine_frame=SHINE - START))


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('output', type=Path, nargs='?')
  run(parser.parse_args().output)
