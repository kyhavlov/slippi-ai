"""Build a vetted Armada shine evaluation panel from procedural scenario seeds."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from slippi_ai.msl import EnvBatch, Stage, scenarios

HORIZON = 180
AIR_UP_B_CHARGE = 354


def rollout(env, stages, seeds, delay, active, approach=None):
    config = env.match_config_view
    config['stage'] = stages
    config['random_seed'] = seeds
    scenarios.configure(env, kind=scenarios.ARMADA_SHINE, seed=seeds, input_delay=delay)
    env.reset_all()
    initial = env.current_frame.copy()
    status = scenarios.status(env)
    side = status['side'].copy()
    charge = np.zeros(env.batch_size, bool)
    airborne_at = np.full(env.batch_size, -1)
    shine_at = np.full(env.batch_size, -1)
    starts_airborne = ~initial['slots'][:, 1]['on_ground'].astype(bool)
    if approach is not None:
        jump, shine_age, turn_age, wait = approach

    for frame in range(HORIZON):
        live = active & (status['end_reason'] == 0)
        if not live.any():
            break
        slots = env.current_frame['slots']
        charge |= live & (slots[:, 0]['action_id'] == AIR_UP_B_CHARGE) & (frame >= delay)
        pad = env.current_action_frame['players'][:, 1]
        pad.fill(0)
        if approach is None and frame >= delay:
            # Retreat high from aerial starts so Fox's own death cannot end
            # the no-intervention check before the defender gets back.
            pad['main_x'][starts_airborne] = -side[starts_airborne] * 80
            if frame == delay:
                pad['buttons'][starts_airborne] = 0x0400
        if approach is not None and frame >= delay + wait:
            first_air = (airborne_at < 0) & ~slots[:, 1]['on_ground'].astype(bool)
            airborne_at[first_air] = frame
            age = frame - airborne_at
            pad['main_x'] = side * 80
            if jump and frame == delay + wait + jump:
                pad['buttons'] = 0x0400
            if turn_age >= 0:
                turning = (airborne_at >= 0) & (age >= turn_age)
                pad['main_x'][turning] = -side[turning] * 80
            shining = (airborne_at >= 0) & (age == shine_age)
            pad['main_x'][shining] = 0
            pad['main_y'][shining] = -80
            pad['buttons'][shining] = 0x0200
            shine_at[shining] = frame
            recovering = (shine_at >= 0) & (frame >= shine_at + 4)
            pad['main_x'][recovering] = -side[recovering] * 80
            pad['buttons'][recovering & (frame == shine_at + 4)] = 0x0400
        env.step(live)
        scenarios.status(env, status)
    return initial, status, charge


def certify(stages, seeds, delay):
    with EnvBatch(len(seeds), length=HORIZON, action_format='raw') as env:
        slots, untouched, charge = rollout(env, stages, seeds, delay, np.ones(len(seeds), bool))
        viable = charge & np.isin(untouched['end_reason'], (2, 3, 5))
        print(f'{viable.sum()} of {len(seeds)} starts recover unopposed after a charge', flush=True)
        witnesses, techs = {}, {}
        for approach in product((0, 3, 6), range(0, 19, 2), (-1, 0, 6, 12), (0, 4)):
            _, status, _ = rollout(env, stages, seeds, delay, viable, approach)
            for lane in np.flatnonzero(status['shine_ko']):
                witnesses.setdefault(int(lane), approach)
            for lane in np.flatnonzero(status['wall_tech'] & status['shine_hit']):
                techs.setdefault(int(lane), approach)
    rows = []
    for lane, approach in witnesses.items():
        players = slots['slots'][lane, :2]
        rows.append(dict(
            seed=int(seeds[lane]), stage=int(stages[lane]), defender=int(players[0]['char_id']),
            side=int(untouched[lane]['side']), airborne=not bool(players[1]['on_ground']),
            witness=approach, tech_witness=techs.get(lane),
            initial=[{field: float(p[field]) for field in ('pos_x', 'pos_y', 'percent')}
                     for p in players],
        ))
    print(f'{len(rows)} starts have a reference shine KO, including '
          f'{sum(row["tech_witness"] is not None for row in rows)} with a wall tech on another approach',
          flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--candidates', type=int, default=192)
    parser.add_argument('--seed', type=int, default=5902)
    parser.add_argument('--delay', type=int, default=18)
    args = parser.parse_args()
    if args.candidates <= 0 or not 0 <= args.seed <= 2**32 - args.candidates:
        parser.error('Provide a positive candidate count with seeds in the uint32 range')
    if args.output.exists():
        parser.error(f'{args.output} already exists')
    rows = []
    stages = np.asarray([stage.value for stage in Stage])
    for offset in range(0, args.candidates, 192):
        n = min(args.candidates - offset, 192)
        seeds = args.seed + np.arange(offset, offset + n, dtype=np.uint32)
        panel_stages = stages[np.arange(offset, offset + n) % len(stages)]
        rows.extend(certify(panel_stages, seeds, args.delay))
    if not rows:
        raise RuntimeError('No starts have a verified shine KO')
    args.output.write_text(json.dumps(rows, indent=2)+'\n')
    print(dict(Counter((row['stage'], row['defender'], row['airborne']) for row in rows)))


if __name__ == '__main__':
    main()
