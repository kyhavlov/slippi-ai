"""Generate Rest-KO practice starts. Runs only at bank creation time."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import melee
from slippi_ai.msl import EnvBatch, MatchConfig, PlayerConfig, puff_setup, replay
import numpy as np
import zstandard

from slippi_ai.controller_nerfs import processed_stick
from slippi_ai.sim_env.experimental.puff_wake import PuffWake
from slippi_ai.sim_env.replay_bank import library_sha256
from slippi_db.replay_situations import EDGE_BOUNDS, LEDGE, PUFF_REST

LENGTH = PuffWake.HISTORY_FRAMES
COAST = 60
OBSERVATION_DELAY = 18
ROSTER = (1, 2, 5, 7, 9, 14, 15, 17, 18, 22)
STAGES = (3, 8, 28, 31, 32)
LEVELS = ('floor', 'side', 'top')
# The physical input ports are victim, helper, Puff and surviving opponent.
VICTIM, HELPER, PUFF, OTHER = range(4)


def propose(rng, level, helper, side, recovery):
  stage = int(rng.choice((28, 31) if level == 2 else STAGES[:-1] if level else STAGES))
  edge = EDGE_BOUNDS[stage][0]
  s = {
    3: melee.Stage.POKEMON_STADIUM,
    8: melee.Stage.YOSHIS_STORY,
    28: melee.Stage.DREAMLAND,
    31: melee.Stage.BATTLEFIELD,
    32: melee.Stage.FINAL_DESTINATION,
  }[stage]
  if level == 0:
    x = rng.uniform(max(10, 92 - edge), edge - 6)
  elif level == 1:
    _, left, right = melee.stages.left_platform_position(s)
    x = rng.uniform(-right + 3, -left - 3)
  else:
    _, _, right = melee.stages.top_platform_position(s)
    x = rng.uniform(6, right - 3)
  x *= side
  inner = max(edge - 35, min(edge - 11, 75 - abs(x)))
  far = -side * rng.uniform(inner if level != 2 else edge - 18, edge - 3)
  if recovery:
    far = -side * (edge - 5)
  near = rng.uniform(max(-edge + 4, x - 59), min(edge - 4, x + 59))
  helper_level = 0
  if stage != 32 and rng.random() < 0.22:
    # The helper can also be above a floor Rest, or start a jump from a side platform.
    _, left, right = melee.stages.left_platform_position(s)
    near = side * rng.uniform(-right + 2, -left - 2)
    helper_level = 1
  elif level == 1 and rng.random() < 0.33:
    near = x + rng.uniform(-9, 9)
  # Avoid contact between the two mobile players or an automatic wake.
  if abs(near) > edge - 3 or abs(near - far) < 15 or (level == helper_level and abs(near - x) < 13):
    return None
  foe, other = (int(v) for v in rng.choice(ROSTER, 2))
  chars = [foe, helper, 15, other]
  percent = [
    int(rng.integers(100, 151)),
    int(rng.integers(0, 121)),
    int(rng.integers(0, 141)),
    int(rng.integers(0, 121)),
  ]
  config = MatchConfig(
    stage=stage,
    is_teams=True,
    friendly_fire=True,
    stocks=4,
    seed=int(rng.integers(1, 2**31)),
    players=tuple(
      PlayerConfig(c, int(i in (HELPER, PUFF)), start_percent=percent[i])
      for i, c in enumerate(chars)
    ),
  )
  facing = rng.choice((-1, 1), 4).tolist()
  facing[OTHER] = side
  rest = int(rng.integers(9, 13))
  # Start partway through knockback. Verify the actual trajectory and
  # contact below rather than assuming all characters fall at the same speed.
  height = 2 * rest + rng.uniform(0, 4) + (5 if foe == 1 else 2 if foe == 22 else 0)
  outside = rng.uniform(33, 68) if recovery else 0
  fall = 0.0
  if recovery:
    # For slower fallers we can also hand over before the double jump
    # without starting the opponent above the normal camera area.
    if other in (5, 9, 14, 15, 17) and rng.random() < 0.4:
      fall = rng.uniform(48, 50)
    else:
      fall = rng.uniform(24, 38)
  pose = (
    [x + facing[PUFF] * rng.uniform(1.2, 2.7), near, x, far],
    [level, helper_level, level, 0],
    facing,
    height,
    outside,
    fall,
  )
  return config, pose, chars, percent, rest


def motion(rng, pads, direction):
  """Dash dance, jump with drift or swing a neutral air, then move again."""
  style = rng.choice(('dash_dance', 'short_hop', 'full_hop', 'aerial'))
  stick = pads['main_x']
  t = 0
  while t < len(stick):
    duration = int(rng.integers(6, 11))
    stick[t : t + duration] = direction * 80
    t += duration
    direction *= -1
  if style != 'dash_dance':
    t = int(rng.integers(5, 12) if style == 'aerial' else rng.integers(6, 30))
    pads['buttons'][t : t + (8 if style == 'full_hop' else 1)] = 1 << 10
    stick[t : t + 6] = stick[t - 1]
    stick[t + 6 : t + 17] = -stick[t - 1]
    if style == 'aerial':
      stick[t + 8 : t + 10] = 0
      pads['buttons'][t + 9] = 1 << 8
  return str(style)


def fly_in(rng, pads, inward, jump):
  # For the higher drops leave the double jump to the policy.
  if not jump:
    pads['main_x'] = inward * int(rng.integers(40, 65))
    return 'return_fall'
  t = int(rng.integers(26, 41))
  pads['main_x'][:t] = inward * int(rng.integers(32, 61))
  pads['main_x'][t:] = inward * 80
  pads['buttons'][t : t + 3] = 1 << 10
  return 'return_jump'


def active_history(f):
  # Check observed motion. Pad inputs by themselves can still leave a fighter
  # standing still during much of the recurrent warmup.
  idle = f['action_id'] == melee.Action.STANDING.value
  if (
    idle[-(OBSERVATION_DELAY + 1)]
    or idle[-1]
    or np.any(idle[:-3] & idle[1:-2] & idle[2:-1] & idle[3:])
  ):
    return False
  for t in range(0, LENGTH, 12):
    block = f[t : t + 13]
    if max(np.ptp(block['pos_x']), np.ptp(block['pos_y'])) < 5:
      return False
  return True


def wire(raw):
  # Bank.controls expects the input into each observation, including t=0.
  buf = np.zeros((len(raw) + 1, replay.FRAME_BYTES), np.uint8)
  pads = replay.pads(buf)[1:]
  pads[:, :, :8] = np.ascontiguousarray(raw).view(np.uint8).reshape(len(raw), 4, 8)
  for k, stick in enumerate(('main', 'c')):
    axes = np.stack([raw[stick + '_x'], raw[stick + '_y']], axis=-1)
    xy = processed_stick(axes.reshape(-1, 2)).reshape(axes.shape)
    pads[:, :, 8 + 2 * k : 10 + 2 * k] = xy.astype(np.int8).view(np.uint8)
  return buf


def valid(p, percent, level, stage, rest, recovery):
  v, h, puff, o = p[-1]
  before = p[rest - 1, VICTIM]
  if (
    before['on_ground']
    or not before['hitstun']
    or before['action_id'] <= 10
    or before['pos_y'] <= p[rest - 1, PUFF]['pos_y']
    or before['pos_y'] >= p[rest - 2, VICTIM]['pos_y']
  ):
    return 'not_falling'
  if (
    before['percent'] != percent[0]
    or p[rest, VICTIM]['percent'] <= percent[0]
    or p[rest, VICTIM]['hitlag'] <= 0
    or p[rest, PUFF]['hitlag'] <= 0
    or p[rest, PUFF]['action_id'] not in PUFF_REST
    or v['action_id'] > 10
  ):
    return 'no_ko'
  if not puff['on_ground'] or puff['action_id'] not in PUFF_REST:
    return 'not_resting'
  if int(puff['pos_y'] > 8) + int(puff['pos_y'] >= 40) != level:
    return 'wrong_surface'
  edge = EDGE_BOUNDS[stage][0]
  for i in (HELPER, PUFF, OTHER):
    if (
      (p[:, i]['percent'] != percent[i]).any()
      or (
        (i != OTHER or not recovery) and (abs(p[-1, i]['pos_x']) >= edge or p[-1, i]['pos_y'] < -4)
      )
      or p[-1, i]['action_id'] <= 13
    ):
      return 'unsafe'

  def dist(f):
    return np.hypot(f['pos_x'] - puff['pos_x'], f['pos_y'] - puff['pos_y'])

  if not 15 <= dist(h) <= 65:
    return 'helper_gap'
  if dist(o) < 90:
    return 'enemy_gap'
  # Otherwise the helper can start right beside a threat while Puff is far away.
  if np.hypot(o['pos_x'] - h['pos_x'], o['pos_y'] - h['pos_y']) < 60:
    return 'contested'
  if recovery:
    sign = np.sign(o['pos_x'])
    if (
      not 8 <= abs(o['pos_x']) - edge <= 25
      or o['on_ground']
      or not -6 <= o['pos_y'] - EDGE_BOUNDS[stage][1] <= 36
      or not (27 <= o['action_id'] <= 34 or (o['char_id'] == 15 and 341 <= o['action_id'] <= 345))
      or sign * (o['pos_x'] - p[-3, OTHER]['pos_x']) >= 0
    ):
      return 'bad_return'
    # Even at the observation informing the first live action, the opposite
    # lip must be a long way off and farther away than the sleeping partner.
    for f in p[-(OBSERVATION_DELAY + 1) :]:
      helper = f[HELPER]
      lip_gap = edge - sign * helper['pos_x']
      if lip_gap < max(70, dist(helper) + 25):
        return 'edgeguard'
  if np.any((p[:, HELPER]['action_id'] >= 252) & (p[:, HELPER]['action_id'] <= 263)):
    return 'helper_ledge'
  if 65 <= h['action_id'] <= 69:
    return 'unfinished_aerial'
  if not active_history(p[:, HELPER]) or not active_history(p[:, OTHER]):
    return 'idle'
  return None


def build(path, cycles, seed, partition, batch=48):
  """Stratify by helper character, floor type and side, without selecting by model."""
  if cycles < 1 or batch < 1 or partition not in ('practice', 'evaluation'):
    raise ValueError('Choose a partition and positive cycle and batch sizes')
  # Disjoint RNG streams even if the same seed is used for both partitions.
  rng = np.random.default_rng([seed, int(partition == 'evaluation')])
  # Each cycle gives each helper five floor, four side and one top. Across
  # four cycles every surface sees both return types on both stage sides.
  plan = [
    (c, level, 1 if (i + j + cycle) % 2 else -1, bool((i + j + cycle // 2) % 2))
    for j, c in enumerate(ROSTER)
    for cycle in range(cycles)
    for i, level in enumerate([0] * 5 + [1] * 4 + [2])
  ]
  rng.shuffle(plan)
  pending = Counter(plan)
  rows, stats = [], Counter()
  compressor = zstandard.ZstdCompressor(level=1)
  with (
    EnvBatch(batch, length=LENGTH + COAST, num_players=4, action_format='raw') as env,
    ZipFile(path, 'x') as z,
  ):
    while plan:
      if sum(stats.values()) > 200 * cycles * len(ROSTER) * 10:
        raise RuntimeError(f'No valid starts for {plan[:4]}')
      picks = [plan[i % len(plan)] for i in range(batch)]
      starts = []
      for c, level, side, recovery in picks:
        proposal = None
        while proposal is None:
          proposal = propose(rng, level, c, side, recovery)
        starts.append(proposal)
      env.configure_matches([s[0] for s in starts])
      env.reset_all()
      puff_setup.start(env, [s[1] for s in starts])
      env.action_view.fill(0)
      pads = env.action_view['players'][:LENGTH]
      moves = []
      for i, (_, _, side, recovery) in enumerate(picks):
        rest = starts[i][-1]
        pads[rest - 1, i, PUFF]['buttons'] = 1 << 9
        # Walk under the target and crouch only briefly to avoid a platform drop.
        facing = starts[i][1][2][PUFF]
        pads[: rest - 4, i, PUFF]['main_x'] = facing * 38
        pads[rest - 4 : rest, i, PUFF]['main_y'] = -80
        saver = motion(rng, pads[:, i, HELPER], int(rng.choice((-1, 1))))
        if recovery:
          jump = starts[i][1][-1] < LENGTH
          opponent = fly_in(rng, pads[:, i, OTHER], side, jump)
          # Validate a simple drift-in, using the jump if it is still
          # available. These extra inputs are never passed to the policy.
          follow = env.action_view['players'][LENGTH:, i, OTHER]
          follow['main_x'] = side * 80
          if not jump:
            follow[0]['buttons'] = 1 << 10
        else:
          opponent = motion(rng, pads[:, i, OTHER], side)
        moves.append((saver, opponent))
      for _ in range(LENGTH):
        env.step()
      # Only serialize viable positions. Continuation inputs are kept out
      # of both the stored history and the snapshot at the fork.
      candidates = []
      for i, (config, _, chars, percent, rest) in enumerate(starts):
        key = picks[i]
        _, level, _, recovery = key
        if not pending[key]:
          continue
        history = env.gamestate_view[: LENGTH + 1, i]
        order = np.argsort(history[-1]['slots']['source_player'])
        p = history['slots'][:, order]
        assert np.array_equal(p[-1]['char_id'], chars)
        reason = valid(p, percent, level, config.stage, rest, recovery)
        if reason:
          stats[reason] += 1
          continue
        candidates.append((i, order, env.save(i)))
      if not candidates:
        rng.shuffle(plan)
        continue
      for _ in range(COAST):
        env.step()
      for i, order, saved in candidates:
        key = picks[i]
        if not pending[key]:
          continue
        _, level, _, recovery = key
        config, _, chars, percent, rest = starts[i]
        history = env.gamestate_view[: LENGTH + 1, i]
        mobile = env.current_frame[i]['slots'][order[[HELPER, OTHER]]]
        settled = mobile['on_ground'].astype(bool) & (
          np.abs(mobile['pos_x']) <= EDGE_BOUNDS[config.stage][0]
        )
        if recovery and mobile[1]['action_id'] in LEDGE:
          settled[1] = True
        if (
          not settled.all()
          or (mobile['action_id'] <= 10).any()
          or env.current_frame[i]['slots'][order[PUFF]]['percent'] != percent[PUFF]
        ):
          stats['coast'] += 1
          continue
        stats['accepted'] += 1
        pending[key] -= 1
        uid = f'wake-{partition}-{seed}-{len(rows)}'
        row = dict(
          id=uid,
          name='rest',
          generated='puff_wake',
          fork=int(history[-1]['frame_id']),
          stage=config.stage,
          slots=order.tolist(),
          order=[0, 1, 2, 3],
          chars=chars,
          level=LEVELS[level],
          motion=moves[i],
          rest_frame=rest,
          offstage=recovery,
          percents=percent,
          seed=config.seed,
          setup=1 - LENGTH,
          side=key[2],
          offset=0,
          demonstrated=False,
          partition=partition,
        )
        for name, data in [
          ('history', history.tobytes()),
          ('pads', wire(pads[:, i]).tobytes()),
          ('state', saved),
        ]:
          z.writestr(f'{uid}/{name}', compressor.compress(data))
        rows.append(row)
      plan = list(pending.elements())
      rng.shuffle(plan)
    z.writestr(
      'manifest.json', json.dumps(dict(version=1, starts=rows, library_sha256=library_sha256()))
    )
  return stats


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('bank', type=Path)
  parser.add_argument('--seed', type=int, default=20261222)
  parser.add_argument('--cycles', type=int, default=2)
  parser.add_argument('--partition', choices=('evaluation', 'practice'), required=True)
  args = parser.parse_args()
  print(build(args.bank, args.cycles, args.seed, args.partition))
