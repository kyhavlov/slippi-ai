"""Evaluate a set of checkpoint matchups with one inference batch fed by CPU simulation workers."""

import math
import time
import collections

import jax
import melee
import numpy as np
from flax import nnx

from scripts.run_evaluator import balanced_assignments, side_indices, team_pool_assignments
from slippi_ai import controller_nerfs, dolphin, eval_lib
from slippi_ai.jax import tf_checkpoint
from slippi_ai.jax.policy_batch import ActivePolicyBatch
from slippi_ai.sim_env import multiprocess_env
from slippi_ai.sim_env.observations import TEAM_IDS, validate_checkpoint_observations


def schedule(config, shard, states):
  """Keep each saved pairing/shard's original character/name/stage schedule."""
  count = shard['games']
  if count <= 0 or count % 2:
    raise ValueError('Each schedule needs a positive, even game count')
  pool = tuple(melee.Character[c.upper()] for c in config['characters'].split(','))
  stages = tuple(melee.Stage[s.upper()] for s in config['stages'].split(','))
  rng = np.random.default_rng(shard['seed'])
  # The existing evaluator draws these before applying the explicit team pool.
  balanced_assignments(rng, range(len(pool)), count // 2, 4)
  chars, names = team_pool_assignments(rng, config['team_pool'], pool, count // 2, states)
  stage_ids = rng.permutation(np.arange(count // 2) % len(stages))
  chars, names = np.tile(chars, (2, 1)), np.tile(names, (2, 1))
  players = [{p: dolphin.AI(pool[c]) for p, c in enumerate(row, 1)} for row in chars]
  return players, [stages[i] for i in np.tile(stage_ids, 2)], names


def ownership_blocks(owners):
  """Group players by checkpoint, splitting uneven counts without padding."""
  owners = np.asarray(owners)
  ids, counts = np.unique(owners, return_counts=True)
  width = math.gcd(*counts.tolist())
  order = np.concatenate([np.flatnonzero(owners == i) for i in ids])
  blocks = np.repeat(ids, counts // width)
  return order, np.argsort(order), blocks, width


def evaluate(configs, states, *, seed=53000, progress=None, max_steps=None,
             simulation_batch_size=128, device_groups=None, compact=False, on_game=None):
  """Return league results with compatible model batches sharing devices.

  max_steps is for bounded validation only; incomplete results are not bankable.
  CPU workers advance native batches; only the parent owns models and inference.
  """
  if not configs or any(not config['shards'] for config in configs):
    raise ValueError('Every evaluation needs at least one scheduled shard')
  if simulation_batch_size <= 0 or (max_steps is not None and max_steps <= 0):
    raise ValueError('Simulation batch size and frame limit must be positive')
  if any(not 0 <= c.get("tail_fraction", 0) < 1 for c in configs):
    raise ValueError("tail_fraction must be in [0, 1)")
  for state in states.values():
    validate_checkpoint_observations(state['config'])
  paths = list(states)
  first = states[paths[0]]
  if device_groups is None:
    device_groups = [dict(device=0, paths=paths)]
  elif isinstance(device_groups, dict):
    # Retained evaluation plans use a device-to-paths mapping.
    device_groups = [dict(device=device, paths=group)
                     for device, group in device_groups.items()]
  assigned = [path for group in device_groups for path in group['paths']]
  if sorted(assigned) != sorted(paths):
    raise ValueError('Device groups must partition the checkpoints exactly once')
  execution = controller_nerfs.config_from_checkpoint(first['config'])
  if any(controller_nerfs.config_from_checkpoint(s['config']) != execution for s in states.values()):
    raise ValueError('Shared evaluation requires matching controller execution settings')
  policies, groups = {}, []
  for group in device_groups:
    group_paths = group['paths']
    device = jax.devices()[int(group['device'])]
    reference = states[group_paths[0]]
    # Critic metadata is unused by inference; older saves omit some defaults.
    config = {k: v for k, v in reference['config'].items() if k != 'value_function'}
    if any({k: v for k, v in states[path]['config'].items() if k != 'value_function'} != config
           for path in group_paths):
      raise ValueError('Checkpoints in one inference group must share policy and observation configuration')
    with jax.default_device(device):
      template = tf_checkpoint.load_policy_from_tf_state(reference, param_dtype='float32')
      for path in group_paths:
        policy = nnx.clone(template)
        policy.set_state(jax.device_put(states[path]['state']['policy'], device))
        policies[paths.index(path)] = policy
    groups.append(dict(device=device, paths=group_paths, reference=reference))
  slots, owners, names = [], [], []
  for job, config in enumerate(configs):
    for shard_id, shard in enumerate(config['shards']):
      players, stages, assigned_names = schedule(config, shard, [states[config['path_a']], states[config['path_b']]])
      n = shard['games']
      sides = np.repeat([0, 1], n // 2)
      indices = side_indices(TEAM_IDS[4], sides)
      model_ids = np.empty(4*n, np.int32)
      codes = np.empty(4*n, np.int32)
      for side, key in enumerate(('path_a', 'path_b'), 1):
        model_ids[indices[side]] = paths.index(config[key])
        codes[indices[side]] = [eval_lib.get_name_code(states[config[key]], name)
                               for name in assigned_names.T.reshape(-1)[indices[side]]]
      inner_batch_size = min(n, simulation_batch_size)
      if n % inner_batch_size:
        raise ValueError('Games per shard must be divisible by the simulation batch size')
      environment = dict(
          num_envs=n, players=players, stage=stages, frame_buffer_length=16,
          inner_batch_size=inner_batch_size,
          seed_offset=shard['seed'], max_frame_id=config['max_game_frames'],
          collect_combat_stats=True, stop_after_game=True,
          inactivity_frames=config.get('inactivity_frames', 0),
          controller_nerfs={port: execution for port in range(1, 5)})
      slots.append(dict(job=job, shard=shard_id, env_args=environment, names=assigned_names,
                        sides=sides, seen=set(), records=[], start=sum(len(x) for x in owners), size=4*n))
      owners.append(model_ids)
      names.append(codes)
  owners, names = np.concatenate(owners), np.concatenate(names)
  total_players = len(owners)
  steps = 0
  simulated_frames = 0
  active_players = np.ones(total_players, dtype=bool)
  first_inference = None
  def record_games(slot, games):
    for game in games:
      lane = game['env_id']
      if lane in slot['seen']:
        raise RuntimeError('One-game evaluator produced a duplicate lane result')
      slot['seen'].add(lane)
      n = len(slot['sides'])
      active_players[slot['start'] + lane + np.arange(4)*n] = False
      side = int(slot['sides'][lane])
      winner = game['winner_team']
      record = dict(game, round=side, model_a_team=side,
          names=slot['names'][lane].tolist(),
          winner_model='tie' if winner is None else 'model_a' if winner == side else 'model_b')
      slot['records'].append(record)
      if on_game is not None:
        on_game(dict(job=slot['job'], shard=slot['shard'], game=record))

  timings = collections.defaultdict(float)
  try:
    for group_id, group in enumerate(groups):
      selected = np.flatnonzero(np.isin(owners, [paths.index(path) for path in group['paths']]))
      order, _, blocks, width = ownership_blocks(owners[selected])
      indices = selected[order]
      with jax.default_device(group['device']):
        batch_policy = ActivePolicyBatch([policies[i] for i in blocks], len(indices))
        agent = eval_lib.JaxDelayedAgent(
            group['reference'], len(indices), policy=batch_policy, batch_steps=8,
            name_code=names[indices].tolist(), jax_param_dtype='float16', seed=seed + group_id)
      group.update(agent=agent, policy=batch_policy, indices=indices, blocks=len(blocks),
                   width=width, live=True, forward_rows=len(indices), forward_player_frames=0, calls=0)
    for slot in slots:
      slot['env'] = multiprocess_env.MultiprocessSimEnvironment(**slot.pop('env_args'))
    if progress:
      progress(dict(event='inference_ready', inference_processes=1, groups=[dict(
          device=str(g['device']), checkpoints=g['paths'], players=len(g['indices']),
          checkpoint_blocks=g['blocks']) for g in groups]))
    started = time.perf_counter()
    while any(len(s['records']) < len(s['sides']) for s in slots):
      if max_steps is not None and steps >= max_steps:
        break
      tick = time.perf_counter()
      observations = [slot['env'].pop() if len(slot['seen']) < len(slot['sides']) else None for slot in slots]
      for slot, observation in zip(slots, observations):
        if observation is not None:
          slot['observation'] = observation
          record_games(slot, slot['env'].pop_completed_games())
          if len(slot['seen']) == len(slot['sides']):
            slot['observation'] = jax.tree.map(np.copy, observation)
            slot['env'].stop()
      for job, config in enumerate(configs):
        job_slots = [slot for slot in slots if slot['job'] == job]
        total = sum(len(slot['sides']) for slot in job_slots)
        remaining = sum(len(slot['sides']) - len(slot['seen']) for slot in job_slots)
        if 0 < remaining <= math.floor(total * config.get('tail_fraction', 0)):
          for slot in job_slots:
            if len(slot['seen']) < len(slot['sides']):
              record_games(slot, slot['env'].finish_games())
              slot['observation'] = jax.tree.map(np.copy, slot['observation'])
              slot['env'].stop()
          if progress:
            progress(dict(event='tail_cutoff', job=job, frames=steps,
                          forced_games=remaining, seconds=time.perf_counter()-started))
      if not active_players.any():
        break
      if steps % 8 == 0:
        for group in groups:
          active = active_players[group['indices']]
          group['live'] = bool(active.any())
          with jax.default_device(group['device']):
            if group['live'] and compact:
              group['forward_rows'] = group['policy'].set_active(active)

      timings['wait_observations'] += time.perf_counter() - tick
      tick = time.perf_counter()
      game, reset = jax.tree.map(
          lambda *xs: np.concatenate(xs),
          *((slot['observation'].game, slot['observation'].needs_reset) for slot in slots))
      timings['gather'] += time.perf_counter() - tick
      tick = time.perf_counter()
      for group in groups:
        if not group['live']:
          continue
        indices = group['indices']
        with jax.default_device(group['device']):
          group['agent'].push(jax.tree.map(lambda x: x[indices], game), reset[indices])
      timings['inference_submit'] += time.perf_counter() - tick
      tick = time.perf_counter()
      controllers = None
      for group in groups:
        if not group['live']:
          continue
        agent = group['agent']
        output = agent.pop()
        group['output'] = output
        decoded = agent.embed_controller.decode(jax.device_get(output.controller_state))
        if controllers is None:
          controllers = jax.tree.map(lambda x: np.zeros((total_players, *x.shape[1:]), x.dtype), decoded)
        for destination, source in zip(jax.tree.leaves(controllers), jax.tree.leaves(decoded)):
          destination[group['indices']] = source
      timings['actions_ready'] += time.perf_counter() - tick
      tick = time.perf_counter()
      for slot in slots:
        if len(slot['seen']) == len(slot['sides']):
          continue
        simulated_frames += len(slot['sides']) - len(slot['seen'])
        start, size = slot['start'], slot['size']
        slot['env'].push(jax.tree.map(lambda x: x[start:start+size], controllers))
      timings['publish_actions'] += time.perf_counter() - tick
      steps += 1
      if steps % 8 == 0:
        for group in groups:
          if group['live']:
            group['calls'] += 1
            group['forward_player_frames'] += group['forward_rows'] * 8
      if steps == 8:
        first_inference = time.perf_counter() - started
      if progress and steps % 80 == 0:
        progress(dict(frames=steps, recorded=sum(len(s['records']) for s in slots),
                      target=sum(len(s['sides']) for s in slots),
                      recorded_by_pair=[sum(len(s['records']) for s in slots if s['job']==job)
                                        for job in range(len(configs))],
                      active_games=int(active_players.sum())//4,
                      inference_rows=sum(g['forward_rows'] for g in groups if g['live']),
                      inactivity_cutoffs=sum(g.get('inactivity_timeout', False) for s in slots for g in s['records']),
                      seconds=time.perf_counter()-started, timings=dict(timings)))
  finally:
    for slot in slots:
      if 'env' in slot:
        slot['env'].stop()
  elapsed = time.perf_counter() - started
  for group in groups:
    with jax.default_device(group['device']):
      group['hidden'] = group['agent'].hidden_state
  finite = all(np.isfinite(np.asarray(x)).all() for g in groups for x in
               jax.tree.leaves((g['hidden'], g['output'])))
  if not finite:
    raise FloatingPointError('Nonfinite batched inference state or outputs')
  results = [[] for _ in configs]
  for slot in slots:
    c = configs[slot['job']]
    shard = c['shards'][slot['shard']]
    result = {k: c[k] for k in ('characters', 'stages', 'max_game_frames', 'team_pool')}
    result.update(model_a=c['path_a'], model_b=c['path_b'], seed=shard['seed'], num_players=4,
        character_pool=result.pop('characters'), stage_pool=result.pop('stages'),
        name_pool='', trained_names=False, name_allowlist='', parallel_sides=True, swap_sides=True,
        games=len(slot['records']), game_records=slot['records'],
        inactivity_frames=c.get('inactivity_frames', 0),
        tail_fraction=c.get('tail_fraction', 0),
        rounds=[dict(seconds=elapsed, first_rollout_seconds=first_inference)])
    results[slot['job']].append(result)
  return results, dict(seconds=elapsed, frames=steps, games=sum(r['games'] for rs in results for r in rs),
      env_frames=simulated_frames, env_fps=simulated_frames/elapsed,
      slot_capacity_frames=steps*total_players//4,
      forward_player_frames=sum(g['forward_player_frames'] for g in groups),
      first_inference_seconds=first_inference, inference_calls=steps//8,
      checkpoint_blocks=sum(g['blocks'] for g in groups), total_players=total_players,
      device_groups=[dict(device=str(g['device']), checkpoints=g['paths'], players=len(g['indices']),
                          checkpoint_blocks=g['blocks'], players_per_block=g['width'],
                          state_devices=sorted({str(d) for x in jax.tree.leaves(g['hidden'])
                                                if isinstance(x, jax.Array) for d in x.devices()}),
                          output_devices=sorted({str(d) for x in jax.tree.leaves(g['output'])
                                                if isinstance(x, jax.Array) for d in x.devices()}),
                          inference_calls=g['calls'], forward_player_frames=g['forward_player_frames']) for g in groups],
      inference_processes=1, simulation_workers=sum(s['env']._num_workers for s in slots),
      timings=dict(timings), devices=[str(x) for x in jax.devices()],
      finite=finite, memory={str(g['device']): g['device'].memory_stats() for g in groups},
      complete=all(r['games']==c['shards'][i]['games'] for c,rs in zip(configs,results) for i,r in enumerate(rs)))
