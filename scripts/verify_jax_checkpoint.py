"""Check converted policy and value recurrence on a real doubles replay."""

import argparse
import json

import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')

import jax
import jax.numpy as jnp
import melee
import numpy as np
import tree
from flax import nnx

from scripts.compare_jax_tf_replay_inference import (
    _jax_policy_unroll_distances, _shifted_action, _tf_policy_unroll_distances,
    _tree_abs_stats)
from slippi_ai import data, saving, utils, value_function
from slippi_ai.flag_utils import dataclass_from_dict
from slippi_ai.jax import jax_utils, saving as jax_saving, train_lib
from slippi_db import parse_libmelee


def flax_carry(state):
  if hasattr(state, 'cell') and hasattr(state, 'hidden'):
    return (state.cell, state.hidden)
  if isinstance(state, (tuple, list)):
    return [flax_carry(x) for x in state]
  return state


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--source', required=True)
  parser.add_argument('--converted', required=True)
  parser.add_argument('--replay', required=True)
  parser.add_argument('--frames', type=int, default=1024)
  parser.add_argument('--output', required=True)
  args = parser.parse_args()
  source = saving.load_state_from_disk(args.source)
  converted = saving.load_state_from_disk(args.converted)
  policy = saving.load_policy_from_state(source)
  # Separate embeddings keep restoring the value MLP from changing the policy.
  vf_policy = saving.policy_from_config(source['config'])
  cfg = source['config']['value_function']
  vf = value_function.ValueFunction(
      network_config=cfg['network'] if cfg['separate_network_config'] else source['config']['network'],
      embed_game=vf_policy.embed_game, embed_state_action=vf_policy.embed_state_action,
      opponent_pooling=cfg['opponent_pooling'])
  console = melee.Console(is_dolphin=False, allow_old_version=True, path=args.replay)
  console.connect()
  games = []
  try:
    while len(games) < args.frames:
      state = console.step()
      if state is None:
        break
      if len(state.players) != 4:
        continue
      ports = sorted(state.players)
      first = ports[0]
      teammate = next(p for p in ports[1:] if state.players[p].team_id == state.players[first].team_id)
      opponents = [p for p in ports if p not in (first, teammate)]
      games.append(parse_libmelee.get_game(
          state, ports=[first, teammate, *opponents], legacy_observation_compat=False))
  finally:
    console.stop()
  if len(games) < 2:
    raise ValueError('Replay must contain doubles frames')
  game = utils.map_nt(lambda *xs: np.asarray(xs)[:, None], *games)
  length = len(games)
  recorded = policy.controller_embedding.from_state(
      utils.map_nt(lambda x: x[:, 0], game.p0.controller))
  action = utils.map_nt(lambda x: x[:, None], _shifted_action(policy.controller_embedding, recorded, length))
  name = np.zeros((length, 1), dtype=data.NAME_DTYPE)
  resetting = np.zeros((length, 1), dtype=bool)
  resetting[0] = True
  tf_frames = data.Frames(
      data.StateAction(policy.embed_game.from_state(game), action, name),
      resetting, np.zeros((length - 1, 1), np.float32))
  tf_result = tf.function(_tf_policy_unroll_distances)(policy, tf_frames, policy.initial_state(1))
  tf_result = (*tf_result[:2], flax_carry(tf_result[2]))
  prev_action = utils.map_nt(lambda x: x[:-1], action)
  next_action = utils.map_nt(lambda x: x[1:], action)
  tf_logits = tf.function(policy.controller_head.distance)(
      tf_result[0], prev_action, next_action).logits
  vf.loss(tf_frames, vf.initial_state(1), .99)
  for variable, saved in zip(vf.variables, source['state']['value_function'], strict=True):
    if variable.shape != saved.shape:
      raise ValueError(f'{variable.name}: {variable.shape} != {saved.shape}')
    variable.assign(saved)
  vf_result, _ = tf.function(vf.loss)(tf_frames, vf.initial_state(1), .99)
  tf_values = vf_result.returns - vf_result.advantages
  jp = jax_saving.load_policy_from_state(converted)
  jvf = train_lib.value_function_from_config(dataclass_from_dict(train_lib.Config, converted['config']), nnx.Rngs(1))
  jax_utils.set_module_state(jvf, converted['state']['value_function'])
  frames = tf_frames._replace(state_action=data.StateAction(jp.network.encode_game(game), action, name))
  results = {}
  for dtype in (jnp.float32, jnp.float16):
    compute_policy = jax_utils.cast_params_to_dtype(jp, dtype)
    result = jax_utils.jit(_jax_policy_unroll_distances)(compute_policy, frames, compute_policy.initial_state((1,)))
    compute_vf = jax_utils.cast_params_to_dtype(jvf, dtype)
    out, _ = jax_utils.jit(type(jvf).loss)(compute_vf, frames, compute_vf.initial_state(1, nnx.Rngs(1)), .99)
    logits = jax_utils.jit(lambda head, x, p, n: head.distance(x, p, n))(
        compute_policy.controller_head, result[0], prev_action, next_action).logits
    kls = jp.controller_head.controller_embedding.map(
        lambda embedding, a, b: embedding.kl_divergence(jnp.asarray(a), b),
        utils.map_nt(np.asarray, tf_logits), logits)
    total_kl = sum(jax.tree.leaves(kls))
    stats = {}
    for label, a, b in zip(('policy_output', 'action_distance', 'policy_hidden', 'value'), (*tf_result, tf_values), (*result, out.returns - out.advantages)):
      maximum, total, count = _tree_abs_stats(a, b)
      stats[label] = dict(max_abs=maximum, mean_abs=total / count)
      print(jnp.dtype(dtype).name, label, stats[label], flush=True)
      for expected, actual in zip(tree.flatten(a), tree.flatten(b), strict=True):
        assert np.isfinite(actual).all(), (dtype, label)
        if dtype == jnp.float32:
          np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=.005,
                                     err_msg=f'float32 {label}')
    stats['conditional_action_kl'] = dict(mean=float(total_kl.mean()), max=float(total_kl.max()))
    # Half-precision cell accumulators drift; bound the resulting action
    # distribution and value errors, and report the internal drift separately.
    assert stats['conditional_action_kl']['mean'] < .001, stats
    assert stats['conditional_action_kl']['max'] < .01, stats
    assert stats['value']['mean_abs'] < .005 and stats['value']['max_abs'] < .05, stats
    results[jnp.dtype(dtype).name] = stats
  report = dict(source=args.source, converted=args.converted, replay=args.replay, frames=length, results=results)
  with open(args.output, 'w') as f:
    json.dump(report, f, indent=2)
  print(json.dumps(report, indent=2))


if __name__ == '__main__':
  main()
