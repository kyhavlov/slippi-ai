"""Export a trusted, untagged 19/4 doubles checkpoint for local play.

One inference handles all three bots. Only the actor graph, its constants and
the observation and controller contracts go into the output. Following
Phillip's exporter, sampling noise is explicit and unused RNG code is pruned.
"""
import argparse
import dataclasses
import json
from pathlib import Path
from unittest.mock import patch

from flax import nnx
import jax
import jax.numpy as jnp
from jax._src import core
from jax._src.interpreters import partial_eval
import jax2onnx
import numpy as np
import onnx

from slippi_ai import eval_lib, jax_cache
from slippi_ai.action_space import custom_v1
from slippi_ai.data import StateAction
from slippi_ai.jax import embed, onnx_directml, tf_checkpoint
from slippi_ai.jax.experimental.looped import Cache


def _layout(policy):
  # Use the actor's actual field order. Flattening a full Game would include
  # many fields the policy never sees, including large controller structures.
  embedding = policy.network._embed_module._embed_game
  pairs, tree = jax.tree_util.tree_flatten_with_path(embedding.dummy((6, 3)))
  operations = embedding.map(lambda op: op)
  fields = []
  for path, value in pairs:
    op = operations
    for key in path:
      op = getattr(op, key.name)
    if isinstance(op, embed.OneHotEmbedding):
      rule, size = op.one_hot_policy.name, op.input_size
    elif type(op).from_state is embed.Embedding.from_state:
      rule, size = 'RAW', 0
    else:
      raise ValueError(f'Unsupported input encoding at {path}')
    fields.append(('.'.join(k.name for k in path), str(value.dtype), rule, size))
  return tree, fields


def trace_step(policy, temperature):
  tree, fields = _layout(policy)
  cache = policy.initial_state(3)
  buttons, stick = (op.size for op in policy.controller_head.embed_flat)
  graph, state = nnx.split(policy)
  params = state.to_pure_dict()
  # Flags, item IDs and stored fighter values need all 32 bits. Transport
  # them separately from the float and small integer observations.
  bits_count = sum(dtype == 'uint32' for _, dtype, _, _ in fields)
  inputs = dict(
      observations=np.zeros((len(fields) - bits_count, 6, 3), np.float32),
      bits=np.zeros((bits_count, 6, 3), np.int32),
      valid=np.ones((6, 3), bool),
      history=np.zeros((19, 3, 2), np.int32),
      kv=np.asarray(cache.kv), mask=np.asarray(cache.valid),
      reset=np.ones(3, bool), noise=np.zeros((4, 3, buttons + stick), np.float32))

  def step(observations, bits, valid, history, kv, mask, reset, noise):
    actor = nnx.merge(graph, params, copy=True)
    values, raw = iter(observations), iter(bits)
    game = tree.unflatten([
        (next(raw) if dtype == 'uint32' else next(values)).astype(dtype)
        for _, dtype, _, _ in fields])
    action = custom_v1.ControllerV1(history[..., 0], history[..., 1])
    sa = StateAction(state=(game, valid), action=action, name=jnp.zeros(3, jnp.int32))
    draws = iter([part for i in range(4)
                  for part in (noise[i, :, :buttons], noise[i, :, buttons:])])

    def categorical(key, logits, axis):
      draw = next(draws)
      if axis != -1 or draw.shape != logits.shape:
        raise ValueError('Unexpected controller sampling layout')
      return jnp.argmax(logits + draw, axis=-1)

    with patch.object(jax.random, 'categorical', categorical):
      samples, memory = actor.sample(
          nnx.Rngs(0), sa, Cache(kv, mask), reset, temperature=temperature)
    if next(draws, None) is not None:
      raise ValueError('Missing controller draws')
    actions = jnp.stack([jnp.stack(tuple(o.controller_state), -1) for o in samples])
    logits = jnp.stack([jnp.concatenate(tuple(o.logits), -1) for o in samples])
    return actions.astype(jnp.int32), memory.kv, memory.valid, logits

  # Opset 20 has no signed/unsigned BitCast. An equal-width JAX integer
  # conversion preserves the bits, including the sign bit. Keep the actual
  # float bitcasts in the graph for Bowser and Peach.
  bitcast = jax.lax.bitcast_convert_type

  def cast(x, dtype):
    if x.dtype == jnp.uint32 and dtype == jnp.int32:
      return x.astype(dtype)
    return bitcast(x, dtype)

  with patch.object(jax.lax, 'bitcast_convert_type', cast):
    traced = jax.make_jaxpr(step)(*inputs.values())
  jaxpr, used = partial_eval.dce_jaxpr(traced.jaxpr, [True] * 4)
  if not all(used):
    raise ValueError('Unexpected unused policy inputs')

  def model(*args):
    return tuple(core.eval_jaxpr(jaxpr, traced.consts, *args))

  return model, inputs, fields


def export(checkpoint, destination, temperature=.75):
  if not np.isfinite(temperature) or temperature <= 0:
    raise ValueError('Temperature must be finite and positive')
  state = eval_lib.load_state(path=str(checkpoint))
  config = state['config']
  policy_config = config['policy']
  if (config['network']['name'] != 'looped' or config['max_names'] != 0
      or (policy_config['delay'], policy_config['frame_skip']) != (19, 4)
      or not config['embed']['items']['with_motion']
      or not config['embed']['player']['with_timing']
      or config['embed']['controller']['type'] != 'custom_v1'
      or config['embed']['controller']['custom_v1'] != dataclasses.asdict(custom_v1.Config.default())
      or policy_config.get('movement_feedback') or policy_config.get('decoder_source')
      or policy_config['offline_rl']['return_conditioning']):
    raise ValueError('Expected an untagged 19/4 looped custom_v1 policy')
  policy = tf_checkpoint.load_policy_from_tf_state(state, param_dtype='float32')
  model, inputs, fields = trace_step(policy, temperature)
  proto = jax2onnx.to_onnx(
      model, [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in inputs.values()],
      input_names=list(inputs), output_names=['actions', 'memory', 'mask_out', 'logits'],
      opset=20, model_name='SlippiDoubles')
  meta = dict(version=1, fields=fields, step=int(state['step']), temperature=temperature,
              observation=config['observation'], controller_nerfs=config.get('controller_nerfs'),
              characters=config['dataset']['allowed_characters'])
  onnx.helper.set_model_props(proto, {'slippi': json.dumps(meta)})
  onnx_directml.flatten_matmuls(proto)
  onnx.checker.check_model(proto)
  with destination.open('xb') as f:
    f.write(proto.SerializeToString())
  print(f'Exported step {meta["step"]} at T={temperature} to {destination}')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('checkpoint', type=Path)
  parser.add_argument('destination', type=Path)
  parser.add_argument('--temperature', type=float, default=.75)
  args = parser.parse_args()
  jax_cache.configure()
  export(args.checkpoint, args.destination, args.temperature)


if __name__ == '__main__':
  main()
