"""Utilities for loading legacy TensorFlow policy checkpoints into JAX."""

from __future__ import annotations

import copy
import typing as tp

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
import tree

from slippi_ai.flag_utils import dataclass_from_dict
from slippi_ai.jax import controller_heads, embed, jax_utils, networks, policies


ArrayTree = dict[str | int, tp.Any]


def _path_parts(path: str) -> list[str | int]:
  result: list[str | int] = []
  for part in path.split('/'):
    result.append(int(part) if part.isdecimal() else part)
  return result


def _get_path(tree_: ArrayTree, path: str):
  cursor = tree_
  for part in _path_parts(path):
    cursor = cursor[part]
  return cursor


def _set_path(params: ArrayTree, path: str, value: np.ndarray) -> None:
  cursor = params
  parts = _path_parts(path)
  for part in parts[:-1]:
    cursor = cursor[part]
  expected = np.asarray(cursor[parts[-1]])
  value = np.asarray(value)
  if value.shape != expected.shape:
    raise ValueError(
        f'shape mismatch for {path}: source {value.shape} != target {expected.shape}')
  cursor[parts[-1]] = value


def _numeric_keys(mapping: dict) -> list[int]:
  return sorted(key for key in mapping if isinstance(key, int))


def _split_lstm_gates(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  return tuple(np.split(np.asarray(x), 4, axis=-1))


def _combined_kernel_shape(core: dict, gates: tuple[str, ...]) -> tuple[int, int]:
  kernels = [np.asarray(core[gate]['kernel']) for gate in gates]
  rows = {kernel.shape[0] for kernel in kernels}
  if len(rows) != 1:
    raise ValueError(f'inconsistent LSTM gate kernel input sizes: {rows}')
  return (rows.pop(), sum(kernel.shape[1] for kernel in kernels))


class LeafReader:
  """Sequential TF leaf reader with target-shape validation."""

  def __init__(self, source_state):
    self._leaves = [np.asarray(x) for x in tree.flatten(source_state)]
    self._index = 0

  @property
  def remaining(self) -> int:
    return len(self._leaves) - self._index

  def read(self, expected_shape: tuple[int, ...], label: str) -> np.ndarray:
    if self._index >= len(self._leaves):
      raise ValueError(f'ran out of TensorFlow leaves while reading {label}')
    value = self._leaves[self._index]
    if value.shape != expected_shape:
      raise ValueError(
          f'shape mismatch for TF leaf {self._index} ({label}): '
          f'{value.shape} != {expected_shape}')
    self._index += 1
    return value

  def finish(self):
    if self._index != len(self._leaves):
      raise ValueError(
          f'converted {self._index} TensorFlow leaves but checkpoint has '
          f'{len(self._leaves)} leaves')


def _set_from_leaf(params: ArrayTree, reader: LeafReader, path: str) -> None:
  expected_shape = np.asarray(_get_path(params, path)).shape
  value = reader.read(expected_shape, path)
  _set_path(params, path, value)


def _convert_autoregressive_head(params: ArrayTree, reader: LeafReader) -> None:
  head = params['_controller_head']
  if 'res_blocks' not in head or 'to_residual' not in head:
    raise ValueError('only legacy autoregressive TensorFlow controller heads are supported')

  # The legacy TF pickle stores leaves in module traversal order. The JAX head
  # has the same logical layers but different tree names, so conversion is a
  # shape-checked replay of that known order into the target parameter tree.
  for block_index in _numeric_keys(head['res_blocks']):
    block = head['res_blocks'][block_index]
    base = f'_controller_head/res_blocks/{block_index}'
    _set_from_leaf(params, reader, f'{base}/decoder/bias')
    _set_from_leaf(params, reader, f'{base}/decoder/kernel')
    for layer_index in _numeric_keys(block['_encoder']['layers']):
      layer_base = f'{base}/_encoder/layers/{layer_index}'
      _set_from_leaf(params, reader, f'{layer_base}/bias')
      _set_from_leaf(params, reader, f'{layer_base}/kernel')

  _set_from_leaf(params, reader, '_controller_head/to_residual/bias')
  _set_from_leaf(params, reader, '_controller_head/to_residual/kernel')


def _convert_lstm_layer(params: ArrayTree, reader: LeafReader, layer_index: int) -> None:
  core_base = f'network/_network/_layers/{layer_index}/_net/_core'
  core = _get_path(params, core_base)
  if not all(gate in core for gate in ('hi', 'hf', 'hg', 'ho', 'ii', 'if_', 'ig', 'io')):
    raise ValueError(f'only LSTM tx_like recurrent layers are supported: {core_base}')

  hidden_shape = _combined_kernel_shape(core, ('hi', 'hf', 'hg', 'ho'))
  input_shape = _combined_kernel_shape(core, ('ii', 'if_', 'ig', 'io'))
  bias_shape = (sum(np.asarray(core[gate]['bias']).shape[0]
                    for gate in ('hi', 'hf', 'hg', 'ho')),)

  hidden_kernel = reader.read(hidden_shape, f'{core_base}/hidden_kernel')
  input_kernel = reader.read(input_shape, f'{core_base}/input_kernel')
  bias = reader.read(bias_shape, f'{core_base}/bias')

  # TF keeps each LSTM core as combined i/f/g/o matrices; the JAX module stores
  # one small linear per gate. Split the combined tensors without changing gate
  # order so converted checkpoints remain numerically equivalent.
  for gate_name, gate_value in zip(('hi', 'hf', 'hg', 'ho'), _split_lstm_gates(hidden_kernel)):
    _set_path(params, f'{core_base}/{gate_name}/kernel', gate_value)
  for gate_name, gate_value in zip(('ii', 'if_', 'ig', 'io'), _split_lstm_gates(input_kernel)):
    _set_path(params, f'{core_base}/{gate_name}/kernel', gate_value)
  for gate_name, gate_value in zip(('hi', 'hf', 'hg', 'ho'), _split_lstm_gates(bias)):
    _set_path(params, f'{core_base}/{gate_name}/bias', gate_value)


def _convert_network(params: ArrayTree, reader: LeafReader, network_config: dict) -> None:
  if network_config['name'] != 'tx_like':
    raise ValueError(
        f"only legacy tx_like TensorFlow policy networks are supported; "
        f"got {network_config['name']!r}")

  layers = params['network']['_network']['_layers']
  layer_indices = _numeric_keys(layers)
  if not layer_indices or layer_indices[0] != 0:
    raise ValueError('expected tx_like network layer 0 to be the input encoder')

  _set_from_leaf(params, reader, 'network/_network/_layers/0/_module/bias')
  _set_from_leaf(params, reader, 'network/_network/_layers/0/_module/kernel')

  remaining = layer_indices[1:]
  if len(remaining) % 2:
    raise ValueError(f'expected recurrent/FFW layer pairs after encoder, got {remaining}')

  for recurrent_layer, ffw_layer in zip(remaining[::2], remaining[1::2]):
    _convert_lstm_layer(params, reader, recurrent_layer)
    ffw_base = f'network/_network/_layers/{ffw_layer}/_module'
    _set_from_leaf(params, reader, f'{ffw_base}/layernorm/bias')
    _set_from_leaf(params, reader, f'{ffw_base}/layernorm/scale')
    _set_from_leaf(params, reader, f'{ffw_base}/linear1/bias')
    _set_from_leaf(params, reader, f'{ffw_base}/linear1/kernel')
    _set_from_leaf(params, reader, f'{ffw_base}/linear2/bias')
    _set_from_leaf(params, reader, f'{ffw_base}/linear2/kernel')


def _skip_legacy_policy_value_readout(reader: LeafReader, network_config: dict) -> None:
  """Skip the TF policy tuple's trailing value readout, if present.

  Legacy TF policy checkpoints can carry a scalar value readout at the end of
  the policy parameter tuple even though the saved checkpoint also has a
  separate `state["value_function"]`. JAX `Policy` has no corresponding module,
  and the previous converter did not use these leaves. Keep that behavior
  explicit and shape-checked instead of silently accepting arbitrary leftovers.
  """
  if reader.remaining == 0:
    return

  tx_like = network_config.get('tx_like', {})
  hidden_size = int(tx_like.get('hidden_size', 0))
  if reader.remaining != 2 or hidden_size <= 0:
    raise ValueError(
        f'unsupported extra TensorFlow policy leaves: {reader.remaining} remain')

  reader.read((1,), 'legacy policy value readout bias')
  reader.read((hidden_size, 1), 'legacy policy value readout kernel')


def jax_config_from_tf_config(config: dict) -> dict:
  """Return a JAX-compatible config dict for the current TF checkpoint format."""
  config = copy.deepcopy(config)

  controller = config['embed']['controller']
  if 'type' not in controller:
    config['embed']['controller'] = {
        'type': 'default',
        'default': controller,
    }

  network = config['network']
  network.setdefault('embed', {
      'name': 'simple',
      'simple': {},
      'enhanced': networks.EnhancedEmbedModule.default_config(),
  })
  network['embed'].setdefault('simple', {})
  network['embed'].setdefault(
      'enhanced', networks.EnhancedEmbedModule.default_config())

  config.setdefault('seed', 0)
  return config


def policy_from_tf_config(
    config: dict,
    *,
    rngs: nnx.Rngs | None = None,
) -> policies.Policy:
  config = jax_config_from_tf_config(config)
  if rngs is None:
    rngs = nnx.Rngs(config.get('seed', 0))

  embed_config = dataclass_from_dict(embed.EmbedConfig, config['embed'])
  policy_config = dataclass_from_dict(policies.PolicyConfig, config['policy'])

  network = networks.build_embed_network(
      rngs=rngs,
      embed_config=embed_config,
      num_names=config['max_names'],
      network_config=config['network'],
      opponent_pooling=policy_config.opponent_pooling,
  )
  controller_head = controller_heads.construct(
      rngs=rngs,
      input_size=network.output_size,
      embed_controller=embed_config.controller.make_embedding(),
      **config['controller_head'],
  )
  return policies.Policy(
      network=network,
      controller_head=controller_head,
      delay=policy_config.delay,
      win_probability=policy_config.win_probability,
      win_probability_state=policy_config.win_probability_state,
      rngs=rngs,
  )


def _convert_mlp(params: ArrayTree, reader: LeafReader, path: str) -> None:
  layers = _get_path(params, path)['layers']
  for index in _numeric_keys(layers):
    for name in ('bias', 'kernel'):
      _set_from_leaf(params, reader, f'{path}/layers/{index}/{name}')


def _convert_item_embeddings(params: ArrayTree, reader: LeafReader) -> None:
  modules = params['network'].get('_embed_module', {}).get('_embedding_modules', {})
  for index in _numeric_keys(modules):
    _convert_mlp(params, reader, f'network/_embed_module/_embedding_modules/{index}/_mlp')


def _convert_opponent_pooling(params: ArrayTree, reader: LeafReader) -> None:
  preprocessor = params['network'].get('_input_preprocessor', {})
  if not preprocessor:
    return
  _convert_mlp(params, reader, 'network/_input_preprocessor/_opp_enc')
  context = '_process_set_context' if '_process_set_context' in preprocessor else '_query'
  _convert_mlp(params, reader, f'network/_input_preprocessor/{context}')


def convert_policy_params(policy: policies.Policy, tf_policy_state: tp.Any) -> dict:
  """Convert every TF policy leaf with shape and traversal checks."""
  params = jax_utils.get_module_state(policy)
  reader = LeafReader(tf_policy_state)
  _convert_opponent_pooling(params, reader)
  _convert_autoregressive_head(params, reader)
  _convert_item_embeddings(params, reader)
  _convert_network(params, reader, {'name': 'tx_like'})
  _skip_legacy_policy_value_readout(reader, {'tx_like': {'hidden_size': policy.network.output_size}})
  reader.finish()
  return params


def convert_value_function_params(value_function, tf_value_state: tp.Any) -> dict:
  """Preserve the separate TF value network, including item and team embeddings."""
  params = jax_utils.get_module_state(value_function)
  reader = LeafReader(tf_value_state)
  _convert_item_embeddings(params, reader)
  _convert_opponent_pooling(params, reader)
  _convert_network(params, reader, {'name': 'tx_like'})
  _set_from_leaf(params, reader, 'value_head/bias')
  _set_from_leaf(params, reader, 'value_head/kernel')
  reader.finish()
  return params


def _dtype_from_name(name: str):
  normalized = str(name).lower()
  if normalized in ('float32', 'fp32', 'f32'):
    return jnp.float32
  if normalized in ('float16', 'fp16', 'f16'):
    return jnp.float16
  if normalized in ('bfloat16', 'bf16'):
    return jnp.bfloat16
  raise ValueError(f'Unsupported JAX policy dtype: {name}')


def cast_floating_state(state: dict, dtype_name: str) -> dict:
  dtype = _dtype_from_name(dtype_name)
  if dtype == jnp.float32:
    return state

  def cast_leaf(value):
    array = np.asarray(value)
    if array.dtype.kind == 'f':
      return jnp.asarray(array, dtype=dtype)
    return value

  return jax.tree.map(cast_leaf, state)


def load_policy_from_tf_state(
    state: dict,
    *,
    param_dtype: str = 'float32',
) -> policies.Policy:
  policy = policy_from_tf_config(state['config'])
  policy_state = state['state']['policy']
  if isinstance(policy_state, dict):
    params = policy_state
  else:
    params = convert_policy_params(policy, policy_state)
  params = cast_floating_state(params, param_dtype)
  jax_utils.set_module_state(policy, params)
  return policy
