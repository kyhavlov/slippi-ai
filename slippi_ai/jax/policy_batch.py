"""Vectorized inference for checkpoints with the same policy architecture."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.policies import Platform


class PolicyBatch(nnx.Module):
  """Each checkpoint controls an equally sized, contiguous block of players."""

  def __init__(self, policies):
    if not policies:
      raise ValueError('A policy batch must contain at least one checkpoint')
    splits = [nnx.split(policy) for policy in policies]
    graph = splits[0][0]
    if any(g != graph for g, _ in splits[1:]):
      raise ValueError('Batched policies must have identical architectures')
    self.models = nnx.merge(graph, jax.tree.map(
        lambda *xs: jnp.stack(xs), *(state for _, state in splits)))
    self.template = policies[0]
    self.count = len(policies)

  @property
  def platform(self):
    return Platform.JAX

  @property
  def network(self):
    return self.template.network

  @property
  def controller_head(self):
    return self.template.controller_head

  @property
  def delay(self):
    return self.template.delay

  @property
  def frame_skip(self):
    return self.template.frame_skip

  @property
  def teammate_name_conditioning(self):
    return self.template.teammate_name_conditioning

  def initial_state(self, batch_size, rngs=None):
    if batch_size % self.count:
      raise ValueError('Player batch must divide evenly across checkpoint blocks')
    return self.template.initial_state(batch_size, rngs)

  def sample(self, rngs, state_action, initial_state, is_resetting, **kwargs):
    def group(x):
      return x.reshape((self.count, -1, *x.shape[1:]))

    graph, states = nnx.split(self.models)
    rng_graph, rng_states = nnx.split(rngs.fork(split=self.count))

    def sample_one(state, rng_state, inputs, hidden, reset):
      policy = nnx.merge(graph, state)
      rng = nnx.merge(rng_graph, rng_state)
      return policy.sample(rng, inputs, hidden, reset, **kwargs)

    outputs = jax.vmap(sample_one)(states, rng_states,
                                  jax.tree.map(group, state_action),
                                  jax.tree.map(group, initial_state), group(is_resetting))
    return jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), outputs)


class ActivePolicyBatch(PolicyBatch):
  """Keep recurrent/delay buffers fixed while forwarding only live player rows."""

  def __init__(self, policies, batch_size):
    super().__init__(policies)
    if batch_size % self.count:
      raise ValueError('Player batch must divide evenly across checkpoint blocks')
    self.width = batch_size // self.count
    self.indices = nnx.Variable(jnp.arange(batch_size).reshape(self.count, self.width))
    self.block_ids = nnx.Variable(jnp.arange(self.count))

  def set_active(self, active):
    active = np.asarray(active, dtype=bool).reshape(self.count, self.width)
    blocks = np.flatnonzero(active.any(axis=1))
    if not len(blocks):
      return 0
    # Bucket both axes so retiring individual games does not recompile every shape.
    block_capacity = min(self.count, 1 << (len(blocks) - 1).bit_length())
    blocks = np.pad(blocks, (0, block_capacity-len(blocks)), constant_values=blocks[-1])
    count = int(active[blocks].sum(axis=1).max())
    capacity = min(self.width, 1 << (count - 1).bit_length())
    indices = []
    for block in blocks:
      live = np.flatnonzero(active[block]) + block * self.width
      indices.append(np.pad(live, (0, capacity-len(live)), constant_values=live[-1]))
    self.indices.set_value(jnp.asarray(np.array(indices)))
    self.block_ids.set_value(jnp.asarray(blocks))
    return len(blocks) * capacity

  def sample(self, rngs, state_action, initial_state, is_resetting, **kwargs):
    indices = self.indices[...]
    graph, states = nnx.split(self.models)
    states = jax.tree.map(lambda x: x[self.block_ids[...]], states)
    # Stable lane keys make packing independent of which other games finished.
    base_key = rngs()
    keys = jax.vmap(jax.vmap(lambda i: jax.random.fold_in(base_key, i)))(indices)

    def sample_one(state, inputs, hidden, reset, lane_keys):
      policy = nnx.merge(graph, state)
      features, hidden = policy.network.step_with_reset(inputs, reset, hidden)
      outputs = jax.vmap(lambda key, feature, previous: policy.controller_head.sample(
          nnx.Rngs(key), feature, previous, **kwargs))(lane_keys, features, inputs.action)
      return outputs, hidden

    outputs, hidden = jax.vmap(sample_one)(states,
        jax.tree.map(lambda x: x[indices], state_action),
        jax.tree.map(lambda x: x[indices], initial_state), is_resetting[indices], keys)
    flat = indices.reshape(-1)
    scatter = lambda x: jnp.zeros((is_resetting.shape[0], *x.shape[2:]), x.dtype).at[flat].set(
        x.reshape((-1, *x.shape[2:])))
    outputs = jax.tree.map(scatter, outputs)
    hidden = jax.tree.map(lambda old, new: old.at[flat].set(new.reshape((-1, *new.shape[2:]))),
                          initial_state, hidden)
    return outputs, hidden
