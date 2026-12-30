import abc
import copy
import logging
import operator
import typing as tp

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.jax.experimental import return_conditioning

from slippi_ai.policy_types import (
    SampleOutputs,
    DistanceOutputs,
    ControllerType,
)
from slippi_ai import policy_types

from slippi_ai.jax import embed, jax_utils, networks
from slippi_ai.types import Controller

Array = jax.Array
T = tp.TypeVar('T')


class ControllerHead(nnx.Module, policy_types.ControllerHead[ControllerType]):

  @abc.abstractmethod
  def sample(
      self,
      rngs: nnx.Rngs | nnx.RngStream,
      inputs: Array,
      prev_controller_state: ControllerType,
      temperature: tp.Optional[float] = None,
  ) -> SampleOutputs[ControllerType]:
    """Sample a controller state given input features and previous state."""

  @abc.abstractmethod
  def distance(
      self,
      inputs: Array,
      prev_controller_state: ControllerType,
      target_controller_state: ControllerType,
  ) -> DistanceOutputs[ControllerType]:
    """A struct of distances (generally, negative log probs)."""

  def logits(
      self,
      inputs: Array,
      prev_controller_state: ControllerType,
      target_controller_state: ControllerType,
  ) -> ControllerType:
    return self.distance(
        inputs, prev_controller_state, target_controller_state).logits

  @classmethod
  @abc.abstractmethod
  def default_config(cls) -> dict[str, tp.Any]:
    """Returns the default config for this ControllerHead."""

  @classmethod
  def construct(cls, **kwargs) -> tp.Self:
    """Constructs a ControllerHead from config."""
    return cls(**kwargs)

  @property
  @abc.abstractmethod
  def controller_embedding(self) -> embed.Embedding[Controller, ControllerType]:
    """Determines how controllers are embedded (e.g. discretized)."""

  def dummy_controller(self, shape: tp.Sequence[int]) -> ControllerType:
    return self.controller_embedding.dummy(shape)

  def dummy_sample_outputs(self, shape: tp.Sequence[int]) -> SampleOutputs[ControllerType]:
    return SampleOutputs(
        controller_state=self.dummy_controller(shape),
        logits=self.controller_embedding.dummy_embedding(shape),
    )

  def decode_controller(self, controller_state: ControllerType) -> Controller:
    return self.controller_embedding.decode(controller_state)


class Independent(ControllerHead[ControllerType]):
  """Models each component of the controller independently."""

  @classmethod
  def default_config(cls):
    return {}

  def __init__(
      self,
      rngs: nnx.Rngs,
      input_size: int,
      embed_controller: embed.Embedding[Controller, ControllerType],
  ):
    self.embed_controller = embed_controller
    self.to_controller_input = nnx.Linear(
        input_size, self.embed_controller.size, rngs=rngs)

  @property
  def controller_embedding(self) -> embed.Embedding[Controller, ControllerType]:
    return self.embed_controller

  def controller_prediction(self, inputs, prev_controller_state) -> ControllerType:
    controller_prediction = self.to_controller_input(inputs)

    # TODO: come up with a better way to do this that generalizes nicely across
    # Independent and AutoRegressive ControllerHeads.
    embed_struct = self.embed_controller.map(lambda e: e)
    embed_sizes = [e.size for e in self.embed_controller.flatten(embed_struct)]
    # Use numpy for split indices to avoid tracing issues with JIT
    split_indices = np.cumsum(embed_sizes[:-1]).tolist()
    leaf_logits = jnp.split(controller_prediction, split_indices, axis=-1)
    return self.embed_controller.unflatten(iter(leaf_logits))

  def sample(self, rngs, inputs, prev_controller_state, temperature=None):
    logits = self.controller_prediction(inputs, prev_controller_state)

    sample = self.embed_controller.map(
        lambda e, l: e.sample(rngs(), l, temperature=temperature), logits)
    return SampleOutputs(controller_state=sample, logits=logits)

  def distance(self, inputs, prev_controller_state, target_controller_state):
    logits = self.controller_prediction(inputs, prev_controller_state)
    distance = self.embed_controller.map(
        lambda e, l, t: e.distance(l, t), logits, target_controller_state)
    return DistanceOutputs(distance=distance, logits=logits)

  def logits(self, inputs, prev_controller_state, target_controller_state):
    del target_controller_state
    return self.controller_prediction(inputs, prev_controller_state)


class AutoRegressiveComponent(nnx.Module):
  """Autoregressive residual component."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      embedder: embed.Embedding,
      residual_size: int,
      depth: int = 0,
  ):
    self.embedder = embedder

    # Build encoder MLP
    self._encoder = jax_utils.MLP(
        rngs,
        input_size=residual_size + embedder.size,
        features=[residual_size] * depth + [embedder.distribution_size()],
        activation=nnx.relu,
        activate_final=False,
    )

    # The decoder doesn't need depth, because a single Linear decoding a one-hot
    # has full expressive power over the output
    self.decoder = nnx.Linear(
        embedder.size, residual_size,
        kernel_init=nnx.initializers.zeros_init(),
        rngs=rngs)

  def sample(
      self,
      rng: jax.Array,
      residual: Array,
      prev_raw: Array,
      **kwargs,
  ) -> tp.Tuple[Array, SampleOutputs]:
    # Directly connect from the same component at time t-1
    prev_embedding = self.embedder(prev_raw).astype(residual.dtype)
    input_ = jnp.concatenate([residual, prev_embedding], axis=-1)
    # Project down to the size desired by the component
    logits = self._encoder(input_)
    # Sample the component
    sample = self.embedder.sample(rng, logits, **kwargs)
    # Condition future components on the current sample
    residual = residual + self._decoder_update(sample)
    return residual, SampleOutputs(controller_state=sample, logits=logits)

  def _decoder_update(self, sample: Array) -> Array:
    # A row gather's fp16 scatter gradient serializes and loses precision
    # when thousands of frames choose the same controller value.
    sample_embedding = self.embedder(sample).astype(jax_utils.module_dtype(self.decoder))
    return self.decoder(sample_embedding)

  def distance(
      self,
      residual: Array,
      prev_raw: Array,
      target_raw: Array,
  ) -> tp.Tuple[Array, DistanceOutputs]:
    # Directly connect from the same component at time t-1
    prev_embedding = self.embedder(prev_raw).astype(residual.dtype)
    input_ = jnp.concatenate([residual, prev_embedding], axis=-1)
    # Project down to the size desired by the component
    logits = self._encoder(input_)
    # Compute the distance between prediction and target
    distance = self.embedder.distance(logits, target_raw)
    # Auto-regress using the target (aka teacher forcing)
    residual = residual + self._decoder_update(target_raw)
    return residual, DistanceOutputs(distance=distance, logits=logits)

  def logits(
      self,
      residual: Array,
      prev_raw: Array,
      target_raw: Array,
  ) -> tp.Tuple[Array, Array]:
    prev_embedding = self.embedder(prev_raw).astype(residual.dtype)
    input_ = jnp.concatenate([residual, prev_embedding], axis=-1)
    logits = self._encoder(input_)
    residual = residual + self._decoder_update(target_raw)
    return residual, logits


class AutoRegressive(ControllerHead[ControllerType]):
  """Samples components sequentially conditioned on past samples."""

  @classmethod
  def default_config(cls):
    return dict(
        residual_size=128,
        component_depth=0,
        remat=False,
    )

  def __init__(
      self,
      rngs: nnx.Rngs,
      input_size: int,
      embed_controller: embed.Embedding[Controller, ControllerType],
      residual_size: int,
      component_depth: int,
      remat: bool = False,
  ):
    self.embed_controller = embed_controller
    self.to_residual = nnx.Linear(input_size, residual_size, rngs=rngs)
    self.embed_struct = self.embed_controller.map(lambda e: e)
    self.embed_flat = list(self.embed_controller.flatten(self.embed_struct))
    self.remat = remat
    self.res_blocks = nnx.List([
        AutoRegressiveComponent(
            rngs, e,
            residual_size=residual_size, depth=component_depth)
        for e in self.embed_flat
    ])

  @property
  def controller_embedding(self) -> embed.Embedding[Controller, ControllerType]:
    return self.embed_controller

  def sample(
      self,
      rngs: nnx.Rngs | nnx.RngStream,
      inputs, prev_controller_state, temperature=None):
    residual = self.to_residual(inputs)
    prev_controller_flat = list(self.embed_controller.flatten(prev_controller_state))

    sample_outputs: list[SampleOutputs] = []
    for res_block, prev in zip(self.res_blocks, prev_controller_flat):
      sample_fn = jax_utils.remat_method(res_block.sample) if self.remat else res_block.sample
      residual, sample = sample_fn(
          rngs(), residual, prev, temperature=temperature)
      sample_outputs.append(sample)

    samples, logits = zip(*sample_outputs)
    return SampleOutputs(
        controller_state=self.embed_controller.unflatten(iter(samples)),
        logits=self.embed_controller.unflatten(iter(logits)),
    )

  def distance(self, inputs, prev_controller_state, target_controller_state):
    residual = self.to_residual(inputs)
    prev_controller_flat = list(self.embed_controller.flatten(prev_controller_state))
    target_controller_flat = list(self.embed_controller.flatten(target_controller_state))

    distance_outputs: list[DistanceOutputs] = []
    for res_block, prev, target in zip(
        self.res_blocks, prev_controller_flat, target_controller_flat):
      distance_fn = jax_utils.remat_method(res_block.distance) if self.remat else res_block.distance
      residual, distance = distance_fn(residual, prev, target)
      distance_outputs.append(distance)

    distances, logits = zip(*distance_outputs)
    return DistanceOutputs(
        distance=self.embed_controller.unflatten(iter(distances)),
        logits=self.embed_controller.unflatten(iter(logits)),
    )

  def logits(self, inputs, prev_controller_state, target_controller_state):
    residual = self.to_residual(inputs)
    prev_controller_flat = list(self.embed_controller.flatten(prev_controller_state))
    target_controller_flat = list(self.embed_controller.flatten(target_controller_state))

    logits = []
    for res_block, prev, target in zip(
        self.res_blocks, prev_controller_flat, target_controller_flat):
      logits_fn = jax_utils.remat_method(res_block.logits) if self.remat else res_block.logits
      residual, component_logits = logits_fn(residual, prev, target)
      logits.append(component_logits)

    return self.embed_controller.unflatten(iter(logits))

NetworkState = tuple[Array, networks.RecurrentState]

class FrameSkipAutoRegressiveEncoder(nnx.Module):

  def __init__(
      self,
      rngs: nnx.Rngs,
      input_size: int,
      network_config: dict,
  ):
    self.network = networks.construct_network(rngs, input_size, **network_config)

  def __call__(self, inputs: Array, modulation=None) -> NetworkState:
    batch_shape = inputs.shape[:-1]
    state = self.network.initial_state(batch_shape, rngs=nnx.Rngs(0))
    state = networks.cast_floating_tree(state, inputs.dtype)
    return return_conditioning.decoder_step(self.network, inputs, state, modulation)

class FrameSkipAutoRegressiveComponent(nnx.Module):

  def __init__(
      self,
      rngs: nnx.Rngs,
      embedder: embed.Embedding,
      network_config: dict,
  ):
    self.embedder = embedder

    self.network = networks.construct_network(rngs, embedder.size, **network_config)
    self.encoder = nnx.Linear(
        self.network.output_size + embedder.size, embedder.distribution_size(),
        rngs=rngs)

  def sample(
      self,
      rng: jax.Array,
      residual: NetworkState,
      prev_raw: Array,
      modulation=None,
      scripted=None,
      **kwargs,
  ) -> tp.Tuple[NetworkState, SampleOutputs]:
    output, state = residual
    # Directly connect from the same component at time t-1
    prev_embedding = self.embedder(prev_raw).astype(output.dtype)
    input_ = jnp.concatenate([output, prev_embedding], axis=-1)
    # Project down to the size desired by the component
    logits = self.encoder(input_)
    # Sample the component
    sample = self.embedder.sample(rng, logits, **kwargs)
    if scripted is not None:
      # Feed the actual prefix through the decoder before sampling
      # later components and live slots of this same action chunk.
      sample = jnp.where(scripted[1], scripted[0], sample)
    # Condition future components on the current sample
    sample_embedding = self.embedder(sample).astype(output.dtype)
    residual = return_conditioning.decoder_step(self.network, sample_embedding, state, modulation)
    return residual, SampleOutputs(controller_state=sample, logits=logits)

  def distance(
      self,
      residual: NetworkState,
      prev_raw: Array,
      target_raw: Array,
      modulation=None,
  ) -> tp.Tuple[NetworkState, DistanceOutputs]:
    output, state = residual
    # Directly connect from the same component at time t-1
    prev_embedding = self.embedder(prev_raw).astype(output.dtype)
    input_ = jnp.concatenate([output, prev_embedding], axis=-1)
    # Project down to the size desired by the component
    logits = self.encoder(input_)
    # Compute the distance between prediction and target
    distance = self.embedder.distance(logits, target_raw)
    # Auto-regress using the target (aka teacher forcing)
    target_embedding = self.embedder(target_raw).astype(output.dtype)
    residual = return_conditioning.decoder_step(self.network, target_embedding, state, modulation)
    return residual, DistanceOutputs(distance=distance, logits=logits)


class FrameSkipAutoRegressive(ControllerHead[ControllerType]):
  """Samples components sequentially conditioned on past samples."""

  @classmethod
  def default_config(cls):
    network_config = networks.default_config()
    del network_config['embed']  # no embed module
    network_config['name'] = 'lstm'

    return dict(
        component=network_config,
        shared=True,
    )

  def __init__(
      self,
      rngs: nnx.Rngs,
      input_size: int,
      frame_skip: int,
      embed_controller: embed.Embedding[Controller, ControllerType],
      component: dict,
      remat: bool = False,
      shared: bool = True,
  ):
    self.embed_controller = embed_controller
    self.encoder = FrameSkipAutoRegressiveEncoder(rngs, input_size, component)
    self.embed_struct = self.embed_controller.map(lambda e: e)
    self.embed_flat = list(self.embed_controller.flatten(self.embed_struct))

    # Remat used to be part of the config, but it should instead be set at
    # runtime (i.e. post-initialization).
    if remat:
      logging.warning('Setting remat in the AutoRegressiveControllerHead config is deprecated, ignoring.')
    self.remat = False

    def build_res_blocks():
      return nnx.List([
          FrameSkipAutoRegressiveComponent(
              rngs, e,
              network_config=component)
          for e in self.embed_flat
      ])

    if not shared:
      if frame_skip != 1:
        raise NotImplementedError('Non-shared autoregressive controller heads are no longer supported.')
      # With frame_skip == 1 shared and non-shared heads are identical.
      logging.warning('shared=False is deprecated for autoregressive controller heads.')

    # Store as a list for compatibility with old checkpoints.
    res_blocks = [build_res_blocks()]
    self.res_blocks = nnx.List(res_blocks)
    self.return_conditioner = None

  def enable_return_conditioning(self, rngs):
    decoder_networks = [self.encoder.network, *(block.network for block in self.res_blocks[0])]
    self.return_conditioner = nnx.data(return_conditioning.ReturnConditioner(decoder_networks, rngs))

  def _return_modulation(self, condition):
    if condition is None:
      return (None,) * (1 + len(self.res_blocks[0]))
    return self.return_conditioner(*condition)

  @property
  def controller_embedding(self) -> embed.Embedding[Controller, ControllerType]:
    return self.embed_controller

  def sample(
      self,
      rngs: nnx.Rngs | nnx.RngStream,
      inputs: Array,
      prev_controller_state: list[ControllerType],
      temperature: tp.Optional[float] = None,
      condition=None,
      scripted=None,
  ) -> list[SampleOutputs[ControllerType]]:
    initial_modulation, *modulations = self._return_modulation(condition)
    residual = self.encoder(inputs, initial_modulation)

    def single_action_sample(
        i: int,
        res_blocks: tp.Iterable[FrameSkipAutoRegressiveComponent],
        rngs: nnx.Rngs | nnx.RngStream,
        prev_controller: ControllerType,
        residual: NetworkState,
    ):
      prev_controller_flat = list(self.embed_controller.flatten(prev_controller))
      component_outputs: list[SampleOutputs] = []
      components = zip(res_blocks, prev_controller_flat, modulations)
      for k, (res_block, prev, modulation) in enumerate(components):
        override = None if scripted is None else (controls[k][i], scripted[1][i])
        residual, sample = res_block.sample(
            rngs(), residual, prev, modulation, temperature=temperature, scripted=override)
        component_outputs.append(sample)

      samples, logits = zip(*component_outputs)
      return SampleOutputs(
          controller_state=self.embed_controller.unflatten(iter(samples)),
          logits=self.embed_controller.unflatten(iter(logits)),
      ), residual

    # A python loop rather than nnx.scan, so that each frame's sampling is
    # traced separately; ONNX export relies on this to give every frame its
    # own noise. Slicing the forked rngs gives the same keys as scanning over
    # them would.
    rngs_graphdef, rngs_state = nnx.split(
        rngs.fork(split=len(prev_controller_state)))

    outputs: list[SampleOutputs[ControllerType]] = []
    if scripted is not None:
      controls = list(self.embed_controller.flatten(scripted[0]))
    for i, prev_controller in enumerate(prev_controller_state):
      frame_rngs = nnx.merge(
          rngs_graphdef, jax.tree.map(operator.itemgetter(i), rngs_state))
      output, residual = single_action_sample(
          i, self.res_blocks[0], frame_rngs, prev_controller, residual)
      outputs.append(output)

    return outputs

  def _distance_outputs(
      self,
      inputs: Array,
      prev_controller_state: list[ControllerType],
      target_controller_state: list[ControllerType],
      output_fn: tp.Callable[[DistanceOutputs[ControllerType]], T],
      condition=None,
  ) -> list[T]:
    initial_modulation, *modulations = self._return_modulation(condition)
    if self.remat:
      residual = jax.remat(self.encoder)(inputs, initial_modulation)
    else:
      residual = self.encoder(inputs, initial_modulation)

    stack = lambda *xs: jnp.stack(xs, axis=0)
    stacked_prev_controller_state = jax.tree.map(stack, *prev_controller_state)
    stacked_target_controller_state = jax.tree.map(stack, *target_controller_state)

    def single_action_distance(
        res_blocks: tp.Iterable[FrameSkipAutoRegressiveComponent],
        prev_controller: ControllerType,
        target_controller: ControllerType,
        residual: NetworkState,
    ):
      prev_controller_flat = list(self.embed_controller.flatten(prev_controller))
      target_controller_flat = list(self.embed_controller.flatten(target_controller))

      component_distances: list[DistanceOutputs] = []
      for res_block, prev, target, modulation in zip(
          res_blocks, prev_controller_flat, target_controller_flat, modulations):
        residual, distance = res_block.distance(residual, prev, target, modulation)
        component_distances.append(distance)

      distances, logits = zip(*component_distances)
      distance_outputs = DistanceOutputs(
          distance=self.embed_controller.unflatten(iter(distances)),
          logits=self.embed_controller.unflatten(iter(logits)),
      )
      return output_fn(distance_outputs), residual

    if self.remat:
      single_action_distance = nnx.remat(single_action_distance)

    stacked_outputs, _ = nnx.scan(
        single_action_distance,
        in_axes=(None, 0, 0, nnx.Carry), out_axes=(0, nnx.Carry))(
        self.res_blocks[0], stacked_prev_controller_state,
        stacked_target_controller_state, residual)

    return [jax.tree.map(lambda x: x[i], stacked_outputs)
            for i in range(len(prev_controller_state))]

  def distance_outputs(
      self,
      inputs: Array,
      prev_controller_state: list[ControllerType],
      target_controller_state: list[ControllerType],
      condition=None,
  ) -> list[DistanceOutputs[ControllerType]]:
    return self._distance_outputs(
        inputs, prev_controller_state, target_controller_state, lambda do: do, condition)

  def distance(
      self,
      inputs: Array,
      prev_controller_state: list[ControllerType],
      target_controller_state: list[ControllerType],
  ) -> list[Array]:
    return self._distance_outputs(
        inputs, prev_controller_state, target_controller_state,
        lambda do: jax_utils.add_n(self.controller_embedding.flatten(do.distance)))


CONSTRUCTORS: dict[str, type[ControllerHead]] = dict(
    independent=Independent,
    autoregressive=AutoRegressive,
)

DEFAULT_CONFIG: dict[str, tp.Any] = dict({k: c.default_config() for k, c in CONSTRUCTORS.items()})
DEFAULT_CONFIG['autoregressive'].update(FrameSkipAutoRegressive.default_config())
DEFAULT_CONFIG.update(name='independent')

def default_config() -> dict:
  return copy.deepcopy(DEFAULT_CONFIG)

def construct(
    rngs: nnx.Rngs,
    input_size: int,
    embed_controller: embed.Embedding[Controller, ControllerType],
    name: str,
    frame_skip: int = 1,
    **config,
) -> ControllerHead[ControllerType]:
  """Construct a controller head from config.

  Args:
    rngs: Random number generators for initialization.
    input_size: Size of the input features from the network.
    embed_controller: Controller embedding to use.
    name: Name of the controller head type ('independent' or 'autoregressive').
    **config: Controller head-specific config dicts keyed by name.

  Returns:
    Constructed controller head.
  """
  options = dict(config[name])
  if name == 'autoregressive':
    if frame_skip > 1:
      options.pop('residual_size', None)
      options.pop('component_depth', None)
      return FrameSkipAutoRegressive(
          rngs, input_size, frame_skip, embed_controller, **options)
    # Existing launches and checkpoints use this name for the residual head.
    options.pop('component', None)
    options.pop('shared', None)
  return CONSTRUCTORS[name].construct(
      rngs=rngs, input_size=input_size, embed_controller=embed_controller, **options)
