import abc
import copy
import logging
import math
from typing import Any, Callable, Optional, Tuple
import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
import tree

from slippi_ai.jax import jax_utils, lstm_training
from slippi_ai.jax.experimental import team_adapters, team_features
from slippi_ai.jax import embed as embed_lib
from slippi_ai.jax import opponent_pooling as opponent_pooling_lib
from slippi_ai.data import StateAction
from slippi_ai.types import Action
from slippi_ai.types import Controller, Game, Player, Nana, Item, S

Array = jax.Array

Rank = tuple[int, ...]

RecurrentState = Any
ArrayTree = tree.StructureKV[str, Array]
Inputs = ArrayTree
Outputs = ArrayTree

def where_pytree(cond: Array, x, y):
  """Like jnp.where but broadcasts cond over pytree leaves."""
  return jax.tree.map(lambda a, b: jax_utils.where(cond, a, b), x, y)


def cast_floating_tree(value, dtype):
  if dtype is None:
    return value
  return jax.tree.map(
      lambda x: x.astype(dtype)
      if hasattr(x, 'dtype') and jnp.issubdtype(x.dtype, jnp.floating)
      else x,
      value)


def first_floating_dtype(value):
  for leaf in jax.tree.leaves(value):
    if hasattr(leaf, 'dtype') and jnp.issubdtype(leaf.dtype, jnp.floating):
      return leaf.dtype
  return None


InputTree = tp.TypeVar('InputTree', bound=Inputs)
OutputTree = tp.TypeVar('OutputTree', bound=Outputs)
OutputTree2 = tp.TypeVar('OutputTree2', bound=Outputs)

Shape = int | tp.Sequence[int]

class Network(nnx.Module, abc.ABC, tp.Generic[InputTree, OutputTree]):

  @property
  @abc.abstractmethod
  def output_size(self) -> int:
    '''Returns the output size of the network.'''

  @abc.abstractmethod
  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs) -> RecurrentState:
    '''Returns the initial state for a batch of size batch_size.'''

  def step(
      self,
      inputs: InputTree,
      prev_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    '''Step without reset.

    Arguments:
      inputs: (batch_size, x_dim)
      prev_state: (batch, state_dim)

    Returns a tuple (outputs, final_state)
      outputs: (batch, out_dim)
      final_state: (batch, state_dim)
    '''
    raise NotImplementedError()

  def step_with_reset(
      self,
      inputs: InputTree,
      reset: Array,
      prev_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    batch_size = reset.shape
    rngs = nnx.Rngs(0)  # TODO: pass rngs properly
    initial_state = where_pytree(
        reset, self.initial_state(batch_size, rngs), prev_state)
    return self.step(inputs, initial_state)

  def _step_with_reset(
      self,
      inputs_and_reset: tuple[InputTree, Array],
      prev_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    """Used for unroll/scan."""
    inputs, reset = inputs_and_reset
    return self.step_with_reset(inputs, reset, prev_state)

  def unroll(
      self,
      inputs: InputTree,
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    '''
    Arguments:
      inputs: (time, batch, x_dim)
      reset: (time, batch)
      initial_state: (batch, state_dim)

    Returns a tuple (outputs, final_state)
      outputs: (time, batch, out_dim)
      final_state: (batch, state_dim)
    '''
    return jax_utils.dynamic_rnn(
        self._step_with_reset, (inputs, reset), initial_state)

  def scan(
      self,
      inputs: InputTree,
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    '''Like unroll but also returns intermediate hidden states.

    Arguments:
      inputs: (time, batch, x_dim)
      reset: (time, batch)
      initial_state: (batch, state_dim)

    Returns a tuple (outputs, hidden_states)
      outputs: (time, batch, out_dim)
      hidden_states: (time, batch, state_dim)
    '''
    return jax_utils.scan_rnn(
        self._step_with_reset, (inputs, reset), initial_state)

  def append(self, other: 'Network[OutputTree, OutputTree2]') -> 'Network[InputTree, OutputTree2]':
    """Appends another network to this one."""
    return Compose(self, other)


class BuildableNetwork(Network[InputTree, OutputTree], abc.ABC):
  """A Network that can be constructed from a config dict."""

  @classmethod
  def name(cls) -> str:
    return cls.__name__

  @classmethod
  def from_config(
      cls,
      rngs: nnx.Rngs,
      input_size: int,
      **config,
  ) -> tp.Self:
    '''Constructs the Network from the given config.'''
    return cls(rngs=rngs, input_size=input_size, **config)

  @classmethod
  @abc.abstractmethod
  def default_config(cls) -> dict[str, tp.Any]:
    '''Returns the default config for this Network.'''

class MLP(BuildableNetwork[Array, Array]):

  @classmethod
  def name(cls) -> str:
    return 'mlp'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
      depth=2,
      width=128,
    )

  def __init__(
      self,
      rngs: nnx.Rngs,
      input_size: int,
      depth: int,
      width: int,
      activation: tp.Callable[[Array], Array] = nnx.relu,
      activation_final: bool = False,
  ):
    self._width = width
    self._mlp = jax_utils.MLP(
        rngs=rngs,
        input_size=input_size,
        features=[width] * depth,
        activation=activation,
        activate_final=activation_final,
    )
    self._output_size = width if depth > 0 else input_size

  @property
  def output_size(self) -> int:
    return self._output_size

  def initial_state(self, batch_size, rngs):
    return ()

  def step(self, inputs, prev_state):
    del prev_state
    return self._mlp(inputs), ()

  def unroll(self, inputs, reset, initial_state):
    del reset, initial_state
    return self._mlp(inputs), ()

class RecurrentWrapper(Network[Array, Array]):
  """Wraps an RNN cell as a Network."""

  def __init__(
      self,
      core: nnx.RNNCellBase,
      input_size: int,
      output_size: int,
      remat: bool = False,
  ):
    self._core = core
    self.input_size = input_size
    self._output_size = output_size
    self._remat = remat

  @property
  def output_size(self) -> int:
    return self._output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    if isinstance(batch_size, int):
      batch_shape = (batch_size,)
    else:
      batch_shape = tuple(batch_size)
    input_shape = batch_shape + (self.input_size,)
    state = self._core.initialize_carry(input_shape, rngs)
    return cast_floating_tree(state, first_floating_dtype(nnx.state(self._core)))

  def step(self, inputs, prev_state):
    # flax's RNNCells have the arguments reversed
    state_dtype = first_floating_dtype(prev_state)
    core = self._core
    if self._remat:
      core = nnx.remat(self._core, prevent_cse=False)
    next_state, output = core(prev_state, inputs)
    output = cast_floating_tree(output, state_dtype)
    next_state = cast_floating_tree(next_state, state_dtype)
    return output, next_state

class FFWWrapper(Network[InputTree, OutputTree]):
  """Wraps a feedforward module as a Network.

  Assumes that the module can handle multiple batch dimensions.
  """

  def __init__(self, module: tp.Callable[[InputTree], OutputTree], output_size: int):
    self._module = module
    self._output_size = output_size

  @property
  def output_size(self) -> int:
    return self._output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del batch_size, rngs
    return ()

  def step(self, inputs, prev_state):
    del prev_state
    return self._module(inputs), ()

  def unroll(self, inputs, reset, initial_state):
    del reset, initial_state
    return self._module(inputs), ()

  def scan(self, inputs, reset, initial_state):
    del reset, initial_state
    return self._module(inputs), ()

class Linear(FFWWrapper[Array, Array]):
  """Linear layer as a Network."""

  def __init__(self, rngs: nnx.Rngs, in_features: int, out_features: int):
    linear = nnx.Linear(in_features, out_features, rngs=rngs)
    super().__init__(linear, output_size=out_features)


class LayerNorm(nnx.Module):
  """TensorFlow policy-compatible last-axis layer norm."""

  def __init__(self, residual_size: int, rngs: nnx.Rngs):
    del rngs
    self.scale = nnx.Param(jnp.ones((residual_size,), dtype=jnp.float32))
    self.bias = nnx.Param(jnp.zeros((residual_size,), dtype=jnp.float32))

  def __call__(self, inputs: Array) -> Array:
    values = inputs.astype(jnp.float32)
    centered = values - jnp.mean(values, axis=-1, keepdims=True)
    stddev = jnp.sqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True))
    return (centered / stddev * self.scale + self.bias).astype(inputs.dtype)

class Identity(Network[InputTree, InputTree]):
  """Identity network."""

  def __init__(
      self,
      output_size: Optional[int] = None,
      io_type: Optional[type[InputTree]] = None,
  ) -> None:
    del io_type
    self._output_size = output_size

  @property
  def output_size(self) -> int:
    if self._output_size is not None:
      return self._output_size

    raise NotImplementedError('Identity network has no fixed output size.')

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del batch_size, rngs
    return ()

  def step(self, inputs, prev_state):
    del prev_state
    return inputs, ()

  def unroll(self, inputs, reset, initial_state):
    del reset, initial_state
    return inputs, ()

  def scan(self, inputs, reset, initial_state):
    del reset, initial_state
    return inputs, ()

MidTree = tp.TypeVar('MidTree', bound=ArrayTree)

class Compose(Network[InputTree, OutputTree]):

  def __init__(
      self,
      first: Network[InputTree, MidTree],
      second: Network[MidTree, OutputTree],
  ):
    self._first = first
    self._second = second

  @property
  def output_size(self) -> int:
    return self._second.output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    first_state = self._first.initial_state(batch_size, rngs)
    second_state = self._second.initial_state(batch_size, rngs)
    return (first_state, second_state)

  def step(
      self,
      inputs: InputTree,
      prev_state: Tuple[RecurrentState, RecurrentState],
  ) -> Tuple[OutputTree, Tuple[RecurrentState, RecurrentState]]:
    first_state, second_state = prev_state
    mid_outputs, next_first_state = self._first.step(inputs, first_state)
    outputs, next_second_state = self._second.step(mid_outputs, second_state)
    return outputs, (next_first_state, next_second_state)

  def unroll(
      self,
      inputs: InputTree,
      reset: Array,
      initial_state: Tuple[RecurrentState, RecurrentState],
  ) -> Tuple[OutputTree, Tuple[RecurrentState, RecurrentState]]:
    first_state, second_state = initial_state
    mid_outputs, final_first_state = self._first.unroll(inputs, reset, first_state)
    outputs, final_second_state = self._second.unroll(mid_outputs, reset, second_state)
    return outputs, (final_first_state, final_second_state)

  def scan(
      self,
      inputs: InputTree,
      reset: Array,
      initial_state: Tuple[RecurrentState, RecurrentState],
  ) -> Tuple[OutputTree, Tuple[RecurrentState, RecurrentState]]:
    first_state, second_state = initial_state
    mid_outputs, hidden_first_state = self._first.scan(inputs, reset, first_state)
    outputs, hidden_second_state = self._second.scan(mid_outputs, reset, second_state)
    return outputs, (hidden_first_state, hidden_second_state)

class Sequential(Network[InputTree, InputTree]):

  def __init__(self, layers: tp.Sequence[Network[InputTree, InputTree]]):
    self._layers = nnx.List(layers)

  @property
  def output_size(self) -> int:
    return self._layers[-1].output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    return [layer.initial_state(batch_size, rngs) for layer in self._layers]

  def step(self, inputs, prev_state):
    next_states: list[RecurrentState] = []
    for layer, state in zip(self._layers, prev_state):
      inputs, next_state = layer.step(inputs, state)
      next_states.append(next_state)
    return inputs, next_states

  def unroll(self, inputs, reset, initial_state):
    final_states: list[RecurrentState] = []
    for layer, state in zip(self._layers, initial_state):
      inputs, final_state = layer.unroll(inputs, reset, state)
      final_states.append(final_state)
    return inputs, final_states

  def scan(self, inputs, reset, initial_state):
    hidden_states: list[RecurrentState] = []
    for layer, state in zip(self._layers, initial_state):
      inputs, hidden_state = layer.scan(inputs, reset, state)
      hidden_states.append(hidden_state)
    return inputs, hidden_states


class ResidualWrapper(Network[InputTree, InputTree]):

  def __init__(self, net: Network[InputTree, InputTree]):
    self._net = net

  @property
  def output_size(self) -> int:
    return self._net.output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    return self._net.initial_state(batch_size, rngs)

  def _combine(self, inputs: InputTree, outputs: InputTree) -> InputTree:
    return jax.tree.map(jnp.add, inputs, outputs)

  def step(self, inputs, prev_state):
    outputs, next_state = self._net.step(inputs, prev_state)
    return self._combine(inputs, outputs), next_state

  def unroll(self, inputs, reset, initial_state):
    outputs, final_state = self._net.unroll(inputs, reset, initial_state)
    return self._combine(inputs, outputs), final_state

  def scan(self, inputs, reset, initial_state):
    outputs, final_state = self._net.scan(inputs, reset, initial_state)
    return self._combine(inputs, outputs), final_state

class RematWrapper(Network[InputTree, OutputTree]):

  def __init__(self, net: Network[InputTree, OutputTree]):
    self._net = net

  @property
  def output_size(self) -> int:
    return self._net.output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    return self._net.initial_state(batch_size, rngs)

  # Note: we can't directly use jax.remat on self._net.step as it raises issues
  # with nnx stuff inside the method. We also have to use nnx.remat as a
  # decorator on the _unbound_ function rather than the method.

  @nnx.remat
  def step(self, inputs, prev_state):
    return self._net.step(inputs, prev_state)

  @nnx.remat
  def unroll(self, inputs, reset, initial_state):
    return self._net.unroll(inputs, reset, initial_state)

  @nnx.remat
  def scan(self, inputs, reset, initial_state):
    return self._net.scan(inputs, reset, initial_state)

class GRU(RecurrentWrapper, BuildableNetwork[Array, Array]):

  @classmethod
  def name(cls) -> str:
    return 'gru'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
      hidden_size=128,
    )

  def __init__(self, rngs: nnx.Rngs, input_size: int, hidden_size: int, remat: bool = False):
    super().__init__(
        nnx.GRUCell(
            in_features=input_size,
            hidden_features=hidden_size,
            rngs=rngs,
        ),
        input_size=input_size,
        output_size=hidden_size,
        remat=remat)

class LSTMCell(nnx.LSTMCell):
  """Combined gate matmuls with the existing per-gate checkpoint layout."""

  def project_input(self, inputs):
    kernel = jnp.concatenate([
        gate.kernel[...] for gate in (self.ii, self.if_, self.ig, self.io)], axis=-1)
    inputs, kernel = self.promote_dtype((inputs, kernel), dtype=self.dtype)
    return inputs @ kernel

  def recurrent_projection(self, hidden):
    gates = (self.hi, self.hf, self.hg, self.ho)
    kernel = jnp.concatenate([gate.kernel[...] for gate in gates], axis=-1)
    bias = jnp.concatenate([gate.bias[...] for gate in gates])
    return self.promote_dtype((hidden, kernel, bias), dtype=self.dtype)

  def step_projected(self, carry, projected):
    c, h = carry
    h, kernel, bias = self.recurrent_projection(h)
    # Same equations as nnx.OptimizedLSTMCell, without changing saved weights.
    new_c, new_h = lstm_training.update_cell(
        c, projected + (h @ kernel + bias), self.gate_fn, self.activation_fn)
    return (new_c, new_h), new_h

  def __call__(self, carry, inputs):
    return self.step_projected(carry, self.project_input(inputs))


class LSTM(RecurrentWrapper, BuildableNetwork[Array, Array]):
  @classmethod
  def name(cls) -> str:
    return 'lstm'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
      hidden_size=128,
    )

  def __init__(self, rngs: nnx.Rngs, input_size: int, hidden_size: int, remat: bool = False):
    super().__init__(
        LSTMCell(
            in_features=input_size,
            hidden_features=hidden_size,
            rngs=rngs,
        ),
        input_size=input_size,
        output_size=hidden_size,
        remat=remat)
    self.batch_weight_gradients = False

  def unroll(self, inputs, reset, initial_state):
    # Inputs are known for the whole training sequence. Project them in one
    # matmul; only the hidden-state projection belongs inside the recurrent loop.
    projected = self._core.project_input(inputs)
    fresh_state = self.initial_state(reset.shape[1:], nnx.Rngs(0))
    state_dtype = first_floating_dtype(initial_state)
    if self.batch_weight_gradients and not self._remat:
      _, kernel, bias = self._core.recurrent_projection(initial_state[1])
      if projected.dtype == kernel.dtype == state_dtype:
        return lstm_training.unroll(projected, reset, initial_state, fresh_state, kernel, bias)
    step = LSTMCell.step_projected
    if self._remat:
      step = nnx.remat(step, prevent_cse=False)

    @nnx.scan(in_axes=(None, nnx.Carry, 0), out_axes=(nnx.Carry, 0))
    def scan(core, carry, frame):
      values, resetting = frame
      carry = where_pytree(resetting, fresh_state, carry)
      return cast_floating_tree(step(core, carry, values), state_dtype)

    final_state, outputs = scan(self._core, initial_state, (projected, reset))
    return outputs, final_state


def enable_batched_lstm_gradients(*models: nnx.Module) -> None:
  for _, module in nnx.iter_graph(models):
    if isinstance(module, LSTM):
      module.batch_weight_gradients = True


class ResBlock(nnx.Module):

  def __init__(
      self,
      rngs: nnx.Rngs,
      residual_size: int,
      hidden_size: Optional[int] = None,
      activation: Callable[[Array], Array] = nnx.relu,
      layer_norm: str = 'tensorflow',
  ):
    if layer_norm == 'nnx':
      self.layernorm = nnx.LayerNorm(residual_size, rngs=rngs)
    elif layer_norm == 'tensorflow':
      self.layernorm = LayerNorm(residual_size, rngs=rngs)
    else:
      raise ValueError(f'Unknown layer norm type: {layer_norm}')
    self.linear1 = nnx.Linear(residual_size, hidden_size or residual_size, rngs=rngs)
    self.activation = activation
    # Initialize the output projection to zero so resnet starts as identity
    self.linear2 = nnx.Linear(
        hidden_size or residual_size, residual_size,
        kernel_init=nnx.initializers.zeros_init(),
        rngs=rngs)

  def __call__(self, residual: Array) -> Array:
    x = self.layernorm(residual)
    x = self.linear1(x)
    x = self.activation(x)
    x = self.linear2(x)
    return residual + x


class TransformerLike(Sequential, BuildableNetwork[Array, Array]):
  """Alternates recurrent and FFW layers."""

  @classmethod
  def name(cls) -> str:
    return 'tx_like'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
        hidden_size=128,
        num_layers=1,
        ffw_multiplier=4,
        recurrent_layer='lstm',
        activation='gelu',
        gelu_approximate=False,
        layer_norm='tensorflow',
    )

  def __init__(
      self,
      rngs: nnx.Rngs,
      input_size: int,
      hidden_size: int,
      num_layers: int,
      ffw_multiplier: int,
      recurrent_layer: str,
      activation: str,
      remat: bool = False,
      gelu_approximate: bool = False,
      layer_norm: str = 'tensorflow',
  ):
    self._hidden_size = hidden_size
    self._num_layers = num_layers
    self._ffw_multiplier = ffw_multiplier

    recurrent_constructor = dict(
        lstm=LSTM,
        gru=GRU,
    )[recurrent_layer]

    activation_fn = dict(
        relu=nnx.relu,
        gelu=lambda x: nnx.gelu(x, approximate=gelu_approximate),
        tanh=nnx.tanh,
    )[activation]

    layers: list[Network[Array, Array]] = []

    # We need to encode for the first residual
    encoder = nnx.Linear(input_size, hidden_size, rngs=rngs)
    layers.append(FFWWrapper(encoder, output_size=hidden_size))

    for _ in range(num_layers):
      recurrent = ResidualWrapper(
          recurrent_constructor(rngs, hidden_size, hidden_size))
      layers.append(recurrent)

      ffw_layer = ResBlock(
          rngs, hidden_size, hidden_size * ffw_multiplier,
          activation=activation_fn, layer_norm=layer_norm)
      layers.append(FFWWrapper(ffw_layer, output_size=hidden_size))

    if remat:
      layers = [RematWrapper(layer) for layer in layers]

    super().__init__(layers)


class StateActionNetwork(nnx.Module, abc.ABC, tp.Generic[Action]):
  """Like a network, but takes StateAction as input."""

  @property
  @abc.abstractmethod
  def output_size(self) -> int:
    """Returns the output size of the network."""

  @abc.abstractmethod
  def dummy(self, shape: S) -> StateAction[S, Action]:
    """Returns a dummy input of the given shape."""

  @abc.abstractmethod
  def encode(self, state_action: StateAction[S, Controller]) -> StateAction[S, Action]:
    """Encodes the state and action into a form suitable for the network."""

  @abc.abstractmethod
  def encode_game(self, game: Game[S]) -> Game[S]:
    """Like encode but only the gamestate.

    Useful for agents who already have encoded actions.
    Assumes that the controller_head's encoding matches that of the network.
    """

  @abc.abstractmethod
  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs) -> RecurrentState:
    pass

  @abc.abstractmethod
  def step(
      self,
      state_action: StateAction[S, Action],
      prev_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    pass

  def step_with_reset(
      self,
      state_action: StateAction[S, Action],
      reset: Array,
      prev_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    batch_size = reset.shape
    rngs = nnx.Rngs(0)  # TODO: pass rngs properly
    initial_state = where_pytree(
        reset, self.initial_state(batch_size, rngs), prev_state)
    return self.step(state_action, initial_state)

  def _step_with_reset(
      self,
      inputs: tuple[StateAction[S, Action], Array],
      prev_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    """Used for unroll/scan."""
    state_action, reset = inputs
    return self.step_with_reset(state_action, reset, prev_state)

  def unroll(
      self,
      state_action: StateAction[S, Action],
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    return jax_utils.dynamic_rnn(
        self._step_with_reset, (state_action, reset), initial_state)

  def scan(
      self,
      state_action: StateAction[S, Action],
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    return jax_utils.scan_rnn(
        self._step_with_reset, (state_action, reset), initial_state)

class EmbedModule(abc.ABC, tp.Generic[Action]):

  @property
  @abc.abstractmethod
  def output_size(self) -> int:
    """Returns the output size of the network."""

  @abc.abstractmethod
  def dummy(self, shape: S) -> StateAction[S, Action]:
    """Returns a dummy input of the given shape."""

  @abc.abstractmethod
  def encode(self, state_action: StateAction[S, Controller]) -> StateAction[S, Action]:
    """Encodes the state and action into a form suitable for the network."""

  @abc.abstractmethod
  def encode_game(self, game: Game[S]) -> Game[S]:
    """Like encode but only the gamestate.

    Useful for agents who already have encoded actions.
    Assumes that the controller_head's encoding matches that of the network.
    """

  @abc.abstractmethod
  def __call__(self, state_action: StateAction[S, Action]) -> Array:
    """Embeds the state and action into an Array suitable for the network."""

class Embeddings(tp.NamedTuple, tp.Generic[Action]):
  config: embed_lib.EmbedConfig[Action]
  num_names: int
  frame_skip: int
  embed_game: embed_lib.Embedding[Game, Game]
  embed_action: embed_lib.Embedding[Controller, Action]
  embed_state_action: embed_lib.Embedding[StateAction[tp.Any, Controller], StateAction[tp.Any, Action]]

  @classmethod
  def init(
    cls,
    config: embed_lib.EmbedConfig[Action],
    num_names: int,
    rngs: nnx.Rngs | None = None,
    embed_action: tp.Optional[embed_lib.Embedding[Controller, Action]] = None,
    frame_skip: int = 1,
    teammate_name_conditioning: bool = False,
  ) -> tp.Self:
    embed_game = config.make_game_embedding(rngs=rngs)
    embed_action = config.make_controller_embedding() if embed_action is None else embed_action
    embed_state_action = embed_lib.get_state_action_embedding(
        embed_game=embed_game,
        embed_action=embed_action,
        num_names=num_names,
        frame_skip=frame_skip,
        teammate_name_conditioning=teammate_name_conditioning,
    )
    return cls(
        config=config,
        num_names=num_names,
        frame_skip=frame_skip,
        embed_game=embed_game,
        embed_action=embed_action,
        embed_state_action=embed_state_action,
    )

class SimpleEmbedModule(nnx.Module, EmbedModule[Action]):

  def __init__(
      self,
      embeddings: Embeddings[Action],
  ):
    self._embed_game = embeddings.embed_game
    self._embed_state_action = embeddings.embed_state_action
    self._embedding_modules = nnx.List(
        _collect_embedding_modules(self._embed_state_action))

  @property
  def output_size(self) -> int:
    return self._embed_state_action.size

  def dummy(self, shape: S) -> StateAction[S, Action]:
    return self._embed_state_action.dummy(shape)

  def encode(self, state_action: StateAction[S, Controller]) -> StateAction[S, Action]:
    return self._embed_state_action.from_state(state_action)

  def encode_game(self, game: Game[S]) -> Game[S]:
    return self._embed_game.from_state(game)

  def __call__(self, state_action: StateAction[S, Action]) -> Array:
    # Bind the static embedding tree to the modules transformed by NNX.
    embedding = copy.deepcopy(self._embed_state_action, {
        id(original): current for original, current in zip(
            _collect_embedding_modules(self._embed_state_action),
            self._embedding_modules, strict=True)})
    return embedding(state_action)

  def embed_game(self, game):
    embedding = copy.deepcopy(self._embed_game, {
        id(original): current for original, current in zip(
            _collect_embedding_modules(self._embed_state_action),
            self._embedding_modules, strict=True)})
    return embedding(game)


def _collect_embedding_modules(embedding: embed_lib.Embedding) -> list[nnx.Module]:
  modules: list[nnx.Module] = []
  if isinstance(embedding, nnx.Module):
    modules.append(embedding)
  if isinstance(embedding, embed_lib.StructEmbedding):
    for _, child in embedding.embedding:
      modules.extend(_collect_embedding_modules(child))
  elif isinstance(embedding, embed_lib.ListEmbedding):
    modules.extend(_collect_embedding_modules(embedding.item_embedding))
  elif isinstance(embedding, embed_lib.CompoundEmbedding):
    modules.extend(_collect_embedding_modules(embedding._embed_mid))
  elif isinstance(embedding, embed_lib.MLPWrapper):
    modules.extend(_collect_embedding_modules(embedding._embed))
  return modules

class SimpleEmbedNetwork(StateActionNetwork[Action]):
  """Embeds the state and action using provided embedding module."""

  def __init__(
      self,
      embed_module: EmbedModule[Action],
      input_preprocessor: tp.Optional[opponent_pooling_lib.OpponentPoolingPreprocessor],
      network: Network[Array, Array],
      remat: bool = False,
      teammate_name_conditioning: bool = False,
      hide_teammate: bool = False,
  ):
    self.interactions = None
    self.pair_memory = None
    self.team_adapters = None
    self._hide_teammate = hide_teammate
    self._embed_module = embed_module
    self.teammate_name_conditioning = teammate_name_conditioning
    self._input_preprocessor = input_preprocessor
    self._network = network
    self._remat = remat

  @property
  def output_size(self) -> int:
    return self._network.output_size

  def dummy(self, shape: S) -> StateAction[S, Action]:
    return self._embed_module.dummy(shape)

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs) -> RecurrentState:
    state = self._network.initial_state(batch_size, rngs)
    dtype = jax_utils.module_dtype(self)
    state = cast_floating_tree(state, dtype)
    if self.pair_memory is not None:
      return state, self.pair_memory.initial_state(batch_size, dtype)
    return state

  def _fill_teammate_name(self, state_action):
    if self.teammate_name_conditioning and isinstance(state_action.teammate_name, tuple):
      return state_action._replace(teammate_name=jnp.full_like(state_action.name, -1))
    return state_action

  def encode(self, state_action: StateAction[S, Controller]) -> StateAction[S, Action]:
    return self._embed_module.encode(self._fill_teammate_name(state_action))

  def encode_game(self, game: Game[S]) -> Game[S]:
    return self._embed_module.encode_game(game)

  def _embed(self, state_action, pairs=None, reset=None, history=False):
    state_action = self._fill_teammate_name(state_action)
    if self._hide_teammate:
      state_action = state_action._replace(state=team_features.hide_teammate(state_action.state))
    if self._remat:
      embedded = nnx.remat(apply)(self._embed_module, state_action)
    else:
      embedded = self._embed_module(state_action)
    embedded = cast_floating_tree(embedded, jax_utils.module_dtype(self))
    if self.pair_memory is not None:
      embedded, pairs = self.interactions.temporal(
          embedded, state_action.state, self.pair_memory, pairs, reset, history)
    elif self.interactions is not None:
      embedded = self.interactions(embedded, state_action.state)
    if self._input_preprocessor is not None:
      embedded = self._input_preprocessor(embedded)
    return (embedded, pairs) if self.pair_memory is not None else embedded

  def _run(self, method, state_action, state, reset=None):
    if self.pair_memory is not None:
      state, pairs = state
      embedded, pairs = self._embed(state_action, pairs, reset, method == 'scan')
    else:
      embedded = self._embed(state_action)
    if self.team_adapters is not None:
      output, state = team_adapters.apply(
          self._network._layers, self.team_adapters, method, embedded,
          state, state_action.state.is_teams, reset)
    elif method == 'step':
      output, state = self._network.step(embedded, state)
    else:
      output, state = getattr(self._network, method)(embedded, reset, state)
    return output, (state, pairs) if self.pair_memory is not None else state

  def step(self, state_action, prev_state):
    return self._run('step', state_action, prev_state)

  def unroll(self, state_action, reset, initial_state):
    return self._run('unroll', state_action, initial_state, reset)

  def scan(self, state_action, reset, initial_state):
    return self._run('scan', state_action, initial_state, reset)

# TODO: unify with controller_heads
class ControllerRNN(nnx.Module, tp.Generic[Action]):
  """Embed controller using an RNN over its components."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      embed_controller: embed_lib.Embedding[Controller, Action],
      hidden_size: int,
      rnn_cell: str = 'lstm',
  ):
    self._embed_controller = embed_controller
    embed_struct = embed_controller.map(lambda e: e)
    self._embed_flat: list[embed_lib.Embedding] = list(embed_controller.flatten(embed_struct))
    if len(self._embed_flat) == 0:
      raise ValueError('ControllerRNN requires at least one embedded component.')

    rnn_constructor = dict(
        lstm=LSTMCell,
        gru=nnx.GRUCell,
    )[rnn_cell]

    cells: list[nnx.RNNCellBase] = []

    for e in self._embed_flat:
      cells.append(rnn_constructor(
          in_features=e.size,
          hidden_features=hidden_size,
          rngs=rngs,
      ))

    self._initial_state_fn = cells[0].initialize_carry
    self._cells = nnx.List(cells)

  def __call__(self, controller: Action) -> Array:
    return self.unroll([controller])

  def unroll(self, controllers: list[Action]) -> Array:
    input_flat: list[Array] = list(self._embed_controller.flatten(controllers[0]))
    input_shape = input_flat[0].shape + (self._embed_flat[0].size,)

    # TODO: pass rngs properly? maybe reuse from __init__?
    hidden_state = self._initial_state_fn(input_shape, rngs=nnx.Rngs(0))
    dtype = jax_utils.module_dtype(self)
    hidden_state = cast_floating_tree(hidden_state, dtype)

    for controller in controllers:
      for cell, embed, component in zip(
          self._cells, self._embed_flat,
          self._embed_controller.flatten(controller)):
        hidden_state, output = cell(hidden_state, embed(component).astype(dtype))

    return output  # type: ignore

P = tp.ParamSpec('P')
T = tp.TypeVar('T')

def apply(f: tp.Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
  return f(*args, **kwargs)

class StackedSequential(Network[InputTree, InputTree]):
  """Maintains a stack of networks, applied sequentially with scan."""

  def __init__(
      self,
      builder: tp.Callable[[nnx.Rngs], Network[InputTree, InputTree]],
      depth: int,
      rngs: nnx.Rngs,
  ):
    self.depth = depth

    stacked_builder = nnx.vmap(builder, in_axes=0, out_axes=0)
    split_rngs = rngs.fork(split=depth)
    self._networks = stacked_builder(split_rngs)

  @property
  def output_size(self) -> int:
    return self._networks.output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs) -> RecurrentState:

    @nnx.vmap(in_axes=(0, 0), out_axes=1, axis_size=self.depth)
    def init_single(net: Network, r: nnx.Rngs) -> RecurrentState:
      return net.initial_state(batch_size, r)

    return init_single(self._networks, rngs.fork(split=self.depth))

  def step(
      self,
      inputs: InputTree,
      prev_state: RecurrentState,  # [B, depth, ...]
  ) -> tuple[InputTree, RecurrentState]:

    @nnx.scan(
        in_axes=(0, nnx.Carry, 1),
        out_axes=(nnx.Carry, 1),
        length=self.depth,
    )
    def step_single(
        net: Network[InputTree, InputTree],
        inp: InputTree,
        state: RecurrentState,
    ) -> tuple[InputTree, RecurrentState]:
      return net.step(inp, state)

    return step_single(self._networks, inputs, prev_state)

  def unroll(
      self,
      inputs: InputTree,
      reset: jax.Array,
      initial_state: RecurrentState,
  ) -> tuple[InputTree, RecurrentState]:

    @nnx.scan(
        in_axes=(0, nnx.Carry, 1),
        out_axes=(nnx.Carry, 1),
        length=self.depth,
    )
    def unroll_single(
        net: Network[InputTree, InputTree],
        inp: InputTree,
        state: RecurrentState,
    ) -> tuple[InputTree, RecurrentState]:
      return net.unroll(inp, reset, state)

    return unroll_single(self._networks, inputs, initial_state)

  def scan(
      self,
      inputs: InputTree,
      reset: jax.Array,
      initial_state: RecurrentState,
  ) -> tuple[InputTree, RecurrentState]:

    @nnx.scan(
        in_axes=(0, nnx.Carry, 1),
        out_axes=(nnx.Carry, 2),
        length=self.depth,
    )
    def scan_single(
        net: Network[InputTree, InputTree],
        inp: InputTree,
        state: RecurrentState,
    ) -> tuple[InputTree, RecurrentState]:
      return net.scan(inp, reset, state)

    return scan_single(self._networks, inputs, initial_state)

class MultiEmbed(nnx.Module):

  def __init__(
      self,
      sizes: tuple[int, ...],
      features: int,
      rngs: nnx.Rngs,
      embedding_init: tp.Optional[nnx.Initializer] = None,
  ):
    self._sizes = sizes
    total_size = math.prod(sizes)
    kwargs = {}
    if embedding_init is not None:
      kwargs['embedding_init'] = embedding_init
    self._embed = nnx.Embed(
        num_embeddings=total_size,
        features=features,
        rngs=rngs,
        **kwargs,
    )

  def __call__(self, *inputs: Array) -> Array:
    assert len(inputs) == len(self._sizes)

    index = jnp.zeros_like(inputs[0])
    valid = jnp.full(index.shape, True)
    for size, inp in zip(self._sizes, inputs):
      valid &= (inp >= 0) & (inp < size)
      index *= size
      index += inp

    embed = jnp.where(valid[..., None], self._embed(index), 0)
    return embed

PlayerOrNana = tp.TypeVar('PlayerOrNana', Player, Nana)

class EnhancedEmbedModule(nnx.Module, EmbedModule[Action]):

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
        hidden_size=128,
        item_mlp_layers=2,
        rnn_cell='lstm',
        use_self_nana=True,
        use_controller_rnn=False,
        use_learned_char=True,
        use_learned_action=True,
        use_char_action_joint=True,
        use_item_sum=True,
        use_items=True,
        hybrid_embed=False,
    )

  def __init__(
      self,
      rngs: nnx.Rngs,
      embeddings: Embeddings[Action],
      hidden_size: int,
      item_mlp_layers: int,
      rnn_cell: str = 'lstm',
      use_self_nana: bool = True,
      use_controller_rnn: bool = False,
      use_learned_char: bool = True,
      use_learned_action: bool = True,
      use_char_action_joint: bool = True,
      use_item_sum: bool = True,
      use_items: bool = True,
      hybrid_embed: bool = False,
  ):
    self._use_self_nana = use_self_nana
    self._use_learned_char = use_learned_char
    self._hybrid_embed = hybrid_embed
    self._use_learned_action = use_learned_action
    self._use_char_action_joint = use_char_action_joint
    self._use_item_sum = use_item_sum
    self._use_items = use_items

    self._embed_game = embeddings.embed_game
    self._embed_controller = embeddings.embed_action
    self._embed_state_action = embeddings.embed_state_action
    self._frame_skip = embeddings.frame_skip

    # Embed all items using the same Linear layer
    self._item_embedding = embeddings.config.make_item_embedding()
    self._item_mlp = jax_utils.MLP(
        rngs=rngs,
        input_size=self._item_embedding.size,
        features=[hidden_size] * item_mlp_layers,
    )

    self._use_controller_rnn = use_controller_rnn
    if use_controller_rnn:
      self._controller_rnn = ControllerRNN(
          rngs=rngs,
          embed_controller=self._embed_controller,
          hidden_size=hidden_size,
          rnn_cell=rnn_cell,
      )

    # Assumes that p0 and p1 have the same embedding structure
    embed_char = embed_lib.embed_char
    embed_char.size

    self._embed_char = nnx.Embed(
        num_embeddings=embed_char.size,
        features=hidden_size,
        rngs=rngs,
    )

    # This refers to the character's action state in-game, not the controller.
    self._embed_action = nnx.Embed(
        num_embeddings=embed_lib.embed_action.size,
        features=hidden_size,
        rngs=rngs,
    )

    self._embed_char_action = MultiEmbed(
        sizes=(embed_char.size, embed_lib.embed_action.size),
        features=hidden_size,
        rngs=rngs,
        embedding_init=nnx.initializers.zeros,
    )

    output_shape = jax_utils.eval_shape_method(self.__call__, self.dummy(()))
    assert output_shape.ndim == 1
    self._output_size = output_shape.shape[0]

  @property
  def output_size(self) -> int:
    return self._output_size

  def dummy(self, shape: S) -> StateAction[S, Action]:
    return self._embed_state_action.dummy(shape)

  def encode(self, state_action: StateAction[S, Controller]) -> StateAction[S, Action]:
    return self._embed_state_action.from_state(state_action)

  def encode_game(self, game: Game[S]) -> Game[S]:
    return self._embed_game.from_state(game)

  def _embed_player_or_nana(self, raw: PlayerOrNana, default: PlayerOrNana) -> Array:
    if self._use_learned_action:
      action = self._embed_action(raw.action)
      if self._use_char_action_joint:
        action = action + self._embed_char_action(raw.character, raw.action)
      if self._hybrid_embed:
        action = jnp.concatenate([action, default.action], axis=-1)
    else:
      action = default.action

    if self._use_learned_char:
      char = self._embed_char(raw.character)
      if self._hybrid_embed:
        char = jnp.concatenate([char, default.character], axis=-1)
    else:
      char = default.character

    parts = [
        default.percent,
        default.facing,
        default.x, default.y,
        action,
        default.invulnerable,
        char,
        default.jumps_left,
        default.shield_strength,
        default.on_ground,
    ]

    if isinstance(default, Nana):
      parts.append(default.exists)

    return jnp.concatenate(parts, axis=-1)

  def _embed_player(self, raw: Player, default: Player, with_nana: bool) -> Array:
    parts = [self._embed_player_or_nana(raw, default)]

    if with_nana:
      parts.append(self._embed_player_or_nana(raw.nana, default.nana))
    return jnp.concatenate(parts, axis=-1)

  def __call__(self, state_action: StateAction[tp.Any, Action]) -> Array:
    raw_game = state_action.state
    default_state_action_embed = self._embed_state_action.map(
        lambda e, v: e(v), state_action)
    default_game = default_state_action_embed.state

    parts = [
        self._embed_player(
            raw_game.p0, default_game.p0,
            with_nana=self._use_self_nana,
        ),
        self._embed_player(
            raw_game.p1, default_game.p1,
            with_nana=True,
        ),
        default_game.stage,
        *default_game.randall,
        *default_game.fod_platforms,
    ]

    if self._use_items:
      # Process items as a batch
      stacked_items: Item = jax.tree.map(
        lambda *args: jnp.stack(args, axis=-1), *raw_game.items)
      item_embed = self._item_embedding(stacked_items)
      assert item_embed.shape[-2:] == (len(raw_game.items), self._item_embedding.size)
      if self._use_item_sum:
        item_embed = self._item_mlp(item_embed)
        item_embed = jnp.where(stacked_items.exists[..., None], item_embed, 0)
        items_embed = jnp.sum(item_embed, axis=-2)
      else:
        # Flatten items to concatenate them
        items_embed = item_embed.reshape(*item_embed.shape[:-2], -1)
      parts.append(items_embed)

    parts.append(tp.cast(Array, default_state_action_embed.name))
    if not isinstance(default_state_action_embed.teammate_name, tuple):
      parts.append(tp.cast(Array, default_state_action_embed.teammate_name))

    actions = [state_action.action] if self._frame_skip == 1 else state_action.action
    if self._use_controller_rnn:
      parts.append(self._controller_rnn.unroll(actions))
    else:
      parts.extend(map(self._embed_controller, actions))

    return jnp.concatenate(parts, axis=-1)

# Factory functions for network construction

_simple_networks: list[type[BuildableNetwork[Array, Array]]] = [
    MLP, LSTM, GRU, TransformerLike,
]
SIMPLE_CONSTRUCTORS = {
    cls.name(): cls for cls in _simple_networks
}

DEFAULT_CONFIG: dict[str, Any] = dict(
    name='mlp',
    **{name: cls.default_config() for name, cls in SIMPLE_CONSTRUCTORS.items()},
)

DEFAULT_CONFIG['embed'] = dict(
    name='simple',
    simple={},
    enhanced=EnhancedEmbedModule.default_config(),
)


def default_config() -> dict[str, Any]:
  """Returns a fresh copy of the default config.

  Use this method when using as a dataclass field default value.
  """
  return copy.deepcopy(DEFAULT_CONFIG)


# Alias for train_lib compatibility
default_network_config = default_config


def construct_network(
    rngs: nnx.Rngs,
    input_size: int,
    name: str,
    **config,
) -> Network[Array, Array]:
  """Construct a network from config.

  Args:
    rngs: Random number generators for initialization.
    input_size: Size of the input features.
    name: Name of the network type (e.g., 'mlp', 'lstm', 'tx_like').
    **config: Network-specific config dicts keyed by network name.

  Returns:
    Constructed network.
  """
  constructor = SIMPLE_CONSTRUCTORS[name]
  return constructor.from_config(rngs=rngs, input_size=input_size, **config[name])

def build_embed_module(
    rngs: nnx.Rngs,
    config: dict,
    embed_config: embed_lib.EmbedConfig[Action],
    num_names: int,
    embed_action: tp.Optional[embed_lib.Embedding[Controller, Action]] = None,
    frame_skip: int = 1,
    teammate_name_conditioning: bool = False,
):
  embeddings = Embeddings.init(
      config=embed_config,
      num_names=num_names,
      rngs=rngs,
      embed_action=embed_action,
      frame_skip=frame_skip,
      teammate_name_conditioning=teammate_name_conditioning,
  )

  name = config['name']
  logging.info('Using embed module: %s', name)

  if name == 'simple':
    return SimpleEmbedModule(embeddings)

  if name == 'enhanced':
    if embed_config.num_players != 2:
      raise ValueError('Enhanced embedding supports only two player slots; use simple for doubles')
    return EnhancedEmbedModule(
        rngs=rngs,
        embeddings=embeddings,
        **config['enhanced'],
    )

  raise ValueError(f'Unknown embed module name: {name}')

def build_embed_network(
    rngs: nnx.Rngs,
    embed_config: embed_lib.EmbedConfig[Action],
    num_names: int,
    network_config: dict,
    opponent_pooling: tp.Optional[opponent_pooling_lib.OpponentPoolingConfig] = None,
    embed_action: tp.Optional[embed_lib.Embedding[Controller, Action]] = None,
    frame_skip: int = 1,
    teammate_name_conditioning: bool = False,
    hide_teammate: bool = False,
) -> StateActionNetwork[Action]:
  """Build a SimpleEmbedNetwork from config.

  Args:
    rngs: Random number generators for initialization.
    embed_config: Configuration for embeddings.
    num_names: Number of player names for the name embedding.
    network_config: Network configuration dict.

  Returns:
    Constructed SimpleEmbedNetwork.
  """
  name = network_config['name']
  assert name == 'looped' or name in SIMPLE_CONSTRUCTORS, f'Unknown network name: {name}'

  embed_module = build_embed_module(
      rngs=rngs,
      config=network_config['embed'],
      embed_config=embed_config,
      num_names=num_names,
      embed_action=embed_action,
      frame_skip=frame_skip,
      teammate_name_conditioning=teammate_name_conditioning,
  )

  input_size = embed_module.output_size
  input_preprocessor = None
  if opponent_pooling is not None and opponent_pooling.enabled:
    input_preprocessor = opponent_pooling_lib.OpponentPoolingPreprocessor(
        rngs=rngs,
        embed_game=embed_module._embed_game,
        config=opponent_pooling,
    )
    input_size = input_preprocessor.output_size + (
        embed_module.output_size - int(embed_module._embed_game.size))

  if name == 'looped':
    from slippi_ai.jax.experimental import looped
    if (input_preprocessor is None or opponent_pooling.mode != 'process_set'
        or network_config['embed']['name'] != 'simple' or frame_skip not in (4, 6)
        or num_names or teammate_name_conditioning or hide_teammate
        or embed_config.controller.type != 'custom_v1'):
      raise ValueError('Looped IL requires untagged custom_v1 and process_set pooling')
    return looped.Network(embed_module, input_preprocessor, rngs, skip=frame_skip, **network_config['looped'])

  network = construct_network(
      rngs=rngs,
      input_size=input_size,
      **network_config,
  )

  return SimpleEmbedNetwork(
      embed_module=embed_module,
      input_preprocessor=input_preprocessor,
      network=network,
      teammate_name_conditioning=teammate_name_conditioning,
      hide_teammate=hide_teammate,
  )
