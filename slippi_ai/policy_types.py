"""Policy interfaces and checkpoint enums shared by inference backends."""

import abc
import enum
import typing as tp

ControllerType = tp.TypeVar('ControllerType')

class SampleOutputs(tp.NamedTuple, tp.Generic[ControllerType]):
  controller_state: ControllerType
  logits: ControllerType

class DistanceOutputs(tp.NamedTuple, tp.Generic[ControllerType]):
  distance: ControllerType
  logits: ControllerType

class ControllerHead(abc.ABC, tp.Generic[ControllerType]):

  @abc.abstractmethod
  def sample(
      self,
      inputs: tp.Any,
      prev_controller_state: ControllerType,
      temperature: tp.Optional[float] = None,
  ) -> SampleOutputs:
    """Sample a controller state given input features and previous state."""

  @abc.abstractmethod
  def distance(
      self,
      inputs: tp.Any,
      prev_controller_state: ControllerType,
      target_controller_state: ControllerType,
  ) -> DistanceOutputs:
    """A struct of distances (generally, negative log probs)."""

  @abc.abstractmethod
  def controller_embedding(self) -> tp.Any:
    """Determines how controllers are embedded (e.g. discretized)."""


class Platform(enum.Enum):
  TF = 'tf'
  JAX = 'jax'


class ItemsType(enum.Enum):
  SKIP = 'skip'
  FLAT = 'flat'
  MLP = 'mlp'


class OpponentType(enum.Enum):
  CPU = 'cpu'
  SELF = 'self'
  OTHER = 'other'
