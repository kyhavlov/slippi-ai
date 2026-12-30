"""Imitation learning with an optional separate value function."""

import contextlib
import dataclasses

from flax import nnx

from slippi_ai import utils
from slippi_ai.jax import networks, policy_learner, train_policy
from slippi_ai.jax import learner as learner_lib
from slippi_ai.jax import value_function as vf_lib
from slippi_ai.jax import opponent_pooling as opponent_pooling_lib

_field = utils.field

@dataclasses.dataclass
class ValueFunctionConfig:
  separate_network_config: bool = True
  network: dict = _field(networks.default_network_config)
  opponent_pooling: opponent_pooling_lib.OpponentPoolingConfig = _field(
      opponent_pooling_lib.OpponentPoolingConfig)
  win_probability: bool = False
  combo_context: bool = False
  enabled: bool = True


@dataclasses.dataclass
class Config(train_policy.Config):
  learner: learner_lib.LearnerConfig = _field(learner_lib.LearnerConfig)  # pyright: ignore[reportIncompatibleVariableOverride]
  value_function: ValueFunctionConfig = _field(ValueFunctionConfig)


def value_function_from_config(
    config: Config,
    rngs: nnx.Rngs,
) -> vf_lib.ValueFunction:
  vf_config = config.value_function
  network_config = config.network
  if vf_config.separate_network_config:
    network_config = vf_config.network

  return vf_lib.ValueFunction(
      rngs=rngs,
      network_config=network_config,
      num_names=config.max_names,
      embed_config=config.embed,
      opponent_pooling_config=vf_config.opponent_pooling,
      win_probability=vf_config.win_probability,
      combo_context=vf_config.combo_context,
  )


def train(config: Config, *, corpus_run=None):
  def make_learner(policy, mesh, **kwargs):
    if not config.value_function.enabled:
      if config.learner.batched_lstm_gradients:
        networks.enable_batched_lstm_gradients(policy)
      return policy_learner.PolicyLearner(policy=policy, mesh=mesh, **kwargs)
    return learner_lib.Learner(
        policy=policy, mesh=mesh,
        value_function=value_function_from_config(config, nnx.Rngs(config.seed + 1)),
        **kwargs)

  with contextlib.ExitStack() as exit_stack:
    train_policy._train(config, exit_stack, make_learner=make_learner, corpus_run=corpus_run)
