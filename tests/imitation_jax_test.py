import dataclasses
import unittest

import fancyflags as ff
from absl import flags

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai import data, flag_utils, observations
from slippi_ai.jax import embed, jax_utils, learner as learner_lib, policy_learner, saving, train_policy, value_function


def tiny_config():
  config = train_policy.Config(max_names=2)
  config.network['name'] = 'tx_like'
  config.network['tx_like'].update(hidden_size=4, num_layers=1, ffw_multiplier=1)
  config.controller_head['name'] = 'independent'
  config.policy.delay = 2
  config.policy.win_probability = True
  config.learner.use_shard_map = False
  return config


def make_policy(config):
  return saving.policy_from_config_dict(dataclasses.asdict(config))


def make_frames(policy):
  shape = (2, 7)
  return data.Frames(
      policy.network.dummy(shape), np.zeros(shape, bool), np.zeros((2, 6), np.float32),
      np.broadcast_to(np.array([[1], [-1]], np.float32), shape))
