import pickle

import numpy as np
import jax
from flax import nnx

from slippi_ai.flag_utils import dataclass_from_dict
from slippi_ai.jax.experimental import interactions, latent, outcomes, pair_memory, team_adapters, trajectory
from slippi_ai.jax import controller_heads, embed, jax_utils, networks, policies

VERSION = 2

def add_missing_embed(network_config: dict):
  if 'embed' not in network_config:
    network_config['embed'] = {
        'name': 'simple',
        'simple': {},
    }

def upgrade_config(config: dict):
  """Upgrades a config to the latest version."""

  version = config['version']
  if not isinstance(version, int):
    raise ValueError(f"Config version must be an int, got {version}")

  if version == 1:
    add_missing_embed(config['network'])
    if 'value_function' in config:
      add_missing_embed(config['value_function']['network'])

    if 'train_value_head' in config['policy']:
      del config['policy']['train_value_head']

    version = 2

  assert version == VERSION
  config['version'] = version
  return config

def policy_from_configs(
    network_config: dict,
    controller_head_config: dict,
    embed_config: embed.EmbedConfig,
    policy_config: policies.PolicyConfig,
    max_name: int,
    rngs: nnx.Rngs,
) -> policies.Policy:
  """Build a Policy from configuration."""
  embed_controller = embed_config.controller.make_embedding()

  if policy_config.hide_teammate and (
      policy_config.teammate_name_conditioning or not embed_config.items.with_motion):
    raise ValueError('The teammate-blind reference requires item ownership and no teammate names')
  four = (network_config['name'] == 'looped' and
          (policy_config.delay, policy_config.frame_skip) == (19, 4))
  if network_config['name'] == 'looped' and (
      ((policy_config.delay, policy_config.frame_skip) != (18, 6) and not four)
      or not policy_config.interaction_width
      or policy_config.temporal_interactions or policy_config.movement_feedback
      or not embed_config.player.with_status or embed_config.player.with_controller):
    raise ValueError('Looped IL requires the V78 observations, interactions and delay')
  network = networks.build_embed_network(
      rngs=rngs,
      embed_config=embed_config,
      num_names=max_name,
      network_config=network_config,
      opponent_pooling=policy_config.opponent_pooling,
      frame_skip=policy_config.frame_skip,
      teammate_name_conditioning=policy_config.teammate_name_conditioning,
      hide_teammate=policy_config.hide_teammate,
  )

  controller_head = controller_heads.construct(
      rngs=rngs,
      input_size=network.output_size,
      embed_controller=embed_controller,
      frame_skip=policy_config.frame_skip,
      **controller_head_config,
  )

  policy = policies.Policy(
      network=network,
      controller_head=controller_head,
      delay=policy_config.delay,
      frame_skip=policy_config.frame_skip,
      offline_rl_config=policy_config.offline_rl,
      movement_loss_weight=policy_config.movement_loss_weight,
      movement_feedback=policy_config.movement_feedback,
      decoder_source=policy_config.decoder_source,
      awr_trunk_gradient_scale=policy_config.awr_trunk_gradient_scale,
      win_probability=policy_config.win_probability,
      win_probability_state=policy_config.win_probability_state,
      rngs=rngs,
  )

  # Initialize after the base policy so its entire seeded parameter draw
  # is identical between the two arms of the interaction ablation.
  if policy_config.interaction_width:
    if not embed_config.player.with_speeds or policy_config.interaction_width < 0:
      raise ValueError('Interactions require positive width and player velocities')
    network.interactions = nnx.data(interactions.Encoder(
        network._embed_module._embed_game, policy_config.interaction_width, rngs))

  if policy_config.temporal_interactions:
    if (network.interactions is None or not embed_config.player.with_status
        or policy_config.frame_skip != 6 or policy_config.delay != 18):
      raise ValueError('Pair memory requires interactions, player port status and 18/6 timing')
    # Base and interaction weights have already consumed their standard draws.
    network.pair_memory = nnx.data(pair_memory.PairMemory(
        policy_config.interaction_width, nnx.Rngs(rngs.params())))

  objective = policy_config.future_objective
  weight = policy_config.future_loss_weight
  if objective or weight:
    if (objective not in ('trajectory', 'focal_trajectory', 'latent', 'outcomes') or not 0. < weight < float('inf')
        or policy_config.movement_loss_weight or policy_config.frame_skip != 6
        or policy_config.delay != 18 or network.interactions is None or embed_config.player.with_controller):
      raise ValueError('Use one weighted future objective with 18/6 interactions and no controller observations')
    if objective == 'outcomes':
      if not embed_config.player.with_timing or not embed_config.player.with_status:
        raise ValueError('Player outcome prediction requires fighter timing and status')
      head = outcomes.Head(network.output_size, rngs)
    elif objective == 'latent':
      head = latent.Head(network.output_size, network.interactions, rngs)
    else:
      head = trajectory.Head(network.output_size, rngs, focal_only=objective == 'focal_trajectory')
    policy.future_head = nnx.data(head)
    policy.future_loss_weight = weight

  # Independent additions to the binned-movement baseline. Keep the original
  # single-head checkpoint layout and the entire shared parameter draw intact.
  lw = policy_config.latent_loss_weight
  ow = policy_config.outcome_loss_weight
  if lw or ow:
    if (policy.future_head is not None or policy.movement_feedback
        or not (0. <= lw < float('inf') and 0. <= ow < float('inf'))
        or ((policy_config.delay, policy_config.frame_skip) != (18, 6) and not four)
        or network.interactions is None or embed_config.player.with_controller):
      raise ValueError('Auxiliary predictions require causal 18/6 or 19/4 interactions and no feedback')
    # One fixed key per predictor so the shared head starts identically in
    # either the standalone or the combined arm.
    latent_key, outcome_key = jax.random.split(rngs.params())
    if lw:
      policy.latent_head = nnx.data(latent.Head(
          network.output_size, network.interactions, nnx.Rngs(latent_key)))
      policy.latent_loss_weight = lw
    if ow:
      if not embed_config.player.with_timing or not embed_config.player.with_status:
        raise ValueError('Player outcome prediction requires fighter timing and status')
      policy.outcome_head = nnx.data(outcomes.Head(network.output_size, nnx.Rngs(outcome_key)))
      policy.outcome_loss_weight = ow

  if width := policy_config.doubles_adapter_width:
    if width < 0 or not isinstance(network._network, networks.TransformerLike):
      raise ValueError('Doubles adapters require tx_like and a positive width')
    network.team_adapters = nnx.data(nnx.List([
        team_adapters.Adapter(network.output_size, width, rngs)
        for _ in range(network._network._num_layers)
    ]))
  if policy_config.multi_horizon_awr:
    from slippi_ai.jax.experimental import multi_awr
    if (not getattr(network, 'looped', False) or not policy_config.offline_rl.awr
        or policy_config.offline_rl.return_conditioning or policy_config.delay != 18
        or policy_config.frame_skip != 6):
      raise ValueError('Multi-horizon AWR requires the unconditioned 18/6 looped policy')
    # Substitute only after the standard draws, keeping all shared weights identical.
    policy.awr_head = nnx.data(multi_awr.Head(
        network.output_size, policy_config.awr_trunk_gradient_scale, rngs))
  return policy

def policy_from_config_dict(config_dict: dict) -> policies.Policy:
  """Load a policy from a config dict.

  Allows any training script (RL, Q-learning, etc.) to be loadable into a
  policy, so long as the config dict has the same structure as imitation.
  """
  config_dict = upgrade_config(config_dict)

  embed_config = dataclass_from_dict(embed.EmbedConfig, config_dict['embed'])
  poliicy_config = dataclass_from_dict(policies.PolicyConfig, config_dict['policy'])
  rngs = nnx.Rngs(config_dict['seed'])

  return policy_from_configs(
      network_config=config_dict['network'],
      controller_head_config=config_dict['controller_head'],
      embed_config=embed_config,
      max_name=config_dict['max_names'],
      policy_config=poliicy_config,
      rngs=rngs,
  )

# Take into account renaming of submodules when loading state dicts.
_submodule_mappings = {
    'controller_head': '_controller_head',
}
_old_keys = ['value_head']

def upgrade_policy(params: dict):
  for old_name, new_name in _submodule_mappings.items():
    if old_name in params:
      assert new_name not in params, f"Both {old_name} and {new_name} found in params, cannot upgrade."
      params[new_name] = params.pop(old_name)

  for old_key in _old_keys:
    if old_key in params:
      del params[old_key]

def load_policy_from_state(state: dict) -> policies.Policy:
  policy = policy_from_config_dict(state['config'])

  # assign using saved params
  params = state['state']['policy']
  upgrade_policy(params)
  jax_utils.set_module_state(policy, params)

  def check_array(x):
    if not isinstance(x, np.ndarray):
      raise ValueError(f"Expected all policy parameters to be numpy arrays, but got {type(x)}")

  jax.tree.map(check_array, params)

  return policy

def load_state_from_disk(path: str) -> dict:
  with open(path, 'rb') as f:
    state = pickle.load(f)

  # Params used to be stored as jax arrays. This causes issues when building
  # multiple modules from the same state and using buffer donation, as jax will
  # consider both modules "deleted" after the first one is used and donated.
  state['state'] = jax.tree.map(np.asarray, state['state'])

  return state

def load_imitation_state_from_disk(path: str) -> dict:
  state = load_state_from_disk(path)
  state['config'] = upgrade_config(state['config'])
  upgrade_policy(state['state']['policy'])
  return state
