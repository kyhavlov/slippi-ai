"""Preserve actor/critic functions while adding clock and ledge inputs."""

import copy

from flax import nnx
import numpy as np

from slippi_ai import flag_utils
from slippi_ai.jax import embed, networks


def _features(embedding, path=()):
  # Timing, status and stored fighter state encode a few raw inputs into a
  # different number of outputs. Keep each such block at its projected width.
  if (isinstance(embedding, embed.StructEmbedding)
      and embedding.size == sum(child.size for _, child in embedding.embedding)):
    return [key for name, child in embedding.embedding
            for key in _features(child, (*path, name))]
  return [(*path, i) for i in range(embedding.size)]


def _input_features(config, key):
  pooling = config[key].get('opponent_pooling', {})
  # Only the actor embeds a chunk of prior actions. The critic sees one frame.
  policy = config['policy'] if key == 'policy' else {}
  embeddings = networks.Embeddings.init(
      flag_utils.dataclass_from_dict(embed.EmbedConfig, config['embed']),
      config['max_names'], nnx.Rngs(0),
      frame_skip=policy.get('frame_skip', 1),
      teammate_name_conditioning=policy.get('teammate_name_conditioning', False))
  features = _features(embeddings.embed_state_action)
  player = dict(embeddings.embed_game.embedding)['p2']
  if not pooling.get('enabled', False):
    return features, None
  if pooling['mode'] != 'process_set':
    raise ValueError('Match-rule migration supports process_set pooling')
  retained = [key for key in features if key[:2] not in (('state', 'p2'), ('state', 'p3'))]
  state = [key for key in retained if key[0] == 'state']
  tail = [key for key in retained if key[0] != 'state']
  pooled = [('pooled', i) for i in range(pooling['k'] * (3 if pooling['include_other'] else 2))]
  return state + pooled + tail, _features(player)


def _expand(kernel, old_features, new_features):
  if kernel.shape[0] != len(old_features):
    raise ValueError('Checkpoint input kernel does not match its embedding layout')
  positions = {key: i for i, key in enumerate(new_features)}
  if len(positions) != len(new_features) or not set(old_features) <= positions.keys():
    raise ValueError('Migration must only add distinct input features')
  result = np.zeros((len(new_features), *kernel.shape[1:]), kernel.dtype)
  result[[positions[key] for key in old_features]] = kernel
  return result


def migrate(state):
  """Return migrated weights/config with optimizer history intentionally omitted."""
  original = state['config']
  if original['embed'].get('with_match_time') or original['embed']['player'].get('with_ledge_limit'):
    raise ValueError('Checkpoint already includes match-rule observations')
  result = dict(config=copy.deepcopy(original), name_map=copy.deepcopy(state['name_map']), step=0,
                state={key: copy.deepcopy(state['state'][key]) for key in ('policy', 'value_function')})
  result['config']['embed']['with_match_time'] = True
  result['config']['embed']['player']['with_ledge_limit'] = True
  for key in ('policy', 'value_function'):
    config = original[key]
    network_config = (original['network'] if key == 'policy' or not config['separate_network_config']
                      else config['network'])
    if network_config['name'] != 'tx_like' or network_config['embed']['name'] != 'simple':
      raise ValueError('Match-rule migration requires simple-embedding tx_like networks')
    old_features, old_player = _input_features(original, key)
    new_features, new_player = _input_features(result['config'], key)
    network = result['state'][key]['network']
    projection = network['_network']['_layers'][0]['_module']
    projection['kernel'] = _expand(projection['kernel'], old_features, new_features)
    if old_player is not None:
      encoder = network['_input_preprocessor']['_opp_enc']['layers'][0]
      encoder['kernel'] = _expand(encoder['kernel'], old_player, new_player)
  return result
