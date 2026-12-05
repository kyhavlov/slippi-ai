"""Store native practice trajectories in the shared Arrow frame format."""

import numpy as np

from slippi_ai import types, utils
from slippi_ai.controller_lib import neutral_controller
from slippi_ai.sim_env.endgames import copy_controller
from slippi_ai.sim_env.observations import game_from_native_frames
from slippi_db.arrow_frames import frame_batch


def add_native_clip(shard, observations, executed, supervised_ports):
  """Store aligned native observations and executed actions in physical port order.

  `executed[i]` produced observation `i + 1`. Each byte in `supervised_ports`
  selects the ports eligible for action loss on that step. Supply zero bits
  for forced actions and leave defender bits clear.
  """
  length = len(observations)
  if length < 2 or len(executed) != length - 1 or len(supervised_ports) != len(executed):
    raise ValueError('Clip requires one more observation than executed actions')
  num_players = int(observations[0]['num_players'])
  if num_players not in (2, 3, 4) or not np.all(observations['num_players'] == num_players):
    raise ValueError('A clip must keep the same player layout')
  frame_ids = observations['frame_id']
  if not np.all(np.diff(frame_ids) == 1):
    raise ValueError('Clip frames must be contiguous')
  supervised_ports = np.asarray(supervised_ports)
  if supervised_ports.shape != (len(executed),) or not np.issubdtype(supervised_ports.dtype, np.integer):
    raise ValueError('Expected one integer supervision mask per executed input')
  if np.any((supervised_ports < 0) | (supervised_ports >= 1 << num_players)):
    raise ValueError('Supervision mask names an absent port')
  action_ports = np.zeros(length, dtype=np.uint8)
  action_ports[1:] = supervised_ports
  controllers = {}
  for port in range(num_players):
    control = neutral_controller((length,))
    # Row zero is the saved observation; its historical input is unavailable.
    copy_controller(utils.map_nt(lambda leaf: leaf[1:], control), executed['players'][:, port])
    controllers[port + 1] = control
  game = game_from_native_frames(observations, controllers, num_players)
  return shard.add(frame_batch(types.array_from_nt(game), frame_ids, action_ports))
