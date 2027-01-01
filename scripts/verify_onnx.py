"""Compare ONNX controls and attention memory to the JAX actor on a doubles SLP.

Run in the exporter environment. The input checkpoint must be trusted. The
replay supplies observations only. Both actors feed back their own decisions.
"""
import argparse
from collections import deque
from unittest.mock import patch

import jax
import melee
import numpy as np

from scripts import eval_doubles
from slippi_ai import eval_lib, jax_cache, onnx_policy, utils
from slippi_ai.match_rules import MatchRulesTracker
from slippi_db.parse_libmelee import get_game


def frames(path, count):
  console = melee.Console(is_dolphin=False, path=path)
  clock = MatchRulesTracker()
  console.connect()
  try:
    for _ in range(count):
      game = console.step()
      if game is None:
        raise ValueError(f'Replay ended before {count} frames')
      if not game.is_teams or set(game.players) != {1, 2, 3, 4}:
        raise ValueError('Use a four-port doubles replay')
      clock.update(game)
      views = []
      for port in (2, 3, 4):
        team = game.players[port].team_id
        mate, = [p for p in game.players if p != port and game.players[p].team_id == team]
        order = eval_doubles._doubles_player_order(port, mate)
        views.append(get_game(game, ports=order, legacy_observation_compat=False))
      yield utils.batch_nest_nt(views)
  finally:
    console.stop()


class Draws:
  """Observe the JAX categorical draws without replacing JAX's own choices."""

  def __init__(self):
    self.pending = deque()
    self.categorical = jax.random.categorical

  def sample(self, key, logits, axis):
    noise = jax.random.gumbel(key, logits.shape, logits.dtype)
    jax.debug.callback(self.pending.append, noise, ordered=True)
    return self.categorical(key, logits, axis=axis)

  def gumbel(self, size):
    if len(self.pending) != 8:
      raise AssertionError('Decision clocks diverged')
    result = np.stack([np.concatenate((self.pending.popleft(), self.pending.popleft()), -1)
                       for _ in range(4)])
    if result.shape != size:
      raise AssertionError('Sampling shapes differ')
    return result


def verify(checkpoint, model, replay, count, device):
  state = eval_lib.load_state(path=checkpoint)
  player = onnx_policy.Agent(model, device)
  if player.config['step'] != state['step']:
    raise ValueError('Checkpoint step differs from the export')
  actor = eval_lib.JaxDelayedAgent(
      state=state, batch_size=3, seed=704, jax_param_dtype='float32',
      sample_kwargs={'temperature': player.config['temperature']})
  draws = Draws()
  player.rng = draws
  games = list(frames(replay, count))
  worst = 0.
  # Include a reset partway through the four-command block.
  sequence = games + games[:5] + games[:16]
  with patch.object(jax.random, 'categorical', draws.sample):
    for i, game in enumerate(sequence):
      reset = np.full(3, i in (0, count, count + 5), bool)
      reference = actor.step_undelayed(game, reset)
      actual = player.step_undelayed(game, reset)
      np.testing.assert_array_equal(reference.controller_state, actual.controller_state,
                                    err_msg=f'Controller mismatch at frame {i}')
      if actual is not player.dummy_sample_outputs:
        expected = np.concatenate(reference.logits, -1)
        worst = max(worst, float(np.max(np.abs(expected - actual.logits))))
        np.testing.assert_allclose(expected, actual.logits, rtol=1e-4, atol=1e-3)
      if i % 4 == 0:
        cache = jax.device_get(actor.hidden_state)
        np.testing.assert_array_equal(cache.valid, player.inputs['mask'])
        np.testing.assert_allclose(cache.kv, player.inputs['kv'], rtol=1e-4, atol=1e-3)
  print(f'{len(sequence) * 3} matched commands including resets, '
        f'max logit error {worst:.6g}, {player.model.get_providers()[0]}')


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('checkpoint')
  parser.add_argument('model')
  parser.add_argument('replay')
  parser.add_argument('--frames', type=int, default=200)
  parser.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'directml'), default='auto')
  args = parser.parse_args()
  if args.frames < 16 or args.frames % 4:
    parser.error('Use a multiple of four, at least 16 frames')
  jax_cache.configure()
  verify(args.checkpoint, args.model, args.replay, args.frames, args.device)
