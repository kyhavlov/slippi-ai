"""Compare every shared page and terminal with one-frame simulation."""
import multiprocessing as mp

import jax
import melee
import numpy as np
import pytest

from slippi_ai import controller_nerfs, dolphin, observations
from slippi_ai.controller_lib import neutral_controller
from slippi_ai.sim_env.env import SimBatchedEnvironment
from slippi_ai.sim_env.fixed_window import FixedWindow
from slippi_ai.sim_env.inference_pages import ObservationPages


@pytest.mark.parametrize("ports,stride", [(2, 4), (4, 6)])
@pytest.mark.parametrize("guard", [False, True])
def test_fixed_window(ports, stride, guard):
  rng = np.random.default_rng(900)
  n = 7
  indices = rng.permutation(n*ports)
  rows = [np.divmod(part, n) for part in np.split(indices, ports)]
  chars = (melee.Character.FOX, melee.Character.FALCO, melee.Character.PEACH, melee.Character.POPO)
  opts = dict(num_envs=n, stop_after_game=True, frame_buffer_length=14, collect_combat_stats=True,
              players={i+1: dolphin.AI(chars[i]) for i in range(ports)})
  if guard:
    rule = controller_nerfs.Config(enabled=True, shared_delay_probability=0.,
                                   independent_delay_probability=0., placement_units=0,
                                   sdi_repeat_frames=6)
    opts.update(controller_nerfs={p: rule for p in opts['players']})
  a, b = (SimBatchedEnvironment(**opts) for _ in range(2))
  try:
    stores = [ObservationPages.allocate(mp.get_context('spawn'), rows, n, stride) for _ in range(2)]
    writers = [s.writer(0, n, observations.ObservationConfig(), require_timing=True,
                        require_status=True) for s in stores]
    for env, writer in zip((a, b), writers):
      env._env.match_config_view['max_frame'][:] = np.arange(n) + 10
      env._env.reset_all()
      env._refresh_observation()
      env.write_current_game(env.game_batch_buffers, np.ones(n, bool))
      writer.write(env.game_batch_buffers.game)

    window = FixedWindow(b, stride)
    for _ in range(40):
      commands = neutral_controller([stride, ports*n])
      for x in jax.tree.leaves(commands):
        x[:] = rng.random(x.shape) if x.dtype.kind == 'f' else rng.random(x.shape) < .1
      expected = []
      for t in range(stride):
        a.advance(jax.tree.map(lambda x: x[t], commands))
        a.write_current_game(a.game_batch_buffers)
        writers[0].write(a.game_batch_buffers.game)
        results = a.pop_completed_games()
        if results:
          expected.append((t, results))
        if not a._evaluation_active.any():
          break
      game, used, records = window.advance(commands)
      writers[1].write_window(game, used)
      assert used == t+1 and records == expected
      assert np.array_equal(*[np.frombuffer(s.storage, np.uint8) for s in stores])
      for name in ('team_pass_frames', 'team_passes', '_episode_frames',
                   '_observation_frame', '_evaluation_active'):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
      if guard:
        for p in a._ports:
          np.testing.assert_array_equal(a._execution.states[p], b._execution.states[p])
      if not b._evaluation_active.any():
        break
    assert not b._evaluation_active.any()
  finally:
    a.stop()
    b.stop()
