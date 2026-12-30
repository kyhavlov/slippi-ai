"""Exercise the same match, hold and episode transitions in both call shapes."""

import numpy as np
import pytest

from slippi_ai.msl import EnvBatch, MatchConfig, PlayerConfig, scenarios


@pytest.mark.parametrize("practice", [False, True])
def test_rollout_window(practice):
    n, frames = 4, 384
    with (EnvBatch(n, length=frames, num_players=3, action_format="raw") as batch,
          EnvBatch(n, length=frames, num_players=3, action_format="raw") as single):
        players = tuple(PlayerConfig(c, team_id=int(i > 0)) for i, c in enumerate((1, 22, 7)))
        for env in (batch, single):
            env.configure_matches([
                MatchConfig(players=players, is_teams=True, stocks=1, seed=81+i,
                            max_frame=5000 if practice else 3+i*19)
                for i in range(n)
            ])
            if practice:
                scenarios.configure(env, kind=scenarios.COMBO, seed=73, input_delay=18,
                                    defenders=(1, 22, 7), attackers=(1, 22, 7))
            env.reset_all()
        rng = np.random.default_rng(98)
        pads = batch.action_view["players"]
        pads["main_x"] = rng.choice([-80, 0, 80], pads.shape)
        pads["buttons"] = rng.choice([0, 0, 0x100, 0x200], pads.shape)
        single.buffers.action[:] = batch.buffers.action
        mask = rng.random((frames, n)) > 0.1
        mask[:3, 1] = False
        with pytest.raises(ValueError):
            batch.step_and_reset_window(16, mask[0])
        assert batch.t == 0
        resets = 0
        for start in range(0, frames, 16):
            if start == 32:
                for env in (batch, single):
                    env.truncate([1])
                mask[start, 1] = False
            fresh, terminal = batch.step_and_reset_window(16, mask[start:start+16])
            expected = np.stack([single.step_and_reset(m)[0] for m in mask[start:start+16]])
            np.testing.assert_array_equal(fresh, expected)
            np.testing.assert_array_equal(terminal, single.terminal_view[start:start+16])
            np.testing.assert_array_equal(scenarios.status(batch), scenarios.status(single))
            resets += fresh.sum()
        assert resets > 1
        for field in ("gamestate", "terminal", "reward_events", "team_passes"):
            assert getattr(batch.buffers, field).tobytes() == getattr(single.buffers, field).tobytes()
        fresh, terminal = batch.step_and_reset_window(1)
        expected, end = single.step_and_reset()
        np.testing.assert_array_equal(fresh[0], expected)
        np.testing.assert_array_equal(terminal[0], end)
        np.testing.assert_array_equal(batch.current_frame, single.current_frame)
        assert batch.t == single.t == 1
