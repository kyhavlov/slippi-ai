import pathlib
import unittest

import numpy as np

import melee

from slippi_ai import reward
from slippi_ai.types import (
    Buttons,
    Controller,
    Game,
    Item,
    Items,
    MAX_ITEMS,
    Nana,
    Player,
    Randall,
    Stick,
)



def _zeros_bool(length: int) -> np.ndarray:
  return np.zeros(length, dtype=np.bool_)


def _zeros_uint8(length: int) -> np.ndarray:
  return np.zeros(length, dtype=np.uint8)


def _zeros_uint16(length: int) -> np.ndarray:
  return np.zeros(length, dtype=np.uint16)


def _zeros_float32(length: int) -> np.ndarray:
  return np.zeros(length, dtype=np.float32)


def make_buttons(length: int) -> Buttons:
  return Buttons(*[_zeros_bool(length) for _ in Buttons._fields])


def make_controller(length: int) -> Controller:
  stick = Stick(x=_zeros_float32(length), y=_zeros_float32(length))
  return Controller(
      main_stick=stick,
      c_stick=stick,
      shoulder=_zeros_float32(length),
      buttons=make_buttons(length),
  )


def make_nana(length: int) -> Nana:
  return Nana(
      exists=_zeros_bool(length),
      percent=_zeros_uint16(length),
      facing=_zeros_bool(length),
      x=_zeros_float32(length),
      y=_zeros_float32(length),
      action=_zeros_uint16(length),
      invulnerable=_zeros_bool(length),
      character=_zeros_uint8(length),
      jumps_left=_zeros_uint8(length),
      shield_strength=_zeros_float32(length),
      on_ground=_zeros_bool(length),
  )


def make_items(length: int) -> Items:
  def empty_item() -> Item:
    return Item(
        exists=_zeros_bool(length),
        type=_zeros_uint16(length),
        state=_zeros_uint8(length),
        x=_zeros_float32(length),
        y=_zeros_float32(length),
    )

  return Items(*[empty_item() for _ in range(MAX_ITEMS)])


def make_player(
    percent: list[int],
    action: list[int],
    stocks_left: list[int],
    *,
    character: melee.Character = melee.Character.FOX,
    character_sequence: list[melee.Character] | None = None,
    x: list[float] | None = None,
    y: list[float] | None = None,
    invulnerable: list[bool] | None = None,
    is_dead: list[bool] | None = None,
    on_ground: list[bool] | None = None,
) -> Player:
  percent_arr = np.asarray(percent, dtype=np.uint16)
  length = percent_arr.shape[0]
  if character_sequence is not None:
    characters = np.asarray([c.value for c in character_sequence], dtype=np.uint8)
  else:
    characters = np.full(length, character.value, dtype=np.uint8)

  return Player(
      percent=percent_arr,
      facing=_zeros_bool(length),
      x=np.asarray(x if x is not None else [0.0] * length, dtype=np.float32),
      y=np.asarray(y if y is not None else [0.0] * length, dtype=np.float32),
      action=np.asarray(action, dtype=np.uint16),
      invulnerable=np.asarray(
          invulnerable if invulnerable is not None else [False] * length,
          dtype=np.bool_,
      ),
      character=characters,
      jumps_left=_zeros_uint8(length),
      shield_strength=_zeros_float32(length),
      on_ground=np.asarray(
          on_ground if on_ground is not None else [False] * length, dtype=np.bool_),
      is_dead=np.asarray(
          is_dead if is_dead is not None else [False] * length, dtype=np.bool_),
      stocks_left=np.asarray(stocks_left, dtype=np.uint8),
      controller=make_controller(length),
      nana=make_nana(length),
  )


def make_game(
    team1: tuple[Player, Player],
    team2: tuple[Player, Player],
    *,
    is_teams: bool,
) -> Game:
  length = team1[0].percent.shape[0]
  stage = np.full(length, melee.Stage.BATTLEFIELD.value, dtype=np.uint8)
  randall_phase = _zeros_float32(length)
  randall = Randall(
      x=_zeros_float32(length),
      y=_zeros_float32(length),
  )
  items = make_items(length)
  return Game(
      p0=team1[0],
      p1=team1[1],
      p2=team2[0],
      p3=team2[1],
      stage=stage,
      randall_phase=randall_phase,
      randall=randall,
      items=items,
      is_teams=np.full(length, is_teams, dtype=np.bool_),
  )


def make_placeholder(length: int) -> Player:
  return make_player(
      percent=[0] * length,
      action=[0xE] * length,
      stocks_left=[0] * length,
      is_dead=[True] * length,
  )


class RewardTest(unittest.TestCase):

  def test_singles_damage_not_halved(self):
    length = 3
    p0 = make_player(
        percent=[0, 10, 20],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p3 = make_placeholder(length)

    game = make_game((p0, p1), (p2, p3), is_teams=False)

    rewards_default = reward.compute_rewards(game)
    rewards_disabled = reward.compute_rewards(
        game, team_size_normalization=False)

    # First timestep only has damage; ensure the normalized reward is twice
    # the legacy value that divided by team size 2 regardless of mode.
    self.assertAlmostEqual(rewards_default[0], -0.1, places=5)
    self.assertAlmostEqual(rewards_disabled[0], -0.05, places=5)

  def test_doubles_damage_matches_legacy(self):
    p0 = make_player(
        percent=[0, 10, 10],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p1 = make_player(
        percent=[0, 10, 10],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p3 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )

    game = make_game((p0, p1), (p2, p3), is_teams=True)

    rewards_default = reward.compute_rewards(game)
    rewards_disabled = reward.compute_rewards(
        game, team_size_normalization=False)

    np.testing.assert_allclose(rewards_default, rewards_disabled)

  def test_ledge_grab_penalty_applies(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, melee.Action.EDGE_CATCHING.value, melee.Action.EDGE_CATCHING.value],
        stocks_left=[4, 4, 4],
        x=[-10.0, -10.0, -10.0],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[-5.0, -5.0, -5.0],
    )
    p3 = make_placeholder(length)

    game = make_game((p0, p1), (p2, p3), is_teams=False)

    baseline = reward.compute_rewards(game)
    penalized = reward.compute_rewards(game, ledge_grab_penalty=0.5)

    self.assertAlmostEqual(baseline[0], 0.0, places=6)
    self.assertAlmostEqual(penalized[0], -0.5, places=6)
    self.assertAlmostEqual(penalized[1], baseline[1], places=6)

  def test_stalling_penalty_applies(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        y=[0.0, 90.0, 0.0],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p3 = make_placeholder(length)

    game = make_game((p0, p1), (p2, p3), is_teams=False)

    baseline = reward.compute_rewards(game)
    penalized = reward.compute_rewards(game, stalling_penalty=0.6)

    expected = -0.6 / 60.0
    self.assertAlmostEqual(penalized[0], expected, places=6)
    self.assertAlmostEqual(penalized[1], baseline[1], places=6)

  def test_stalling_threshold_controls_penalty(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        y=[0.0, 70.0, 0.0],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p3 = make_placeholder(length)

    game = make_game((p0, p1), (p2, p3), is_teams=False)

    default_threshold = reward.compute_rewards(
        game, stalling_penalty=0.6)
    lower_threshold = reward.compute_rewards(
        game, stalling_penalty=0.6, stalling_threshold=5.0)

    self.assertAlmostEqual(default_threshold[0], 0.0, places=6)
    self.assertAlmostEqual(lower_threshold[0], -0.6 / 60.0, places=6)
    self.assertLess(lower_threshold[0], default_threshold[0])

  def test_approaching_factor_reward(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[-30.0, -20.0, -10.0],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[0.0, 0.0, 0.0],
    )
    p3 = make_placeholder(length)

    game = make_game((p0, p1), (p2, p3), is_teams=False)

    baseline = reward.compute_rewards(game)
    rewarded = reward.compute_rewards(game, approaching_factor=0.01)

    self.assertGreater(rewarded[0], baseline[0])
    self.assertGreater(rewarded[1], baseline[1])
    np.testing.assert_allclose(rewarded, baseline + 0.1, rtol=1e-5)

  def test_singles_approach_not_gated_by_placeholder_opponent(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[-10.0, -20.0, -30.0],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[-40.0, -40.0, -40.0],
    )
    p3 = make_placeholder(length)

    game = make_game((p0, p1), (p2, p3), is_teams=False)

    baseline = reward.compute_rewards(game)
    rewarded = reward.compute_rewards(game, approaching_factor=0.01)

    self.assertGreater(rewarded[0], baseline[0])
    self.assertGreater(rewarded[1], baseline[1])
    np.testing.assert_allclose(rewarded, baseline + 0.1, rtol=1e-5)

  def test_doubles_approaching_factor_gated_when_between_opponents(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[0.0, 10.0, 20.0],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[-40.0, -40.0, -40.0],
    )
    p3 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[40.0, 40.0, 40.0],
    )

    game = make_game((p0, p1), (p2, p3), is_teams=True)

    baseline = reward.compute_rewards(game)
    rewarded = reward.compute_rewards(game, approaching_factor=0.01)
    np.testing.assert_allclose(rewarded, baseline, rtol=1e-6, atol=1e-6)

  def test_doubles_approaching_factor_is_off_when_outside_opponents(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[-30.0, -20.0, -10.0],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[0.0, 0.0, 0.0],
    )
    p3 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[20.0, 20.0, 20.0],
    )

    game = make_game((p0, p1), (p2, p3), is_teams=True)

    baseline = reward.compute_rewards(game)
    rewarded = reward.compute_rewards(game, approaching_factor=0.01)

    np.testing.assert_array_equal(rewarded, baseline)

  def test_doubles_approaching_factor_stays_off_after_elimination(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[0.0, -10.0, -20.0],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        x=[-40.0, -40.0, -40.0],
    )
    p3 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[1, 0, 0],
        x=[40.0, 40.0, 40.0],
    )

    game = make_game((p0, p1), (p2, p3), is_teams=True)

    baseline = reward.compute_rewards(game)
    rewarded = reward.compute_rewards(game, approaching_factor=0.01)

    np.testing.assert_array_equal(rewarded, baseline)

  def test_mode_scaling(self):
    length = 3
    singles = make_game(
        (
            make_player(percent=[0, 10, 20], action=[0xE, 0xE, 0xE], stocks_left=[4, 4, 4]),
            make_placeholder(length),
        ),
        (
            make_player(percent=[0, 0, 0], action=[0xE, 0xE, 0xE], stocks_left=[4, 4, 4]),
            make_placeholder(length),
        ),
        is_teams=False,
    )
    doubles = make_game(
        (
            make_player(percent=[0, 10, 10], action=[0xE, 0xE, 0xE], stocks_left=[4, 4, 4]),
            make_player(percent=[0, 0, 0], action=[0xE, 0xE, 0xE], stocks_left=[4, 4, 4]),
        ),
        (
            make_player(percent=[0, 0, 0], action=[0xE, 0xE, 0xE], stocks_left=[4, 4, 4]),
            make_player(percent=[0, 0, 0], action=[0xE, 0xE, 0xE], stocks_left=[4, 4, 4]),
        ),
        is_teams=True,
    )

    singles_base = reward.compute_rewards(singles)
    singles_scaled = reward.compute_rewards(singles, singles_scale=3.0)
    np.testing.assert_allclose(singles_scaled, singles_base * 3.0)

    doubles_base = reward.compute_rewards(doubles)
    doubles_scaled = reward.compute_rewards(doubles, doubles_scale=0.5)
    np.testing.assert_allclose(doubles_scaled, doubles_base * 0.5)

  def test_zelda_penalty_applied_per_frame(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        character_sequence=[
            melee.Character.SHEIK,
            melee.Character.ZELDA,
            melee.Character.SHEIK,
        ],
        on_ground=[False, True, False],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p3 = make_placeholder(length)

    game = make_game((p0, p1), (p2, p3), is_teams=False)

    baseline = reward.compute_rewards(game)
    penalized = reward.compute_rewards(game, zelda_penalty=0.002)

    self.assertAlmostEqual(penalized[0], baseline[0] - 0.002, places=6)
    self.assertAlmostEqual(penalized[1], baseline[1], places=6)

  def test_zelda_penalty_requires_grounded(self):
    length = 3
    p0 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
        character_sequence=[
            melee.Character.SHEIK,
            melee.Character.ZELDA,
            melee.Character.SHEIK,
        ],
        on_ground=[False, False, False],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p3 = make_placeholder(length)

    game = make_game((p0, p1), (p2, p3), is_teams=False)

    baseline = reward.compute_rewards(game)
    penalized = reward.compute_rewards(game, zelda_penalty=0.002)

    np.testing.assert_allclose(penalized, baseline)

  def test_high_percent_stock_has_full_value(self):
    length = 3
    p0 = make_player(
        percent=[0, 200, 200],
        action=[0xE, 0xE, 0x0],
        stocks_left=[4, 4, 4],
    )
    p1 = make_placeholder(length)
    p2 = make_player(
        percent=[0, 0, 0],
        action=[0xE, 0xE, 0xE],
        stocks_left=[4, 4, 4],
    )
    p3 = make_placeholder(length)

    game = make_game((p0, p1), (p2, p3), is_teams=False)

    actual = reward.compute_rewards(game)
    self.assertAlmostEqual(actual[1], -1.0, places=5)


class RewardReplayTest(unittest.TestCase):
  """Final Slippi frames around 38 real damage/KO events, with NumPy goldens."""

  @classmethod
  def setUpClass(cls):
    path = pathlib.Path(__file__).parent / 'data' / 'reward_replay_frames.npz'
    with np.load(path, allow_pickle=False) as fixture:
      recorded = fixture['frames']
      # Preserve the historical replay fixture; newly added native-only events are zero.
      cls.frames = np.zeros(recorded.shape, reward.native_reward.FRAME_DTYPE)
      for name in recorded.dtype.names:
        if name not in ('players', '_pad'):
          cls.frames[name] = recorded[name]
      for name in recorded['players'].dtype.names:
        if name == 'is_zelda':
          cls.frames['players']['character'] = np.where(
              recorded['players'][name], melee.Character.ZELDA.value, melee.Character.UNKNOWN_CHARACTER.value)
        else:
          cls.frames['players'][name] = recorded['players'][name]
      cls.expected = fixture['expected_base']
      # Preserve the recorded fixture and damage goldens. These real KO rows
      # have no simultaneous damage; each now pays the fixed doubles stock price.
      for frame_id, cost in ((1404, -.5), (1621, .5), (2555, .5),
                             (3818, -.5), (4705, .5), (5098, .5),
                             (5656, -.5), (6027, -.5), (8340, -.5),
                             (8511, -.5), (8944, .5), (9217, .5),
                             (9699, -.5), (13316, .5), (15712, .5)):
        index = np.flatnonzero(fixture['slippi_frame_ids'][1] == frame_id).item()
        cls.expected[0, index] = cost

  def test_real_replay_base_rewards(self):
    actual = reward.native_reward.compute(self.frames)
    np.testing.assert_allclose(actual, self.expected, atol=3e-7)
    self.assertTrue(np.any(actual != 0))
    np.testing.assert_allclose(
        reward.native_reward.compute(self.frames, doubles_scale=.25), actual * .25)

  def test_real_replay_team_symmetry_and_components(self):
    options = dict(approaching_factor=.001, stalling_penalty=.1,
                   stalling_threshold=50, ledge_grab_penalty=.02)
    actual, components = reward.native_reward.compute(self.frames, components=True, **options)
    swapped = self.frames.copy()
    swapped['players']['team'] = 1 - swapped['players']['team']
    opposite = reward.native_reward.compute(swapped, **options)
    np.testing.assert_allclose(actual, -opposite, atol=3e-7)
    np.testing.assert_allclose(sum(components.values()), actual, atol=3e-7)
    np.testing.assert_array_equal(components['handoff'], 0)

  def test_preserved_live_shaping_matches_numpy_reference(self):
    from tests import reward_reference
    rng = np.random.default_rng(31)
    length = 64
    players = [make_player(
        percent=rng.integers(0, 180, length).tolist(),
        action=rng.choice([14, 252], length).tolist(), stocks_left=[4] * length,
        x=rng.uniform(-120, 120, length).tolist(), y=rng.uniform(-60, 130, length).tolist(),
        invulnerable=(rng.random(length) < .1).tolist()) for _ in range(4)]
    game = make_game(tuple(players[:2]), tuple(players[2:]), is_teams=True)
    options = dict(approaching_factor=.001, stalling_penalty=.1,
                   stalling_threshold=50, ledge_grab_penalty=.02, zelda_penalty=.01)
    np.testing.assert_allclose(reward.compute_rewards(game, **options),
                               reward_reference.compute_rewards(game, **dict(options, approaching_factor=0)),
                               atol=4e-7)


if __name__ == '__main__':
  unittest.main()
