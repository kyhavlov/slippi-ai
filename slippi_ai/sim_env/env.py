"""Single-process melee-sim-light environment adapter.

This module is the direct bridge from `melee_sim.EnvBatch` native buffers to the
slippi-ai `Game`/`Controller` structures used by policies. It owns the Python
API for a batched sim env, including stage and character-pool setup, reset
handling, terminal side-channel views, and conversion from native SoA buffers to
the libmelee-shaped observation nest.

There are two use modes. `current_state`/`step` preserve the familiar
port-keyed Dolphin env interface for tests and small tools. The high-throughput
path uses `write_current_game` and `advance`: one reusable `GameBatch`
stores one contiguous batch per player port, and policy
action buckets are decoded straight into the native action ring. That path avoids
rebuilding Python game objects during rollout and is what the JAX sim pipeline
uses.
"""

import collections
import contextlib
import itertools
import typing as tp

import melee
from slippi_ai import msl as melee_sim
from slippi_ai.msl import reward as native_reward, punish
import numpy as np

from slippi_ai import controller_nerfs as execution_lib
from slippi_ai import dolphin, utils
from slippi_ai.envs import EnvOutput
from slippi_ai.sim_env.matchmaking import ASSIGNMENT_DTYPE, Matchmaker
from slippi_ai.sim_env.scenarios import Scenario
from slippi_ai.sim_env import team_holds
from slippi_ai.sim_env.observations import (
    GameBatchBuffer, copy_controller_slice as _copy_controller_slice,
    GameBatch, build_trajectory_buffer, TEAM_IDS, write_reward_frames,
    OUTCOME_DTYPE, timeout_winners,
)
from slippi_ai.types import Buttons, Controller, Stick, reify_tuple_type


Port = int
Controllers = tp.Mapping[Port, Controller]

_SUPPORTED_PORT_SETS = ((1, 2), (1, 2, 3), (1, 2, 3, 4))
_MELEE_TO_SIM_STAGE = {
    melee.Stage.FOUNTAIN_OF_DREAMS: melee_sim.Stage.FOUNTAIN_OF_DREAMS,
    melee.Stage.POKEMON_STADIUM: melee_sim.Stage.POKEMON_STADIUM,
    melee.Stage.YOSHIS_STORY: melee_sim.Stage.YOSHIS_STORY,
    melee.Stage.DREAMLAND: melee_sim.Stage.DREAM_LAND_N64,
    melee.Stage.BATTLEFIELD: melee_sim.Stage.BATTLEFIELD,
    melee.Stage.FINAL_DESTINATION: melee_sim.Stage.FINAL_DESTINATION,
}
SUPPORTED_STAGES = tuple(_MELEE_TO_SIM_STAGE)
DOUBLES_STAGES = tuple(stage for stage in SUPPORTED_STAGES
                       if stage != melee.Stage.FOUNTAIN_OF_DREAMS)
SUPPORTED_CHARACTERS = tuple(melee.Character(int(character))
                             for character in melee_sim.Character)
_CHARACTER_BY_NAME = {
    character.name.lower(): character for character in SUPPORTED_CHARACTERS
}

class SimStepInfo(tp.NamedTuple):
  terminal: np.ndarray
  step_t: int


PlayerConfigs = tp.Mapping[int, dolphin.AI]
CharacterPool = str | tp.Sequence[melee.Character | str | int]


class SimBatchedEnvironment:
  """Batched melee_sim-backed environment using slippi-ai Game objects.

  The public env shape mirrors the Dolphin-backed envs: callers pass controller
  actions and receive `EnvOutput` objects. High-throughput paths should use
  `write_current_game` and `advance` to avoid rebuilding per-port Python
  objects while still feeding the same policy-facing fields.
  """

  def __init__(
      self,
      num_envs: int,
      players: PlayerConfigs | tp.Sequence[PlayerConfigs] | None = None,
      *,
      frame_buffer_length: int = 128,
      stage: melee.Stage | tp.Sequence[melee.Stage] = melee.Stage.FINAL_DESTINATION,
      character_pool: CharacterPool | None = None,
      max_frame_id: int | None = None,
      data_dir: str | None = None,
      fake: bool = False,
      seed_offset: int = 0,
      stocks: int = 4,
      scenario: Scenario | None = None,
      endgame_bank=None,
      action_delay: int = 0,
      collect_combat_stats: bool = False,
      collect_team_holds: bool = False,
      stop_after_game: bool = False,
      inactivity_frames: int = 0,
      matchmaking=None,
      controller_nerfs=None,
      scenario_trace_dir=None,
  ):
    self._num_envs = num_envs
    self._frame_buffer_length = frame_buffer_length
    self._max_frame_id = max_frame_id
    self._seed_offset = seed_offset
    self._fake = fake
    self._collect_combat_stats = collect_combat_stats
    if inactivity_frames and not stop_after_game:
      raise ValueError('Inactivity adjudication is only supported for one-game evaluation')
    self._stop_after_game = stop_after_game
    self._inactivity_limit = inactivity_frames
    self._evaluation_active = np.ones(num_envs, dtype=bool)
    self._inactive_frames = np.zeros(num_envs, dtype=np.int32)
    self._inactivity_timeout = np.zeros(num_envs, dtype=bool)
    self._tail_timeout = np.zeros(num_envs, dtype=bool)
    self._previous_progress = None
    self.num_steps = 1

    if players is None:
      default_players = {
          1: dolphin.AI(melee.Character.FOX),
          2: dolphin.AI(melee.Character.FOX),
      }
      self._players_by_env = (default_players,) * self._num_envs
    elif isinstance(players, tp.Mapping):
      self._players_by_env = (players,) * self._num_envs
    else:
      self._players_by_env = tuple(players)
      if len(self._players_by_env) != self._num_envs:
        raise ValueError(f'players sequence must have length num_envs={self._num_envs}')
    self._players = self._players_by_env[0]
    self._ports = tuple(sorted(self._players))
    if self._ports not in _SUPPORTED_PORT_SETS:
      raise ValueError('Sim environments support 2, 3, or 4 consecutive ports starting at 1.')
    self._num_players = len(self._ports)
    if any(tuple(sorted(players)) != self._ports for players in self._players_by_env):
      raise ValueError('Every environment must have the same player ports.')
    self.scenario = scenario or Scenario(type={2: '1v1', 3: '2v1', 4: '2v2'}[self._num_players], stocks=stocks)
    if self.scenario.num_players != self._num_players:
      raise ValueError('Player ports must match the scenario format')
    if bool(self.scenario.source or self.scenario.capture) != (endgame_bank is not None):
      raise ValueError('Captured scenarios require their configured endgame bank')
    stocks = self.scenario.stocks
    if self.scenario.max_frames is not None:
      self._max_frame_id = self.scenario.max_frames
    self._scenario = self.scenario.make_runtime(self, endgame_bank, action_delay, scenario_trace_dir)

    execution_configs = controller_nerfs or {}
    if not isinstance(execution_configs, tp.Mapping):
      if len(execution_configs) != num_envs or any(c != execution_configs[0] for c in execution_configs):
        raise ValueError('Controller execution configurations must be constant within each simulator worker')
      execution_configs = execution_configs[0]
    if any(p not in self._ports for p in execution_configs):
      raise ValueError('Controller execution ports must be present in the environment')
    self._execution = execution_lib.Controllers.build(execution_configs, num_envs, seed_offset)

    # `stage` can be one value for every lane or an explicit per-env list.
    if isinstance(stage, melee.Stage):
      stages = [stage] * self._num_envs
    else:
      stages = list(stage)
      if len(stages) != self._num_envs:
        raise ValueError(f'stage sequence must have length num_envs={self._num_envs}')
    for item in stages:
      if item not in SUPPORTED_STAGES:
        raise ValueError(f'SimBatchedEnvironment currently supports {SUPPORTED_STAGES}.')
      if self._num_players > 2 and item == melee.Stage.FOUNTAIN_OF_DREAMS:
        raise ValueError('Fountain of Dreams is only available for 1v1 environments')
    self._stage_by_env = np.asarray(stages, dtype=object)

    # Static lanes use explicit rosters or cycle through the supplied pool.
    # Dynamic matchmaking replaces these rosters before native initialization.
    if character_pool is None or matchmaking is not None:
      character_assignments = tuple(
          tuple(_coerce_character(player_map[port].character)
                for port in self._ports)
          for player_map in self._players_by_env
      )
    else:
      if isinstance(character_pool, str):
        characters = tuple(
            _coerce_character(name.strip())
            for name in character_pool.split(',')
            if name.strip())
      else:
        characters = tuple(_coerce_character(character) for character in character_pool)
      pool = tuple(dict.fromkeys(characters))
      if not pool:
        raise ValueError('character pool must not be empty')
      unsupported = tuple(
          character for character in pool if character not in SUPPORTED_CHARACTERS)
      if unsupported:
        raise ValueError(
            f'unsupported sim character pool {pool!r}; '
            f'supported characters are {SUPPORTED_CHARACTERS}')
      matrix = tuple(itertools.product(pool, repeat=self._num_players))
      character_assignments = tuple(
          matrix[i % len(matrix)] for i in range(self._num_envs))

    self.matchmaking = matchmaking
    self._matchmaker = None
    self._assignments = np.empty((num_envs, self._num_players), ASSIGNMENT_DTYPE)
    self._assignments['character'] = [[c.value for c in cs] for cs in character_assignments]
    self._assignments['name'] = -1
    self._episode_active_frames = np.zeros((num_envs, self._num_players), np.int64)
    # Native seeds use the global env index; static rosters are reproducible
    # across process partitions. Dynamic matchmaking has worker-local history.
    match_configs = [
        melee_sim.MatchConfig(
            stage=_MELEE_TO_SIM_STAGE[stage],
            players=tuple(
                melee_sim.PlayerConfig(character=int(character.value), team_id=team)
                for character, team in zip(char_pair, TEAM_IDS[self._num_players])),
            is_teams=self._num_players != 2,
            friendly_fire=self._num_players != 2,
            max_frame=-1 if self._max_frame_id is None else self._max_frame_id,
            stocks=stocks,
            seed=seed_offset + i,
        )
        for i, (stage, char_pair) in enumerate(
            zip(self._stage_by_env, character_assignments))
    ]

    # EnvBatch owns and binds its native rollout ring. Python keeps views into
    # that storage and only writes controller actions / reads observations at
    # the current cursor.
    self._env = melee_sim.EnvBatch(
        batch_size=self._num_envs,
        length=self._frame_buffer_length,
        num_players=self._num_players,
        data_dir=data_dir,
    )
    self._env.configure_matches(match_configs)
    self._scenario.configure()
    self._scenario.prepare_reset(np.arange(num_envs))
    self._assignments['character'] = self._env.match_config_view['players']['character'][:, :self._num_players]
    if matchmaking is not None:
      self._matchmaker = Matchmaker(matchmaking, num_envs, self._num_players, seed_offset)
      self._matchmaker.reset(np.arange(num_envs), self._episode_active_frames,
                            np.zeros(num_envs),
                            self._scenario.characters)
      self._assignments = self._matchmaker.assignments
      character_assignments = [[melee.Character(int(c)) for c in row]
                               for row in self._assignments['character']]

    self._env.match_config_view['players']['character'][:, :self._num_players] = self._assignments['character']
    self._env.reset_all()
    self._scenario.start(np.arange(num_envs))
    self.team_passes = np.zeros(num_envs, np.uint32)
    self.team_pass_frames = np.zeros(num_envs, np.uint8)
    self.team_hold_counts = np.zeros((num_envs, *team_holds.SHAPE), np.uint32)
    self._team_holds = (team_holds.Tracker(num_envs, TEAM_IDS[self._num_players])
                        if collect_team_holds and self._num_players > 2 and not self.scenario.bank else None)
    self._hold_windows = np.empty((num_envs, 4), punish.WINDOW_DTYPE)

    # Previous-controller observations are policy-visible, so they live beside
    # the native env and are reset for lanes as games finish.
    self._last_controllers = {
        port: neutral_controllers(self._num_envs) for port in self._ports
    }

    self._last_step_info = SimStepInfo(
        terminal=np.zeros(self._num_envs, dtype=melee_sim.terminal_dtype()),
        step_t=-1,
    )
    self._episode_ids = np.zeros(self._num_envs, dtype=np.int64)
    self._episode_frames = np.zeros(self._num_envs, dtype=np.int64)
    self._completed_games: list[dict[str, tp.Any]] = []

    # Reusable policy-facing observation tree for the high-throughput path.
    # TODO: this is only used in test_sim_env.py and should be removed
    game_batch = utils.map_single_structure(
        lambda dtype: np.empty([self._num_envs * self._num_players], dtype=dtype),
        reify_tuple_type(GameBatch),
    )
    self._game_batch_buffer = GameBatchBuffer(game_batch, self._num_players)
    self._scenario.initialize()
    self._scenario.restore(np.arange(num_envs))
    self._controller_writer = execution_lib.NativeWriter(
        self._ports, self._last_controllers, self._execution, num_envs,
        self._env.current_action_frame.dtype)
    self._observation_frame = self._env.current_frame
    self._refresh_observation()
    if self._team_holds is not None:
      self._hold_slot_order = np.argsort(
          self._env.current_frame['slots']['source_player'][0, :self._num_players])
      np.testing.assert_array_equal(self._env.current_frame['slots']['source_player'][:, self._hold_slot_order],
          np.broadcast_to(np.arange(self._num_players), (num_envs, self._num_players)))
      self._track_team_holds(np.zeros(num_envs, bool), np.ones(num_envs, bool),
                             np.zeros(num_envs, bool))

  def _track_team_holds(self, active, resetting, terminal):
    if self._team_holds is None:
      return
    trace = self._env.window_trace
    if trace is None:
      punish.windows(self._env, self._hold_windows)
      holders = self._hold_windows['previous_holder']
    else:
      holders = trace.holders[self._env.t - 1]
      if (active | resetting).all() and self._team_holds.empty_frame(
          self._env.current_frame['slots'], self._hold_slot_order, holders):
        self.team_hold_counts.fill(0)
        return
    actions = self._env.action_view[max(0, self._env.t - 1)]['players']
    self.team_hold_counts[:] = self._team_holds.step(
        self._env.current_frame['slots'][:, self._hold_slot_order],
        holders, actions, active, resetting, terminal)

  def _refresh_observation(self):
    self._observation_frame = self._scenario.observe()

  def write_replay_inputs(self, output, env_slice=None):
    self._scenario.write_inputs(output, env_slice)

  def write_assignments(self, output, env_slice=None):
    env_slice = slice(0, self._num_envs) if env_slice is None else env_slice
    output.reshape(self._num_players, -1)[:, env_slice] = self._assignments.T

  def _prepare_matchups(self, ids):
    self._scenario.prepare_reset(ids)
    if self._matchmaker is not None and ids.size:
      characters = self._scenario.characters
      self._matchmaker.reset(ids, self._episode_active_frames[ids], self._episode_frames[ids],
                            None if characters is None else characters[ids])
      self._env.match_config_view['players']['character'][ids, :self._num_players] = (
          self._assignments['character'][ids])

  def write_reward_data(self, output, needs_reset, env_slice=None):
    if env_slice is None:
      env_slice = slice(0, self._num_envs)
    events = self._scenario.reward_events()
    write_reward_frames(self._observation_frame, events, needs_reset,
                        output, self._num_players, env_slice)
    self._scenario.mark_reward_frames(output, env_slice)

  def stop(self):
    try:
      self._scenario.close()
    finally:
      self._env.close()

  def write_outcomes(self, output, needs_reset, env_slice=None):
    if env_slice is None:
      env_slice = slice(0, self._num_envs)
    self._scenario.write_outcomes(output, needs_reset, env_slice)

  def current_state(self, needs_reset: np.ndarray | None = None) -> EnvOutput:
    needs_reset = np.zeros(self._num_envs, dtype=np.bool_) if needs_reset is None else needs_reset
    buffer = GameBatchBuffer.from_frame(
        self._observation_frame, needs_reset, self._last_controllers, self._num_players)
    return EnvOutput(
        gamestates={
            port: utils.map_nt(lambda x: x[(port - 1) * self._num_envs:port * self._num_envs], buffer.game)
            for port in self._ports
        },
        needs_reset=buffer.needs_reset[:self._num_envs],
    )

  @property
  def game_batch_buffers(self) -> GameBatchBuffer:
    return self._game_batch_buffer

  def write_current_game(
      self,
      game_batch: GameBatchBuffer,
      needs_reset: np.ndarray | None = None,
      *,
      env_slice: slice | None = None,  # overridden when inside an MP env
  ):
    """Write the current sim observation into reusable policy input buffers."""
    needs_reset = np.zeros(self._num_envs, dtype=np.bool_) if needs_reset is None else needs_reset
    if env_slice is None:
      env_slice = slice(0, self._num_envs)
    game_batch.fill_slice(
        self._observation_frame,
        needs_reset,
        env_slice,
        self._last_controllers,
    )

  def reset(self, env_ids: tp.Sequence[int] | np.ndarray | None = None) -> np.ndarray:
    ids = (np.arange(self._num_envs, dtype=np.int64) if env_ids is None else
           np.unique(np.asarray(env_ids, dtype=np.int64).reshape(-1)))
    if np.any(ids < 0) or np.any(ids >= self._num_envs):
      raise ValueError('env_ids contains an out-of-range env index')
    self._prepare_matchups(ids)
    self._env.reset_matches(ids)
    self.team_passes[ids] = self.team_pass_frames[ids] = 0
    if self._team_holds is not None:
      self._team_holds.eligible[ids] = False
      self._team_holds.holder[ids] = -1
    self._finish_reset(ids)
    self._scenario.restore(ids)
    self._refresh_observation()
    needs_reset = np.zeros(self._num_envs, dtype=np.bool_)
    needs_reset[ids] = True
    self._track_team_holds(np.zeros(self._num_envs, bool), needs_reset,
                           np.zeros(self._num_envs, bool))
    return needs_reset

  def _finish_reset(self, ids: np.ndarray):
    """Episode bookkeeping for envs whose matches were just reset."""
    if self._execution is not None:
      self._execution.reset(ids)
    if self._matchmaker is None:
      self._assignments['character'][ids] = (
          self._env.match_config_view['players']['character'][ids, :self._num_players])
      self._assignments['name'][ids] = -1
    self._episode_ids[ids] += 1
    self._episode_frames[ids] = 0
    self._episode_active_frames[ids] = 0
    self._last_step_info.terminal['done'][ids] = False
    self._scenario.start(ids)
    if ids.size:
      neutral = neutral_controllers(ids.size)
      for port in self._last_controllers:
        _copy_controller_slice(
            self._last_controllers[port], neutral, ids)

  @property
  def buffers(self):
    return self._env.buffers

  @property
  def cursor(self) -> int:
    return self._env.t

  @property
  def stages(self) -> np.ndarray:
    return self._stage_by_env.copy()

  @property
  def last_step_info(self) -> SimStepInfo:
    return self._last_step_info

  @property
  def episode_ids(self) -> np.ndarray:
    return self._episode_ids

  def pop_completed_games(self) -> list[dict[str, tp.Any]]:
    completed_games = self._completed_games
    self._completed_games = []
    return completed_games

  def active_games(self) -> list[dict[str, int | str]]:
    return [
        {
            'env_id': env_id,
            'episode_id': int(self._episode_ids[env_id]),
            'stage': self._stage_by_env[env_id].name,
            'stage_id': int(self._stage_by_env[env_id].value),
        }
        for env_id in range(self._num_envs)
    ]

  def advance(self, controllers: Controllers, *, window=None):
    if self._stop_after_game and not self._evaluation_active.any():
      return np.zeros(self._num_envs, dtype=bool)
    if self._stop_after_game and self._env.t >= self._env.length:
      self._env.reset_cursor()
    if isinstance(controllers, Controller):
      controllers = {port: utils.map_nt(lambda x, i=i: x[i*self._num_envs:(i+1)*self._num_envs],
                                        controllers)
                     for i, port in enumerate(self._ports)}
    controllers = self._scenario.controllers(controllers)
    active = self._scenario.execution_active() if self._execution is not None else None
    self._controller_writer.write(self._scenario.action_frame(), controllers,
                                  active, self._scenario.requested)
    hold = self._scenario.before_step()
    if self._stop_after_game:
      hold = ~self._evaluation_active if hold is None else hold | ~self._evaluation_active
    if self._fake:
      needs_reset = np.zeros(self._num_envs, dtype=np.bool_)
      return needs_reset

    # Resets are deferred by one step: a finishing lane publishes its terminal
    # frame (with the game-ending reward intact), then resets on the next
    # advance, publishing the new episode's entry frame flagged is_resetting.
    step_mask = None if hold is None or not np.any(hold) else ~hold
    if window is not None:
      is_resetting, terminal = window.consume()
    elif self._stop_after_game:
      self._env.step(step_mask)
      is_resetting = np.zeros(self._num_envs, dtype=bool)
      terminal = self._env.terminal_view[self._env.t - 1].copy()
      # Held lanes keep the terminal snapshot. Score a practice ending once,
      # before finish_step can publish it to the completed-games queue.
      terminal['done'] &= self._evaluation_active
    else:
      self._prepare_matchups(np.flatnonzero(self._last_step_info.terminal['done']))
      is_resetting, terminal = self._env.step_and_reset(step_mask)
      terminal = terminal.copy()

    self.team_pass_frames[:] = ~is_resetting if hold is None else ~is_resetting & ~hold
    self.team_passes[:] = self._env.buffers.team_passes[self._env.t - 1].sum(axis=1) * self.team_pass_frames
    self._scenario.finish_step(is_resetting, terminal)
    self._episode_frames += (~is_resetting if hold is None else ~is_resetting & ~hold)
    self._last_step_info = SimStepInfo(terminal=terminal, step_t=self._env.t - 1)
    self._refresh_observation()
    if self._stop_after_game:
      if self._inactivity_limit:
        slots = [_slot_for_source(self._observation_frame['slots'], p) for p in range(self._num_players)]
        percent = np.stack([p['percent'] for p in slots], axis=1)
        stocks = np.stack([p['stocks'] for p in slots], axis=1)
        progressed = np.ones(self._num_envs, dtype=bool)
        if self._previous_progress is not None:
          last_percent, last_stocks = self._previous_progress
          progressed = (percent > last_percent).any(axis=1) | (stocks != last_stocks).any(axis=1)
        counting = self._evaluation_active & (self._observation_frame['frame_id'] >= 0)
        self._inactive_frames = np.where(counting & ~progressed, self._inactive_frames + 1, 0)
        self._previous_progress = (percent.copy(), stocks.copy())
        self._inactivity_timeout = counting & ~terminal['done'].astype(bool) & (self._inactive_frames >= self._inactivity_limit)
        terminal['done'][self._inactivity_timeout] = True
        terminal['frame_id'][self._inactivity_timeout] = self._observation_frame['frame_id'][self._inactivity_timeout]
      self._evaluation_active &= ~terminal['done'].astype(bool)
    self._scenario.record_completed(terminal, self._observation_frame)
    ids = np.flatnonzero(is_resetting)
    if ids.size:
      self._finish_reset(ids)
      self._scenario.restore(ids)
      self._refresh_observation()
    if self._matchmaker is not None:
      valid = ~is_resetting if hold is None else ~is_resetting & ~hold
      slots = [_slot_for_source(self._observation_frame['slots'], p)
               for p in range(self._num_players)]
      for port, slot in enumerate(slots):
        active = slot['stocks'] > 0
        for teammate, team in enumerate(TEAM_IDS[self._num_players]):
          if teammate != port and team == TEAM_IDS[self._num_players][port]:
            active |= slots[teammate]['stocks'] > 1
        self._episode_active_frames[:, port] += active & valid
    self._scenario.after_step(is_resetting, terminal)
    valid = ~is_resetting if hold is None else ~is_resetting & ~hold
    self._track_team_holds(valid, is_resetting, terminal['done'].astype(bool))
    return is_resetting

  def finish_games(self):
    """Adjudicate remaining evaluation lanes at their current frame."""
    if not self._stop_after_game:
      raise ValueError('Forced adjudication requires one-game evaluation')
    terminal = np.zeros_like(self._last_step_info.terminal)
    terminal['done'] = self._evaluation_active
    terminal['frame_id'] = self._observation_frame['frame_id']
    self._tail_timeout = self._evaluation_active.copy()
    self._inactivity_timeout[:] = False
    self._record_completed_games(terminal, self._observation_frame)
    self._evaluation_active[:] = False

  def _record_completed_games(self, terminal: np.ndarray, frame: np.ndarray):
    done_ids = np.flatnonzero(terminal['done'])
    if done_ids.size == 0:
      return
    combat = self._env.combat_stats() if self._collect_combat_stats else None
    slots = [_slot_for_source(frame['slots'], source)
             for source in range(self._num_players)]
    team_ids = TEAM_IDS[self._num_players]
    timeout_results = (timeout_winners(frame, self._num_players)
                       if self.scenario.adjudicate_timeouts else None)
    for env_id in done_ids:
      env_id = int(env_id)
      stocks = tuple(int(slot['stocks'][env_id]) for slot in slots)
      percents = tuple(float(slot['percent'][env_id]) for slot in slots)
      team_stocks = tuple(sum(stock for stock, t in zip(stocks, team_ids) if t == team)
                          for team in (0, 1))
      team_percents = tuple(
          sum(percent for percent, stock, t in zip(percents, stocks, team_ids)
              if t == team and stock > 0)
          for team in (0, 1))
      scores = tuple((stock, -percent) for stock, percent in zip(team_stocks, team_percents))
      winner_team = None if scores[0] == scores[1] else int(scores[1] > scores[0])
      if timeout_results is not None and (terminal[env_id]['max_frame_reached'] or self._inactivity_timeout[env_id] or self._tail_timeout[env_id]):
        winner_team = int(timeout_results[env_id])
      winner_port = None if winner_team is None else (1, 2)[winner_team]
      terminal_row = terminal[env_id]
      stage = self._stage_by_env[env_id]
      self._completed_games.append({
          'env_id': env_id,
          'episode_id': int(self._episode_ids[env_id]),
          'stage': stage.name,
          'stage_id': int(stage.value),
          'frame_id': int(terminal_row['frame_id']),
          'frames': int(self._episode_frames[env_id]),
          'mode': {2: '1v1', 3: '2v1', 4: '2v2'}[self._num_players],
          'scenario': self.scenario.name,
          'natural_start': self._scenario.natural_start(env_id),
          'winner_port': winner_port,
          'winner_team': winner_team,
          'team_stocks': team_stocks,
          'team_percents': team_percents,
          'characters': tuple(int(slot['char_id'][env_id]) for slot in slots),
          'assigned_characters': self._assignments['character'][env_id].tolist(),
          'stocks': stocks,
          'percents': percents,
          'match_ended': bool(terminal_row['match_ended']),
          'stockout': bool(terminal_row['stockout']),
          'max_frame_reached': bool(terminal_row['max_frame_reached']),
          **(dict(tail_timeout=bool(self._tail_timeout[env_id]),
                  inactivity_timeout=bool(self._inactivity_timeout[env_id]),
                  inactivity_frames=int(self._inactive_frames[env_id])) if self._stop_after_game else {}),
      })
      if combat is not None:
        self._completed_games[-1]['combat'] = [
            {name: player[name].item() for name in combat.dtype.names}
            for player in combat[env_id, :self._num_players]]
      if self.matchmaking is not None:
        self._completed_games[-1]['names'] = [self.matchmaking.names[int(n)]
                                              for n in self._assignments['name'][env_id]]

class CompatSimBatchedEnvironment(SimBatchedEnvironment):
  """Presents an interface compatible with slippi_ai.envs.BatchedEnvironment"""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)

    # Old (slower) async interface.
    # Match the existing env push/pop contract by seeding an initial observation.
    self._output_queue = collections.deque([
        self.current_state(needs_reset=np.ones(self._num_envs, dtype=np.bool_))
    ])

  @contextlib.contextmanager
  def run(self):
    try:
      yield self
    finally:
      self.stop()

  def reset(self, env_ids: tp.Sequence[int] | np.ndarray | None = None) -> EnvOutput:
    needs_reset = super().reset(env_ids)
    return self.current_state(needs_reset=needs_reset)

  def push(self, controllers: Controllers):
    self._output_queue.append(self.step(controllers))

  def pop(self) -> EnvOutput:
    return self._output_queue.popleft()

  def peek(self) -> EnvOutput:
    return self._output_queue[0]

  def step(self, controllers: Controllers) -> EnvOutput:
    needs_reset = self.advance(controllers)
    return self.current_state(needs_reset=needs_reset)

  def multi_step(self, controllers: list[Controllers]) -> list[EnvOutput]:
    return [self.step(c) for c in controllers]


# We use two different subclasses to avoid type signature clash on push/pop
class AsyncSimBatchedEnvironment(SimBatchedEnvironment):
  """Synchronously implements new async interface."""

  def __init__(self, *args, runahead: int = 0, **kwargs):
    super().__init__(*args, **kwargs)

    self._needs_reset = np.ones(self._num_envs, dtype=np.bool_)

    # New async interface
    self._capacity = runahead + 1
    self._read_index = 0
    self._write_index = 0
    self._pushed_minus_popped = 1
    self._trajectory_buffer = build_trajectory_buffer(
        GameBatch,
        batch_size=self._num_envs * self._num_players,
        rollout_length=self._capacity,
    )
    self._game_batch_buffers = [
        GameBatchBuffer(game_batch, self._num_players)
        for game_batch in self._trajectory_buffer.slots
    ]
    self._reward_buffer = np.empty((self._capacity, self._num_envs * self._num_players),
                                   native_reward.FRAME_DTYPE)
    self._outcome_buffer = np.empty((self._capacity, self._num_envs * self._num_players),
                                    OUTCOME_DTYPE)
    self._team_pass_buffer = np.zeros((self._capacity, self._num_envs, 2), np.uint32)
    self._team_hold_buffer = np.zeros((self._capacity, self._num_envs, *team_holds.SHAPE), np.uint32)
    self._assignment_buffer = np.empty((self._capacity, self._num_envs * self._num_players),
                                       ASSIGNMENT_DTYPE)
    self.write_current_game(
        self._game_batch_buffers[self._write_index], self._needs_reset)
    self.write_reward_data(self._reward_buffer[self._write_index], self._needs_reset)
    self.write_outcomes(self._outcome_buffer[self._write_index], self._needs_reset)
    self.write_assignments(self._assignment_buffer[self._write_index])
    self._team_pass_buffer[self._write_index, :, 0] = self.team_passes
    self._team_pass_buffer[self._write_index, :, 1] = self.team_pass_frames
    self._team_hold_buffer[self._write_index] = self.team_hold_counts

  def pop(self) -> GameBatch:
    self._pushed_minus_popped -= 1
    if self._pushed_minus_popped < 0:
      raise RuntimeError('not enough actions pushed')

    obs = self._trajectory_buffer.slots[self._read_index]
    self.reward_data = self._reward_buffer[self._read_index]
    self.outcome = self._outcome_buffer[self._read_index]
    self.assignments = self._assignment_buffer[self._read_index]
    self.team_pass_data = self._team_pass_buffer[self._read_index]
    self.team_hold_data = self._team_hold_buffer[self._read_index]
    self._read_index = (self._read_index + 1) % self._capacity
    return obs

  def push(self, controllers: Controllers):
    self._pushed_minus_popped += 1
    if self._pushed_minus_popped > self._capacity:
      raise RuntimeError('too many actions pushed')

    self._needs_reset = self.advance(controllers)
    self._write_index = (self._write_index + 1) % self._capacity
    self.write_current_game(
        self._game_batch_buffers[self._write_index], self._needs_reset)
    self.write_reward_data(self._reward_buffer[self._write_index], self._needs_reset)
    self.write_outcomes(self._outcome_buffer[self._write_index], self._needs_reset)
    self.write_assignments(self._assignment_buffer[self._write_index])
    self._team_pass_buffer[self._write_index, :, 0] = self.team_passes
    self._team_pass_buffer[self._write_index, :, 1] = self.team_pass_frames
    self._team_hold_buffer[self._write_index] = self.team_hold_counts

  def peek(self) -> GameBatch:
    if not (self._pushed_minus_popped > 0):
      raise RuntimeError('no observations available')
    self.reward_data = self._reward_buffer[self._read_index]
    self.outcome = self._outcome_buffer[self._read_index]
    self.assignments = self._assignment_buffer[self._read_index]
    self.team_pass_data = self._team_pass_buffer[self._read_index]
    self.team_hold_data = self._team_hold_buffer[self._read_index]
    return self._trajectory_buffer.slots[self._read_index]


def neutral_controllers(batch_size: int) -> Controller:
  shape = (int(batch_size),)
  return Controller(
      main_stick=Stick(
          x=np.full(shape, 0.5, dtype=np.float32),
          y=np.full(shape, 0.5, dtype=np.float32),
      ),
      c_stick=Stick(
          x=np.full(shape, 0.5, dtype=np.float32),
          y=np.full(shape, 0.5, dtype=np.float32),
      ),
      shoulder=np.zeros(shape, dtype=np.float32),
      buttons=Buttons(**{
          name: np.zeros(shape, dtype=np.bool_)
          for name in Buttons._fields
      }),
  )


def _slot_for_source(slots: np.ndarray, source_player: int) -> np.ndarray:
  for slot_index in range(slots.shape[1]):
    slot = slots[:, slot_index]
    if np.all(slot['source_player'] == int(source_player)):
      return slot
  raise RuntimeError(f'melee_sim gamestate did not contain source player {source_player}')


def _coerce_character(character) -> melee.Character:
  if isinstance(character, melee.Character):
    return character
  if isinstance(character, str):
    try:
      return _CHARACTER_BY_NAME[character.lower()]
    except KeyError as exc:
      raise ValueError(f'unsupported character {character!r}') from exc
  return melee.Character(character)
