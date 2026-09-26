"""Pipelined JAX rollout assembly from shared native simulator observations."""

import collections
import contextlib
import dataclasses
import logging
from pathlib import Path
import time
import typing as tp

import jax
import jax.numpy as jnp
import melee
from melee_sim import reward as native_reward
import numpy as np

from slippi_ai import observations, controller_nerfs
from slippi_ai import eval_lib
from slippi_ai import data
from slippi_ai import reward
from slippi_ai import sim_env
from slippi_ai import utils
from slippi_ai.sim_env.observations import OUTCOME_DTYPE, build_trajectory_buffer, trajectory_buffer_from_struct
from slippi_ai.sim_env.layout import Layout, loss_weights
from slippi_ai.sim_env.matchmaking import ASSIGNMENT_DTYPE
from slippi_ai.controller_heads import SampleOutputs
from slippi_ai.evaluators import GameOutcome, Port, Timings, Trajectory
from slippi_ai.jax.jax_utils import fast_map, slice_map, jit
from slippi_ai.policies import Platform

T = tp.TypeVar('T')

Agent = eval_lib.DelayedAgent | eval_lib.JaxDelayedAgent

class AgentInfo(tp.NamedTuple):
  agent: Agent
  ports: tuple[Port, ...]
  env_slice: slice | np.ndarray
  env_to_port_slices: tuple[slice, ...]
  agent_to_port_slices: tuple[slice, ...]
  name_lookup: np.ndarray | None = None
  # buffer: _TrajectoryStateBuffer

@jit
def jax_stack(list_of_trees: list[T]) -> T:
  """Stack a list of pytrees into a single pytree with an extra leading axis."""
  return utils.map_nt(lambda *xs: jnp.stack(xs, axis=0), *list_of_trees)

@jit
def replay_actions(sampled, recorded, mask):
  return jax.tree.map(lambda proposed, actual: jnp.where(mask, actual, proposed),
                      sampled, recorded)


class JaxSimRolloutWorker:
  """RolloutWorker-compatible adapter for JAX policies on one sim batch."""

  def __init__(
      self,
      *,
      agent_kwargs: tp.Mapping[int | tuple[int, ...], dict],
      dolphin_kwargs: tp.Union[dict, tp.Sequence[dict]],
      num_envs: int,
      rollout_length: int,
      per_agent_outputs: bool = True,
      use_fake_envs: bool = False,
      async_envs: bool = False,
      inner_batch_size: tp.Optional[int] = None,
      # NOTE: if copy_data is False, calling rollout a second time invalidates
      # the first rollout's trajectory data.
      copy_data: bool = True,
      keep_agent_outputs_on_device: bool = True,
      seed: int = 0,
      max_game_frames: int = 28800,
      agent_indices: tp.Mapping[int, np.ndarray] | None = None,
      stocks: int | tp.Sequence[int] = 4,
      endgame_capacity: int = 0,
      endgame_warmup: int = 128,
      collect_combat_stats: bool = False,
      matchmaking=None,
      combo_practice=False,
      combo_frozen_defender_envs=0,
      combo_practice_envs=None,
      adjudicate_timeouts=False,
      combo_defender_characters=None,
      combo_attacker_characters=None,
      combo_attacker_max_percent=0,
      combo_defender_high_percent_probability=0,
      combo_defender_nerfs=None,
      combo_practice_log_dir=None,
  ):
    self._num_envs = num_envs
    initial_kwargs = dolphin_kwargs if isinstance(dolphin_kwargs, dict) else dolphin_kwargs[0]
    self.ports = tuple(sorted(initial_kwargs['players']))
    if self.ports not in ((1, 2), (1, 2, 3), (1, 2, 3, 4)):
      raise ValueError('Sim rollout requires two, three, or four player ports.')
    self._num_players = self._num_envs * len(self.ports)
    self._rollout_length = rollout_length
    self._per_agent_outputs = per_agent_outputs
    self._copy_data = copy_data
    self._keep_agent_outputs_on_device = keep_agent_outputs_on_device
    self.matchmaking = matchmaking

    self._batch_slice_by_port = {
        port: slice(i * self._num_envs, (i + 1) * self._num_envs)
        for i, port in enumerate(self.ports)
    }
    if isinstance(dolphin_kwargs, dict):
      dolphin_kwargs = [dolphin_kwargs.copy() for _ in range(self._num_envs)]
    elif self._num_envs != len(dolphin_kwargs):
      raise ValueError(
          f'num_envs={self._num_envs} does not match '
          f'{len(dolphin_kwargs)} dolphin kwargs entries.')
    else:
      dolphin_kwargs = list(dolphin_kwargs)


    self.layout = Layout([kwargs['players'] for kwargs in dolphin_kwargs],
                         combo_practice=combo_practice,
                         combo_frozen_defender_envs=combo_frozen_defender_envs,
                         combo_practice_envs=combo_practice_envs)
    stages = []
    for group in self.layout.groups:
      pool = sim_env.SUPPORTED_STAGES if group.num_players == 2 else sim_env.DOUBLES_STAGES
      for index, kwargs in enumerate(dolphin_kwargs[group.start:group.stop]):
        stage = kwargs['stage']
        if stage == melee.Stage.RANDOM_STAGE:
          stage = pool[index % len(pool)]
        if group.num_players > 2 and stage == melee.Stage.FOUNTAIN_OF_DREAMS:
          raise ValueError('Fountain of Dreams is only available for 1v1 environments')
        stages.append(stage)
    combo_envs = np.zeros(num_envs, bool)
    for group in self.layout.groups:
      if group.name.startswith('combo'):
        combo_envs[group.start:group.stop] = True
    self._num_players = self.layout.num_players
    self._flat_actions = agent_indices is not None
    if len(self.layout.groups) > 1 and (not self._flat_actions or not async_envs):
      raise ValueError('Mixed sim groups require explicit agent_indices and async_envs=True')
    if self._flat_actions and not per_agent_outputs:
      raise ValueError('Explicit agent_indices require per_agent_outputs=True')
    self._flat_controllers = sim_env.neutral_controllers(self._num_players)
    if self._flat_actions:
      all_indices = np.concatenate(list(agent_indices.values()))
      if not np.array_equal(np.sort(all_indices), np.arange(self._num_players)):
        raise ValueError('agent_indices must partition the complete player batch')

    self._agents: list[AgentInfo] = []
    execution_configs = [{} for _ in range(num_envs)]
    execution_ports = np.concatenate([np.repeat(np.arange(1, g.num_players + 1), g.num_envs)
                                       for g in self.layout.groups])
    self._port_to_agent: dict[Port, Agent] = {}
    given_ports = set[Port]()

    for ports, kwargs in agent_kwargs.items():
      if isinstance(ports, int):
        ports = (ports,)

      for port in ports:
        if port not in self.ports:
          raise ValueError(f'Invalid port {port} in agent_kwargs, expected one of {self.ports}')
        if port in given_ports:
          raise ValueError(f'Multiple entries for port {port} in agent_kwargs')
        given_ports.add(port)

      if kwargs.get('async_inference', False):
        raise ValueError('Sim rollout pipelines inference directly; set async_inference=False.')

      # TODO: check that agent's character matches the env
      agent = eval_lib.build_delayed_agent(
          console_delay=0,
          batch_size=(len(agent_indices[ports[0]]) if self._flat_actions
                    else len(ports) * self._num_envs),
          **kwargs)
      self._port_to_agent[ports[0]] = agent
      if rollout_length % agent.batch_steps != 0:
        raise ValueError(f'agent batch steps ({agent.batch_steps}) must divide rollout length ({rollout_length})')

      if all(b == a + 1 for a, b in zip(ports, ports[1:])):
        env_slice = slice((ports[0] - 1) * num_envs, ports[-1] * num_envs)
      else:
        env_slice = np.concatenate([
            np.arange((port - 1) * num_envs, port * num_envs) for port in ports])

      env_to_port_slices = tuple(
          slice((port - 1) * self._num_envs, port * self._num_envs)
          for port in ports
      )

      agent_to_port_slices = tuple(
          slice(i * self._num_envs, (i + 1) * self._num_envs)
          for i in range(len(ports))
      )

      if self._flat_actions:
        indices = np.asarray(agent_indices[ports[0]], dtype=np.int64)
        env_slice = (slice(int(indices[0]), int(indices[-1]) + 1)
                     if np.all(np.diff(indices) == 1) else indices)
        env_to_port_slices = (env_slice,)
        agent_to_port_slices = (slice(0, len(indices)),)

      execution_config = controller_nerfs.config_from_checkpoint(kwargs['state']['config'])
      for row in np.arange(self._num_players)[env_slice]:
        port = int(execution_ports[row])
        config = (dataclasses.replace(execution_config, enabled=combo_defender_nerfs)
                  if combo_envs[self.layout.env_indices[row]] and port == 1
                  and combo_defender_nerfs is not None
                  else execution_config)
        execution_configs[self.layout.env_indices[row]][port] = config

      name_lookup = None
      if matchmaking is not None:
        name_map = kwargs['state']['name_map']
        name_lookup = np.array([eval_lib.get_name_code(kwargs['state'], name)
                               if name in name_map else -1 for name in matchmaking.names], np.int32)
        for team in np.unique(self.layout.teams[env_slice]):
          required = {n for names in matchmaking.allowed[int(team)] for n in names}
          if any(name_lookup[n] < 0 for n in required):
            raise ValueError('Character/name allowlist references a name absent from the checkpoint')
      self._agents.append(AgentInfo(
          agent=agent,
          ports=ports,
          env_slice=env_slice,
          env_to_port_slices=env_to_port_slices,
          agent_to_port_slices=agent_to_port_slices,
          name_lookup=name_lookup,
      ))

    if not self._flat_actions and given_ports != set(self.ports):
      raise ValueError(f'Got agent kwargs for ports {given_ports}, expected {self.ports}')

    # Initialize prev_agent_outputs queues with a single dummy action
    self._prev_agent_outputs = collections.deque[list[SampleOutputs]]()
    self._prev_agent_outputs.append([
        agent_info.agent.dummy_sample_outputs
        for agent_info in self._agents
    ])

    # Translate the Dolphin-style environment config into the smaller sim env
    # config. The sim path still accepts the same high-level launch config as
    # the generic rollout worker.
    dolphin_kwargs_0 = dolphin_kwargs[0]
    # Get the environment to run ahead as much as possible.
    # Because we push env states to the agents once per main loop iteration,
    # we need to leave each agent with at least batch_steps - 1 actions in its
    # buffer. This ensures that the agent will have enough env states pushed to
    # take a multi_step just as its output queue runs out.
    max_env_runahead = min(
        info.agent.delay - (info.agent.batch_steps - 1)
        for info in self._agents)

    # We always want a second agent multi_step to be in flight before we start
    # retrieving the results of the first multi_step. This allows jax to overlap
    # the execution of the first multi_step with the pushing of env states for
    # the second multi_step. We accomplish this by giving each agent at least
    # batch_steps slack.
    target_env_runahead = min(
        info.agent.delay - (2 * info.agent.batch_steps - 1)
        for info in self._agents)
    target_env_runahead = max(target_env_runahead, 1)

    if max_env_runahead < 0:
      raise ValueError('Policy delay cannot accommodate the inference batch_steps.')
    self._env_runahead = min(max_env_runahead, target_env_runahead)
    logging.info("env_runahead=%d", self._env_runahead)

    self._async_envs = async_envs
    self._inner_batch_size = inner_batch_size
    self._env_kwargs = dict(
        num_envs=self._num_envs,
        players=[kwargs['players'] for kwargs in dolphin_kwargs],
        stage=stages,
        max_frame_id=(
            -1 if dolphin_kwargs_0['infinite_time'] else max_game_frames - 123),
        fake=use_fake_envs,
        frame_buffer_length=max(16, self._env_runahead + 2),
        runahead=self._env_runahead,
        seed_offset=seed,
        stocks=stocks,
        collect_combat_stats=collect_combat_stats,
        matchmaking=matchmaking,
        controller_nerfs=execution_configs,
        combo_practice=combo_practice,
        adjudicate_timeouts=adjudicate_timeouts,
        combo_defender_characters=combo_defender_characters,
        combo_attacker_characters=combo_attacker_characters,
        combo_attacker_max_percent=combo_attacker_max_percent,
        combo_defender_high_percent_probability=combo_defender_high_percent_probability,
        combo_practice_trace_dir=(None if not combo_practice_log_dir else
                                  str(Path(combo_practice_log_dir) / 'traces')),
    )
    self._practice_metrics = None
    if async_envs:
      self._env_kwargs['combo_frozen_defender_envs'] = combo_frozen_defender_envs
      self._env_kwargs['combo_practice_envs'] = combo_practice_envs
    elif combo_frozen_defender_envs:
      raise ValueError('Frozen combo defenders require async environments')
    if combo_practice:
      from slippi_ai.sim_env.combo_practice import Metrics
      self._practice_metrics = Metrics(combo_practice_log_dir)

    self._replay_history = None
    if endgame_capacity or combo_practice:
      if not async_envs or use_fake_envs or not per_agent_outputs:
        raise ValueError('Fresh practice and endgame replay require real async sim envs and per-agent outputs')
      if any(info.agent._batch_steps == 0 for info in self._agents):
        raise ValueError('Endgame replay requires batched JAX inference')
      delays = {info.agent.delay for info in self._agents}
      if len(delays) != 1:
        raise ValueError('Endgame agents must have the same action delay')
      delay = delays.pop()
      if endgame_capacity and endgame_warmup < delay:
        raise ValueError('Endgame warmup must cover action delay')
      self._env_kwargs.update(endgame_capacity=endgame_capacity,
                              endgame_warmup=endgame_warmup, action_delay=delay)
      from slippi_ai.sim_env.endgames import REPLAY_DTYPE, replay_inputs
      self._replay_raw = np.empty((rollout_length + 1, self._num_players), REPLAY_DTYPE)
      self._replay_history = trajectory_buffer_from_struct(replay_inputs(self._replay_raw))
      self._forced_buffers = [info.agent.embed_controller.dummy((len(info.agent.name_code),))
                              for info in self._agents]
      self._seed_buffers = [info.agent.embed_controller.dummy((len(info.agent.name_code),))
                            for info in self._agents]
    self._build_env()
    self._needs_reset = np.ones(self._num_envs, dtype=np.bool_)
    # TODO: consider per-agent buffers to avoid some extra slicing
    self._state_buffer = build_trajectory_buffer(
        sim_env.GameBatch,
        batch_size=self._num_players,
        rollout_length=self._rollout_length + 1)
    self._team_passes = np.empty((rollout_length + 1, self._num_envs), np.uint32)
    self._team_pass_frames = np.empty_like(self._team_passes)
    self._reward_data = np.empty((self._rollout_length + 1, self._num_players),
                                 native_reward.FRAME_DTYPE)
    self._outcomes = np.empty((self._rollout_length + 1, self._num_players),
                              OUTCOME_DTYPE)
    self._names = np.empty((self._rollout_length + 1, self._num_players), data.NAME_DTYPE)
    self._assignments = np.empty((self._rollout_length + 1, self._num_players), ASSIGNMENT_DTYPE)

    # Start env runahead
    for _ in range(self._env_runahead):
      self._push_actions()

  def start(self):
    pass

  @contextlib.contextmanager
  def run(self):
    try:
      self.start()
      yield
    finally:
      self.stop()

  def stop(self):
    self._env.stop()

  def active_sim_games(self) -> list[dict[str, int | str]]:
    return self._env.active_games()

  def reset_env(self):
    raise NotImplementedError('Sim games reset at episode boundaries; rebuild the worker for a global reset.')

  def update_variables(self, updates: tp.Mapping[Port, tp.Any]):
    for port, update in updates.items():
      # When using merged agents, we key the agent only by its first port, but
      # the learner doesn't know this and will send updates for all ports.
      # TODO: make the merged agent interface explicit. Currently we need to
      # "hide" it because the dolphin evaluator doesn't support it.
      if port not in self._port_to_agent:
        continue
      self._port_to_agent[port].policy.set_state(update)

  def _push_actions(self, timings: tp.Optional[dict] = None):
    """Pop actions from the agents and push them to the environment."""
    agent_outputs: list[SampleOutputs] = []
    controllers = self._flat_controllers if self._flat_actions else {}

    for agent_info in self._agents:
      agent = agent_info.agent

      # Note: game_batch contains mutable views: the agent should write these
      # into its own internal state if it needs to reference them later, e.g.
      # if it batches steps across time.
      pop_start = time.perf_counter()
      output = agent.pop()
      if agent.policy.platform is Platform.JAX and not self._keep_agent_outputs_on_device:
        output = jax.device_get(output)
      agent_outputs.append(output)

      controller = output.controller_state
      if agent.policy.platform is Platform.JAX:
        # Ensure the controller state is on the host before decoding.
        controller = jax.device_get(controller)
      decoded_controllers = agent.embed_controller.decode(controller)
      # TODO: send actions to the environment without slicing by port
      if self._flat_actions:
        if len(self._agents) == 1:
          controllers = decoded_controllers
        else:
          def copy_controller(dst, src):
            dst[agent_info.env_slice] = src
          fast_map(copy_controller, controllers, decoded_controllers)
      else:
        for port, port_slice in zip(agent_info.ports, agent_info.agent_to_port_slices):
          controllers[port] = slice_map(port_slice, decoded_controllers)

      if timings:
        elapsed = time.perf_counter() - pop_start
        elapsed_per_port = elapsed / len(agent_info.ports)
        for port in agent_info.ports:
          timings[f'agent_pop'][port] += elapsed_per_port

    self._prev_agent_outputs.append(agent_outputs)

    push_start = time.perf_counter()
    self._env.push(controllers)
    if timings:
      timings['env_push'] += time.perf_counter() - push_start

  def rollout(
      self,
      num_steps: int,
      verbose: bool = False,
  ) -> tuple[tp.Mapping[Port, Trajectory], Timings]:
    timings: dict = collections.defaultdict(float)
    for key in ['agent_step', 'agent_pop']:
      timings[key] = collections.defaultdict(float)

    if num_steps != self._rollout_length:
      raise ValueError(
          f'JaxSimRolloutWorker was built for rollout_length={self._rollout_length}, '
          f'got rollout({num_steps}).')

    state_buffer = self._state_buffer

    action_buffers: list[list[SampleOutputs]] = [
        [] for _ in self._agents
    ]

    initial_states = [
        agent_info.agent.hidden_state
        for agent_info in self._agents
    ]

    if verbose:
      import tqdm
      step_iter = tqdm.trange(num_steps, desc='Rollout', unit='step')
    else:
      step_iter = range(num_steps)

    def record_state(
        game_batch: sim_env.GameBatch,
        prev_agent_outputs: list[SampleOutputs],
        t: int,
    ):
      copy_start = time.perf_counter()

      fast_map(np.copyto, state_buffer.slots[t], game_batch)
      np.copyto(self._reward_data[t], self._env.reward_data)
      np.copyto(self._outcomes[t], self._env.outcome)
      np.copyto(self._assignments[t], self._env.assignments)
      self._team_passes[t] = self._env.team_pass_data[:, 0]
      self._team_pass_frames[t] = self._env.team_pass_data[:, 1]
      for info in self._agents:
        names = info.agent.name_code
        if info.name_lookup is not None:
          ids = self._assignments[t]['name'][info.env_slice]
          if np.any(ids < 0) or np.any(ids >= len(info.name_lookup)):
            raise RuntimeError('Simulator published an invalid conditioning name ID')
          names = info.name_lookup[ids]
          if np.any(names < 0):
            raise RuntimeError('Simulator assigned a name missing from this player checkpoint')
        self._names[t, info.env_slice] = names
      if self._replay_history is not None:
        np.copyto(self._replay_raw[t].view(np.uint8), self._env.replay_frame.view(np.uint8))

      for buffer, output in zip(action_buffers, prev_agent_outputs):
        buffer.append(output)

      timings['state_copy'] += time.perf_counter() - copy_start

    for t in step_iter:
      env_pop_start = time.perf_counter()
      game_batch = self._env.pop()

      record_state(game_batch, self._prev_agent_outputs.popleft(), t)
      timings['env_pop'] += time.perf_counter() - env_pop_start

      for agent_index, agent_info in enumerate(self._agents):
        agent = agent_info.agent

        if len(self._agents) == 1:
          # If there's only one agent, we can skip the slicing.
          agent_inputs = game_batch
        else:
          agent_inputs = slice_map(agent_info.env_slice, game_batch)

        # Note: game_batch contains mutable views: the agent should write these
        # into its own internal state if it needs to reference them later, e.g.
        # if it batches steps across time.
        push_start = time.perf_counter()
        if agent_info.name_lookup is not None:
          agent.set_name_code(self._names[t, agent_info.env_slice])
        if self._replay_history is None:
          filtered_game = agent.push(agent_inputs.game, agent_inputs.needs_reset)
        else:
          replay = slice_map(agent_info.env_slice, self._env.replay_inputs)
          from slippi_ai.sim_env.endgames import encode_selected
          recorded = encode_selected(agent.embed_controller, replay.future, replay.forced,
                                     self._forced_buffers[agent_index])
          seed = encode_selected(agent.embed_controller, replay.seed, replay.seed_forced,
                                  self._seed_buffers[agent_index])
          filtered_game = agent.push(agent_inputs.game, agent_inputs.needs_reset,
                     forced=(recorded, replay.forced, seed, replay.seed_forced))

        if agent.observation_filter.config.animation.mask:
          observations.copy_filtered_actions(
              state_buffer.slots[t].game, filtered_game, agent_info.env_slice)

        elapsed = time.perf_counter() - push_start
        elapsed_per_port = elapsed / len(agent_info.ports)
        for port in agent_info.ports:
          timings['agent_step'][port] += elapsed_per_port

      # Feed the actions from the agents into the environment.
      self._push_actions(timings)

    # Capture the T+1 terminal observation and assemble the learner trajectory
    # trees expected by the existing PPO path.
    record_state(self._env.peek(), self._prev_agent_outputs[0], num_steps)
    for info in self._agents:
      if info.agent.observation_filter.config.animation.mask:
        endpoint = slice_map(info.env_slice, self._env.peek())
        filtered = info.agent.observation_filter.filter(
            endpoint.game, endpoint.needs_reset, advance=False)
        observations.copy_filtered_actions(
            state_buffer.slots[num_steps].game, filtered, info.env_slice)

    build_start = time.perf_counter()
    rewards = reward.ko_diff(state_buffer.time_major.game)

    # Record the delayed actions.
    assert len(self._prev_agent_outputs) == 1 + self._env_runahead
    remaining_actions = list(self._prev_agent_outputs)[1:]

    trajectories: dict[Port, Trajectory] = {}
    for i, agent_info in enumerate(self._agents):
      initial_state = initial_states[i]
      agent = agent_info.agent
      env_slice = agent_info.env_slice
      encode_game = (agent.policy.encode_game if agent.policy.platform is Platform.JAX
                     else agent.policy.embed_game.from_state)

      actions = action_buffers[i]
      if agent.policy.platform is Platform.JAX and self._keep_agent_outputs_on_device:
        # Keep jax SampleOutputs on device for consumption by the learner.
        actions = jax_stack(actions)
      else:
        actions = fast_map(utils.stack, *actions)

      delayed_actions = [actions[i] for actions in remaining_actions]
      num_left = agent_info.agent.delay - self._env_runahead
      delayed_actions.extend(agent_info.agent.peek_n(num_left))

      if self._per_agent_outputs:
        if self._copy_data:
          slice_trajectory = lambda x: x[:, env_slice].copy()
        else:
          slice_trajectory = lambda x: x[:, env_slice]
        states = fast_map(slice_trajectory, state_buffer.time_major)
        trajectory = Trajectory(
            states=encode_game(states.game),
            name=slice_trajectory(self._names),
            actions=actions,
            rewards=rewards[:, env_slice].astype(np.float32),
            is_resetting=states.needs_reset,
            initial_state=initial_state,
            delayed_actions=delayed_actions,
            reward_data=slice_trajectory(self._reward_data),
            outcome=GameOutcome(*(slice_trajectory(self._outcomes[name])
                                  for name in GameOutcome._fields)),
        )
        warmup = None
        if self._replay_history is not None:
          replay = slice_map((slice(None), env_slice), self._replay_history.time_major)
          warmup = replay.warmup
          trajectory = trajectory._replace(value_actions=actions.controller_state)
          from slippi_ai.sim_env.endgames import encode_selected
          trajectory = trajectory._replace(
              policy_seed=encode_selected(agent.embed_controller, replay.seed, replay.seed_forced),
              policy_seed_mask=replay.seed_forced)
          if np.any(replay.previous_forced):
            recorded = encode_selected(agent.embed_controller, replay.previous, replay.previous_forced)
            trajectory = trajectory._replace(value_actions=replay_actions(
                actions.controller_state, recorded, replay.previous_forced))
        if self._flat_actions or self._replay_history is not None:
          trajectory = trajectory._replace(loss_weights=loss_weights(
              trajectory, self.layout, env_slice, agent.delay, warmup))
        trajectories[agent_info.ports[0]] = trajectory
      else:
        for port, env_to_port_slice, agent_to_port_slice in zip(
            agent_info.ports, agent_info.env_to_port_slices, agent_info.agent_to_port_slices):

          if self._copy_data:
            slice_trajectory = lambda x: x[:, env_to_port_slice].copy()
          else:
            slice_trajectory = lambda x: x[:, env_to_port_slice]

          states = fast_map(slice_trajectory, state_buffer.time_major)
          trajectories[port] = Trajectory(
              states=encode_game(states.game),
              name=slice_trajectory(self._names),
              actions=slice_map((slice(None), agent_to_port_slice), actions),
              rewards=rewards[:, env_to_port_slice].astype(np.float32),
              is_resetting=states.needs_reset,
              initial_state=slice_map(agent_to_port_slice, initial_state),
              delayed_actions=slice_map(agent_to_port_slice, delayed_actions),
              reward_data=slice_trajectory(self._reward_data),
              outcome=GameOutcome(*(slice_trajectory(self._outcomes[name])
                                    for name in GameOutcome._fields)),
          )

    timings['trajectory_build'] = time.perf_counter() - build_start
    timing = jax.tree.map(lambda x: x / num_steps, timings)

    mode_stats = {}
    warm_frames = 0
    damage = handoff_damage = eligible_frames = 0.0
    offstage_teammate_damage = offstage_teammate_hits = 0.0
    rest_wake_damage = rest_wakes = 0.0
    for group in self.layout.groups:
      warm = (0 if self._replay_history is None else
              int(self._replay_history.time_major.warmup[:num_steps,
                  group.player_start:group.player_start + group.num_envs].sum()))
      warm_frames += warm
      mode_stats[group.name] = dict(
          envs=group.num_envs, inference_players=group.num_envs * group.num_players,
          warmup_fraction=warm / (num_steps * group.num_envs))
      passes = int(self._team_passes[1:, group.start:group.stop].sum())
      pass_frames = int(self._team_pass_frames[1:, group.start:group.stop].sum())
      mode_stats[group.name].update(team_passes=passes, team_pass_frames=pass_frames,
          team_passes_per_minute=3600 * passes / max(pass_frames, 1))
      # One perspective per physical game avoids counting doubles events four times.
      lanes = slice(group.player_start, group.player_start + group.num_envs)
      packet = self._reward_data[:, lanes]
      eligible = ~packet['is_resetting'][1:].astype(bool)
      if self._replay_history is not None:
        eligible &= ~self._replay_history.time_major.warmup[1:, lanes]
      active = (packet['players']['stocks'][:-1] > 0) & eligible[..., None]
      damage += np.sum(np.maximum(np.diff(packet['players']['percent'], axis=0), 0) * active)
      handoff_damage += np.sum(packet['players']['handoff_damage'][1:] * active)
      offstage_teammate_damage += np.sum(packet['players']['offstage_teammate_damage'][1:] * active)
      offstage_teammate_hits += np.sum(packet['players']['offstage_teammate_hits'][1:] * active)
      rest_wake_damage += np.sum(packet['players']['rest_wake_damage'][1:] * active)
      rest_wakes += np.sum(packet['players']['rest_wakes'][1:] * eligible[..., None])
      eligible_frames += np.sum(eligible)
    assignment_stats = {}
    if self.matchmaking is not None:
      changed = self._assignments[1:] != self._assignments[:-1]
      if np.any(changed & ~state_buffer.time_major.needs_reset[1:]):
        raise RuntimeError('Character/name assignment changed without an episode reset')
      assignment_stats['changed_player_slots'] = int(changed.sum())
      for group in self.layout.groups:
        mode = group.name
        assigned = self._assignments[:-1, group.player_slice]
        group_stats = {}
        for index, character in enumerate(self.matchmaking.characters):
          for name in sorted({n for team in self.matchmaking.allowed for n in team[index]}):
            selected = (assigned['character'] == character) & (assigned['name'] == name)
            label = f'{melee.Character(character).name.lower()}/{self.matchmaking.names[name]}'
            group_stats[label] = dict(frames=int(selected.sum()), fraction=float(selected.mean()))
        assignment_stats[mode] = group_stats
    bank = getattr(self._env, 'endgame_bank', None)
    completed = self._env.pop_completed_games()
    practice_stats = {} if self._practice_metrics is None else self._practice_metrics.record(
        [game for game in completed if game['mode'] == 'combo_practice'])
    return trajectories, {
        'modes': mode_stats,
        'reward': dict(
            damage_per_game_frame=float(damage / max(eligible_frames, 1)),
            handoff_damage_per_game_frame=float(handoff_damage / max(eligible_frames, 1)),
            handoff_damage_fraction=float(handoff_damage / max(damage, 1e-6)),
            offstage_teammate_damage_per_game_frame=float(offstage_teammate_damage / max(eligible_frames, 1)),
            offstage_teammate_hits_per_minute=float(3600 * offstage_teammate_hits / max(eligible_frames, 1)),
            rest_wake_damage_per_game_frame=float(rest_wake_damage / max(eligible_frames, 1)),
            rest_wakes_per_minute=float(3600 * rest_wakes / max(eligible_frames, 1))),
        'endgames': {} if bank is None else bank.stats(),
        'combo_practice': practice_stats,
        'matchmaking': assignment_stats,
        'live_env_fraction': 1 - warm_frames / (num_steps * self._num_envs),
        'timing': timing,
        'unexpected_reset': np.concatenate([
            state_buffer.time_major.needs_reset[1:, g.player_start:g.player_start + g.num_envs]
            for g in self.layout.groups], axis=1),
        'completed_games': completed,
    }

  def _build_env(self):
    if self._async_envs:
      assert self._inner_batch_size is not None
      self._env = sim_env.MultiprocessSimEnvironment(
          **self._env_kwargs,
          inner_batch_size=self._inner_batch_size,
      )
    else:
      self._env = sim_env.AsyncSimBatchedEnvironment(**self._env_kwargs)

  def combo_practice_summary(self):
    return self._practice_metrics.summary()

  def combo_practice_interval(self):
    return self._practice_metrics.flush()
