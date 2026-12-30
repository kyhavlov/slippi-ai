"""One permanent imitation slot and three rotating, inference-only snapshots."""

import logging

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.jax import jax_utils
from slippi_ai.sim_env.observations import TEAM_IDS

SLOTS = 4


def frozen_rows(layout):
  """Partition whole opposing teams into equal batches, pinning teacher seats."""
  slots = [[] for _ in range(SLOTS)]
  teams = []
  for group in layout.groups:
    roles = group.scenario.policies
    if all(role == 'main' for role in roles):
      continue
    ports = [i for i, role in enumerate(roles) if role != 'main']
    team = TEAM_IDS[group.num_players][ports[0]]
    if (ports != [i for i, t in enumerate(TEAM_IDS[group.num_players]) if t == team]
        or len({roles[i] for i in ports}) != 1):
      raise ValueError(f'{group.name}: freeze exactly one whole team')
    for env in range(group.num_envs):
      rows = [group.player_start + p * group.num_envs + env for p in ports]
      if roles[ports[0]] == 'teacher':
        slots[0].extend(rows)
      else:
        teams.append(rows)
  # Place pairs before singletons so no doubles team has to straddle a boundary.
  for team in sorted(teams, key=len, reverse=True):
    min(slots, key=len).extend(team)
  if not slots[0] or len(set(map(len, slots))) != 1:
    raise ValueError(f'Need four equal frozen slots, got {list(map(len, slots))}')
  return np.asarray(slots, dtype=np.intp).reshape(-1)


def validate(config):
  opp = config.opponent
  if (type(opp.pool_interval) is not int or opp.pool_interval < 1 or
      opp.train or opp.update_interval is not None or opp.type.value != 'self'):
    raise ValueError('Opponent pool requires a positive interval, self, train=false and no update_interval')
  if config.learner.ppo.num_epochs != 1:
    raise ValueError('Opponent snapshots require one PPO epoch per rollout update')
  if not (config.actor.use_sim_envs and config.actor.async_envs and config.agent.compile):
    raise ValueError('Opponent pool requires compiled async simulator training')


class OpponentPool:
  """The actor owns one fixed row order and one state/queue per physical player.

  When a slot rotates, finish current games with the outgoing model. During
  that transition, vmap one extra copy of the slot inputs and select the
  output and next state by episode. Replay warmups also count as game starts.
  """

  def __init__(self, interval, seed, accepted=0, saved=None):
    self.interval = interval
    self.seed = seed
    self.draw = 0
    self.updates = [0] * SLOTS
    self.retiring = {}
    self.weights = None
    self._saved = saved
    # Store the history of interval changes, not a second copy of the pool.
    # This lets us validate ages across later restarts, including before the
    # first new rotation. Each schedule applies strictly after its boundary.
    self.schedule = [(0, interval)]
    if saved is None:
      if accepted >= interval:
        raise ValueError('Missing opponent snapshots for resumed training')
      return
    self.schedule = list(saved.get('schedule', [(0, saved['interval'])]))
    if (not self.schedule or self.schedule[0][0] != 0 or
        self.schedule[-1][1] != saved['interval']):
      raise ValueError('Invalid opponent rotation schedule')
    ends = [start for start, _ in self.schedule[1:]] + [accepted]
    for (start, period), end in zip(self.schedule, ends):
      if period < 1 or start > end:
        raise ValueError('Invalid opponent rotation interval')
      for step in range((start // period + 1) * period, end + 1, period):
        self.updates[self._oldest()] = step
    if (saved['updates'] != self.updates or
        set(saved['snapshots']) != set(self.updates) - {0}):
      raise ValueError('Opponent snapshot ages disagree with the accepted policy counter')
    if interval != saved['interval']:
      self.schedule.append((accepted, interval))

  def _oldest(self):
    return min(range(1, SLOTS), key=self.updates.__getitem__)

  def bind(self, policy, sample, dtype, batch_size):
    looped = getattr(policy.network, 'looped', False)
    timings = ((19, 4), (18, 6)) if looped else ((18, 6),)
    if (policy.delay, policy.frame_skip) not in timings or batch_size % SLOTS:
      raise ValueError('Opponent pool requires supported chunk timing and four equal batches')
    self.width = batch_size // SLOTS
    self.pending = np.zeros((SLOTS, self.width), bool)
    self.dtype = dtype
    graph = nnx.graphdef(policy)
    anchor = self._copy(policy.get_state(to_numpy=False))
    self.slots = [anchor] * SLOTS
    if self._saved is not None:
      for i, update in enumerate(self.updates):
        if update:
          snapshot = self._saved['snapshots'][update]
          if jax.tree.structure(snapshot) != jax.tree.structure(anchor) or any(
              x.shape != y.shape or x.dtype != y.dtype for x, y in zip(
                  jax.tree.leaves(snapshot), jax.tree.leaves(anchor), strict=True)):
            raise ValueError('Incompatible frozen opponent state')
          self.slots[i] = jax.device_put(snapshot)
      self._saved = None

    def one(state, key, game_reset, names, previous, hidden):
      return sample(nnx.merge(graph, state), nnx.Rngs(key),
                    game_reset, names, previous, hidden)

    packer = jax_utils.ArgPacker(0)

    @jax.jit
    def batched(weights, key, inputs, names, previous, hidden, source, take):
      # Split on seats, preserving time within POST and controller histories.
      def split(x):
        rows = x.reshape(SLOTS, self.width, *x.shape[1:])
        return rows if source is None else rows[source]

      def split_time(x):
        return split(x.swapaxes(0, 1)).swapaxes(1, 2)

      game, reset = packer.unpack(inputs)
      state = (jax.tree.map(split_time if looped else split, game), split(reset))
      ids, memory = jax.tree.map(split, (names, hidden))
      prev = jax.tree.map(split_time, previous)
      keys = jax.random.split(jax.random.fold_in(jax.random.key(self.seed), key), SLOTS)
      (outputs, block), memory = jax.vmap(one)(
          weights, keys if source is None else keys[source], state, ids, prev, memory)

      def join(x):
        flat = x.reshape(-1, *x.shape[2:])
        return flat if take is None else flat[take]

      actions = jax.tree.map(lambda x: join(x.swapaxes(1, 2)).swapaxes(0, 1), block)
      return (jax.tree.map(join, outputs), actions), jax.tree.map(join, memory)

    def infer(inputs, names, previous, hidden):
      source = take = None
      if self.retiring:
        self.pending &= ~inputs[1].reshape(self.pending.shape)
        for slot in tuple(self.retiring):
          if not self.pending[slot].any():
            del self.retiring[slot]
            self.weights = None
      if self.retiring:
        source = np.array([*range(SLOTS), *self.retiring], np.int32)
        take = np.arange(batch_size, dtype=np.int32).reshape(self.pending.shape)
        for idx, slot in enumerate(self.retiring, SLOTS):
          take[slot, self.pending[slot]] += (idx - slot) * self.width
        take = take.ravel()
      if self.weights is None:
        self.weights = jax.tree.map(lambda *xs: jnp.stack(xs), *self.slots, *self.retiring.values())
      self.draw += 1
      return batched(self.weights, np.uint32(self.draw), packer.pack(inputs),
                     names, previous, hidden, source, take)

    return infer

  def _copy(self, state):
    # Learner buffers may be donated on the very next update.
    return jax.tree.map(jnp.copy, jax_utils.cast_floats_to_dtype(state, self.dtype))

  def advance(self, accepted, policy_variables):
    if accepted <= max(self.updates) or accepted % self.interval:
      return
    slot = self._oldest()
    if slot in self.retiring:
      raise RuntimeError('Rotation lapped unfinished games. Increase pool_interval.')
    self.retiring[slot] = self.slots[slot]
    self.pending[slot] = True
    self.slots[slot] = self._copy(policy_variables(to_numpy=False))
    self.updates[slot] = accepted
    self.weights = None
    logging.info('Opponent slots at actor %s: %s (new games only)', accepted, self.updates)

  def stats(self):
    return {f'slot_{i}': dict(update=update, awaiting_reset=int(self.pending[i].sum()))
            for i, update in enumerate(self.updates)}

  def checkpoint(self):
    # Simulator games restart on resume, so no retiring policy is needed.
    return dict(interval=self.interval, schedule=self.schedule.copy(), updates=self.updates.copy(),
                snapshots={u: jax.device_get(s) for u, s in zip(self.updates, self.slots) if u})
