"""Character-balanced match starts with character-specific name conditioning."""

import dataclasses
import itertools

import melee
import numpy as np

from slippi_ai import nametags
from slippi_ai.sim_env.observations import TEAM_IDS


ASSIGNMENT_DTYPE = np.dtype([('character', np.int16), ('name', np.int16)])


def allowed_names(spec, characters, default_names):
  """Resolve ALL and character entries; aliases never get extra sampling weight."""
  if not spec:
    names = tuple(dict.fromkeys(nametags.normalize_name(n.strip()) for n in default_names))
    if not names or any(not n for n in names):
      raise ValueError('At least one nonempty conditioning name is required')
    return tuple(names for _ in characters)
  entries = {}
  current = None
  for token in spec.split(','):
    token = token.strip()
    if not token:
      raise ValueError('Empty name in character/name allowlist')
    if ':' in token:
      key, token = token.split(':', 1)
      key = key.strip().upper()
      if key != 'ALL' and key not in melee.Character.__members__:
        raise ValueError(f'Unknown character in name allowlist: {key}')
      current = key
      entries.setdefault(current, [])
    if current is None or not token.strip():
      raise ValueError('Use character:name entries, optionally preceded by ALL:name')
    entries[current].append(nametags.normalize_name(token.strip()))
  result = []
  for character in characters:
    names = tuple(dict.fromkeys(entries.get('ALL', []) +
                                entries.get(melee.Character(character).name, [])))
    if not names:
      raise ValueError(f'No conditioning names allowed for {melee.Character(character).name}')
    result.append(names)
  return tuple(result)


def checkpoint_names(rng, state, characters, default_names, *, allowlist=None):
  """Balanced evaluation names for one checkpoint and an [env, port] roster."""
  rl_config = state.get('rl_config', {})
  agent = rl_config.get('agent', state.get('agent_config', {}))
  pool = tuple(int(c) for c in np.unique(characters))
  actor = rl_config.get('actor', {})
  training_pool = actor.get('sim_character_pool') if actor.get('use_sim_envs') else None
  if training_pool:
    supported = {melee.Character[c.strip().upper()].value for c in training_pool.split(',')}
    if actor.get('scenarios'):
      from slippi_ai.sim_env.scenarios import parse
      supported = set().union(*(set(spec.characters) if spec.characters else supported
                                for spec in parse(actor['scenarios']) if spec.weight > 0))
    if not set(pool) <= supported:
      raise ValueError('Evaluation character pool includes characters outside this checkpoint training pool')
  names = agent.get('name', default_names) or [nametags.DEFAULT_NAME]
  names = [names] if isinstance(names, str) else names
  groups = allowed_names(agent.get('name_allowlist', ''), pool, names)
  if allowlist is not None:
    selected = allowed_names(allowlist, pool, names)
    if any(not set(chosen) <= set(trained) for chosen, trained in zip(selected, groups)):
      raise ValueError('Evaluation allowlist includes pairs outside the checkpoint training rules')
    groups = selected
  known = state.get('name_map', {})
  if known and any(name not in known for group in groups for name in group):
    raise ValueError('Training name rules reference a name missing from the checkpoint')
  assigned = np.empty(characters.shape, object)
  for port in range(characters.shape[1]):
    for character, names in zip(pool, groups):
      rows = np.flatnonzero(characters[:, port] == character)
      assigned[rows, port] = np.asarray(names)[rng.permutation(np.arange(len(rows)) % len(names))]
  return assigned, {melee.Character(c).name.lower(): list(names) for c, names in zip(pool, groups)}


@dataclasses.dataclass(frozen=True)
class Matchmaking:
  characters: tuple[int, ...]
  names: tuple[str, ...]
  # Two entries describe teams; three/four entries describe physical ports.
  allowed: tuple[tuple[tuple[int, ...], ...], ...]

  @classmethod
  def build(cls, characters, specs, default_names):
    characters = tuple(int(c.value if isinstance(c, melee.Character) else c) for c in characters)
    if not characters or len(set(characters)) != len(characters):
      raise ValueError('Matchmaking needs distinct characters')
    if len(specs) not in (2, 3, 4) or len(default_names) != len(specs):
      raise ValueError('Matchmaking requires rules for both teams or every player')
    groups = tuple(allowed_names(spec, characters, names)
                   for spec, names in zip(specs, default_names))
    names = tuple(dict.fromkeys(n for group in groups for ns in group for n in ns))
    return cls(characters, names, tuple(tuple(tuple(names.index(n) for n in ns)
                                              for ns in group) for group in groups))

  def for_port(self, port, num_players):
    if len(self.allowed) not in (2, num_players):
      raise ValueError('Matchmaking player rules must match the scenario format')
    return self.allowed[TEAM_IDS[num_players][port] if len(self.allowed) == 2 else port]


class Matchmaker:
  """Each worker balances its ports over time; reset handling owns all state.

  Finished-game exposure and one estimated game per live slot share the same
  units. Reservations prevent a batch of new games from choosing the same
  deficit. No cross-process scheduling or full-roster enumeration is needed.
  """

  def __init__(self, config, num_envs, num_players, seed):
    self.config = config
    self.rng = np.random.default_rng(seed)
    self.teams = TEAM_IDS[num_players]
    self.allowed = tuple(config.for_port(p, num_players) for p in range(num_players))
    self.pairs = tuple(itertools.combinations(range(num_players), 2))
    self.character_index = {c: i for i, c in enumerate(config.characters)}
    self.assignments = np.empty((num_envs, num_players), ASSIGNMENT_DTYPE)
    self.assigned = np.zeros(num_envs, bool)
    shape = (num_players, len(config.characters))
    self.character_frames = np.zeros(shape, np.float64)
    self.name_frames = np.zeros((*shape, len(config.names)), np.float64)
    self.pair_frames = np.zeros((len(self.pairs), len(config.characters), len(config.characters)), np.float64)
    self.live_characters = np.zeros_like(self.character_frames)
    self.live_names = np.zeros_like(self.name_frames)
    self.live_pairs = np.zeros_like(self.pair_frames)
    self.games = 0
    self.duration = 0.0

  def _account(self, assignment, frames, live_delta):
    chars = [self.character_index[int(c)] for c in assignment['character']]
    for port, (character, name) in enumerate(zip(chars, assignment['name'])):
      self.character_frames[port, character] += frames[port]
      self.name_frames[port, character, name] += frames[port]
      self.live_characters[port, character] += live_delta
      self.live_names[port, character, name] += live_delta
    for index, (a, b) in enumerate(self.pairs):
      self.pair_frames[index, chars[a], chars[b]] += min(frames[a], frames[b])
      self.live_pairs[index, chars[a], chars[b]] += live_delta

  def reset(self, ids, active_frames, durations, characters=None):
    if characters is not None:
      if np.shape(characters) != (len(ids), len(self.teams)):
        raise ValueError('Explicit characters must describe every resetting player')
      characters = [[self.character_index[int(c)] for c in row] for row in characters]
    zeros = np.zeros(len(self.teams))
    for lane, frames, duration in zip(ids, active_frames, durations):
      if self.assigned[lane]:
        self._account(self.assignments[lane], frames, -1)
        self.duration += duration
        self.games += 1
    for row, lane in enumerate(ids):
      estimate = max(self.duration / max(self.games, 1), 1)
      if characters is None:
        exposure = self.character_frames + estimate * self.live_characters
        pair_exposure = self.pair_frames + estimate * self.live_pairs
        candidates = self.rng.integers(len(self.config.characters), size=(32, len(self.teams)))
        scores = (exposure[np.arange(len(self.teams)), candidates] /
                  np.maximum(exposure.mean(axis=1), estimate)).mean(axis=1)
        pair_scores = np.stack([pair_exposure[i, candidates[:, a], candidates[:, b]] /
                               max(pair_exposure[i].mean(), estimate)
                               for i, (a, b) in enumerate(self.pairs)])
        scores += .05 * pair_scores.mean(axis=0)
        chars = candidates[int(np.argmin(scores))]
      else:
        chars = characters[row]
      assignment = self.assignments[lane]
      for port, character in enumerate(chars):
        allowed = self.allowed[port][character]
        costs = (self.name_frames[port, character, list(allowed)] +
                 estimate * self.live_names[port, character, list(allowed)])
        name = allowed[int(self.rng.choice(np.flatnonzero(costs == costs.min())))]
        assignment[port] = (self.config.characters[character], name)
      self._account(assignment, zeros, 1)
      self.assigned[lane] = True

  def restore(self, ids, assignments):
    """Replace fresh-start reservations with the actual restored survivors."""
    zeros = np.zeros(len(self.teams))
    for lane, assignment in zip(ids, assignments):
      assignment = assignment.copy()
      for port, (character, name) in enumerate(assignment):
        index = self.character_index[int(character)]
        allowed = self.allowed[port][index]
        if int(name) not in allowed:
          # Restoring into the lone-survivor role can change which policy owns
          # this player. Preserve the original tag whenever that policy allows it.
          assignment['name'][port] = self.rng.choice(allowed)
      self._account(self.assignments[lane], zeros, -1)
      self.assignments[lane] = assignment
      self._account(assignment, zeros, 1)
