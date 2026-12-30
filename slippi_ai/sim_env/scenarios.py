"""Explicit native match and practice specifications, independent of batching."""

import dataclasses
import json
import math
from pathlib import Path

import melee

from slippi_ai import reward
from slippi_ai.sim_env.observations import TEAM_IDS


# Team that earns the terminal reward when the objective is met.
NATIVE_OBJECTIVE_TEAMS = {
    'armada_shine': 1, 'tech_chase': 1, 'rest_punish': 1, 'rest_wake': 0}
OBJECTIVE_TEAMS = {**NATIVE_OBJECTIVE_TEAMS, 'replay_1v1': 1, 'replay_2v2': 1, 'target_switch': 1, 'ledge_save': 1, 'puff_wake': 1}
PLAYER_COUNTS = {'1v1': 2, '2v1': 3, '2v2': 4, 'combo': 3, 'edgeguard_1v1': 2, 'edgeguard_2v1': 3,
                 'armada_shine': 2, 'tech_chase': 2, 'rest_punish': 2,
                 'rest_wake': 4, 'replay_1v1': 2, 'replay_2v2': 4, 'target_switch': 4, 'ledge_save': 3, 'puff_wake': 4}
CHARACTERS = (1, 22, 7, 18, 2, 9, 15, 14)
POLICIES = ('main', 'opponent', 'teacher')


@dataclasses.dataclass(frozen=True)
class Combo:
  allow_edgeguard: bool = False
  platform_grabs: bool = False
  defenders: tuple[int, ...] = (1, 22, 7, 18, 2, 9, 15, 14)
  attackers: tuple[int, ...] = ()  # Empty preserves the Fox/Sheik pair.
  attacker_max_percent: int = 0
  high_percent_probability: float = 0
  defender_nerfs: bool | None = None

  def __post_init__(self):
    if not self.defenders or not set(self.defenders) <= set(CHARACTERS):
      raise ValueError('Combo defenders must be supported practice characters')
    if not set(self.attackers) <= set(CHARACTERS):
      raise ValueError('Combo attackers must be supported practice characters')
    if type(self.attacker_max_percent) is not int or not 0 <= self.attacker_max_percent <= 150:
      raise ValueError('Combo attacker_max_percent must be an integer in 0..150')
    if not 0 <= self.high_percent_probability <= 1:
      raise ValueError('Combo high_percent_probability must be in [0, 1]')


@dataclasses.dataclass(frozen=True)
class Edgeguard:
  defenders: tuple[int, ...] = CHARACTERS
  attackers: tuple[int, ...] = CHARACTERS
  attacker_max_percent: int = 150
  start: str = 'mixed'
  defender_nerfs: bool | None = None

  def __post_init__(self):
    if not set(self.defenders) <= set(CHARACTERS):
      raise ValueError('Edgeguard defenders must be supported practice characters')
    if not set(self.attackers) <= set(CHARACTERS):
      raise ValueError('Edgeguard attackers must be supported practice characters')
    if type(self.attacker_max_percent) is not int or not 0 <= self.attacker_max_percent <= 150:
      raise ValueError('Edgeguard attacker_max_percent must be an integer in 0..150')
    if self.start not in ('mixed', 'launch', 'fall', 'throw'):
      raise ValueError('Edgeguard start must be mixed, launch, fall, or throw')


@dataclasses.dataclass(frozen=True)
class Capture:
  capacity: int = 32
  warmup: int = 128

  def __post_init__(self):
    if self.capacity < 1 or self.warmup < 1:
      raise ValueError('Endgame capture capacity and warmup must be positive')


@dataclasses.dataclass(frozen=True)
class LedgeOpening:
  type: str
  probability: float

  def __post_init__(self):
    if self.type not in ('shine', 'occupied'):
      raise ValueError(f'Unknown ledge opening: {self.type}')
    if type(self.probability) not in (int, float) or not 0 <= self.probability <= 1:
      raise ValueError('Ledge opening probabilities must be in [0, 1]')


@dataclasses.dataclass(frozen=True)
class Scenario:
  type: str = '1v1'
  name: str = ''
  weight: float = 1
  stocks: int = 0  # Default by format; the sampling maximum for 1v1 edgeguards.
  max_frames: int | None = None
  policies: tuple[str, ...] = ()  # Physical player order; empty selects team roles.
  characters: tuple[int, ...] = ()  # Empty inherits the launcher's character pool.
  stages: tuple[int, ...] = ()  # Empty uses the launcher's stage selection.
  reward: dict = dataclasses.field(default_factory=dict)
  adjudicate_timeouts: bool | None = None  # Inherit whether this reward uses terminal wins.
  source: str = ''  # Captured 2v1 starts from this doubles scenario's bank.
  capture: Capture | None = None
  combo: Combo | None = None
  edgeguard: Edgeguard | None = None
  bank: str = ''
  tasks: tuple[str, ...] = ()
  balance_demonstrations: bool = False
  live_armada_defender: bool = False
  ledge_openings: tuple[LedgeOpening, ...] | None = None
  wake_bonus: float | None = None  # Peak credit in stocks for the helper only.
  ledge_max_percent: int = 0  # Zero keeps the original undamaged start.

  def __post_init__(self):
    if self.type not in PLAYER_COUNTS:
      raise ValueError(f'Unknown scenario type: {self.type}')
    if self.type == 'puff_wake':
      if not self.bank or self.tasks or self.characters or self.balance_demonstrations:
        raise ValueError('Puff wake requires its generated bank and full character pool')
      if self.max_frames is not None:
        raise ValueError('Puff wake uses the Rest practice stopping conditions')
      if self.stocks not in (0, 4) or (self.policies and self.policies != ('main',) * 4):
        raise ValueError('Puff wake uses four stocks and the current policy for all players')
      if self.wake_bonus is None:
        object.__setattr__(self, 'wake_bonus', .1)
    if self.wake_bonus is not None:
      if self.type not in ('puff_wake', '2v2'):
        raise ValueError('Only puff_wake and 2v2 accept wake_bonus')
      if not math.isfinite(self.wake_bonus) or self.wake_bonus < 0:
        raise ValueError('Wake bonus must be finite and nonnegative')
    if self.type == 'target_switch':
      if not self.bank or self.tasks or self.balance_demonstrations:
        raise ValueError('Target switching requires a start bank without task filters')
      if self.stocks not in (0, 4) or self.max_frames is not None:
        raise ValueError('Target switching uses four stocks and a 360-frame live continuation')
    elif self.type.startswith('replay_'):
      from slippi_ai.sim_env.replay_scores import SINGLES, DOUBLES
      if not self.bank or not set(self.tasks) <= set(SINGLES if self.num_players == 2 else DOUBLES):
        raise ValueError('Replay practice requires a bank and compatible tasks')
    elif self.type != 'puff_wake' and (self.bank or self.tasks or self.balance_demonstrations):
      raise ValueError('Only replay scenarios accept bank or tasks')
    if self.ledge_openings is not None:
      if self.type != 'ledge_save':
        raise ValueError('Only ledge_save accepts ledge_openings')
      if len({entry.type for entry in self.ledge_openings}) != len(self.ledge_openings):
        raise ValueError('Duplicate ledge opening type')
      if not math.isclose(math.fsum(entry.probability for entry in self.ledge_openings), 1.):
        raise ValueError('Ledge opening probabilities must sum to 1')
    elif self.type == 'ledge_save':
      object.__setattr__(self, 'ledge_openings', (LedgeOpening('shine', 1.),))
    if type(self.ledge_max_percent) is not int or (self.ledge_max_percent and (
        self.type != 'ledge_save' or not 5 <= self.ledge_max_percent <= 150)):
      raise ValueError('ledge_max_percent must be 0 or 5..150 for ledge_save')
    if self.type == 'ledge_save':
      if self.stocks not in (0, 1) or self.characters:
        raise ValueError('Ledge saves use the generated roster and one stock per ally')
      if self.policies and self.policies != ('main',) * 3:
        raise ValueError('Ledge saves train all three players after their handoffs')
    if self.live_armada_defender and (self.type != 'replay_1v1' or self.tasks != ('armada_shine',)):
      raise ValueError('Live Armada defense requires a dedicated Armada shine replay group')
    if not self.name:
      object.__setattr__(self, 'name', self.type)
    if not self.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in self.name):
      raise ValueError('Scenario names must contain only letters, digits, underscores, or hyphens')
    if not math.isfinite(self.weight) or self.weight < 0:
      raise ValueError('Scenario weight must be finite and nonnegative')
    if self.stocks == 0:
      object.__setattr__(self, 'stocks', 1 if self.type in ('ledge_save', '2v1', 'combo', 'edgeguard_2v1', 'armada_shine') else 4)
    if type(self.stocks) is not int or not 1 <= self.stocks <= 255:
      raise ValueError('Scenario stocks must be an integer in 1..255')
    if self.max_frames is not None and (type(self.max_frames) is not int or self.max_frames < -1):
      raise ValueError('Scenario max_frames must be -1 or a nonnegative frame limit')
    if not self.policies:
      # These drills can run a single policy on every seat. The rollout worker
      # separately masks scripted frames and any inference-only seats.
      main_team = int(self.is_practice)
      object.__setattr__(self, 'policies', ('main',) * self.num_players if self.type in ('rest_wake', 'target_switch', 'ledge_save', 'puff_wake') else tuple(
          'main' if team == main_team else 'opponent' for team in TEAM_IDS[self.num_players]))
    if len(self.policies) != self.num_players or not set(self.policies) <= set(POLICIES):
      raise ValueError('Scenario policies must assign main, opponent, or teacher to every player')
    if self.type == 'combo':
      if self.stocks != 1:
        raise ValueError('Combo practice requires one stock')
      if self.combo is None:
        object.__setattr__(self, 'combo', Combo())
    elif self.combo is not None:
      raise ValueError('Combo setup requires a combo scenario')
    if self.type.startswith('edgeguard_'):
      if self.type == 'edgeguard_2v1':
        object.__setattr__(self, 'stocks', 1)
      if self.edgeguard is None:
        object.__setattr__(self, 'edgeguard', Edgeguard())
    elif self.edgeguard is not None:
      raise ValueError('Edgeguard setup requires an edgeguard scenario')
    if self.type in ('rest_punish', 'rest_wake') and not set(self.characters) <= set(CHARACTERS):
      raise ValueError('Rest practice requires supported practice characters')
    if self.type in NATIVE_OBJECTIVE_TEAMS:
      object.__setattr__(self, 'reward', {
          'damage_ratio': 0, 'stock_scale': 0, 'win_reward': 1, **self.reward})
    if self.source and self.type != '2v1':
      raise ValueError('Captured starts require a 2v1 scenario')
    if self.capture is not None and self.type != '2v2':
      raise ValueError('Only full doubles scenarios capture natural endgames')
    unknown = self.reward.keys() - {f.name for f in dataclasses.fields(reward.RewardConfig)}
    if unknown:
      raise ValueError(f'Unknown scenario reward fields: {sorted(unknown)}')
    reward.RewardConfig(**self.reward)
    if self.num_players > 2 and melee.Stage.FOUNTAIN_OF_DREAMS.value in self.stages:
      raise ValueError('Fountain of Dreams is only available for 1v1 scenarios')

  @property
  def num_players(self):
    return PLAYER_COUNTS[self.type]

  @property
  def learning_players(self):
    """Main-policy seats contributing losses after the scripted opening."""
    return 1 if self.type == 'puff_wake' else self.policies.count('main')

  @property
  def is_practice(self):
    return (self.type in OBJECTIVE_TEAMS or self.type == 'combo'
            or self.type.startswith('edgeguard_'))

  @property
  def scripted_chunks(self):
    return bool(self.bank) or self.type == 'ledge_save'

  @property
  def replay_inputs(self):
    return self.is_practice or bool(self.source) or self.capture is not None

  def make_runtime(self, owner, bank, action_delay, trace_directory):
    if self.type == 'puff_wake':
      from slippi_ai.sim_env.experimental.puff_wake import PuffWake
      return PuffWake(owner, self, bank, action_delay, trace_directory)
    if self.type == 'ledge_save':
      from slippi_ai.sim_env.experimental.ledge_training import LedgeSave
      return LedgeSave(owner, self, bank, action_delay, trace_directory)
    if self.type == 'target_switch':
      from slippi_ai.sim_env.target_switch import TargetSwitch
      return TargetSwitch(owner, self, bank, action_delay, trace_directory)
    if self.bank:
      from slippi_ai.sim_env.replay_runtime import ReplayPractice
      return ReplayPractice(owner, self, bank, action_delay, trace_directory)
    from slippi_ai.sim_env.scenario_runtime import Match, Endgame, Practice
    runtime = Practice if self.is_practice else Endgame if self.type == '2v1' else Match
    return runtime(owner, self, bank, action_delay, trace_directory)

  def make_metrics(self, directory):
    if self.type == 'ledge_save':
      from slippi_ai.sim_env.experimental.ledge_training import LedgeSaveMetrics
      return LedgeSaveMetrics(directory, self.ledge_openings)
    if self.type in OBJECTIVE_TEAMS:
      from slippi_ai.sim_env.practice import ObjectiveMetrics
      return ObjectiveMetrics(directory)
    if self.is_practice:
      from slippi_ai.sim_env.practice import Metrics
      return Metrics(directory, edgeguard=self.edgeguard is not None)
    return None


def _characters(values):
  return tuple(melee.Character[value.upper()].value if isinstance(value, str) else int(value)
               for value in values)


def from_dict(values):
  values = dict(values)
  # Older checkpoints serialized this null field even for ordinary matches.
  if values.get('team_save') is None:
    values.pop('team_save', None)
  if values.get('ledge_openings') is not None:
    entries = values['ledge_openings']
    if not isinstance(entries, list) or not all(
        isinstance(entry, dict) and entry.keys() == {'type', 'probability'} for entry in entries):
      raise ValueError('ledge_openings requires a list of type and probability pairs')
    values['ledge_openings'] = tuple(LedgeOpening(**entry) for entry in entries)
  if values.get('combo') is not None:
    combo = dict(values['combo'])
    for name in ('defenders', 'attackers'):
      if name in combo:
        combo[name] = _characters(combo[name])
    values['combo'] = Combo(**combo)
  if values.get('edgeguard') is not None:
    edgeguard = dict(values['edgeguard'])
    for name in ('defenders', 'attackers'):
      if name in edgeguard:
        edgeguard[name] = _characters(edgeguard[name])
    values['edgeguard'] = Edgeguard(**edgeguard)
  if values.get('capture') is not None:
    values['capture'] = Capture(**values['capture'])
  if 'tasks' in values:
    values['tasks'] = tuple(values['tasks'])
  if 'policies' in values:
    values['policies'] = tuple(values['policies'])
  if 'characters' in values:
    values['characters'] = _characters(values['characters'])
  if 'stages' in values:
    values['stages'] = tuple(melee.Stage[v.upper()].value if isinstance(v, str) else int(v)
                             for v in values['stages'])
  return Scenario(**values)


def parse(spec):
  """Read a JSON list, or @path at launch; checkpoints store the resolved list."""
  if spec.startswith('@'):
    spec = Path(spec[1:]).read_text()
  values = json.loads(spec)
  if not isinstance(values, list) or not values:
    raise ValueError('scenarios must be a nonempty JSON list')
  return tuple(from_dict(value) for value in values)


def serialize(scenarios):
  return json.dumps([dataclasses.asdict(s) for s in scenarios], separators=(',', ':'))


def migrate_actor(actor):
  """Convert saved pre-scenario actor settings once, at the config boundary."""
  if not actor.get('use_sim_envs') or actor.get('scenarios'):
    return actor
  from slippi_ai.sim_env.layout import Layout
  mix = actor.get('sim_env_mix', '')
  weights = {}
  for item in mix.split(',') if mix else ():
    kind, weight = item.split(':')
    kind = kind.strip()
    if kind not in ('1v1', '2v1', '2v2') or kind in weights:
      raise ValueError('Saved sim_env_mix must contain distinct 1v1, 2v1, or 2v2 entries')
    weights[kind] = float(weight)
  if not weights:
    weights[{2: '1v1', 3: '2v1', 4: '2v2'}[actor.get('num_players', 2)]] = 1
  workers = actor.get('inner_batch_size', 1) if actor.get('async_envs') else 1
  old_layout = Layout.allocate([Scenario(type=kind, weight=weights[kind])
                               for kind in sorted(weights)], actor.get('num_envs', 1), workers)
  counts = {g.name: g.num_envs for g in old_layout.groups}
  enabled = actor.get('sim_combo_practice', False)
  main_team = int(enabled)
  entries = []
  capture = None
  if actor.get('sim_endgame_capacity', 32) and {'2v1', '2v2'} <= counts.keys():
    if enabled:
      raise ValueError('Saved combo configuration cannot also enable endgame capture')
    capture = Capture(actor.get('sim_endgame_capacity', 32), actor.get('sim_endgame_warmup_frames', 128))
  for kind, count in counts.items():
    policies = tuple('main' if team == main_team else 'opponent' for team in TEAM_IDS[PLAYER_COUNTS[kind]])
    if kind == '2v1' and enabled:
      fraction = actor.get('sim_combo_practice_fraction', 1)
      frozen_fraction = actor.get('sim_combo_frozen_defender_fraction', 0)
      if not 0 <= fraction <= 1 or not 0 <= frozen_fraction <= 1:
        raise ValueError('Saved combo fractions must be in [0, 1]')
      practice_workers = count / workers * fraction
      frozen_workers = practice_workers * frozen_fraction
      if any(not math.isclose(n, round(n), abs_tol=1e-8, rel_tol=0) for n in (practice_workers, frozen_workers)):
        raise ValueError('Saved combo fractions must allocate whole workers')
      practice, frozen = round(practice_workers) * workers, round(frozen_workers) * workers
      setup = dict(attacker_max_percent=actor.get('sim_combo_attacker_max_percent', 0),
                   high_percent_probability=actor.get('sim_combo_defender_high_percent_probability', 0),
                   defender_nerfs=actor.get('sim_combo_defender_nerfs'))
      for old, new in (('sim_combo_defender_pool', 'defenders'), ('sim_combo_attacker_pool', 'attackers')):
        if actor.get(old):
          setup[new] = _characters([name.strip() for name in actor[old].split(',')])
      for name, size, roles in (('combo_frozen', frozen, ('teacher', 'main', 'main')),
                                ('combo', practice - frozen, policies)):
        if size:
          entries.append(Scenario(type='combo', name=name, weight=size, policies=roles, combo=Combo(**setup)))
      count -= practice
    if count:
      entries.append(Scenario(type=kind, weight=count, policies=policies,
          stocks=actor.get('sim_2v1_stocks', 1) if kind == '2v1' else 4,
          source='2v2' if kind == '2v1' and capture else '',
          capture=capture if kind == '2v2' else None))
  return dict(actor, scenarios=serialize(entries))
