"""Track known player nametags and connect codes."""

import collections
from typing import Iterable, Optional, Union
import melee
from melee import Character

DEFAULT_NAME = 'Master Player'
NAME_UNKNOWN = ''

def get_player(raw: str) -> Optional[str]:
  """The convention for personal dumps is Players/NAME/..."""
  if raw.startswith('Players/'):
    return raw.split('/')[1]
  return None

# Some player dumps have a lot of local games with no name or code.
# For such players, we assume any game with that player's main is them.
PLAYER_MAINS = {
    ('Solobattle', melee.Character.JIGGLYPUFF),
    ('Franz', melee.Character.DOC),
}

def name_from_metadata(player_meta: dict, raw: Optional[str] = None) -> str:
  netplay = player_meta['netplay']

  if netplay is not None:
    # Player dumps will have netplay codes, while the ranked-anonymized dumps
    # have an empty code and the name set to "Platinum/Diamond/Master Player".
    if netplay['code']:
      # Internally, connect codes use the Shift-JIS hash sign.
      return netplay['code'].replace('＃', '#')

    if netplay['name']:
      return netplay['name']

  if raw:
    player_name = get_player(raw)
    if player_name:
      char = melee.Character(player_meta['character'])
      if (player_name, char) in PLAYER_MAINS:
        return player_name

  # Offline games (e.g. tournaments)
  if player_meta['name_tag']:
    return player_meta['name_tag']

  return NAME_UNKNOWN

# TODO: we could scrape code -> ELO from the slippi website?

# TODO: put this in a json?
name_groups = [
  ('Mang0', 'mang', 'mang0', 'MANG#0'),
  ('Zain', 'zain', 'DontTestMe', 'ZAIN#0', 'DTM#664'),
  ('Cody', 'iBDW', 'iBGW', 'cody', 'IBDW#0', 'IBGW#917', 'IBDW#734', 'JBDW#120', 'JEW#493', 'MONK#573', 'SCHW#377'),
  ('S2J', 'Mr Plow', 'John Redcorn', 'SSJ#998'),
  ('Amsa', 'AMSA#0'),
  ('Phillip AI', 'PHAI#591', 'BOT#570', 'BOT#323', 'BOT#265'),
  ('Hax', 'XX#02', 'HAX#472'),
  ('Aklo', 'AKLO#381', 'AKLO#239'),
  ('Morsecode', 'MORS#762'),
  ('YCZ6', 'YCZ#667', 'YCZ#6', 'WH#0'),
  ('BBB', 'BBB#960', 'KIM#148', 'ILY#686', 'BOB#283'),
  ('Kodorin', 'KOD#0', '8#9'),
  ('SFAT', 'SFAT#9', 'OHMA#175', 'SFAT#99', 'SFAT#783', 'VEGG#890'),
  ('Solobattle', '666#666', 'SOLO#735'),  # TODO: many Solobattle games have no name
  ('Frenzy', 'FRNZ#141'),
  ('Gosu', 'WIZZ#310', 'TATE#360'),
  # Most Franz games are local with no name; for those we assume any Doctor Mario is Franz.
  ('Franz', 'XELA#158', 'PLATO#0'),
  ('Ginger', 'GING#345'),

  ('xRunRiot', 'DUBS#185', 'JOKR#744', 'YMCM#734'),
  ('Tempo', 'TEMP#0', 'TMPO#972'),
  ('Enzyme', 'ENZYME#0', 'ZYME#749', 'ENZ#643'),
  ('Darkatma', 'CROU#224', 'ATMA#372', 'DKDK#583'),
  ('Ralph', 'ROWF#148'),
  ('Light', 'ROCK#906'),
  ('Woopty', 'WOOP#518'),
  ('Azusa', 'AMY#890'),
  ('Openzmindz', 'MIND#733'),
  ('Notorious', 'NTRS#538'),
  ('Shinobi', 'SHIN#474'),
  ('Zbert', 'ZBOT#673', 'ZBRT#561'),
  ('TK', 'TK#703'),
  ('Buttlet', 'FUZZ#987'),
  ('Azel', 'AZEL#0', 'AOI#632', 'AZEL#392'),
  ('Dragunov', 'BASK#629', 'MRGW#989', 'BLIK#539', 'HARD#666', 'BALL#442', 'EXTR#468', 'BEPP#895', 'KEY#639', 'MARRA#776', 'CLAU#856'),
  ('Nuckels', 'NUCK#205'),
  ('Buddyboom', 'ZAP#151'),
  ('Drunk', 'DRNK#468'),
  ('JahRidin', 'Jah Ridin', 'Jah Ridin’', 'JAH#516'),

  ('$TYN', 'STYN#511'),
  ('Aerius', 'AERI#564'),
  ('Artan', 'TRON#612'),
  ('BillyBoPeep', 'BILLY#0'),
  ('BlueBuddy', 'BLUE#147'),
  ('Bones', 'BONES#0'),
  ('Cactuar', 'TUAR#403'),
  ('Colbol', 'CLBL#989'),
  ('Conflict', 'KARILS#1'),
  ('Cyrain', 'CYRA#963'),
  ('Danny Phantom', 'FNTM#845'),
  ('Dart', 'DART#352'),
  ('Dova', 'DOVA#365', 'GOON#446'),
  ('Druggedfox', 'SAMI#669'),
  ('Fecfec', 'FECF#121', 'FECF#131'),
  ('Fraggin&Laggin', 'TNST#848'),
  ('friend', 'FREN#129'),
  ('Fuzzyness', 'FUZZ#741'),
  ('i4', 'FOUR#893'),
  ('Ice', 'ICE#315'),
  ('ILikeTurtles', 'ILT#987'),
  ('ImpX', 'IMPX#183'),
  ('Inngenn', 'INNG#569'),
  ('irfan', 'KINS#0', 'IRF#650'),
  ('Jmook', 'JM#0', 'JMO#192', 'JMOOK#0'),
  ('Joker', 'JOKE#810'),
  ('Justus', 'A#24'),
  ('JV', 'JV#556'),
  ('Krudo', 'CHUG#596', 'GRAB#320', 'SHEIK#1'),
  ('kzook', 'ZOOK#828'),
  ('mayb', 'MAYB#774'),
  ('Medz', 'MEDZ#841'),
  ('moky', 'MOKY#475'),
  ('nagaimo', 'NAGA#725'),
  ('PewPewU', 'LIJ#345'),
  ('Plup', 'PLUB#754'),
  ('RapMonster', 'RAPM#151'),
  ('Red', 'RED#297'),
  ('Rocky', 'ROCKY#0'),
  ('Shroomed', 'DASH#909'),
  ('Siddward', 'SIDD#539'),
  ('SoVADusk', 'DAWN#288', 'DUSK#915'),
  ('Syrox', 'SYRO#914'),
  ('Unruly', 'SIC#106'),
  ('WatchingTime', 'TIME#526'),
  ('Yano', 'YANO#183'),
  ('Zamu', 'A#9', 'AA#999'),
  ('Zion', 'ZION#999'),
  ('Zuppy', 'ZUPPY#0', 'ZUPP#736'),

  ('Axe', 'AXE#845', 'YUNG#538', 'AMSA#241', 'GNON#572'),
  ('CookBook', 'COOK#671'),
  ('Daniel', 'DAN#877'),
  ('DSJ', 'DSJ#0'),
  ('FknSilver', 'THA#837', 'FUCKIN#1', 'FKN#165'),
  ('Grab2Win', 'G2W#0', 'G2W#1'),
  ('Isdsar', 'ISDS#767'),
  ('JChu', 'JCHU#536'),
  ('Kandayo', 'KAND#898'),
  ('KJH', 'KJH#23'),
  ('M2K', 'KOTU#737', 'CHU#352'),
  ('Milkman', 'GAY#69'),
  ('MOF', 'MOF#366'),
  ('Monotheon', 'MON#0'),
  ('Nicki', 'NICKI#1'),
  ('PJ', 'PJ#276'),
  ('RedX', 'REDX#668'),
  ('Trif', 'TRIF#0', 'JOSH#450', 'TRIF#268'),
  ('Uhhei', 'SUTT#456'),
  ('Veto', 'VETO#536'),

  ('2Saint', 'TWO#555'),
  ('Agent', 'AGNT#607'),
  ('Albert', 'AAAA#300'),
  ('Albert (Falco)', 'ALBE#135'),
  ('alex', 'ALEX#546'),
  ('bab', 'BABA#763'),
  ('Bbatts', 'BATS#195'),
  ('Ben', 'BEN#129'),
  ('Boshi', 'BOSH#1'),
  ('Chemjamin', 'CHEM#105'),
  ('Danubi', 'DANU#602'),
  ('Dawson', 'DAWSON#0'),
  ('Duck', 'DUCK#403'),
  ('eq', 'EQUI#264'),
  ('Faust', 'PTBO#289'),
  ('Fiction', 'FFF#641'),
  ('FLiiNcHy', 'BIRB#540'),
  ('FoxyGrandpa', 'FOXY#748'),
  ('Gahtzu', 'GAHT#867'),
  ('Hungrybox', 'HBOX#305'),
  ('Inky', 'INKY#398'),
  ('Joey Donuts', 'JOEY#870'),
  ('JoJo', 'JOJO#350'),
  ('Joshman', 'LOVE#1', 'WOOF#111'),
  ('Kacey', 'WAR#803'),
  ('Khyrke', 'KRYK#698'),
  ('Kins0', 'KINS#532'),
  ('Komodo', 'KYLE#626'),
  ('Leffen', 'LEFFEN#0'),
  ('lloD', 'LLOD#74', 'LLOD#579'),
  ('Logan', 'LOGAN#0', 'LSD#986'),
  ('Logos', 'LOGO#5'),
  ('lowercase hero', 'LOWH#158'),
  ('Lucky', 'LUCK#0', 'LUCK#286'),
  ('Magi', 'MAGI#732'),
  ('Max', 'MAX#0'),
  ('Michael', 'MICH#623'),
  ('null', 'NULL#478'),
  ('Ossify', 'OSSIFY#0'),
  ('Paladin', 'PAL#0'),
  ('Pipsqueak', 'PIP#827'),
  ('Prof', 'PWOF#704', 'STOP#937', 'PISS#582'),
  ('Professor Pro', 'PROF#279'),
  ('Rikzz', 'RIKZ#401'),
  ('Rishi', 'RISH#1'),
  ('Ryobeat', 'RYBT#0'),
  ('Salt', 'SALT#747'),
  ('SDJ', 'SDJ#613'),
  ('SFOP', 'SFOP#675'),
  ('Soonsay', 'SOON#122'),
  ('Spark', 'SPARK#0', 'FSGS#282'),
  ('TheRealThing', 'TRT#879'),
  ('Umarth', 'UMAR#289'),
  ('Wizzrobe', 'WIZY#0'),
  ('Zeod', 'ZEOD#609'),

  ('Nocki', 'NOCK#354', 'NOCK#726'),
  ('Zuijin', 'ZUIJ#435'),
  ('Mino', 'MINO#616'),
]

name_map = {}
for first, *rest in name_groups:
  for name in rest:
    name_map[name] = first

def normalize_name(name):
  name = name.replace('＃', '#')
  return name_map.get(name, name)


def normalize_player_names(names: Optional[Iterable[str]]) -> Optional[set[str]]:
  if names is None:
    return None
  return {normalize_name(name.strip()) for name in names if name.strip()}


def _player_name_lines(path: str) -> Iterable[str]:
  with open(path) as f:
    for line in f:
      name = line.strip()
      if name and not name.startswith('#'):
        yield name


def load_player_names_file(path: Optional[str]) -> Optional[set[str]]:
  return normalize_player_names(_player_name_lines(path)) if path else None


def load_blacklist(
    source: Optional[Union[str, list[str], dict[str, list[str]]]],
) -> Optional[dict[Optional[int], set[str]]]:
  """Read global exclusions and add per-character exclusions."""
  if isinstance(source, dict):
    default = normalize_player_names(source.get('default', ()))
    return {None: default, **{
        Character[group.upper()].value: default | normalize_player_names(names)
        for group, names in source.items() if group != 'default'}}
  names = (load_player_names_file(source) if isinstance(source, str)
           else normalize_player_names(source))
  return {None: names} if names is not None else None


def load_whitelist(
    source: Optional[Union[str, list[str], dict[str, list[str]]]],
) -> Optional[dict[Optional[int], set[str]]]:
  """Read default names and per-character overrides from config or a file."""
  names: dict[Optional[int], set[str]] = {None: set()}
  if isinstance(source, dict):
    for group, players in source.items():
      character = None if group == 'default' else Character[group.upper()].value
      names[character] = normalize_player_names(players)
    return names
  if isinstance(source, list):
    return {None: normalize_player_names(source)}
  if not source:
    return None

  character = None
  for line in _player_name_lines(source):
    if line.startswith('[') and line.endswith(']'):
      character = Character[line[1:-1].strip().upper()].value
      names.setdefault(character, set())
    else:
      names[character].add(normalize_name(line))
  return names


def player_filters(dataset: dict, mode: str) -> dict:
  """Combine the shared and mode-specific filters for full human games."""
  scoped = dataset.get(mode, {})
  shared_whitelist = load_whitelist(dataset.get('whitelist'))
  mode_whitelist = load_whitelist(scoped.get('whitelist', dataset.get(f'{mode}_whitelist')))
  whitelist = None
  if shared_whitelist is not None or mode_whitelist is not None:
    shared_whitelist = shared_whitelist or {}
    mode_whitelist = mode_whitelist or {}
    defaults = shared_whitelist.get(None, set()) | mode_whitelist.get(None, set())
    whitelist = {**shared_whitelist, **mode_whitelist, None: defaults}

  shared_blacklist = load_blacklist(dataset.get('blacklist')) or {None: set()}
  mode_blacklist = load_blacklist(scoped.get('blacklist', dataset.get(f'{mode}_blacklist')))
  mode_blacklist = mode_blacklist or {None: set()}
  blacklist = {
      character: shared_blacklist.get(character, shared_blacklist[None])
      | mode_blacklist.get(character, mode_blacklist[None])
      for character in shared_blacklist.keys() | mode_blacklist.keys()}
  return dict(whitelist=whitelist, blacklist=blacklist if any(blacklist.values()) else None)


def selected_main_player_indices(
    row: dict, *, whitelist: Optional[dict[Optional[int], set[str]]] = None,
    blacklist: Optional[dict[Optional[int], set[str]]] = None,
) -> list[int]:
  if whitelist is None and blacklist is None:
    return list(range(len(row['players'])))
  matching = []
  for i, player in enumerate(row['players']):
    name = normalize_name(name_from_metadata(player, raw=row.get('raw')))
    character = player['character']
    if whitelist is not None and name not in whitelist.get(character, whitelist[None]):
      continue
    if blacklist is not None and name in blacklist.get(character, blacklist[None]):
      continue
    matching.append(i)
  return matching

def max_name_code(name_map: dict[str, int]) -> int:
  return (max(name_map.values()) + 1) if name_map else 0

def name_encoder(name_map: dict[str, int]):
  missing_name_code = max_name_code(name_map)
  def encode_name(name: str) -> int:
    # Do we want to normalize here?
    return name_map.get(normalize_name(name), missing_name_code)
  return encode_name

for name, _ in PLAYER_MAINS:
  assert name in name_map.values(), name

def parse_name_whitelist(name_whitelist: str) -> list[str]:
  names = []
  seen = set()
  for raw_name in name_whitelist.split(','):
    raw_name = raw_name.strip()
    if not raw_name:
      continue
    name = normalize_name(raw_name)
    if name in seen:
      continue
    names.append(name)
    seen.add(name)
  return names


def add_name_group_aliases(name_map: dict[str, int]) -> dict[str, int]:
  # Aliases share the canonical name code.
  for first, *rest in name_groups:
    if first not in name_map:
      continue
    for name in rest:
      name_map[name] = name_map[first]
  return name_map


def create_name_map(
    names: Iterable[str],
    max_names: int,
    name_whitelist: str = '',
) -> dict[str, int]:
  whitelisted_names = parse_name_whitelist(name_whitelist)
  if whitelisted_names:
    name_map = {name: i for i, name in enumerate(whitelisted_names)}
    return add_name_group_aliases(name_map)

  name_map = {}
  name_counts = collections.Counter()

  normalized_names = [
      normalize_name(name) for name in names]
  name_counts.update(normalized_names)

  for i, (name, _) in enumerate(name_counts.most_common(max_names)):
    name_map[name] = i

  return add_name_group_aliases(name_map)
