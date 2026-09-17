"""Track known player nametags and connect codes."""

import collections
from typing import Iterable, Optional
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
  ('Cody', 'iBDW', 'cody', 'IBDW#0', 'IBDW#734', 'JBDW#120'),
  ('S2J', 'Mr Plow', 'John Redcorn', 'SSJ#998'),
  ('Amsa', 'AMSA#0'),
  ('Phillip AI', 'PHAI#591', 'BOT#570', 'BOT#323', 'BOT#265'),
  ('Hax', 'XX#02', 'HAX#472'),
  ('Aklo', 'AKLO#381', 'AKLO#239'),
  ('Morsecode', 'MORS#762'),
  ('YCZ6', 'YCZ#667', 'YCZ#6', 'WH#0'),
  ('BBB', 'BBB#960'),
  ('Kodorin', 'KOD#0', '8#9'),
  ('SFAT', 'SFAT#9', 'OHMA#175', 'SFAT#99', 'SFAT#783'),
  ('Solobattle', '666#666', 'SOLO#735'),  # TODO: many Solobattle games have no name
  ('Frenzy', 'FRNZ#141'),
  ('Gosu', 'WIZZ#310'),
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
  ('Azel', 'AZEL#0', 'AOI#632'),
  ('Dragunov', 'BASK#629', 'MRGW#989', 'BLIK#539'),
  ('Nuckels', 'NUCK#205'),
  ('Buddyboom', 'ZAP#151'),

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


def load_player_names_file(path: Optional[str]) -> Optional[set[str]]:
  if not path:
    return None
  with open(path) as f:
    return normalize_player_names(
        line for line in f if line.strip() and not line.strip().startswith('#'))


def selected_main_player_indices(
    row: dict, *, singles_blacklist: Optional[set[str]],
    doubles_whitelist: Optional[set[str]],
) -> list[int]:
  names = doubles_whitelist if row.get('is_teams') else singles_blacklist
  if names is None:
    return list(range(len(row['players'])))
  matching = []
  for i, player in enumerate(row['players']):
    name = normalize_name(name_from_metadata(player, raw=row.get('raw')))
    if (name in names) == bool(row.get('is_teams')):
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
