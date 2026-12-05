"""Read-only inclusion and replay-sampling report using the training loader."""

import collections
import dataclasses
import hashlib
import itertools
import json
from pathlib import Path

import melee

from slippi_ai import data, nametags
from slippi_db import metadata_db
from slippi_db.scripts.summarize_dataset import print_table


def sampling_shares(counts, config):
  """Long-run probabilities per replay selection, before duration weighting."""
  total = sum(counts.values())
  if not total:
    return {}
  mode_counts = collections.Counter()
  character_counts = collections.Counter()
  for (mode, character), count in counts.items():
    mode_counts[mode] += count
    character_counts[character] += count
  ratio = min(1., max(0., config.character_balance_ratio)) if config.balance_characters else 0.
  balance_modes = config.balance_singles_doubles and len(mode_counts) == 2
  shares = {}
  for (mode, character), count in counts.items():
    if balance_modes:
      num_characters = sum(m == mode for m, _ in counts)
      shares[mode, character] = .5 * ((1 - ratio) * count / mode_counts[mode] + ratio / num_characters)
    else:
      shares[mode, character] = ((1 - ratio) * count / total +
          ratio * count / (len(character_counts) * character_counts[character]))
  return shares


def _cell(info):
  return ('singles' if info.meta.is_singles else 'doubles',
          melee.Character(info.main_player.character).name.lower())


def summarize_split(replays, config, preview_selections):
  games = set()
  perspectives = set()
  cell_games = collections.defaultdict(set)
  cell_perspectives = collections.Counter()
  cell_counts = collections.Counter()
  player_counts = collections.Counter()
  player_perspectives = collections.Counter()
  for info in replays:
    game = info.meta.slp_md5
    cell = _cell(info)
    name = nametags.normalize_name(info.main_player_name)
    player_cell = (*cell, name)
    games.add(game)
    cell_games[cell].add(game)
    cell_counts[cell] += 1
    player_counts[player_cell] += 1
    perspective = (game, info.main_player_index)
    if perspective not in perspectives:
      perspectives.add(perspective)
      cell_perspectives[cell] += 1
      player_perspectives[player_cell] += 1
  shares = sampling_shares(cell_counts, config)
  preview = collections.Counter()
  if replays and preview_selections:
    stream = data.replay_stream(replays,
        balance_characters=config.balance_characters,
        balance_singles_doubles=config.balance_singles_doubles,
        character_balance_ratio=config.character_balance_ratio)
    preview.update(_cell(info) for info in itertools.islice(stream, preview_selections))
  return dict(
      games=len(games), perspectives=len(perspectives), views=len(replays),
      preview_selections=sum(preview.values()),
      modes=[dict(mode=mode,
                  games=len(set().union(*(keys for (m, _), keys in cell_games.items() if m == mode))),
                  perspectives=sum(count for (m, _), count in cell_perspectives.items() if m == mode),
                  views=sum(count for (m, _), count in cell_counts.items() if m == mode))
             for mode in ('singles', 'doubles')],
      cells=[dict(mode=mode, character=character, games=len(cell_games[mode, character]),
                  perspectives=cell_perspectives[mode, character], views=count,
                  expected_share=shares[mode, character],
                  preview_count=preview[mode, character],
                  preview_share=preview[mode, character] / preview_selections if preview_selections else None)
             for (mode, character), count in sorted(cell_counts.items())],
      players=[dict(mode=mode, character=character, name=name,
                    perspectives=player_perspectives[mode, character, name], views=count,
                    expected_share=shares[mode, character] * count / cell_counts[mode, character])
               for (mode, character, name), count in sorted(player_counts.items())])


def make_report(dataset_config, data_config, *, preview_selections=100000):
  if preview_selections < 0:
    raise ValueError('preview_selections must be nonnegative')
  filters = {}
  for key in ('singles_blacklist', 'doubles_whitelist'):
    source = getattr(dataset_config, key)
    path = source if isinstance(source, str) else None
    if key == 'doubles_whitelist':
      rules = nametags.load_doubles_whitelist(source)
      names = set().union(*rules.values()) if rules is not None else None
    else:
      rules = None
      names = nametags.load_singles_blacklist(source)
    filters[key] = dict(path=path, names=sorted(names) if names is not None else None,
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None)
    if rules and len(rules) > 1:
      filters[key]['by_character'] = {
          melee.Character(character).name.lower(): sorted(names)
          for character, names in rules.items() if character is not None}

  print('Counting the full training-eligible catalog before IL filters...', flush=True)
  catalog = collections.Counter()
  for row in metadata_db.read_training_metadata(dataset_config.meta_path):
    if not data.is_supported_replay_layout(row):
      catalog['unsupported_layout_games'] += 1
      continue
    mode = 'doubles' if row.get('is_teams') else 'singles'
    catalog[mode + '_games'] += 1

  print('Loading the exact training perspectives and checking referenced Parquet paths...', flush=True)
  train, test = data.train_test_split(dataset_config)
  report = dict(dataset=dataclasses.asdict(dataset_config), sampling=dataclasses.asdict(data_config),
      filters=filters, catalog_before_il_filters=dict(catalog),
      train=summarize_split(train, data_config, preview_selections),
      test=summarize_split(test, data_config, preview_selections))
  report['totals'] = {key: report['train'][key] + report['test'][key]
                      for key in ('games', 'perspectives', 'views')}
  coverage = collections.Counter()
  for split in ('train', 'test'):
    for cell in report[split]['players']:
      if cell['mode'] == 'doubles':
        coverage[cell['name']] += cell['perspectives']
  report['doubles_whitelist_coverage'] = {
      name: coverage[name] for name in filters['doubles_whitelist']['names'] or []}
  report['notes'] = [
      'Games are unique replay hashes; perspectives are eligible main-player slots; views include opponent permutations.',
      'Character game counts overlap when one game has multiple eligible characters.',
      'Train/test partition whole games with the configured seed; all referenced Parquet paths were checked.',
      'Expected shares are per replay selection, not per training frame. Longer replays produce more chunks.',
      'Preview uses the actual replay sampler on each shuffled split; finite prefixes can differ from long-run shares.',
      'Counts precede frame loading: corrupt, too-short, or frame-level-ineligible data cannot be detected by this metadata-only report.',
      'SQLite reads the full eligible catalog, ignoring the old dataset selection table and saved perspective masks.',
      'Legacy JSON can only provide games present in that snapshot; use SQLite to recover previously excluded games.',
      'Names use the existing connect-code-first identity and known aliases; unknown codes do not match unrelated display names.',
  ]
  return report


def print_report(report):
  print_table('Exact inclusion totals', ('Split', 'Games', 'Perspectives', 'Views'), (
      (split, *(f'{report[split][key]:,}' for key in ('games', 'perspectives', 'views')))
      for split in ('totals', 'train', 'test')))
  print_table('Full catalog before IL filters', ('Measure', 'Count'), report['catalog_before_il_filters'].items())
  print_table('Exact inclusion by mode', ('Split', 'Mode', 'Games', 'Perspectives', 'Views'), (
      (split, mode['mode'], *(f'{mode[key]:,}' for key in ('games', 'perspectives', 'views')))
      for split in ('train', 'test') for mode in report[split]['modes']))
  for split in ('train', 'test'):
    print_table(f'{split.title()} — character coverage and replay-selection balance',
        ('Mode', 'Character', 'Games', 'Perspectives', 'Views', 'Expected %', 'Preview %'), (
        (cell['mode'], cell['character'], f"{cell['games']:,}", f"{cell['perspectives']:,}",
         f"{cell['views']:,}", f"{100 * cell['expected_share']:.3f}",
         f"{100 * cell['preview_share']:.3f}" if cell['preview_share'] is not None else '-')
        for cell in report[split]['cells']))
  print_table('Doubles whitelist coverage for the requested characters', ('Identity', 'Perspectives'),
              report['doubles_whitelist_coverage'].items())
  for mode in ('singles', 'doubles'):
    players = collections.defaultdict(lambda: [0, 0.])
    for cell in report['train']['players']:
      if cell['mode'] == mode:
        players[cell['name']][0] += cell['perspectives']
        players[cell['name']][1] += cell['expected_share']
    print_table(f'Train {mode} — top 20 identities by expected replay share',
        ('Identity', 'Perspectives', '% of all selections'), (
        (name or '(unknown)', f'{count:,}', f'{100 * share:.3f}')
        for name, (count, share) in sorted(players.items(), key=lambda item: -item[1][1])[:20]))
  for note in report['notes']:
    print(note)


def run(dataset_config, data_config, output_path):
  report = make_report(dataset_config, data_config)
  output_path = Path(output_path)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(json.dumps(report, indent=2) + '\n')
  print_report(report)
  print(f'Full report: {output_path}')
  return report
