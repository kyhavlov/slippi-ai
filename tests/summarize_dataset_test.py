import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from melee import Character
from slippi_db import metadata_db
from slippi_db.scripts import summarize_dataset


def player(character, code='', name='', tag=''):
  return dict(character=character.value, netplay=dict(code=code, name=name), name_tag=tag)


class SummarizeDatasetTest(unittest.TestCase):
  def test_aliases_modes_fallbacks_and_character_columns(self):
    players = [
        [player(Character.FOX, 'IBDW＃0'), player(Character.MARTH, 'NEW#1', 'Unmapped name')],
        [player(Character.SHEIK, 'JBDW#120'), player(Character.FALCO, name='Diamond Player')],
        [player(Character.FOX, 'IBDW#734'), player(Character.MARTH, 'JBDW#120'),
         player(Character.PEACH, 'OTHER#1'), player(Character.FALCO, tag='Offline')],
    ]
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / metadata_db.FILENAME
      rows = [dict(slp_md5=f'{i:032x}', name=f'{i}.slp', valid=True, is_training=True,
                   is_teams=len(group) == 4, players=group)
              for i, group in enumerate(players)]
      with metadata_db.MetadataDB(path) as db:
        db.write_results('local', 'games.zip', rows)
        db.select_dataset([dict(rows[2], allowed_main_player_indices=[1])])
      output = io.StringIO()
      with contextlib.redirect_stdout(output):
        summarize_dataset.summarize(path, top=0, top_characters=2)
      text = output.getvalue()
      singles = text.split('Singles — by player name')[1].split('Doubles — by character')[0]
      doubles = text.split('Doubles — by player name')[1]
      singles_cody = next(line for line in singles.splitlines() if line.startswith('Cody '))
      doubles_cody = next(line for line in doubles.splitlines() if line.startswith('Cody '))
      self.assertEqual(singles_cody.split()[:3], ['Cody', '2', '2'])
      self.assertEqual(doubles_cody.split()[:3], ['Cody', '1', '2'])
      self.assertIn('FOX (1)', singles_cody)
      self.assertIn('SHEIK (1)', singles_cody)
      self.assertIn('MARTH (1)', doubles_cody)
      self.assertIn('NEW#1', singles)
      self.assertNotIn('Unmapped name', singles)
      self.assertIn('Diamond Player', singles)
      self.assertIn('Offline', doubles)
      self.assertNotIn('IBDW', text)
      self.assertNotIn('Character 3', text)

      output = io.StringIO()
      with contextlib.redirect_stdout(output):
        summarize_dataset.summarize(path, scope='selected', top=1, top_characters=1)
      doubles = output.getvalue().split('Doubles — by player name')[1]
      cody = next(line for line in doubles.splitlines() if line.startswith('Cody '))
      self.assertEqual(cody.split()[:3], ['Cody', '1', '1'])
      self.assertIn('MARTH (1)', cody)
      self.assertNotIn('FOX (', doubles)


if __name__ == '__main__':
  unittest.main()
