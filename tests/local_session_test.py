"""Controls shared between the launcher and the local Dolphin loop."""
import threading
import unittest
from unittest.mock import Mock, call, patch

import melee

from slippi_ai import dolphin
from slippi_ai.local_session import LocalSession


class LocalNametagTest(unittest.TestCase):
  def setUp(self):
    self.game = dolphin.Dolphin.__new__(dolphin.Dolphin)
    self.game._local_session = LocalSession()
    self.game._connect_code = self.game._teams_connect_code = None
    self.game._prev_menu_state = True
    self.game._autostart = False
    self.game._desired_teams = {1: 0, 2: 1, 3: 1, 4: 0}
    self.game._stage = melee.Stage.BATTLEFIELD
    self.game.menu_helper = melee.MenuHelper(is_singles=False)
    self.game._players = {1: dolphin.Human(), 2: dolphin.AI(), 3: dolphin.AI(), 4: dolphin.AI()}
    self.game.controllers = {i: Mock(port=i) for i in self.game._players}
    self.game._menuing_controllers = [
        (self.game.controllers[i], self.game._players[i]) for i in (2, 3, 4)]
    self.entry = melee.GameState()
    self.entry.menu_state = melee.Menu.CHARACTER_SELECT
    self.entry.submenu = melee.SubMenu.NAME_ENTRY_SUBMENU
    self.entry.frame = 17
    self.entry.menu_selection = 13
    self.match = melee.GameState()
    self.match.menu_state = melee.Menu.IN_GAME

  def test_bots_wait_for_human_and_apply_queued_pick_after_typing(self):
    self.game._local_session.changes.put((2, 'marth'))
    css = melee.GameState()
    css.menu_state = melee.Menu.CHARACTER_SELECT
    css.players = {i: melee.PlayerState() for i in range(1, 5)}

    def frames():
      yield self.entry
      yield self.entry
      self.game.controllers[1].release_all.assert_not_called()
      for port in (2, 3, 4):
        self.assertEqual(self.game.controllers[port].method_calls, [call.release_all()] * 2)
      self.assertEqual(self.game._players[2].character, melee.Character.FOX)
      yield css
      yield self.match

    self.game.next_gamestate = Mock(side_effect=frames())
    with patch.object(self.game.menu_helper, 'choose_character') as choose:
      self.assertIs(self.game.step(), self.match)
      self.assertEqual(choose.call_count, 3)
      self.assertEqual(choose.call_args_list[0].kwargs['character'], melee.Character.MARTH)

  def test_iterator_preserves_nametag_frames(self):
    self.game.next_gamestate = Mock(side_effect=[self.entry, self.match])
    states = self.game.iter_gamestates(skip_menu_frames=False)
    self.assertIs(next(states), self.entry)
    self.assertIs(next(states), self.match)
    self.game.controllers[2].release_all.assert_called_once_with()

  def test_stale_submenu_does_not_block_sheik_at_stage_select(self):
    self.game._players[4].character = melee.Character.SHEIK
    self.game.menu_helper.done_selecting_character = {2: True, 3: True, 4: True}
    self.entry.menu_state = melee.Menu.STAGE_SELECT
    self.game.next_gamestate = Mock(side_effect=[self.entry, self.match])
    self.game.step()
    self.game.controllers[4].press_button.assert_called_once_with(melee.Button.BUTTON_A)

  def test_online_code_entry_still_runs(self):
    self.entry.menu_state = melee.Menu.SLIPPI_ONLINE_CSS
    self.game._teams_connect_code = 'ABC#123'
    self.game.next_gamestate = Mock(side_effect=[self.entry, self.match])
    with patch.object(self.game.menu_helper, 'enter_direct_code') as enter:
      self.game.step()
      self.assertEqual(enter.call_args.kwargs['connect_code'], 'ABC#123')


class LocalSessionTest(unittest.TestCase):
  def test_picks_coalesce_per_port_and_are_consumed_once(self):
    session = LocalSession()
    session.changes.put((3, 'marth'))
    session.changes.put((2, 'fox'))
    session.changes.put((3, 'sheik'))
    self.assertEqual(session.pending_picks(), {2: 'fox', 3: 'sheik'})
    self.assertEqual(session.pending_picks(), {})

  def test_close_before_or_after_attach_only_stops_own_child(self):
    for before in (True, False):
      session = LocalSession()
      process = Mock(pid=100)
      process.poll.return_value = None
      with patch('slippi_ai.local_session.os.getpgid', return_value=200, create=True):
        if before:
          session.stop()
        session.attach(process)
        session.stop()
        session.stop()
      process.kill.assert_called_once_with()
      self.assertTrue(session.stopped.is_set())

  def test_silence_is_not_exit_and_external_close_wakes_receiver(self):
    waiting = threading.Event()
    exited = threading.Event()
    receiver_stop = threading.Event()

    def wait():
      waiting.set()
      exited.wait()

    process = Mock()
    process.wait.side_effect = wait
    session = LocalSession()
    session.attach(process, receiver_stop)
    try:
      self.assertTrue(waiting.wait(2))
      self.assertFalse(receiver_stop.is_set())
      self.assertFalse(session.stopped.is_set())
    finally:
      exited.set()
    self.assertTrue(receiver_stop.wait(2))
    process.kill.assert_not_called()

  def test_end_session_also_wakes_a_paused_receiver(self):
    process = Mock(pid=100)
    exited = threading.Event()
    process.wait.side_effect = exited.wait
    process.poll.return_value = None
    process.kill.side_effect = exited.set
    receiver_stop = threading.Event()
    session = LocalSession()
    session.attach(process, receiver_stop)
    with patch('slippi_ai.local_session.os.getpgid', return_value=200, create=True):
      session.stop()
    self.assertTrue(receiver_stop.is_set())
    process.kill.assert_called_once_with()

  def test_dolphin_already_closed(self):
    session = LocalSession()
    process = Mock()
    process.poll.return_value = 0
    session.attach(process)
    session.stop()
    process.kill.assert_not_called()


if __name__ == '__main__':
  unittest.main()
