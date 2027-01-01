"""Input comparisons for the portable launcher's zero-delay Dolphin session."""
import unittest

import melee

from slippi_ai.controller_lib import neutral_controller
from slippi_ai.input_delivery import InputDelivery


class InputDeliveryTest(unittest.TestCase):
  def setUp(self):
    self.monitor = InputDelivery()
    self.game = melee.GameState()
    self.game.frame = 0
    for port in (1, 2, 3, 4):
      player = melee.PlayerState()
      player.stock = 4
      self.game.players[port] = player
    self.idle = neutral_controller(())
    self.press = self.idle._replace(buttons=self.idle.buttons._replace(A=True))

  def step(self, action, *, port=2, waited=False):
    self.monitor.sent(self.game, port, action, waited)
    self.game.frame += 1
    self.monitor.observe(self.game)

  def test_stale_input_and_recovery_with_and_without_wait(self):
    self.step(self.idle)
    self.step(self.press)
    self.step(self.press, waited=True)
    self.game.players[2].controller_state.button[melee.Button.BUTTON_A] = True
    self.step(self.press)
    with self.assertLogs(level='WARNING') as log:
      self.monitor.report()
      self.monitor.report()
    self.assertEqual(len(log.output), 1)
    line = log.output[0]
    self.assertIn('P2 2/4 mismatches, 1/1 changes missed', line)
    self.assertIn('1 without inference wait', line)
    self.assertIn('first f2, longest 2f, buttons', line)

  def test_per_port_order_and_window_boundary(self):
    self.monitor.sent(self.game, 4, self.press, False)
    self.game.players[4].controller_state.button[melee.Button.BUTTON_A] = True
    self.step(self.idle, port=1)
    with self.assertLogs(level='INFO') as log:
      self.monitor.report()
    self.assertIn('P1 0/1', log.output[0])
    self.assertIn('P4 0/1', log.output[0])
    self.assertNotIn('P2', log.output[0])
    # Last command in one reporting window can arrive in the next.
    self.monitor.sent(self.game, 4, self.idle, False)
    self.monitor.report()
    self.game.frame += 1
    self.monitor.observe(self.game)
    with self.assertLogs(level='WARNING') as log:
      self.monitor.report()
    self.assertIn('P4 1/1 mismatches, 1/1 changes missed', log.output[0])

  def test_discontinuities_and_rematches(self):
    self.step(self.idle)
    for boundary in ('gap', 'missing', 'stock', 'menu'):
      self.monitor.sent(self.game, 2, self.press, False)
      self.game.frame += 1
      player = self.game.players[2]
      if boundary == 'gap':
        self.game.frame += 1
      elif boundary == 'missing':
        del self.game.players[2]
      elif boundary == 'stock':
        player.stock -= 1
      else:
        self.game.frame = -123
      with self.assertNoLogs(level='WARNING'):
        self.monitor.observe(self.game)
      self.game.players[2] = player
    self.game.frame = 0
    self.monitor.observe(self.game)
    self.step(self.idle)
    self.game.players[2].stock = 0
    self.step(self.press)
    with self.assertLogs(level='INFO') as log:
      self.monitor.report()
    self.assertIn('P2 0/1 mismatches, 0/0 changes missed', log.output[0])

  def test_raw_main_processed_c_and_trigger(self):
    action = self.idle._replace(main_stick=(1., .5), c_stick=(.85625, .14375), shoulder=.35)
    read = self.game.players[2].controller_state
    read.raw_main_stick = (80, 0)
    read.c_stick = (.85, .15)  # 57, -57 after radial clamp
    read.l_shoulder = .35
    self.step(action)
    read.raw_main_stick = (79, 0)
    read.c_stick = (.5, .5)
    read.l_shoulder = 0.
    self.step(action)
    with self.assertLogs(level='WARNING') as log:
      self.monitor.report()
    self.assertIn('P2 1/2 mismatches', log.output[0])
    self.assertIn('C/main/trigger', log.output[0])

  def test_digital_shoulder_can_override_analog(self):
    for name in ('L', 'R', 'Z'):
      action = self.idle._replace(buttons=self.idle.buttons._replace(**{name: True}))
      read = melee.ControllerState()
      read.button[melee.Button(name)] = True
      read.l_shoulder = 1.
      self.game.players[2].controller_state = read
      self.step(action)
    with self.assertLogs(level='INFO') as log:
      self.monitor.report()
    self.assertIn('0/3 mismatches', log.output[0])
