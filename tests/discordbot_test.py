import dataclasses
import types
import unittest
from unittest import mock
from typing import Optional

import numpy as np

from scripts import discordbot
from slippi_ai.controller_heads import SampleOutputs


@dataclasses.dataclass
class FakeGameState:
  frame: int
  finalized_frame: Optional[int]
  custom: dict = dataclasses.field(default_factory=dict)


class FinalizedDelayBufferTest(unittest.TestCase):

  def test_first_frame_waits_for_full_delay(self):
    buffer = discordbot.FinalizedDelayBuffer(delay=3)

    self.assertEqual(
        buffer.push(FakeGameState(100, finalized_frame=100)),
        [],
    )
    self.assertEqual(
        buffer.push(FakeGameState(101, finalized_frame=101)),
        [],
    )
    self.assertEqual(
        buffer.push(FakeGameState(102, finalized_frame=102)),
        [],
    )
    self.assertEqual(
        [
            state.frame
            for state in buffer.push(FakeGameState(103, finalized_frame=103))
        ],
        [100],
    )

  def test_waits_for_delay_target_instead_of_latest_finalized(self):
    buffer = discordbot.FinalizedDelayBuffer(delay=3)

    outputs = []
    for frame in range(100, 106):
      outputs.extend(buffer.push(FakeGameState(frame, finalized_frame=105)))

    self.assertEqual([state.frame for state in outputs], [100, 101, 102])
    self.assertNotIn(105, [state.frame for state in outputs])

  def test_does_not_publish_speculative_target(self):
    buffer = discordbot.FinalizedDelayBuffer(delay=3)

    outputs = []
    for frame in range(100, 111):
      outputs.extend(buffer.push(FakeGameState(frame, finalized_frame=106)))

    self.assertEqual([state.frame for state in outputs], list(range(100, 107)))

  def test_publishes_backlog_in_order_when_finalization_jumps(self):
    buffer = discordbot.FinalizedDelayBuffer(delay=2)

    outputs = []
    for frame in range(100, 103):
      outputs.extend(buffer.push(FakeGameState(frame, finalized_frame=99)))
    outputs.extend(buffer.push(FakeGameState(103, finalized_frame=103)))

    self.assertEqual([state.frame for state in outputs], [100, 101])

  def test_marks_published_frames_as_delayed_finalized(self):
    buffer = discordbot.FinalizedDelayBuffer(delay=1)

    outputs = []
    for frame in range(100, 102):
      outputs.extend(buffer.push(FakeGameState(frame, finalized_frame=101)))

    self.assertEqual([state.frame for state in outputs], [100])
    self.assertTrue(outputs[0].custom['discordbot_delayed_finalized'])

  def test_clear_prevents_old_game_frames_from_publishing(self):
    buffer = discordbot.FinalizedDelayBuffer(delay=3)
    buffer.push(FakeGameState(100, finalized_frame=99))
    buffer.push(FakeGameState(101, finalized_frame=99))
    buffer.clear()

    outputs = []
    for frame in range(200, 204):
      outputs.extend(buffer.push(FakeGameState(frame, finalized_frame=203)))

    self.assertEqual([state.frame for state in outputs], [200])


class DiscordInGameFrameProcessorTest(unittest.TestCase):

  def test_negative_reset_frame_does_not_require_finalized_frame(self):
    processor = discordbot.DiscordInGameFrameProcessor(
        logical_port=1,
        observation_delay=0,
    )

    outputs = processor.process(FakeGameState(frame=-123, finalized_frame=None))

    self.assertEqual([state.frame for state in outputs], [-123])
    self.assertTrue(outputs[0].custom['discordbot_delayed_finalized'])

  def test_non_negative_frame_requires_finalized_frame(self):
    processor = discordbot.DiscordInGameFrameProcessor(
        logical_port=1,
        observation_delay=0,
    )

    with self.assertRaisesRegex(RuntimeError, 'missing finalized_frame'):
      processor.process(FakeGameState(frame=0, finalized_frame=None))

  def test_game_starts_after_negative_reset_marker(self):
    processor = discordbot.DiscordInGameFrameProcessor(
        logical_port=1,
        observation_delay=0,
    )

    reset_outputs = processor.process(FakeGameState(frame=-123, finalized_frame=None))
    game_outputs = processor.process(FakeGameState(frame=0, finalized_frame=0))

    self.assertEqual([state.frame for state in reset_outputs], [-123])
    self.assertEqual([state.frame for state in game_outputs], [0])
    self.assertTrue(game_outputs[0].custom['discordbot_delayed_finalized'])


class DiscordAutocompleteHelperTest(unittest.TestCase):

  def test_playstyle_autocomplete_uses_supported_names(self):
    state = {
        'name_map': {
            'Master Player': 0,
            'Cody': 1,
            'Amsa': 2,
        },
    }

    choices = discordbot.get_playstyle_autocomplete_choices(state, 'co')

    self.assertEqual([(choice.name, choice.value) for choice in choices], [('Cody', 'Cody')])

  def test_playstyle_autocomplete_includes_default_option(self):
    state = {'name_map': {'Master Player': 0, 'Cody': 1}}

    choices = discordbot.get_playstyle_autocomplete_choices(state, '')

    self.assertEqual(
        (choices[0].name, choices[0].value),
        ('Default (Master Player)', discordbot.DEFAULT_PLAYSTYLE_SENTINEL),
    )
    self.assertEqual(
        [(choice.name, choice.value) for choice in choices[1:]],
        [('Cody', 'Cody'), ('Master Player (Singles)', 'Master Player')],
    )

  def test_playstyle_autocomplete_uses_character_default_option(self):
    state = {
        'name_map': {
            'Master Player': 0,
            'Dragunov': 1,
            'Ralph': 2,
        },
    }

    choices = discordbot.get_playstyle_autocomplete_choices(state, '', 'Dragunov')

    self.assertEqual(
        (choices[0].name, choices[0].value),
        ('Default (Dragunov)', discordbot.DEFAULT_PLAYSTYLE_SENTINEL),
    )
    self.assertEqual(
        [(choice.name, choice.value) for choice in choices[1:]],
        [('Ralph', 'Ralph'), ('Master Player (Singles)', 'Master Player')],
    )

  def test_playstyle_autocomplete_filters_master_player_singles_label(self):
    state = {'name_map': {'Master Player': 0, 'Cody': 1}}

    choices = discordbot.get_playstyle_autocomplete_choices(state, 'singles')

    self.assertEqual(
        [(choice.name, choice.value) for choice in choices],
        [('Master Player (Singles)', 'Master Player')],
    )

  def test_playstyle_autocomplete_uses_none_for_models_without_names(self):
    state = {}

    choices = discordbot.get_playstyle_autocomplete_choices(state, '')

    self.assertEqual(
        [(choice.name, choice.value) for choice in choices],
        [('None', discordbot.DEFAULT_PLAYSTYLE_SENTINEL)],
    )

  def test_default_playstyle_sentinel_resolves_to_model_default(self):
    state = {'name_map': {'Master Player': 0, 'Cody': 1}}

    resolved = discordbot.resolve_playstyle_for_state(
        discordbot.DEFAULT_PLAYSTYLE_SENTINEL,
        'Master Player',
        state,
    )

    self.assertEqual(resolved, 'Master Player')

  def test_default_playstyle_label_resolves_to_model_default(self):
    state = {'name_map': {'Master Player': 0, 'Darkatma': 1}}

    resolved = discordbot.resolve_playstyle_for_state(
        'Default (Darkatma)',
        'Darkatma',
        state,
    )

    self.assertEqual(resolved, 'Darkatma')
    self.assertEqual(
        discordbot.format_playstyle('Default (Darkatma)', resolved),
        'Darkatma',
    )

  def test_missing_playstyle_resolves_to_character_default(self):
    state = {'name_map': {'Master Player': 0, 'Dragunov': 1}}

    resolved = discordbot.resolve_playstyle_for_state(
        None,
        'Dragunov',
        state,
    )

    self.assertEqual(resolved, 'Dragunov')

  def test_parse_model_scoped_character_playstyle_defaults(self):
    defaults = discordbot.parse_default_playstyle_by_character(
        'rl_doubles_d21_v4_latest:MARTH=Dragunov,FOX=Ralph,SHEIK=Darkatma')

    self.assertEqual(
        defaults,
        {
            'rl_doubles_d21_v4_latest': {
                discordbot.Character.MARTH: 'Dragunov',
                discordbot.Character.FOX: 'Ralph',
                discordbot.Character.SHEIK: 'Darkatma',
            },
        },
    )

  def test_character_default_playstyle_validates_supported_name(self):
    state = {'name_map': {'Master Player': 0, 'Dragunov': 1}}
    defaults = {
        'rl_doubles_d21_v4_latest': {
            discordbot.Character.MARTH: 'dragunov',
        },
    }

    default = discordbot.get_character_default_playstyle(
        'rl_doubles_d21_v4_latest',
        discordbot.Character.MARTH,
        defaults,
        state,
    )

    self.assertEqual(default, 'Dragunov')

  def test_character_autocomplete_uses_allowed_characters(self):
    state = {
        'config': {
            'dataset': {
                'allowed_characters': 'fox,marth',
            },
        },
    }

    choices = discordbot.get_character_autocomplete_choices(state, '')

    self.assertEqual(
        [(choice.name, choice.value) for choice in choices],
        [('Fox', 'FOX'), ('Marth', 'MARTH')],
    )

  def test_character_autocomplete_filters_by_query(self):
    state = {'config': {'dataset': {'allowed_characters': 'fox,marth'}}}

    choices = discordbot.get_character_autocomplete_choices(state, 'mar')

    self.assertEqual([(choice.name, choice.value) for choice in choices], [('Marth', 'MARTH')])


class DiscordPlayerOrderTest(unittest.TestCase):

  def test_three_player_lobby_without_teammate_keeps_p1_empty(self):
    order = discordbot.build_discord_player_order(
        my_port=2,
        present_ports=[2, 3, 4],
        teammate_port=None,
    )

    self.assertEqual(order, (2, 1, 3, 4))

  def test_three_player_lobby_with_teammate_puts_human_opponent_after_team(self):
    order = discordbot.build_discord_player_order(
        my_port=2,
        present_ports=[1, 2, 3],
        teammate_port=3,
    )

    self.assertEqual(order, (2, 3, 1, 4))


class DiscordGamePlayerOrderTest(unittest.TestCase):

  def _game_with_port_markers(self):
    game = discordbot._make_dummy_raw_game(1)
    return game._replace(
        p0=game.p0._replace(percent=np.array([10], dtype=np.uint16)),
        p1=game.p1._replace(percent=np.array([20], dtype=np.uint16)),
        p2=game.p2._replace(percent=np.array([30], dtype=np.uint16)),
        p3=game.p3._replace(percent=np.array([40], dtype=np.uint16)),
    )

  def test_reorders_canonical_players_without_changing_other_fields(self):
    game = self._game_with_port_markers()

    reordered = discordbot.reorder_game_players(
        game,
        source_order=(1, 2, 3, 4),
        target_order=(3, 4, 1, 2),
    )

    self.assertEqual(
        [int(player.percent[0]) for player in reordered[:4]],
        [30, 40, 10, 20],
    )
    self.assertEqual(reordered.stage, game.stage)
    self.assertIsNone(discordbot.first_game_mismatch(game, game))

  def test_reports_changed_model_leaf(self):
    game = self._game_with_port_markers()
    changed = game._replace(
        p2=game.p2._replace(percent=np.array([31], dtype=np.uint16)))

    self.assertIsNotNone(discordbot.first_game_mismatch(game, changed))

  def test_observation_mismatch_is_logged_without_raising(self):
    game = self._game_with_port_markers()
    changed = game._replace(
        p3=game.p3._replace(
            controller=game.p3.controller._replace(
                main_stick=game.p3.controller.main_stick._replace(
                    y=np.array([0.93125], dtype=np.float32)))))

    with self.assertLogs(level='WARNING') as logs:
      diverged = discordbot.log_game_view_mismatch(
          frame=8100,
          canonical_port=1,
          logical_port=3,
          canonical_game=game,
          other_game=changed,
      )

    self.assertTrue(diverged)
    self.assertIn(
        'field=p3.controller.main_stick.y',
        '\n'.join(logs.output),
    )
    self.assertIn(
        'continuing with per-worker observations',
        '\n'.join(logs.output),
    )


class DiscordPlayerPortRefreshTest(unittest.TestCase):

  def _session(self):
    session = object.__new__(discordbot.DoublesSession)
    session._bot_codes = {1: 'BOT#123'}
    session._player_orders = {}
    session._teammate_ports = {}
    session._team_signatures = {}
    session._no_teammate_signatures = {}
    session._player_order_signatures = {}
    return session

  def _gamestate(self, local_player_port, teams):
    return types.SimpleNamespace(
        local_player_port=local_player_port,
        players={
            port: types.SimpleNamespace(team_id=team_id, connectCode='')
            for port, team_id in teams.items()
        },
    )

  def test_refreshes_when_randomized_teams_change_after_game_start(self):
    session = self._session()
    initial = self._gamestate(
        local_player_port=3,
        teams={1: 0, 2: 0, 3: 0, 4: 0},
    )
    randomized = self._gamestate(
        local_player_port=3,
        teams={1: 0, 2: 1, 3: 1, 4: 0},
    )

    discordbot.DoublesSession._set_player_ports(session, 1, initial)

    should_refresh, team_signature = discordbot.DoublesSession._player_port_refresh(
        session, 1, initial, new_game=False)
    self.assertFalse(should_refresh)
    self.assertIsNotNone(team_signature)

    should_refresh, team_signature = discordbot.DoublesSession._player_port_refresh(
        session, 1, randomized, new_game=False)
    self.assertTrue(should_refresh)
    discordbot.DoublesSession._set_player_ports(
        session, 1, randomized, team_signature)

    self.assertEqual(session._teammate_ports[1], 2)
    self.assertEqual(session._player_orders[1], (3, 2, 1, 4))

  def test_keeps_cached_order_when_refresh_frame_cannot_identify_bot(self):
    session = self._session()
    initial = self._gamestate(
        local_player_port=3,
        teams={1: 0, 2: 1, 3: 0, 4: 1},
    )
    unidentifiable = self._gamestate(
        local_player_port=9,
        teams={1: 0, 2: 1, 3: 0, 4: 1},
    )

    discordbot.DoublesSession._set_player_ports(session, 1, initial)

    should_refresh, team_signature = discordbot.DoublesSession._player_port_refresh(
        session, 1, unidentifiable, new_game=False)
    self.assertFalse(should_refresh)
    self.assertIsNone(team_signature)
    self.assertEqual(session._player_orders[1], (3, 1, 2, 4))

  def test_keeps_cached_order_when_new_game_marker_cannot_identify_bot(self):
    session = self._session()
    initial = self._gamestate(
        local_player_port=3,
        teams={1: 0, 2: 1, 3: 0},
    )
    unidentifiable = self._gamestate(
        local_player_port=9,
        teams={1: 0, 2: 1, 3: 0},
    )

    discordbot.DoublesSession._set_player_ports(session, 1, initial)

    should_refresh, team_signature = discordbot.DoublesSession._player_port_refresh(
        session, 1, unidentifiable, new_game=True)

    self.assertFalse(should_refresh)
    self.assertIsNone(team_signature)
    self.assertEqual(session._player_orders[1], (3, 1, 2, 4))


class DiscordStockStealTest(unittest.TestCase):

  class FakeController:

    def __init__(self):
      self.calls = []

    def release_all(self):
      self.calls.append(('release_all',))

    def press_button(self, button):
      self.calls.append(('press_button', button))

    def release_button(self, button):
      self.calls.append(('release_button', button))

  def _session(self):
    session = object.__new__(discordbot.DoublesSession)
    session._dead_frames = {1: 119}
    session._pressed_start = {1: False}
    session._teammate_ports = {1: 2}
    return session

  def test_stock_steal_neutralizes_model_input_before_start(self):
    session = self._session()
    controller = self.FakeController()
    gamestate = types.SimpleNamespace(
        players={2: types.SimpleNamespace(stock=2)})

    discordbot.DoublesSession._maybe_stock_steal(
        session, 1, True, gamestate, controller)

    self.assertEqual(controller.calls, [
        ('release_all',),
        ('press_button', discordbot.melee.Button.BUTTON_START),
    ])
    self.assertTrue(session._pressed_start[1])

  def test_stock_steal_release_frame_stays_neutral(self):
    session = self._session()
    session._pressed_start[1] = True
    controller = self.FakeController()
    gamestate = types.SimpleNamespace(
        players={2: types.SimpleNamespace(stock=2)})

    discordbot.DoublesSession._maybe_stock_steal(
        session, 1, True, gamestate, controller)

    self.assertEqual(controller.calls, [('release_all',)])
    self.assertFalse(session._pressed_start[1])

  def test_stock_steal_releases_start_after_bot_becomes_alive(self):
    session = self._session()
    session._pressed_start[1] = True
    session._dead_frames[1] = 120
    controller = self.FakeController()
    gamestate = types.SimpleNamespace(
        players={2: types.SimpleNamespace(stock=1)})

    discordbot.DoublesSession._maybe_stock_steal(
        session, 1, False, gamestate, controller)

    self.assertEqual(controller.calls, [('release_all',)])
    self.assertFalse(session._pressed_start[1])
    self.assertEqual(session._dead_frames[1], 0)

  def test_game_over_uses_raw_player_stocks(self):
    session = self._session()
    session._player_orders = {1: (3, 1, 2, 4)}
    gamestate = types.SimpleNamespace(
        frame=100,
        players={
            2: types.SimpleNamespace(stock=2),
            3: types.SimpleNamespace(stock=0),
            4: types.SimpleNamespace(stock=1),
        },
    )

    self.assertTrue(
        discordbot.DoublesSession._is_game_over(session, 1, gamestate))

  def test_game_continues_while_both_teams_have_stock(self):
    session = self._session()
    session._player_orders = {1: (3, 1, 2, 4)}
    gamestate = types.SimpleNamespace(
        frame=100,
        players={
            1: types.SimpleNamespace(stock=0),
            2: types.SimpleNamespace(stock=2),
            3: types.SimpleNamespace(stock=1),
            4: types.SimpleNamespace(stock=0),
        },
    )

    self.assertFalse(
        discordbot.DoublesSession._is_game_over(session, 1, gamestate))


class DiscordBotPlaystyleDefaultTest(unittest.IsolatedAsyncioTestCase):

  def _bot(self):
    bot = object.__new__(discordbot.DiscordBot)
    bot._default_agent_name = 'rl_doubles_d21_v4_latest'
    bot._requested_agents = {}
    bot.agent_kwargs = {'name': 'Master Player'}
    bot._models = {
        'rl_doubles_d21_v4_latest': {
            'name_map': {
                'Master Player': 0,
                'Dragunov': 1,
                'Ralph': 2,
            },
        },
    }
    bot._default_playstyles_by_character = {
        'rl_doubles_d21_v4_latest': {
            discordbot.Character.MARTH: 'Dragunov',
            discordbot.Character.FOX: 'Ralph',
        },
    }
    return bot

  async def test_playstyle_autocomplete_uses_selected_character_default(self):
    bot = self._bot()
    interaction = types.SimpleNamespace(
        user=types.SimpleNamespace(id=1),
        namespace=types.SimpleNamespace(character1='MARTH'),
    )

    choices = await discordbot.DiscordBot._autocomplete_playstyle_for_port(
        bot, interaction, '', 1)

    self.assertEqual(
        (choices[0].name, choices[0].value),
        ('Default (Dragunov)', discordbot.DEFAULT_PLAYSTYLE_SENTINEL),
    )

  def test_missing_playstyle_uses_character_default_at_launch(self):
    bot = self._bot()

    resolved = discordbot.DiscordBot._resolve_playstyle(
        bot,
        'rl_doubles_d21_v4_latest',
        None,
        discordbot.Character.FOX,
    )

    self.assertEqual(resolved, 'Ralph')


class FakeEmbedController:

  def decode(self, controller_state):
    return np.array(controller_state, copy=True) + 1000


class FakeDelayedAgent:

  def __init__(self, batch_size: int, names: list[str], delay: int):
    self.batch_size = batch_size
    self.names = list(names)
    self.delay = delay
    self.embed_controller = FakeEmbedController()
    self.started = 0
    self.stopped = 0
    self.step_calls = 0
    self.base = ord(self.names[0][0])
    controller = np.zeros([batch_size], dtype=np.int32)
    self.dummy_sample_outputs = SampleOutputs(
        controller_state=controller,
        logits=controller,
    )

  def start(self):
    self.started += 1

  def stop(self):
    self.stopped += 1

  def step_undelayed(self, game, needs_reset):
    self.last_game = game
    self.last_needs_reset = np.array(needs_reset, copy=True)
    self.step_calls += 1
    controller = np.full(
        [self.batch_size],
        self.base + self.step_calls,
        dtype=np.int32,
    )
    return SampleOutputs(controller_state=controller, logits=controller)

  def step(self, game, needs_reset):
    return self.step_undelayed(game, needs_reset)


class SharedGameTransportTest(unittest.TestCase):

  def test_round_trip_preserves_every_game_leaf_and_reset_flag(self):
    transport = discordbot._SharedGameTransport.create(2)
    self.addCleanup(transport.close)
    attached = discordbot._SharedGameSlot.attach(transport.specs[0], 2)
    self.addCleanup(attached.close)
    game = discordbot._make_dummy_raw_game(2)._replace(
        stage=np.array([2, 31], dtype=np.uint8),
        randall_phase=np.array([17.0, 901.0], dtype=np.float32),
        fod_platforms=(),
    )
    needs_reset = np.array([False, True], dtype=np.bool_)

    transport.slots[0].write(game, needs_reset)

    for expected, actual in zip(
        discordbot.tree.flatten(game),
        discordbot.tree.flatten(attached.game),
    ):
      np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(attached.needs_reset, needs_reset)

  def test_round_trip_packs_unbatched_game_views_directly(self):
    transport = discordbot._SharedGameTransport.create(2)
    self.addCleanup(transport.close)
    attached = discordbot._SharedGameSlot.attach(transport.specs[0], 2)
    self.addCleanup(attached.close)
    first = discordbot.utils.map_nt(
        lambda value: np.asarray(value)[0],
        discordbot._make_dummy_raw_game(1)._replace(fod_platforms=()),
    )
    second = first._replace(
        stage=np.uint8(31),
        p0=first.p0._replace(percent=np.uint16(73)),
    )
    needs_reset = np.array([False, True], dtype=np.bool_)

    transport.slots[0].write_views([first, second], needs_reset)

    self.assertEqual(
        attached.game.stage.tolist(),
        [int(first.stage), 31],
    )
    self.assertEqual(attached.game.p0.percent.tolist(), [0, 73])
    np.testing.assert_array_equal(attached.needs_reset, needs_reset)

  def test_writes_independent_rows_from_dolphin_workers(self):
    transport = discordbot._SharedGameTransport.create(2)
    self.addCleanup(transport.close)
    attached = discordbot._SharedGameSlot.attach(transport.specs[0], 2)
    self.addCleanup(attached.close)
    game = discordbot.utils.map_nt(
        lambda value: np.asarray(value)[0],
        discordbot._make_dummy_raw_game(1)._replace(fod_platforms=()),
    )

    transport.slots[0].write_row(
        0, game._replace(stage=np.uint8(2)))
    transport.slots[0].write_row(
        1, game._replace(stage=np.uint8(31)))

    self.assertEqual(attached.game.stage.tolist(), [2, 31])

  def test_rejects_a_mismatched_live_game_shape(self):
    transport = discordbot._SharedGameTransport.create(1)
    self.addCleanup(transport.close)
    game = discordbot._make_dummy_raw_game(1)._replace(
        stage=np.uint8(2),
        fod_platforms=(),
    )

    with self.assertRaisesRegex(ValueError, 'array mismatch'):
      transport.slots[0].write(
          game, np.zeros([1], dtype=np.bool_))


class DiscordGpuInferenceWorkerTest(unittest.TestCase):

  def setUp(self):
    self.fake_state = {
        'name_map': {'A': 0, 'B': 1},
        'config': {'policy': {'delay': 18}},
        'agent_config': {'path': 'unused'},
    }
    self.created_agents = []
    self.build_kwargs = []

    def build_agent(*, batch_size, name, **kwargs):
      self.build_kwargs.append(kwargs)
      delay = (
          self.fake_state['config']['policy']['delay'] -
          kwargs['console_delay']
      )
      agent = FakeDelayedAgent(
          batch_size=batch_size,
          names=name,
          delay=delay,
      )
      self.created_agents.append(agent)
      return agent

    self.load_state_patcher = mock.patch.object(
        discordbot.eval_lib, 'load_state', return_value=self.fake_state)
    self.build_agent_patcher = mock.patch.object(
        discordbot.eval_lib, 'build_delayed_agent', side_effect=build_agent)
    self.load_state_patcher.start()
    self.build_agent_patcher.start()
    self.addCleanup(self.load_state_patcher.stop)
    self.addCleanup(self.build_agent_patcher.stop)

  def _server(self):
    return discordbot.DiscordGpuInferenceWorker(
        model_path='unused',
        console_delay=15,
        max_sessions=4,
        max_local_bots=3,
        batch_window_ms=2.0,
        compile=True,
        jit_compile=True,
        sample_temperature=1.0,
        batch_steps=0,
        memory_limit_mb=None,
    )

  def test_register_session_prewarms_agent_before_infer(self):
    server = self._server()
    self.addCleanup(server.close)
    transport = discordbot._SharedGameTransport.create(3)
    self.addCleanup(transport.close)

    registration = server.register_session(
        's1', ['A', 'A', 'A'], transport.specs)
    session_agent = server._session_agents['s1'].agent
    self.assertEqual(session_agent.started, 1)
    self.assertEqual(session_agent.step_calls, 3)
    self.assertEqual(registration['delay'], 3)
    self.assertEqual(registration['observation_delay'], 2)
    self.assertEqual(registration['pipeline_frames'], 1)
    np.testing.assert_array_equal(
        registration['initial_output'],
        np.full([3], 1000, dtype=np.int32),
    )
    self.assertEqual(session_agent.delay, 0)
    self.assertEqual(self.build_kwargs[-1]['console_delay'], 18)
    self.assertFalse(self.build_kwargs[-1]['threaded_inference'])

    game = discordbot._make_dummy_raw_game(3)
    result = server.infer('s1', game, np.zeros([3], dtype=np.bool_))

    self.assertEqual(session_agent.step_calls, 4)
    np.testing.assert_array_equal(
        result,
        np.full([3], ord('A') + 1004, dtype=np.int32),
    )

    shared_game = game._replace(
        stage=np.array([2, 3, 8], dtype=np.uint8),
        fod_platforms=(),
    )
    shared_reset = np.array([False, True, False], dtype=np.bool_)
    transport.slots[0].write(shared_game, shared_reset)
    shared_result = server.infer_shared('s1', 0)

    self.assertEqual(session_agent.step_calls, 5)
    np.testing.assert_array_equal(
        session_agent.last_game.stage,
        shared_game.stage,
    )
    np.testing.assert_array_equal(
        session_agent.last_needs_reset,
        shared_reset,
    )
    np.testing.assert_array_equal(
        shared_result,
        np.full([3], ord('A') + 1005, dtype=np.int32),
    )

    server.unregister_session('s1')
    self.assertEqual(session_agent.stopped, 1)

  def test_sessions_use_independent_agents(self):
    server = self._server()
    self.addCleanup(server.close)
    game = discordbot._make_dummy_raw_game(1)._replace(fod_platforms=())
    needs_reset = np.zeros([1], dtype=np.bool_)
    transport1 = discordbot._SharedGameTransport.create(1)
    transport2 = discordbot._SharedGameTransport.create(1)
    self.addCleanup(transport1.close)
    self.addCleanup(transport2.close)

    server.register_session('s1', ['A'], transport1.specs)
    server.register_session('s2', ['B'], transport2.specs)

    out1 = server.infer('s1', game, needs_reset)
    out2 = server.infer('s2', game, needs_reset)
    agent1 = server._session_agents['s1'].agent
    agent2 = server._session_agents['s2'].agent

    self.assertIsNot(agent1, agent2)
    self.assertEqual(agent1.step_calls, 4)
    self.assertEqual(agent2.step_calls, 4)
    self.assertEqual(int(out1[0]), ord('A') + 1004)
    self.assertEqual(int(out2[0]), ord('B') + 1004)

  def test_duplicate_session_is_rejected(self):
    server = self._server()
    self.addCleanup(server.close)
    transport = discordbot._SharedGameTransport.create(1)
    self.addCleanup(transport.close)

    server.register_session('s1', ['A'], transport.specs)
    with self.assertRaisesRegex(ValueError, 'already registered'):
      server.register_session('s1', ['A'], transport.specs)


class FakeRemoteMethod:

  def __init__(self, function):
    self._function = function

  def remote(self, *args, **kwargs):
    return self._function(*args, **kwargs)


class FakeGpuWorker:

  def __init__(self):
    self.infer_calls = []
    self.unregistered = []
    self.register_session = FakeRemoteMethod(self._register_session)
    self.infer_shared = FakeRemoteMethod(self._infer_shared)
    self.unregister_session = FakeRemoteMethod(self._unregister_session)

  def _register_session(self, session_key, names, shared_slot_specs):
    self.shared_slot_specs = shared_slot_specs
    return {
        'delay': 3,
        'observation_delay': 2,
        'pipeline_frames': 1,
        'batch_size': len(names),
        'initial_output': np.array([-1], dtype=np.int32),
    }

  def _infer_shared(self, session_key, slot_index):
    self.infer_calls.append((session_key, slot_index))
    return np.array([len(self.infer_calls)], dtype=np.int32)

  def _unregister_session(self, session_key):
    self.unregistered.append(session_key)


class DiscordGpuInferenceClientTest(unittest.TestCase):

  def test_returns_initial_output_then_prior_worker_result(self):
    worker = FakeGpuWorker()
    client = discordbot.DiscordGpuInferenceClient(worker)
    game = discordbot._make_dummy_raw_game(1)._replace(fod_platforms=())
    needs_reset = np.zeros([1], dtype=np.bool_)

    with (
        mock.patch.object(discordbot.ray, 'get', side_effect=lambda value: value),
        mock.patch.object(discordbot.ray, 'put', side_effect=lambda value: value),
    ):
      registration = client.register_session('s1', ['A'])
      first = client.infer('s1', game, needs_reset)
      second = client.infer('s1', game, needs_reset)
      client.unregister_session('s1')

    self.assertEqual(registration['pipeline_frames'], 1)
    np.testing.assert_array_equal(first, np.array([-1], dtype=np.int32))
    np.testing.assert_array_equal(second, np.array([1], dtype=np.int32))
    self.assertEqual(worker.infer_calls, [('s1', 0), ('s1', 1)])
    self.assertEqual(worker.unregistered, ['s1'])

  def test_result_can_be_consumed_before_next_submission(self):
    worker = FakeGpuWorker()
    client = discordbot.DiscordGpuInferenceClient(worker)
    game = discordbot._make_dummy_raw_game(1)._replace(fod_platforms=())
    needs_reset = np.zeros([1], dtype=np.bool_)

    with (
        mock.patch.object(discordbot.ray, 'get', side_effect=lambda value: value),
        mock.patch.object(discordbot.ray, 'put', side_effect=lambda value: value),
    ):
      client.register_session('s1', ['A'])
      first = client.take_result('s1', needs_reset)
      self.assertEqual(worker.infer_calls, [])

      client.submit('s1', game, needs_reset)
      second = client.take_result('s1', needs_reset)
      self.assertEqual(worker.infer_calls, [('s1', 0)])

      client.submit('s1', game, needs_reset)
      client.unregister_session('s1')

    np.testing.assert_array_equal(first, np.array([-1], dtype=np.int32))
    np.testing.assert_array_equal(second, np.array([1], dtype=np.int32))

  def test_result_ref_preserves_initial_and_reset_outputs(self):
    worker = FakeGpuWorker()
    client = discordbot.DiscordGpuInferenceClient(worker)
    game = discordbot._make_dummy_raw_game(1)._replace(fod_platforms=())
    no_reset = np.zeros([1], dtype=np.bool_)
    reset = np.ones([1], dtype=np.bool_)

    with (
        mock.patch.object(discordbot.ray, 'get', side_effect=lambda value: value),
        mock.patch.object(discordbot.ray, 'put', side_effect=lambda value: value),
    ):
      client.register_session('s1', ['A'])
      initial = client.take_result_ref('s1', no_reset)
      client.submit('s1', game, no_reset)
      inferred = client.take_result_ref('s1', no_reset)
      client.submit('s1', game, no_reset)
      reset_output = client.take_result_ref('s1', reset)
      client.unregister_session('s1')

    np.testing.assert_array_equal(initial, np.array([-1], dtype=np.int32))
    np.testing.assert_array_equal(inferred, np.array([1], dtype=np.int32))
    np.testing.assert_array_equal(reset_output, np.array([-1], dtype=np.int32))

  def test_submits_unbatched_game_views(self):
    worker = FakeGpuWorker()
    client = discordbot.DiscordGpuInferenceClient(worker)
    first = discordbot.utils.map_nt(
        lambda value: np.asarray(value)[0],
        discordbot._make_dummy_raw_game(1)._replace(fod_platforms=()),
    )
    second = first._replace(stage=np.uint8(31))
    needs_reset = np.array([False, True], dtype=np.bool_)

    with (
        mock.patch.object(discordbot.ray, 'get', side_effect=lambda value: value),
        mock.patch.object(discordbot.ray, 'put', side_effect=lambda value: value),
    ):
      client.register_session('s1', ['A', 'B'])
      client.submit_views('s1', [first, second], needs_reset)
      attached = discordbot._SharedGameSlot.attach(
          worker.shared_slot_specs[0], 2)
      self.addCleanup(attached.close)
      self.assertEqual(
          attached.game.stage.tolist(),
          [int(first.stage), 31],
      )
      np.testing.assert_array_equal(attached.needs_reset, needs_reset)
      client.unregister_session('s1')

    self.assertEqual(worker.infer_calls, [('s1', 0)])

  def test_submits_prepared_shared_slot_in_order(self):
    worker = FakeGpuWorker()
    client = discordbot.DiscordGpuInferenceClient(worker)
    needs_reset = np.array([True], dtype=np.bool_)

    with (
        mock.patch.object(discordbot.ray, 'get', side_effect=lambda value: value),
        mock.patch.object(discordbot.ray, 'put', side_effect=lambda value: value),
    ):
      client.register_session('s1', ['A'])
      client.submit_prepared('s1', 0, needs_reset)
      result = client.take_result('s1', np.zeros([1], dtype=np.bool_))
      with self.assertRaisesRegex(ValueError, 'expected shared slot 1'):
        client.submit_prepared('s1', 0, needs_reset)
      client.unregister_session('s1')

    np.testing.assert_array_equal(result, np.array([1], dtype=np.int32))
    self.assertEqual(worker.infer_calls, [('s1', 0)])

  def test_reset_discards_previous_game_result(self):
    worker = FakeGpuWorker()
    client = discordbot.DiscordGpuInferenceClient(worker)
    game = discordbot._make_dummy_raw_game(1)._replace(fod_platforms=())
    no_reset = np.zeros([1], dtype=np.bool_)
    reset = np.ones([1], dtype=np.bool_)

    with (
        mock.patch.object(discordbot.ray, 'get', side_effect=lambda value: value),
        mock.patch.object(discordbot.ray, 'put', side_effect=lambda value: value),
    ):
      client.register_session('s1', ['A'])
      first = client.infer('s1', game, no_reset)
      second = client.infer('s1', game, no_reset)
      reset_frame = client.infer('s1', game, reset)
      after_reset = client.infer('s1', game, no_reset)
      client.unregister_session('s1')

    np.testing.assert_array_equal(first, np.array([-1], dtype=np.int32))
    np.testing.assert_array_equal(second, np.array([1], dtype=np.int32))
    np.testing.assert_array_equal(reset_frame, np.array([-1], dtype=np.int32))
    np.testing.assert_array_equal(after_reset, np.array([3], dtype=np.int32))
    self.assertEqual(
        worker.infer_calls,
        [('s1', 0), ('s1', 1), ('s1', 0), ('s1', 1)],
    )


class DiscordDoublesSessionCleanupTest(unittest.TestCase):

  def test_run_loop_cleanup_unregisters_gpu_session(self):
    session = object.__new__(discordbot.DoublesSession)
    session._agent = None
    session._gpu_session_key = 's1'
    session._gpu_server = mock.Mock()
    session.stop_requested = discordbot.threading.Event()
    session._reader_threads = {}
    session._stop_dolphins = mock.Mock()

    discordbot.DoublesSession._cleanup_after_run_loop(session)

    session._gpu_server.unregister_session.assert_called_once_with('s1')
    self.assertIsNone(session._gpu_session_key)
    session._stop_dolphins.assert_called_once_with()


class DiscordGcTest(unittest.IsolatedAsyncioTestCase):

  async def test_gc_does_not_treat_menu_wait_as_stale_in_game(self):
    bot = object.__new__(discordbot.DiscordBot)
    bot.lock = discordbot.threading.RLock()
    bot._sessions = {}
    bot._menu_timeout = 3
    bot._stop_sessions = mock.Mock()

    session = mock.Mock()
    session.status.return_value = {
        'is_alive': True,
        'num_menu_frames': 60,
        'has_entered_game': True,
        'in_menu': True,
        'seconds_since_activity': 10,
        'seconds_since_frame_advance': discordbot.STALL_TIMEOUT_SECONDS + 30,
    }
    info = discordbot.SessionInfo(
        session=session,
        start_time=discordbot.datetime.datetime.now(),
        discord_name='vet0_',
        discord_id=1,
        connect_code='BABA',
        agents={},
        team_colors={},
        playstyles={},
        bot_specs=[],
        launch_message=None,
    )
    bot._sessions[1] = info

    gc_infos = await discordbot.DiscordBot._gc_sessions(bot)

    self.assertEqual(gc_infos, [])
    bot._stop_sessions.assert_called_once_with([])


if __name__ == '__main__':
  unittest.main(failfast=True)
