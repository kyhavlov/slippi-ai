from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

from slippi_ai.discordbot.config import load_config
from slippi_ai.discordbot.discord_ui.bot import DiscordServiceBot
from slippi_ai.discordbot.discord_ui.rendering import playstyle_choices
from slippi_ai.discordbot.domain import BotSpec, ModelDescriptor, PlaystyleIntent
from slippi_ai.discordbot.model_catalog import resolve_bot_specs


class _Coordinator:
    models = {}


class DiscordCommandRegistrationTest(unittest.TestCase):
    def test_all_commands_and_autocomplete_register(self):
        config = load_config('slippi_ai/discordbot/service.toml')
        bot = DiscordServiceBot(config, _Coordinator())
        self.assertEqual(
            {command.name for command in bot.tree.get_commands()},
            {
                'agent', 'agents', 'gc', 'help', 'play1', 'play2', 'play3',
                'reload', 'status', 'stop', 'stop_session',
            },
        )
        play1 = bot.tree.get_command('play1')
        self.assertEqual(
            [parameter.name for parameter in play1.parameters],
            ['connect_code', 'character', 'team_color', 'playstyle'],
        )
        agent = bot.tree.get_command('agent')
        self.assertTrue(agent.parameters[0].autocomplete)
        reload_command = bot.tree.get_command('reload')
        self.assertTrue(reload_command.parameters[0].autocomplete)


class PlaystyleChoicesTest(unittest.TestCase):
    def setUp(self):
        self.model = ModelDescriptor(
            model_id='model', display_name='model', path='/tmp/model',
            checkpoint_step=1, policy_delay_frames=21,
            supported_characters=('FOX', 'JIGGLYPUFF'),
            playstyles=('Master Player', 'Cody', 'Dragunov', 'Darkatma'),
            default_playstyle='Master Player',
        )

    def load_defaults(self, puff_value):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'service.toml'
            path.write_text(
                '[dolphin]\npath="dolphin"\niso="game.iso"\n'
                'account_paths=["account.json"]\nreplay_dir="replays"\n'
                '[models]\ndirectory="models"\ndefault_model_id="model"\n'
                '[models.character_defaults.model]\nFOX="Cody"\n'
                f'JIGGLYPUFF={puff_value}\n')
            return load_config(path).models.character_defaults

    def test_ordered_choices_match_resolved_default_and_keep_explicit_choice(self):
        defaults = self.load_defaults('["dragunov", "Darkatma"]')
        choices = playstyle_choices(self.model, 'JIGGLYPUFF', defaults, '')
        self.assertEqual(
            [choice.name for choice in choices],
            ['Default (Dragunov)', 'Darkatma', 'Master Player (Singles)', 'Cody'])
        for intent, expected in (
            (PlaystyleIntent.default(), 'Dragunov'),
            (PlaystyleIntent.explicit('Darkatma'), 'Darkatma'),
        ):
            specs = resolve_bot_specs(
                self.model, (BotSpec(1, 'JIGGLYPUFF', 0, intent, ''),), defaults)
            self.assertEqual(specs[0].resolved_playstyle, expected)
        self.assertEqual(
            [choice.value for choice in playstyle_choices(
                self.model, 'JIGGLYPUFF', defaults, 'dark')], ['Darkatma'])

    def test_single_name_and_unspecified_character_keep_existing_order(self):
        defaults = self.load_defaults('"Dragunov"')
        self.assertEqual(defaults['model']['FOX'], ('Cody',))
        choices = playstyle_choices(self.model, 'FOX', defaults, '')
        self.assertEqual(
            [choice.name for choice in choices],
            ['Default (Cody)', 'Master Player (Singles)', 'Dragunov', 'Darkatma'])
        self.assertEqual(
            playstyle_choices(self.model, None, defaults, '')[0].name,
            'Default (Master Player)')

    def test_empty_or_invalid_preference_is_rejected(self):
        for value in ('[]', '["Dragunov", 3]', '[""]'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load_defaults(value)


if __name__ == '__main__':
    unittest.main()
