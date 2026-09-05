from __future__ import annotations

import unittest

from slippi_ai.discordbot.config import load_config
from slippi_ai.discordbot.discord_ui.bot import DiscordServiceBot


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


if __name__ == '__main__':
    unittest.main()
