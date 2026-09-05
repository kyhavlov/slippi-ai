"""Thin Discord adapter for the Discordbot application coordinator."""

from __future__ import annotations

import logging
from typing import Optional

import discord
from discord import app_commands
from discord.ext import commands, tasks

from slippi_ai.discordbot.config import ServiceConfig
from slippi_ai.discordbot.coordinator import CommandError, ServiceCoordinator
from slippi_ai.discordbot.domain import (
    BotSpec,
    ErrorCode,
    PlaystyleIntent,
    SessionPhase,
    UserRef,
)
from slippi_ai.discordbot.model_catalog import normalize_playstyle_intent
from slippi_ai.discordbot.discord_ui import rendering


TEAM_CHOICES = [
    app_commands.Choice(name='Red', value='red'),
    app_commands.Choice(name='Blue', value='blue'),
    app_commands.Choice(name='Green', value='green'),
]
TEAM_VALUES = {'red': 0, 'blue': 1, 'green': 2}


class RestrictedCommandTree(app_commands.CommandTree):
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.guild is None:
            return True
        client = interaction.client
        channel_name = client.service_config.discord.channel_name
        if interaction.channel and interaction.channel.name == channel_name:
            return True
        await interaction.response.send_message(
            f'Commands can only be used in #{channel_name}.', ephemeral=True)
        return False


class DiscordServiceBot(commands.Bot):
    def __init__(
        self,
        config: ServiceConfig,
        coordinator: ServiceCoordinator,
        operations=None,
    ):
        intents = discord.Intents.default()
        intents.guilds = True
        intents.members = True
        super().__init__(
            command_prefix=config.discord.command_prefix,
            intents=intents,
            tree_cls=RestrictedCommandTree,
        )
        self.service_config = config
        self.coordinator = coordinator
        self.operations = operations
        self._launch_messages: dict[str, discord.Message] = {}
        self._rendered_signatures: dict[str, tuple] = {}
        self._register_commands()

    async def setup_hook(self) -> None:
        self.coordinator.start()
        if self.operations is not None:
            await self.operations.start()
        await self.tree.sync()
        if not self._update_messages.is_running():
            self._update_messages.start()
        logging.info('Discordbot slash commands synchronized.')

    async def on_ready(self) -> None:
        await self.change_presence(
            activity=discord.Game(name='Use /help to learn commands'))
        logging.info('Discordbot logged in as %s.', self.user)

    async def close(self) -> None:
        if self._update_messages.is_running():
            self._update_messages.cancel()
        if self.operations is not None:
            await self.operations.close()
        await self.coordinator.close()
        await super().close()

    def _register_commands(self) -> None:
        @self.tree.command(name='help', description='Show Discordbot commands')
        async def help_command(interaction: discord.Interaction):
            embed = discord.Embed(
                title='Slippi AI Doubles Bot',
                description='Play against or with AI agents in doubles mode.',
                color=discord.Color.blue(),
            )
            embed.add_field(
                name='Basic Commands',
                value=(
                    '`/play1` - Start a game with one AI agent\n'
                    '`/play2` - Start a game with two AI agents\n'
                    '`/play3` - Start a game with three AI agents\n'
                    '`/stop` - Stop your current game session\n'
                    '`/status` - Show current bot status'),
                inline=False,
            )
            embed.add_field(
                name='Agent Selection',
                value=(
                    '`/agents` - List available AI agents\n'
                    '`/agent` - Select a specific AI agent'),
                inline=False,
            )
            embed.add_field(
                name='How to Play',
                value=(
                    'Use `/play1`, `/play2`, or `/play3` with your connect code, '
                    'create a direct lobby, and wait for the AI to join.'),
                inline=False,
            )
            embed.add_field(
                name='Info',
                value=(
                    'Character and playstyle choices automatically reflect the '
                    'selected model.\n'
                    f'Max concurrent sessions: '
                    f'{self.service_config.runtime.max_sessions}'),
                inline=False,
            )
            await interaction.response.send_message(embed=embed)

        @self.tree.command(name='agents', description='List available AI agents')
        async def agents_command(interaction: discord.Interaction):
            embed = rendering.agents_embed(
                self.coordinator.models,
                self.coordinator.snapshot().default_model_id,
            )
            await interaction.response.send_message(embed=embed)

        @self.tree.command(name='agent', description='Select an agent to play against')
        @app_commands.describe(agent_name='Name of the agent to use')
        async def agent_command(
            interaction: discord.Interaction,
            agent_name: str,
        ):
            await interaction.response.defer(ephemeral=True)
            try:
                result = await self.coordinator.select_model(
                    self._user(interaction), agent_name)
            except Exception as exc:
                message = (
                    exc.error.user_message
                    if isinstance(exc, CommandError) else str(exc)
                )
                await interaction.edit_original_response(content=message[:1900])
                return
            if result['pending']:
                message = (
                    f'Selected {agent_name}. The active session will switch '
                    f'after the current game.')
            else:
                message = f'Selected agent {agent_name} for your games'
            await interaction.edit_original_response(content=message)

        @agent_command.autocomplete('agent_name')
        async def agent_autocomplete(
            interaction: discord.Interaction,
            current: str,
        ):
            del interaction
            return rendering.model_choices(self.coordinator.models, current)

        @self.tree.command(name='stop', description='Stop your current session')
        async def stop_command(interaction: discord.Interaction):
            if self.coordinator.user_session(interaction.user.id) is None:
                await interaction.response.send_message(
                    f"{interaction.user.name}, you're not playing right now.",
                    ephemeral=True,
                )
                return
            await interaction.response.defer()
            snapshot = await self.coordinator.stop_user(interaction.user.id)
            message = (
                f'Stopped playing against {interaction.user.name}'
                if snapshot is not None
                else f"{interaction.user.name}, you're not playing right now."
            )
            await interaction.edit_original_response(content=message)

        @self.tree.command(name='status', description='Show active bot sessions')
        async def status_command(interaction: discord.Interaction):
            snapshot = self.coordinator.snapshot()
            if not snapshot.sessions:
                await interaction.response.send_message('No active sessions.')
                return
            await interaction.response.send_message(
                embed=rendering.status_embed(snapshot))

        @self.tree.command(name='reload', description='Reload models (Admin only)')
        @app_commands.describe(default_model='Optional new service default model')
        async def reload_command(
            interaction: discord.Interaction,
            default_model: Optional[str] = None,
        ):
            if not await self._require_admin(interaction):
                return
            await interaction.response.defer(ephemeral=True)
            try:
                result = await self.coordinator.reload_models(default_model)
                fallback_count = len(result['fallback_user_ids'])
                fallback_text = (
                    f' {fallback_count} remembered selection(s) were reset '
                    'because their model was removed.'
                    if fallback_count else ''
                )
                await interaction.edit_original_response(
                    content=(
                        f'Reloaded {len(result["models"])} models; default is '
                        f'{result["default_model_id"]}.{fallback_text}'))
            except Exception as exc:
                logging.exception('Discordbot model reload failed')
                await interaction.edit_original_response(
                    content=f'Model reload failed: {str(exc)[:1500]}')

        @reload_command.autocomplete('default_model')
        async def reload_model_autocomplete(
            interaction: discord.Interaction,
            current: str,
        ):
            del interaction
            return rendering.model_choices(self.coordinator.models, current)

        @self.tree.command(name='gc', description='Clean idle sessions (Admin only)')
        async def gc_command(interaction: discord.Interaction):
            if not await self._require_admin(interaction):
                return
            await interaction.response.defer(ephemeral=True)
            stopped = await self.coordinator.gc()
            names = ', '.join(value.owner.username for value in stopped) or 'none'
            await interaction.edit_original_response(
                content=f'Stopped idle sessions: {names}.')

        @self.tree.command(
            name='stop_session',
            description='Stop a specific session (Admin only)',
        )
        @app_commands.describe(user='Discord username for the session to stop')
        async def stop_session_command(
            interaction: discord.Interaction,
            user: str,
        ):
            if not await self._require_admin(interaction):
                return
            await interaction.response.defer(ephemeral=True)
            sessions = self.coordinator.snapshot().sessions
            user_value = user.strip()
            if user_value.isdecimal():
                matches = [
                    session for session in sessions
                    if session.owner.discord_id == int(user_value)
                ]
            else:
                matches = [
                    session for session in sessions
                    if session.owner.username.casefold() == user_value.casefold()
                ]
            if not matches:
                await interaction.edit_original_response(
                    content=f'No active session found for "{user}".')
                return
            if len(matches) != 1:
                await interaction.edit_original_response(
                    content=(
                        f'Multiple sessions match "{user}"; select the user '
                        'from autocomplete.'))
                return
            snapshot = await self.coordinator.stop_user(
                matches[0].owner.discord_id, ErrorCode.STOPPED_BY_ADMIN)
            message = (
                f'Stopped session(s): {matches[0].owner.username}'
                if snapshot is not None
                else f'No active session found for "{user}".'
            )
            await interaction.edit_original_response(content=message)

        @stop_session_command.autocomplete('user')
        async def stop_session_autocomplete(
            interaction: discord.Interaction,
            current: str,
        ):
            del interaction
            normalized = current.strip().casefold()
            sessions = self.coordinator.snapshot().sessions
            return [
                app_commands.Choice(
                    name=session.owner.username,
                    value=str(session.owner.discord_id),
                )
                for session in sessions
                if not normalized
                or normalized in session.owner.username.casefold()
                or normalized in str(session.owner.discord_id)
            ][:25]

        @self.tree.command(name='play1', description='Start with one AI player')
        @app_commands.describe(
            connect_code='Your Slippi lobby code',
            character='Character for the AI',
            team_color='Team color for the AI',
            playstyle='Optional supported playstyle',
        )
        @app_commands.choices(team_color=TEAM_CHOICES)
        async def play1(
            interaction: discord.Interaction,
            connect_code: str,
            character: str,
            team_color: str = 'red',
            playstyle: Optional[str] = None,
        ):
            await self._play(
                interaction,
                connect_code,
                ((character, team_color, playstyle),),
            )

        @self.tree.command(name='play2', description='Start with two AI players')
        @app_commands.describe(
            connect_code='Your Slippi lobby code',
            character1='Character for AI 1',
            team1='Team color for AI 1',
            character2='Character for AI 2',
            team2='Team color for AI 2',
            playstyle1='Optional supported playstyle for AI 1',
            playstyle2='Optional supported playstyle for AI 2',
        )
        @app_commands.choices(team1=TEAM_CHOICES, team2=TEAM_CHOICES)
        async def play2(
            interaction: discord.Interaction,
            connect_code: str,
            character1: str,
            team1: str,
            character2: str,
            team2: str,
            playstyle1: Optional[str] = None,
            playstyle2: Optional[str] = None,
        ):
            await self._play(
                interaction,
                connect_code,
                (
                    (character1, team1, playstyle1),
                    (character2, team2, playstyle2),
                ),
            )

        @self.tree.command(name='play3', description='Start with three AI players')
        @app_commands.describe(
            connect_code='Your Slippi lobby code',
            character1='Character for AI 1',
            team1='Team color for AI 1',
            character2='Character for AI 2',
            team2='Team color for AI 2',
            character3='Character for AI 3',
            team3='Team color for AI 3',
            playstyle1='Optional supported playstyle for AI 1',
            playstyle2='Optional supported playstyle for AI 2',
            playstyle3='Optional supported playstyle for AI 3',
        )
        @app_commands.choices(
            team1=TEAM_CHOICES, team2=TEAM_CHOICES, team3=TEAM_CHOICES)
        async def play3(
            interaction: discord.Interaction,
            connect_code: str,
            character1: str,
            team1: str,
            character2: str,
            team2: str,
            character3: str,
            team3: str,
            playstyle1: Optional[str] = None,
            playstyle2: Optional[str] = None,
            playstyle3: Optional[str] = None,
        ):
            await self._play(
                interaction,
                connect_code,
                (
                    (character1, team1, playstyle1),
                    (character2, team2, playstyle2),
                    (character3, team3, playstyle3),
                ),
            )

        self._attach_autocomplete(play1, 1)
        self._attach_autocomplete(play2, 2)
        self._attach_autocomplete(play3, 3)

    def _attach_autocomplete(self, command, bot_count: int) -> None:
        for slot in range(1, bot_count + 1):
            character_option = 'character' if bot_count == 1 else f'character{slot}'
            playstyle_option = 'playstyle' if bot_count == 1 else f'playstyle{slot}'
            command.autocomplete(character_option)(
                self._character_autocomplete_callback())
            command.autocomplete(playstyle_option)(
                self._playstyle_autocomplete_callback(slot, bot_count))

    def _character_autocomplete_callback(self):
        async def callback(
            interaction: discord.Interaction,
            current: str,
        ):
            model = self._selected_descriptor(interaction.user.id)
            return rendering.character_choices(model, current)

        return callback

    def _playstyle_autocomplete_callback(self, slot: int, bot_count: int):
        async def callback(
            interaction: discord.Interaction,
            current: str,
        ):
            model = self._selected_descriptor(interaction.user.id)
            namespace = interaction.namespace
            option = 'character' if bot_count == 1 else f'character{slot}'
            raw_character = getattr(namespace, option, None)
            try:
                character = (
                    rendering.parse_character(raw_character)
                    if raw_character else None
                )
            except ValueError:
                character = None
            return rendering.playstyle_choices(
                model,
                character,
                self.service_config.models.character_defaults,
                current,
            )

        return callback

    async def _play(
        self,
        interaction: discord.Interaction,
        connect_code: str,
        requested_bots,
    ) -> None:
        await interaction.response.defer()
        try:
            specs = tuple(
                BotSpec(
                    bot_slot=index,
                    character=rendering.parse_character(character),
                    team=TEAM_VALUES[str(team).lower()],
                    playstyle=normalize_playstyle_intent(playstyle),
                    resolved_playstyle='',
                )
                for index, (character, team, playstyle) in enumerate(
                    requested_bots, start=1)
            )
            snapshot = await self.coordinator.launch(
                interaction.id,
                self._user(interaction),
                connect_code,
                specs,
            )
        except CommandError as exc:
            await self._send_deferred_error(
                interaction, exc.error.user_message)
            return
        except Exception:
            logging.exception('Discordbot play command failed before launch')
            await self._send_deferred_error(
                interaction,
                'The bot session could not be started because of an internal error.',
            )
            return

        try:
            message = await interaction.edit_original_response(
                content=None, embed=rendering.session_embed(snapshot))
            self._launch_messages[snapshot.session_id] = message
            self._rendered_signatures[snapshot.session_id] = self._signature(snapshot)
        except Exception:
            logging.exception(
                'Failed to create launch message for session %s',
                snapshot.session_id)

    @tasks.loop(seconds=1)
    async def _update_messages(self) -> None:
        service = self.coordinator.snapshot()
        snapshots = {
            snapshot.session_id: snapshot
            for snapshot in (*service.sessions, *service.recent_sessions)
        }
        for session_id, message in list(self._launch_messages.items()):
            snapshot = snapshots.get(session_id)
            if snapshot is None:
                continue
            signature = self._signature(snapshot)
            if self._rendered_signatures.get(session_id) != signature:
                try:
                    await message.edit(embed=rendering.session_embed(snapshot))
                    self._rendered_signatures[session_id] = signature
                except Exception:
                    logging.exception(
                        'Failed to update launch message for session %s',
                        session_id,
                    )
            if snapshot.phase == SessionPhase.PLAYING or snapshot.phase.terminal:
                self._launch_messages.pop(session_id, None)
                self._rendered_signatures.pop(session_id, None)

    @staticmethod
    async def _send_deferred_error(
        interaction: discord.Interaction,
        message: str,
    ) -> None:
        message = message[:1900]
        try:
            await interaction.followup.send(message, ephemeral=True)
            try:
                await interaction.delete_original_response()
            except Exception:
                logging.exception(
                    'Failed to remove deferred response after command error')
            return
        except Exception:
            logging.exception('Failed to deliver an ephemeral command error')
        try:
            await interaction.edit_original_response(content=message, embed=None)
        except Exception:
            logging.exception('Failed to deliver fallback command error')

    async def _require_admin(self, interaction: discord.Interaction) -> bool:
        if self._is_admin(interaction):
            return True
        await interaction.response.send_message(
            'You do not have permission to use this command.', ephemeral=True)
        return False

    def _is_admin(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id in self.service_config.discord.admin_user_ids:
            return True
        roles = getattr(interaction.user, 'roles', ())
        return any(
            role.name == self.service_config.discord.admin_role_name
            for role in roles
        )

    def _selected_descriptor(self, user_id: int):
        return self.coordinator.models[self.coordinator.selected_model(user_id)]

    @staticmethod
    def _user(interaction: discord.Interaction) -> UserRef:
        return UserRef(interaction.user.id, interaction.user.name)

    @staticmethod
    def _signature(snapshot) -> tuple:
        return (
            snapshot.phase,
            snapshot.match_phase,
            snapshot.model_id,
            snapshot.pending_model_id,
            snapshot.game_epoch,
            snapshot.terminal_error,
            snapshot.last_error,
        )
