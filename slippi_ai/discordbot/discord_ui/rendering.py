"""Discord-specific presentation of typed service state."""

from __future__ import annotations

import datetime as dt
import re
from typing import Iterable

import discord

from slippi_ai import nametags
from slippi_ai.discordbot.domain import (
    ErrorCode,
    ModelDescriptor,
    ServiceSnapshot,
    SessionPhase,
    SessionSnapshot,
)
from slippi_ai.discordbot.model_catalog import (
    DEFAULT_PLAYSTYLE_SENTINEL,
    canonical_playstyle,
)


CHARACTER_CHOICES = (
    ('Fox', 'FOX'),
    ('Falco', 'FALCO'),
    ('Sheik', 'SHEIK'),
    ('Marth', 'MARTH'),
    ('Peach', 'PEACH'),
    ('Captain Falcon', 'CPTFALCON'),
    ('Jigglypuff', 'JIGGLYPUFF'),
    ('Pikachu', 'PIKACHU'),
    ('Samus', 'SAMUS'),
    ('Yoshi', 'YOSHI'),
    ('Ice Climbers', 'POPO'),
    ('Luigi', 'LUIGI'),
    ('Donkey Kong', 'DK'),
    ('Mr. Game & Watch', 'GAMEANDWATCH'),
    ('Ganondorf', 'GANONDORF'),
    ('Bowser', 'BOWSER'),
    ('Link', 'LINK'),
    ('Dr. Mario', 'DOC'),
    ('Mario', 'MARIO'),
    ('Ness', 'NESS'),
    ('Mewtwo', 'MEWTWO'),
    ('Roy', 'ROY'),
    ('Zelda', 'ZELDA'),
    ('Young Link', 'YLINK'),
    ('Pichu', 'PICHU'),
)

CHARACTER_ALIASES = {
    'falcon': 'CPTFALCON',
    'captain falcon': 'CPTFALCON',
    'doc': 'DOC',
    'dr mario': 'DOC',
    'ganon': 'GANONDORF',
    'jiggs': 'JIGGLYPUFF',
    'puff': 'JIGGLYPUFF',
    'g&w': 'GAMEANDWATCH',
    'game & watch': 'GAMEANDWATCH',
    'icies': 'POPO',
    'ice climbers': 'POPO',
    'dk': 'DK',
    'young link': 'YLINK',
}

DISPLAY_BY_CHARACTER = {value: name for name, value in CHARACTER_CHOICES}
TEAM_NAMES = ('Red', 'Blue', 'Green')
TEAM_MARKERS = ('🟥', '🟦', '🟩')


def parse_character(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in CHARACTER_ALIASES:
        return CHARACTER_ALIASES[normalized]
    for display, character in CHARACTER_CHOICES:
        if normalized in (display.lower(), character.lower()):
            return character
    partial = [
        character for display, character in CHARACTER_CHOICES
        if normalized and normalized in display.lower()
    ]
    if len(partial) == 1:
        return partial[0]
    raise ValueError(f'Unknown or ambiguous character: {value!r}.')


def character_name(character: str) -> str:
    return DISPLAY_BY_CHARACTER.get(
        character, character.replace('_', ' ').title())


def _filter_choices(
    values: Iterable[tuple[str, str]],
    current: str,
) -> list[discord.app_commands.Choice[str]]:
    normalized = current.strip().lower()
    filtered = [
        (name, value) for name, value in values
        if not normalized
        or normalized in name.lower()
        or normalized in value.lower()
    ]
    return [
        discord.app_commands.Choice(name=name, value=value)
        for name, value in filtered[:25]
    ]


def model_choices(
    models: Iterable[str],
    current: str,
) -> list[discord.app_commands.Choice[str]]:
    return _filter_choices(
        ((model_id, model_id) for model_id in sorted(models)), current)


def agents_embed(
    models: Iterable[str],
    default_model_id: str,
) -> discord.Embed:
    def sort_key(model_id: str) -> tuple:
        natural = tuple(
            (1, int(part)) if part.isdigit() else (0, part.lower())
            for part in re.split(r'(\d+)', model_id)
        )
        return model_id != default_model_id, natural

    model_ids = sorted(set(models), key=sort_key)
    sections = (
        ('Basic', [name for name in model_ids if name.startswith('imitation_')]),
        ('Trained', [name for name in model_ids if name.startswith('rl_')]),
        (
            'Other',
            [
                name for name in model_ids
                if not name.startswith(('imitation_', 'rl_'))
            ],
        ),
    )
    embed = discord.Embed(
        title='Available Agents',
        color=discord.Color.green(),
    )
    for section, names in sections:
        if names:
            embed.add_field(
                name=section,
                value='\n'.join(f'`{name}`' for name in names),
                inline=False,
            )
    return embed


def character_choices(
    model: ModelDescriptor,
    current: str,
) -> list[discord.app_commands.Choice[str]]:
    allowed = set(model.supported_characters or ())
    values = [
        (display, character)
        for display, character in CHARACTER_CHOICES
        if not allowed or character in allowed
    ]
    return _filter_choices(values, current)


def playstyle_choices(
    model: ModelDescriptor,
    character: str | None,
    character_defaults,
    current: str,
) -> list[discord.app_commands.Choice[str]]:
    configured = (
        character_defaults.get(model.model_id, {}).get((character or '').upper(), ())
    )
    preferred = tuple(canonical_playstyle(model, name) for name in configured)
    default_name = preferred[0] if preferred else model.default_playstyle
    default_label = (
        f'Default ({default_name})' if model.playstyles else 'None')
    values = [(default_label, DEFAULT_PLAYSTYLE_SENTINEL)]
    for name in dict.fromkeys((*preferred, *model.playstyles)):
        if name is None or name == default_name:
            continue
        label = f'{name} (Singles)' if name == nametags.DEFAULT_NAME else name
        values.append((label, name))
    return _filter_choices(values, current)


def format_duration(seconds: float) -> str:
    return str(dt.timedelta(seconds=max(0, int(seconds))))


def _session_color(snapshot: SessionSnapshot) -> discord.Color:
    if snapshot.phase == SessionPhase.FAILED:
        return discord.Color.red()
    if snapshot.phase == SessionPhase.PLAYING:
        return discord.Color.green()
    if snapshot.phase in (SessionPhase.STOPPED, SessionPhase.STOPPING):
        return discord.Color.dark_grey()
    return discord.Color.orange()


def session_embed(snapshot: SessionSnapshot) -> discord.Embed:
    status = {
        SessionPhase.LAUNCHING: 'Launching',
        SessionPhase.QUEUEING: 'Queueing',
        SessionPhase.PLAYING: 'Playing',
        SessionPhase.STOPPING: 'Stopping',
        SessionPhase.STOPPED: 'Stopped',
        SessionPhase.FAILED: 'Failed',
        SessionPhase.RESERVED: 'Launching',
    }[snapshot.phase]
    title = {
        SessionPhase.PLAYING: 'Playing',
        SessionPhase.STOPPED: 'Session Stopped',
        SessionPhase.FAILED: 'Session Failed',
    }.get(snapshot.phase, 'Session Launched')
    embed = discord.Embed(
        title=title,
        description=(
            f'Opponent: `{snapshot.owner.username}`\n'
            f'Connect code: `{snapshot.connect_code}`'),
        color=_session_color(snapshot),
    )
    if snapshot.pending_model_id:
        status += f' (switching to {snapshot.pending_model_id} next game)'
    embed.add_field(name='Status', value=status, inline=False)
    for spec in snapshot.bot_specs:
        embed.add_field(
            name=f'Agent {spec.bot_slot} · `{snapshot.model_id}`',
            value=(
                f'{TEAM_MARKERS[spec.team]} - '
                f'{character_name(spec.character)} - '
                f'({spec.resolved_playstyle})'),
            inline=False,
        )
    error = snapshot.terminal_error or snapshot.last_error
    if error is not None:
        embed.add_field(
            name=('Reason' if snapshot.phase == SessionPhase.STOPPED
                  and error.code == ErrorCode.MENU_TIMEOUT else 'Error'),
            value=error.user_message[:1024], inline=False)
    return embed


def status_embed(snapshot: ServiceSnapshot) -> discord.Embed:
    embed = discord.Embed(
        title='Active Sessions',
        color=discord.Color.blue(),
    )
    for session in snapshot.sessions:
        agents = '\n'.join(
            f'Port {spec.bot_slot}: {session.model_id} '
            f'(Team {TEAM_NAMES[spec.team]}, Playstyle {spec.resolved_playstyle})'
            for spec in session.bot_specs
        )
        model = session.model_id
        if session.pending_model_id:
            model += f' -> {session.pending_model_id}'
        details = (
            f'Connect code: {session.connect_code}\n'
            f'Duration: {format_duration(session.age_seconds)}\n'
            f'Menu time: {format_duration(session.menu_seconds)}\n'
            f'Model: {model}\n'
            f'Agents:\n{agents}'
        )
        embed.add_field(
            name=f'Playing against {session.owner.username}',
            value=details[:1024],
            inline=False,
        )
    return embed
