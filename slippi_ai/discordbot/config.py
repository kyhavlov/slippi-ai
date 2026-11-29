"""Strict configuration for the Discordbot rewrite."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import tomllib
from typing import Any, Mapping

from slippi_ai.discordbot.domain import to_jsonable


@dataclasses.dataclass(frozen=True)
class DiscordConfig:
    token_env: str = 'DISCORD_BOT_TOKEN'
    command_prefix: str = '!'
    channel_name: str = 'phillip-connect'
    admin_role_name: str = 'AI Admin'
    admin_user_ids: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class DolphinSettings:
    path: Path
    iso: Path
    account_paths: tuple[Path, ...]
    replay_dir: Path
    online_delay_frames: int = 15
    force_lan_ip: str | None = None
    headless: bool = True
    custom_headless: bool = True
    render: bool = False
    disable_audio: bool = True
    log_level: int = 3
    log_types: tuple[str, ...] = ('SLIPPI_ONLINE',)


@dataclasses.dataclass(frozen=True)
class ModelSettings:
    directory: Path
    default_model_id: str
    gpu_memory_limit_mb: int | None = None
    compile: bool = True
    sample_temperature: float = 1.0
    character_defaults: Mapping[str, Mapping[str, tuple[str, ...]]] = dataclasses.field(
        default_factory=dict)

@dataclasses.dataclass(frozen=True)
class RuntimeConfig:
    max_sessions: int = 2
    activity_host: str = '127.0.0.1'
    activity_port: int = 8765
    launch_timeout_s: float = 180.0
    menu_timeout_s: float = 180.0
    stall_timeout_s: float = 120.0
    status_poll_s: float = 1.0
    maintenance_interval_s: float = 5.0
    rpc_timeout_s: float = 10.0
    shutdown_timeout_s: float = 15.0
    recent_session_limit: int = 32
    runtime_dir: Path = Path('discordbot/runtime-v2')
    ray_temp_dir: Path = Path('/tmp/slippi-discordbot-ray')
    log_dir: Path = Path('discordbot/logs-v2')
    incident_dir: Path = Path('discordbot/incidents-v2')


@dataclasses.dataclass(frozen=True)
class ServiceConfig:
    source_path: Path
    root_dir: Path
    discord: DiscordConfig
    dolphin: DolphinSettings
    models: ModelSettings
    runtime: RuntimeConfig

    @property
    def token(self) -> str:
        token = os.environ.get(self.discord.token_env)
        if not token:
            raise ValueError(
                f'Environment variable {self.discord.token_env} is required.')
        return token

    def stable_hash(self) -> str:
        payload = json.dumps(
            to_jsonable(self), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(payload.encode()).hexdigest()


def _expect_keys(
    section: str,
    values: Mapping[str, Any],
    allowed: set[str],
) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f'Unknown keys in [{section}]: {unknown}')


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_config(path: str | Path) -> ServiceConfig:
    source_path = Path(path).expanduser().resolve()
    with source_path.open('rb') as config_file:
        raw = tomllib.load(config_file)

    _expect_keys(
        'root', raw, {'root_dir', 'discord', 'dolphin', 'models', 'runtime'})
    root_value = str(raw.get('root_dir', '.'))
    root_dir = _resolve(source_path.parent, root_value)

    discord_raw = dict(raw.get('discord', {}))
    _expect_keys('discord', discord_raw, {
        'token_env', 'command_prefix', 'channel_name', 'admin_role_name',
        'admin_user_ids',
    })
    discord = DiscordConfig(
        token_env=str(discord_raw.get('token_env', 'DISCORD_BOT_TOKEN')),
        command_prefix=str(discord_raw.get('command_prefix', '!')),
        channel_name=str(discord_raw.get('channel_name', 'phillip-connect')),
        admin_role_name=str(discord_raw.get('admin_role_name', 'AI Admin')),
        admin_user_ids=tuple(
            int(value) for value in discord_raw.get('admin_user_ids', [])),
    )

    dolphin_raw = dict(raw.get('dolphin', {}))
    _expect_keys('dolphin', dolphin_raw, {
        'path', 'iso', 'account_paths', 'replay_dir', 'online_delay_frames',
        'force_lan_ip', 'headless', 'custom_headless', 'render',
        'disable_audio', 'log_level', 'log_types',
    })
    required_dolphin = ('path', 'iso', 'account_paths', 'replay_dir')
    missing = [key for key in required_dolphin if key not in dolphin_raw]
    if missing:
        raise ValueError(f'Missing required [dolphin] keys: {missing}')
    dolphin = DolphinSettings(
        path=_resolve(root_dir, str(dolphin_raw['path'])),
        iso=_resolve(root_dir, str(dolphin_raw['iso'])),
        account_paths=tuple(
            _resolve(root_dir, str(value))
            for value in dolphin_raw['account_paths']
        ),
        replay_dir=_resolve(root_dir, str(dolphin_raw['replay_dir'])),
        online_delay_frames=int(dolphin_raw.get('online_delay_frames', 15)),
        force_lan_ip=(
            str(dolphin_raw['force_lan_ip'])
            if dolphin_raw.get('force_lan_ip') else None
        ),
        headless=bool(dolphin_raw.get('headless', True)),
        custom_headless=bool(dolphin_raw.get('custom_headless', True)),
        render=bool(dolphin_raw.get('render', False)),
        disable_audio=bool(dolphin_raw.get('disable_audio', True)),
        log_level=int(dolphin_raw.get('log_level', 3)),
        log_types=tuple(str(value) for value in dolphin_raw.get(
            'log_types', ['SLIPPI_ONLINE'])),
    )

    models_raw = dict(raw.get('models', {}))
    _expect_keys('models', models_raw, {
        'directory', 'default_model_id', 'gpu_memory_limit_mb',
        'compile',
        'sample_temperature', 'character_defaults',
    })
    required_models = ('directory', 'default_model_id')
    missing = [key for key in required_models if key not in models_raw]
    if missing:
        raise ValueError(f'Missing required [models] keys: {missing}')
    character_defaults = models_raw.get('character_defaults', {})
    if not isinstance(character_defaults, dict):
        raise ValueError('[models].character_defaults must be a table.')
    parsed_defaults = {}
    for model_id, defaults in character_defaults.items():
        parsed_defaults[model_id] = {}
        for character, value in defaults.items():
            names = [value] if isinstance(value, str) else value
            if not isinstance(names, list) or not names or not all(
                isinstance(name, str) and name.strip() for name in names
            ):
                raise ValueError(
                    f'{model_id}/{character} defaults must be a name or '
                    'a nonempty list of names.')
            parsed_defaults[model_id][character.upper()] = tuple(names)
    models = ModelSettings(
        directory=_resolve(root_dir, str(models_raw['directory'])),
        default_model_id=str(models_raw['default_model_id']),
        gpu_memory_limit_mb=(
            int(models_raw['gpu_memory_limit_mb'])
            if models_raw.get('gpu_memory_limit_mb') is not None else None
        ),
        compile=bool(models_raw.get('compile', True)),
        sample_temperature=float(models_raw.get('sample_temperature', 1.0)),
        character_defaults=parsed_defaults,
    )

    runtime_raw = dict(raw.get('runtime', {}))
    _expect_keys('runtime', runtime_raw, {
        'activity_host', 'activity_port',
        'max_sessions', 'launch_timeout_s', 'menu_timeout_s',
        'stall_timeout_s', 'status_poll_s', 'maintenance_interval_s',
        'rpc_timeout_s', 'shutdown_timeout_s', 'recent_session_limit',
        'runtime_dir', 'ray_temp_dir', 'log_dir', 'incident_dir',
    })
    runtime = RuntimeConfig(
        max_sessions=int(runtime_raw.get('max_sessions', 2)),
        activity_host=str(runtime_raw.get('activity_host', '127.0.0.1')),
        activity_port=int(runtime_raw.get('activity_port', 8765)),
        launch_timeout_s=float(runtime_raw.get('launch_timeout_s', 180)),
        menu_timeout_s=float(runtime_raw.get('menu_timeout_s', 180)),
        stall_timeout_s=float(runtime_raw.get('stall_timeout_s', 120)),
        status_poll_s=float(runtime_raw.get('status_poll_s', 1)),
        maintenance_interval_s=float(
            runtime_raw.get('maintenance_interval_s', 5)),
        rpc_timeout_s=float(runtime_raw.get('rpc_timeout_s', 10)),
        shutdown_timeout_s=float(runtime_raw.get('shutdown_timeout_s', 15)),
        recent_session_limit=int(runtime_raw.get('recent_session_limit', 32)),
        runtime_dir=_resolve(
            root_dir, str(runtime_raw.get('runtime_dir', 'discordbot/runtime-v2'))),
        ray_temp_dir=_resolve(
            root_dir, str(runtime_raw.get('ray_temp_dir', '/tmp/slippi-discordbot-ray'))),
        log_dir=_resolve(
            root_dir, str(runtime_raw.get('log_dir', 'discordbot/logs-v2'))),
        incident_dir=_resolve(
            root_dir, str(runtime_raw.get('incident_dir', 'discordbot/incidents-v2'))),
    )

    config = ServiceConfig(
        source_path=source_path,
        root_dir=root_dir,
        discord=discord,
        dolphin=dolphin,
        models=models,
        runtime=runtime,
    )
    validate_config(config)
    return config


def validate_config(config: ServiceConfig) -> None:
    if not 1 <= config.runtime.activity_port <= 65535:
        raise ValueError('runtime.activity_port must be between 1 and 65535.')
    if not config.runtime.activity_host.strip():
        raise ValueError('runtime.activity_host must not be empty.')
    if config.runtime.max_sessions <= 0:
        raise ValueError('runtime.max_sessions must be positive.')
    for field_name in (
        'launch_timeout_s', 'menu_timeout_s', 'stall_timeout_s',
        'status_poll_s', 'maintenance_interval_s', 'rpc_timeout_s',
        'shutdown_timeout_s',
    ):
        if getattr(config.runtime, field_name) <= 0:
            raise ValueError(f'runtime.{field_name} must be positive.')
    if not 1 <= len(config.dolphin.account_paths) <= 3:
        raise ValueError('dolphin.account_paths must contain one to three accounts.')
    if config.dolphin.online_delay_frames < 0:
        raise ValueError('dolphin.online_delay_frames must be nonnegative.')
    if (
        config.models.gpu_memory_limit_mb is not None
        and config.models.gpu_memory_limit_mb <= 0
    ):
        raise ValueError('models.gpu_memory_limit_mb must be positive.')
    if config.models.sample_temperature <= 0:
        raise ValueError('models.sample_temperature must be positive.')
