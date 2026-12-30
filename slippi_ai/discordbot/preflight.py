"""Fail-fast deployment checks for the Discordbot service."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

import ray

from slippi_ai import utils
from slippi_ai.discordbot.config import ServiceConfig
from slippi_ai.discordbot.domain import DelayPlan
from slippi_ai.discordbot.model_catalog import ModelCatalog


@ray.remote(num_cpus=1, max_calls=1)
def _check_session_imports() -> dict[str, str]:
    # Session dependencies must work in Ray's environment before Discord login.
    from slippi_ai.msl import reward
    from slippi_ai.discordbot.session import runtime

    return {
        'name': 'session_worker_imports',
        'runtime': runtime.__file__,
        'native_reward': reward.__file__,
    }


def _check_writable(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    descriptor, path = tempfile.mkstemp(prefix='.discordbot-preflight-', dir=directory)
    os.close(descriptor)
    Path(path).unlink()


def run_preflight(
    config: ServiceConfig,
    catalog: ModelCatalog,
) -> dict[str, Any]:
    checks = [ray.get(_check_session_imports.remote(), timeout=60)]

    if not config.dolphin.path.is_file():
        raise ValueError(f'Dolphin executable does not exist: {config.dolphin.path}')
    if not os.access(config.dolphin.path, os.X_OK):
        raise ValueError(f'Dolphin executable is not executable: {config.dolphin.path}')
    if 'doublesbot' not in config.dolphin.path.name.lower():
        raise ValueError(
            f'Configured Dolphin does not look like the doublesbot build: '
            f'{config.dolphin.path.name}')
    checks.append({'name': 'dolphin', 'path': str(config.dolphin.path)})

    if not config.dolphin.iso.is_file() or not os.access(config.dolphin.iso, os.R_OK):
        raise ValueError(f'Melee ISO is not readable: {config.dolphin.iso}')
    checks.append({'name': 'iso', 'path': str(config.dolphin.iso)})

    connect_codes = []
    for account_path in config.dolphin.account_paths:
        if not account_path.is_file():
            raise ValueError(f'Bot account does not exist: {account_path}')
        with account_path.open() as account_file:
            account = json.load(account_file)
        connect_code = account.get('connectCode')
        if not isinstance(connect_code, str) or not connect_code:
            raise ValueError(f'Bot account has no connectCode: {account_path}')
        connect_codes.append(connect_code)
    if len(set(connect_codes)) != len(connect_codes):
        raise ValueError('Bot account connect codes must be unique.')
    checks.append({
        'name': 'bot_accounts',
        'count': len(config.dolphin.account_paths),
        'unique_connect_codes': True,
    })

    for directory in (
        config.dolphin.replay_dir,
        config.runtime.runtime_dir,
        config.runtime.log_dir,
        config.runtime.incident_dir,
    ):
        _check_writable(directory)
    checks.append({'name': 'writable_directories', 'ok': True})

    probe_count = min(
        12,
        config.runtime.max_sessions * len(config.dolphin.account_paths),
    )
    ports = utils.find_open_udp_ports(probe_count)
    if len(set(ports)) != probe_count:
        raise ValueError('UDP port allocator returned duplicate ports.')
    checks.append({'name': 'udp_allocator', 'count': probe_count})

    delay_plans = {}
    for model_id, descriptor in catalog.models.items():
        delay_plan = DelayPlan.build(
            descriptor.policy_delay_frames,
            config.dolphin.online_delay_frames,
            pipeline_frames=1,
        )
        delay_plan.validate()
        delay_plans[model_id] = delay_plan
    checks.append({'name': 'model_delay_plans', 'count': len(delay_plans)})

    gpu_count = float(ray.cluster_resources().get('GPU', 0))
    if gpu_count < 1:
        raise ValueError('Discordbot inference requires one GPU, but Ray sees none.')
    checks.append({'name': 'gpu', 'count': gpu_count})

    # Validate token presence without ever returning or logging its value.
    config.token
    checks.append({'name': 'discord_token', 'present': True})

    return {
        'ok': True,
        'config_path': str(config.source_path),
        'config_hash': config.stable_hash(),
        'catalog_version': catalog.version,
        'default_model_id': config.models.default_model_id,
        'model_count': len(catalog.models),
        'model_ids': sorted(catalog.models),
        'checks': checks,
    }
