"""Command-line client for the local Discordbot operations socket."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='discordbotctl')
    parser.add_argument(
        '--socket',
        default='discordbot/runtime-v2/discordbot.sock',
        help='Path to the running service operations socket.',
    )
    parser.add_argument('--json', action='store_true', help='Emit JSON.')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('health', 'status', 'models'):
        commands.add_parser(name)
    preflight = commands.add_parser('preflight')
    preflight.add_argument(
        '--config', default='slippi_ai/discordbot/service.toml')
    for name in ('session', 'explain', 'capture', 'stop'):
        command = commands.add_parser(name)
        command.add_argument('session_id')
    events = commands.add_parser('events')
    events.add_argument('session_id')
    events.add_argument('--limit', type=int, default=200)
    reload_models = commands.add_parser('reload-models')
    reload_models.add_argument('--default-model-id')
    plan = commands.add_parser('plan')
    plan.add_argument('--model-id', required=True)
    plan.add_argument('--bot-count', type=int, required=True)
    return parser


def _request(args: argparse.Namespace) -> dict:
    arguments = {}
    for key in ('session_id', 'limit', 'default_model_id', 'model_id', 'bot_count'):
        value = getattr(args, key, None)
        if value is not None:
            arguments[key] = value
    return {'version': 1, 'command': args.command, 'arguments': arguments}


def main() -> None:
    args = _parser().parse_args()
    if args.command == 'preflight':
        _offline_preflight(args.config, args.json)
        return
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.connect(str(Path(args.socket)))
    client.sendall((json.dumps(_request(args)) + '\n').encode())
    chunks = []
    while True:
        chunk = client.recv(64 * 1024)
        if not chunk:
            break
        chunks.append(chunk)
        if b'\n' in chunk:
            break
    response = json.loads(b''.join(chunks))
    if args.json:
        print(json.dumps(response, sort_keys=True, indent=2))
    elif response.get('ok'):
        result = response.get('result')
        if isinstance(result, str):
            print(result)
        else:
            print(json.dumps(result, sort_keys=True, indent=2))
    else:
        print(response['error']['message'], file=sys.stderr)
        raise SystemExit(1)


def _offline_preflight(config_path: str, json_output: bool) -> None:
    import ray

    from slippi_ai.discordbot.config import load_config
    from slippi_ai.discordbot.model_catalog import ModelCatalog
    from slippi_ai.discordbot.preflight import run_preflight
    from slippi_ai.discordbot.ray_runtime import start_ray

    config = load_config(config_path)
    start_ray(config.runtime.ray_temp_dir)
    catalog = ModelCatalog(
        config.models,
        config.runtime.runtime_dir / 'model-metadata-v1.pkl',
    )
    try:
        catalog.reload()
        report = run_preflight(config, catalog)
        if json_output:
            print(json.dumps(report, sort_keys=True, indent=2, default=str))
        else:
            print(
                f'Preflight passed: {report["model_count"]} models, '
                'GPU available.')
    finally:
        ray.shutdown()


if __name__ == '__main__':
    main()
