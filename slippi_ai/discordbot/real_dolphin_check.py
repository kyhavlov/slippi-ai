"""Local real-Dolphin regression exercise for the Discordbot data plane."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Optional

import melee
import ray

from slippi_ai import dolphin as dolphin_lib
from slippi_ai.discordbot.config import load_config
from slippi_ai.discordbot.coordinator import ServiceCoordinator
from slippi_ai.discordbot.domain import (
    BotSpec,
    ErrorCode,
    PlaystyleIntent,
    UserRef,
)
from slippi_ai.discordbot.inference.router import InferenceRouter
from slippi_ai.discordbot.model_catalog import ModelCatalog
from slippi_ai.discordbot.operations import OperationsServer
from slippi_ai.discordbot.telemetry import Telemetry


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--client', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument(
        '--config', default='slippi_ai/discordbot/service.toml')
    parser.add_argument('--connect-code', default='CDX7')
    parser.add_argument('--force-lan-ip', default=os.environ.get('SLIPPI_LAN_IP'))
    parser.add_argument('--first-model', default='rl_doubles_d21_v4_latest')
    parser.add_argument('--second-model', default='rl_doubles_d21_v4_4000')
    parser.add_argument('--third-model', default='imitation_d18_v2')
    parser.add_argument(
        '--cold-cancel-model', default='rl_doubles_d21_v4_6000')
    parser.add_argument(
        '--client-model', default='models/rl_doubles_v31_7300.pkl')
    parser.add_argument(
        '--client-user-json',
        default='~/.config/SlippiOnline/Slippi/user.json',
    )
    parser.add_argument('--lras-frame', type=int, default=480)
    parser.add_argument('--final-frame', type=int, default=240)
    parser.add_argument('--timeout-s', type=float, default=300)
    parser.add_argument('--artifacts')
    parser.add_argument('--dolphin-path', help=argparse.SUPPRESS)
    parser.add_argument('--iso-path', help=argparse.SUPPRESS)
    parser.add_argument('--online-delay', type=int, help=argparse.SUPPRESS)
    return parser


def _set_client_ports(
    gamestate: melee.GameState,
    agent: eval_lib.Agent,
    connect_code: str,
) -> int:
    local_port = getattr(gamestate, 'local_player_port', None)
    if local_port not in gamestate.players:
        matches = [
            port for port, player in gamestate.players.items()
            if player.connectCode == connect_code
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f'Could not identify client port; matching ports={matches}.')
        local_port = matches[0]
    teammate = next((
        port for port, player in gamestate.players.items()
        if port != local_port
        and player.team_id == gamestate.players[local_port].team_id
    ), None)
    if teammate is None:
        raise RuntimeError('Could not identify the client teammate.')
    agent.players = (int(local_port), int(teammate))
    agent.players += tuple(
        port for port in (1, 2, 3, 4) if port not in agent.players)
    agent.teammate_port = int(teammate)
    return int(local_port)


def _run_client(args: argparse.Namespace) -> None:
    from slippi_ai import eval_lib

    eval_lib.disable_gpus()
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
    )
    user_json_path = Path(args.client_user_json).expanduser().resolve()
    with user_json_path.open() as source:
        client_code = str(json.load(source)['connectCode'])

    player = dolphin_lib.AI(character=melee.Character.FOX)
    dolphin = dolphin_lib.Dolphin(
        path=str(Path(args.dolphin_path).resolve()),
        iso=str(Path(args.iso_path).resolve()),
        players={1: player},
        online_delay=int(args.online_delay),
        blocking_input=True,
        save_replays=False,
        headless=True,
        custom_headless=True,
        render=False,
        disable_audio=True,
        teams_connect_code=args.connect_code,
        user_json_path=str(user_json_path),
        desired_teams={1: 1},
        force_lan_ip=args.force_lan_ip,
    )
    agent = eval_lib.build_agent(
        controller=dolphin.controllers[1],
        opponent_port=None,
        teammate_port=None,
        console_delay=int(args.online_delay),
        run_on_cpu=True,
        path=str(Path(args.client_model).resolve()),
        name='Cody',
        async_inference=False,
        jit_compile=True,
    )
    eval_lib.update_character(player, agent.config)
    agent._agent.warmup()
    agent.start()
    print('CLIENT_READY', flush=True)

    game_number = 0
    lras_pending_release = False
    ended_games: set[int] = set()
    try:
        for gamestate in dolphin.iter_gamestates(skip_menu_frames=False):
            if dolphin_lib.is_menu_state(gamestate):
                if lras_pending_release:
                    dolphin.controllers[1].release_all()
                    lras_pending_release = False
                continue

            frame = int(gamestate.frame)
            if frame == -123:
                game_number += 1
                local_port = _set_client_ports(gamestate, agent, client_code)
                print(
                    f'CLIENT_GAME_START game={game_number} local_port={local_port}',
                    flush=True,
                )

            if lras_pending_release:
                dolphin.controllers[1].release_all()
                lras_pending_release = False
            else:
                agent.step(gamestate)

            if (
                1 <= game_number <= 3
                and frame >= args.lras_frame
                and game_number not in ended_games
            ):
                controller = dolphin.controllers[1]
                controller.release_all()
                for button in (
                    melee.Button.BUTTON_L,
                    melee.Button.BUTTON_R,
                    melee.Button.BUTTON_A,
                    melee.Button.BUTTON_START,
                ):
                    controller.press_button(button)
                ended_games.add(game_number)
                lras_pending_release = True
                print(
                    f'CLIENT_LRAS game={game_number} frame={frame}', flush=True)

            if game_number >= 4 and frame >= args.final_frame:
                print(
                    f'CLIENT_COMPLETE game={game_number} frame={frame}', flush=True)
                time.sleep(1)
                return
    finally:
        agent.stop()
        dolphin.stop()


def _requested_specs() -> tuple[BotSpec, ...]:
    return (
        BotSpec(1, 'FOX', 0, PlaystyleIntent.default(), ''),
        BotSpec(2, 'FOX', 0, PlaystyleIntent.default(), ''),
        BotSpec(3, 'FOX', 1, PlaystyleIntent.default(), ''),
    )


def _dolphin_pids(dolphin_path: Path) -> set[int]:
    executable = str(dolphin_path.resolve()).encode()
    result = set()
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            arguments = (entry / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if executable in arguments:
            result.add(int(entry.name))
    return result


async def _operations_request(
    socket_path: Path,
    command: str,
    arguments: Optional[dict] = None,
) -> dict:
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    writer.write((json.dumps({
        'version': 1,
        'command': command,
        'arguments': arguments or {},
    }) + '\n').encode())
    await writer.drain()
    response = json.loads(await reader.readline())
    writer.close()
    await writer.wait_closed()
    return response


async def _exercise_launch_stop(
    coordinator: ServiceCoordinator,
    operations_socket: Path,
    dolphin_path: Path,
) -> dict:
    baseline_pids = _dolphin_pids(dolphin_path)
    user = UserRef(900000000000000002, 'launch-stop-user')
    await coordinator.select_model(user, 'rl_doubles_d21_v4_latest')
    launched = await coordinator.launch(
        800000000000000002,
        user,
        f'CDX{os.getpid()}',
        (BotSpec(1, 'FOX', 0, PlaystyleIntent.default(), ''),),
    )

    deadline = time.monotonic() + 10
    new_pids: set[int] = set()
    during = None
    while time.monotonic() < deadline:
        during = coordinator.user_session(user.discord_id)
        new_pids = _dolphin_pids(dolphin_path) - baseline_pids
        if during is not None and during.phase.value == 'launching' and new_pids:
            break
        await asyncio.sleep(0.01)
    else:
        raise RuntimeError(
            'Did not observe a real Dolphin process during Launching: '
            f'status={during}, pids={new_pids}.')

    response = await _operations_request(
        operations_socket,
        'stop',
        {'session_id': launched.session_id},
    )
    if not response.get('ok') or response['result']['phase'] != 'stopped':
        raise RuntimeError(f'Operations stop failed: {response}.')

    remaining = _dolphin_pids(dolphin_path) - baseline_pids
    service = coordinator.snapshot()
    if (
        remaining
        or service.sessions
        or service.capacity.reserved_sessions != 0
        or service.capacity.active_bots != 0
    ):
        raise RuntimeError(
            'Launch cancellation leaked resources: '
            f'pids={remaining}, service={service}.')
    return {
        'session_id': launched.session_id,
        'observed_phase': during.phase.value,
        'observed_dolphin_pids': sorted(new_pids),
    }


async def _exercise_cold_load_stop(
    coordinator: ServiceCoordinator,
    operations_socket: Path,
    router: InferenceRouter,
    model_id: str,
    dolphin_path: Path,
) -> dict:
    descriptor = coordinator.catalog.get(model_id)
    if router.is_model_loaded(descriptor):
        raise RuntimeError(f'Cold-cancel model is already loaded: {model_id}.')
    baseline_pids = _dolphin_pids(dolphin_path)
    user = UserRef(900000000000000003, 'cold-load-stop-user')
    launched = await coordinator.launch(
        800000000000000003,
        user,
        f'COLD{os.getpid()}',
        (BotSpec(1, 'FOX', 0, PlaystyleIntent.default(), ''),),
    )
    await asyncio.sleep(0.25)
    response = await _operations_request(
        operations_socket,
        'stop',
        {'session_id': launched.session_id},
    )
    if not response.get('ok') or response['result']['phase'] != 'stopped':
        raise RuntimeError(f'Cold-load operations stop failed: {response}.')

    deadline = time.monotonic() + 30
    seen_pids: set[int] = set()
    while time.monotonic() < deadline:
        seen_pids.update(_dolphin_pids(dolphin_path) - baseline_pids)
        if router.is_model_loaded(descriptor):
            break
        await asyncio.sleep(0.05)
    else:
        raise RuntimeError(f'Cancelled model load did not settle: {model_id}.')
    await asyncio.sleep(0.25)

    service = coordinator.snapshot()
    remaining = _dolphin_pids(dolphin_path) - baseline_pids
    if (
        seen_pids
        or remaining
        or service.sessions
        or service.capacity.reserved_sessions != 0
        or service.capacity.active_bots != 0
    ):
        raise RuntimeError(
            'Cold-load cancellation created resources after stop: '
            f'seen_pids={seen_pids}, remaining={remaining}, service={service}.')
    return {
        'session_id': launched.session_id,
        'model_id': model_id,
        'dolphin_started': False,
    }


async def _run_check(args: argparse.Namespace) -> None:
    root = Path.cwd()
    artifacts = (
        Path(args.artifacts).resolve()
        if args.artifacts
        else Path('/tmp') / f'discordbot-real-check-{int(time.time())}'
    )
    artifacts.mkdir(parents=True, exist_ok=False)
    base_config = load_config(args.config)
    dolphin_settings = dataclasses.replace(
        base_config.dolphin,
        force_lan_ip=args.force_lan_ip,
        replay_dir=artifacts / 'replays',
    )
    runtime_settings = dataclasses.replace(
        base_config.runtime,
        runtime_dir=artifacts / 'runtime',
        log_dir=artifacts / 'logs',
        incident_dir=artifacts / 'incidents',
    )
    config = dataclasses.replace(
        base_config,
        dolphin=dolphin_settings,
        runtime=runtime_settings,
    )

    ray.init(log_to_driver=True)
    catalog = ModelCatalog(
        config.models, runtime_settings.runtime_dir / 'model-metadata-v1.pkl')
    router = InferenceRouter(
        config.models,
        dolphin_settings.online_delay_frames,
        maximum_batch_size=len(config.dolphin.account_paths),
    )
    telemetry = Telemetry(
        runtime_settings.runtime_dir,
        runtime_settings.log_dir,
        runtime_settings.incident_dir,
        config.stable_hash(),
    )
    coordinator = ServiceCoordinator(config, catalog, router, telemetry)
    operations = None
    client = None
    client_log = None
    session_id: Optional[str] = None
    stopped = False
    try:
        catalog.reload()
        for name in (
            args.first_model,
            args.second_model,
            args.third_model,
            args.cold_cancel_model,
        ):
            catalog.get(name)
        if router.stats():
            raise RuntimeError('GPU host started before any model was requested.')
        router.ensure_model(
            catalog.default,
            runtime_settings.launch_timeout_s,
        )
        if (
            not router.is_model_loaded(catalog.default)
            or len(router.stats()) != 1
        ):
            raise RuntimeError('Default model did not warm on service startup.')
        coordinator.start()
        await coordinator.select_model(
            UserRef(900000000000000010, 'preload-second'),
            args.second_model,
        )
        await coordinator.select_model(
            UserRef(900000000000000011, 'preload-third'),
            args.third_model,
        )
        operations_socket = runtime_settings.runtime_dir / 'discordbot.sock'
        operations = OperationsServer(
            coordinator, operations_socket, {'ok': True}, activity_port=0)
        await operations.start()
        health = await _operations_request(operations_socket, 'health')
        if (
            not health.get('ok')
            or health['result']['capacity']['reserved_sessions'] != 0
        ):
            raise RuntimeError(f'Operations health failed: {health}.')
        user = UserRef(900000000000000001, 'real-check-user')
        initial = await coordinator.launch(
            800000000000000001,
            user,
            args.connect_code,
            _requested_specs(),
        )
        session_id = initial.session_id
        duplicate = await coordinator.launch(
            800000000000000001,
            user,
            args.connect_code,
            _requested_specs(),
        )
        duplicate_snapshot = coordinator.snapshot()
        if (
            duplicate.session_id != session_id
            or len(duplicate_snapshot.sessions) != 1
            or duplicate_snapshot.capacity.reserved_sessions != 1
            or duplicate_snapshot.capacity.active_bots != 3
        ):
            raise RuntimeError(
                'Repeated launch delivery was not idempotent: '
                f'first={initial}, duplicate={duplicate}, '
                f'service={duplicate_snapshot}.')
        await coordinator.select_model(
            UserRef(900000000000000003, 'cold-load-stop-user'),
            args.cold_cancel_model,
        )
        if router.is_model_loaded(catalog.get(args.cold_cancel_model)):
            raise RuntimeError(
                'Selecting a cold future model loaded it during an active session.')

        client_log = (artifacts / 'client.log').open('w')
        environment = dict(os.environ)
        environment['CUDA_VISIBLE_DEVICES'] = ''
        client = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'slippi_ai.discordbot.real_dolphin_check',
                '--client',
                '--connect-code', args.connect_code,
                '--force-lan-ip', args.force_lan_ip,
                '--client-model', str(Path(args.client_model).resolve()),
                '--client-user-json', str(Path(args.client_user_json).expanduser()),
                '--dolphin-path', str(dolphin_settings.path),
                '--iso-path', str(dolphin_settings.iso),
                '--online-delay', str(dolphin_settings.online_delay_frames),
                '--lras-frame', str(args.lras_frame),
                '--final-frame', str(args.final_frame),
            ],
            cwd=root,
            env=environment,
            stdout=client_log,
            stderr=subprocess.STDOUT,
        )
        started = time.monotonic()
        print('SESSION_RESERVED', session_id, flush=True)

        queued_epochs: set[int] = set()
        expected_models = {
            1: args.first_model,
            2: args.second_model,
            3: args.third_model,
            4: args.first_model,
        }
        last_progress: Optional[tuple[int, Optional[int], str]] = None
        status = initial
        while time.monotonic() - started < args.timeout_s:
            if client.poll() not in (None, 0):
                raise RuntimeError(
                    f'Client process exited with status {client.returncode}; '
                    f'see {artifacts / "client.log"}.')
            status = coordinator.user_session(user.discord_id)
            if status is None:
                raise RuntimeError('Coordinator lost the active session record.')
            if status.terminal_error is not None or status.phase.terminal:
                raise RuntimeError(f'Session failed: {status}')
            progress = (
                int(status.game_epoch),
                status.gameplay_frame,
                str(status.model_id),
            )
            if progress != last_progress and (
                progress[1] is None
                or progress[1] == -123
                or progress[1] >= 0 and progress[1] % 120 == 0
            ):
                print('PROGRESS', progress, flush=True)
                last_progress = progress

            epoch = int(status.game_epoch)
            frame = status.gameplay_frame
            if epoch in expected_models and frame is not None and frame >= -123:
                expected = expected_models[epoch]
                if status.model_id != expected:
                    raise RuntimeError(
                        f'Epoch {epoch} uses {status.model_id}; '
                        f'expected {expected}.')

            if epoch in (1, 2, 3) and frame is not None and frame >= 120:
                if epoch not in queued_epochs:
                    target_name = {
                        1: args.second_model,
                        2: args.third_model,
                        3: args.first_model,
                    }[epoch]
                    switch_result = await coordinator.select_model(
                        user, target_name)
                    if (
                        switch_result['selected_model_id'] != target_name
                        or not switch_result['pending']
                    ):
                        raise RuntimeError(
                            f'Switch to {target_name} was not retained: '
                            f'{switch_result}.')
                    queued_epochs.add(epoch)
                    print(
                        f'SWITCH_QUEUED epoch={epoch} target={target_name}',
                        flush=True,
                    )

            if epoch >= 4 and frame is not None and frame >= args.final_frame:
                client_text = (artifacts / 'client.log').read_text(
                    encoding='utf-8', errors='replace')
                if 'CLIENT_COMPLETE' not in client_text:
                    await asyncio.sleep(0.1)
                    continue
                live_stats = router.stats()
                final_status = await coordinator.stop_user(
                    user.discord_id, ErrorCode.STOPPED_BY_USER)
                if final_status is None or not final_status.phase.terminal:
                    raise RuntimeError(
                        f'Coordinator did not finalize the session: {final_status}.')
                if (
                    final_status.pending_model_id is not None
                    or final_status.pending_model_preparing
                    or final_status.reset_waiting_slots
                    or any(worker.alive for worker in final_status.workers)
                ):
                    raise RuntimeError(
                        f'Terminal session retained live state: {final_status}.')
                stopped = True
                service = coordinator.snapshot()
                if (
                    service.sessions
                    or service.capacity.reserved_sessions != 0
                    or service.capacity.active_bots != 0
                ):
                    raise RuntimeError(
                        f'Coordinator leaked session capacity: {service}.')
                recent = next((
                    candidate
                    for candidate in service.recent_sessions
                    if candidate.session_id == session_id
                ), None)
                if recent != final_status:
                    raise RuntimeError(
                        'Published terminal snapshot did not match finalized '
                        f'state: recent={recent}, final={final_status}.')
                stopped_stats = router.stats()
                if (
                    len(stopped_stats) != 1
                    or stopped_stats[0]['registered_sessions'] != 0
                ):
                    raise RuntimeError(
                        f'Inference hosts were not released cleanly: '
                        f'{stopped_stats}.')
                if client.poll() is None:
                    await asyncio.to_thread(client.wait, 5)
                cold_load_stop = await _exercise_cold_load_stop(
                    coordinator,
                    operations_socket,
                    router,
                    args.cold_cancel_model,
                    dolphin_settings.path,
                )
                launch_stop = await _exercise_launch_stop(
                    coordinator,
                    operations_socket,
                    dolphin_settings.path,
                )
                print('REAL_DOLPHIN_CHECK_PASSED', {
                    'artifacts': str(artifacts),
                    'epoch': epoch,
                    'frame': frame,
                    'model': status.model_id,
                    'live_host_stats': live_stats,
                    'stopped_host_stats': stopped_stats,
                    'events': len(telemetry.events(session_id, limit=1000)),
                    'runtime_log': status.runtime_log_path,
                    'cold_load_stop': cold_load_stop,
                    'launch_stop': launch_stop,
                }, flush=True)
                return
            await asyncio.sleep(0.1)
        raise TimeoutError(
            f'Real Dolphin check exceeded {args.timeout_s}s; last status={status}.')
    finally:
        if not stopped and session_id is not None:
            try:
                await coordinator.stop_session_id(
                    session_id, ErrorCode.STOPPED_BY_ADMIN)
            except Exception:
                logging.exception('Failed to stop real-check session cleanly')
        if client is not None and client.poll() is None:
            try:
                client.wait(timeout=3)
            except subprocess.TimeoutExpired:
                client.send_signal(signal.SIGINT)
                try:
                    client.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    client.kill()
                    client.wait(timeout=5)
        if client_log is not None:
            client_log.close()
        if operations is not None:
            await operations.close()
        await coordinator.close()
        router.close()
        ray.shutdown()


def main() -> None:
    args = _parser().parse_args()
    if args.client:
        _run_client(args)
    else:
        asyncio.run(_run_check(args))


if __name__ == '__main__':
    main()
