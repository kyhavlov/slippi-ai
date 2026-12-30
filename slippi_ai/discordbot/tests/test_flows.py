"""Bounded integration tests using real checkpoints, Ray actors and online Dolphins.

Run explicitly; these tests require a GPU, the custom Dolphin/ISO, and four
Slippi accounts. No Discord messages are sent. See the package README.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import itertools
import json
import logging
import os
import re
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata

import aiohttp
import melee
import peppi_py
import psutil
import ray

from slippi_ai.discordbot.config import load_config
from slippi_ai.discordbot.coordinator import CommandError, ServiceCoordinator
from slippi_ai.discordbot.discord_ui.bot import DiscordServiceBot
from slippi_ai.discordbot.domain import BotSpec, ErrorCode, PlaystyleIntent, UserRef, to_jsonable
from slippi_ai.discordbot.inference.router import InferenceRouter
from slippi_ai.discordbot.model_catalog import ModelCatalog
from slippi_ai.discordbot.operations import OperationsServer
from slippi_ai.discordbot.ray_runtime import start_ray
from slippi_ai.discordbot.telemetry import Telemetry


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def specs(*characters_and_teams):
    return tuple(BotSpec(i, character, team, PlaystyleIntent.default(), '')
                 for i, (character, team) in enumerate(characters_and_teams, 1))


def lobby(three_players=False):
    code = ''.join(secrets.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789') for _ in range(6))
    return code + ('%3' if three_players else '')


class Flows:
    def __init__(self, args, ray_temp_dir):
        self.args = args
        self.artifacts = args.artifacts.resolve()
        self.artifacts.mkdir(parents=True, exist_ok=False)
        base = load_config(args.config)
        # Use the requested real files, without scanning unrelated checkpoints.
        models = self.artifacts / 'models'
        models.mkdir()
        for name in (args.first_model, args.second_model):
            source = base.models.directory / name
            require(source.is_file(), f'Missing real checkpoint: {source}')
            (models / name).symlink_to(source)
        self.config = dataclasses.replace(
            base,
            dolphin=dataclasses.replace(base.dolphin, force_lan_ip=args.force_lan_ip,
                                       replay_dir=self.artifacts / 'replays'),
            models=dataclasses.replace(base.models, directory=models,
                                       default_model_id=args.first_model,
                                       character_defaults={name: defaults for name, defaults in base.models.character_defaults.items()
                                                           if name in (args.first_model, args.second_model)}),
            runtime=dataclasses.replace(base.runtime, status_poll_s=.1,
                                        stall_timeout_s=120 if args.case == 'postgame' else 10,
                                        menu_timeout_s=(35 if args.case == 'postgame'
                                                        else base.runtime.menu_timeout_s),
                                        runtime_dir=self.artifacts / 'runtime',
                                        ray_temp_dir=ray_temp_dir,
                                        log_dir=self.artifacts / 'logs',
                                        incident_dir=self.artifacts / 'incidents'),
        )
        self.catalog = ModelCatalog(self.config.models, self.artifacts / 'metadata.pkl')
        self.router = InferenceRouter(self.config.models, self.config.dolphin.online_delay_frames,
                                      maximum_batch_size=3)
        self.telemetry = Telemetry(self.config.runtime.runtime_dir, self.config.runtime.log_dir,
                                   self.config.runtime.incident_dir, self.config.stable_hash())
        self.service = ServiceCoordinator(self.config, self.catalog, self.router, self.telemetry)
        self.socket = self.config.runtime.runtime_dir / 'discordbot.sock'
        self.operations = OperationsServer(self.service, self.socket, {}, activity_port=0)
        self.ids = itertools.count(800000000000000001)
        self.user = UserRef(900000000000000001, 'integration-player')
        self.other = UserRef(900000000000000002, 'integration-other')
        self.client = None
        self.client_log = None
        self.request = None
        self.owned_dolphins = {}
        self.owned_shared_memory = set()
        self.production_checked = 0.
        self.results = {}
        self.case = 'startup'

    def remember_dolphins(self):
        # AppImage children can reparent themselves. The inherited run marker
        # identifies only this test's emulators, even after worker death.
        for process in psutil.process_iter(['cmdline']):
            try:
                if (str(self.config.dolphin.path) in (process.info['cmdline'] or ())
                        and process.environ().get('DISCORDBOT_INTEGRATION_RUN') == str(self.artifacts)):
                    self.owned_dolphins[process.pid] = process
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        for session in self.service.snapshot().sessions:
            for worker in session.workers:
                if worker.dolphin_pid:
                    try:
                        self.owned_dolphins.setdefault(worker.dolphin_pid, psutil.Process(worker.dolphin_pid))
                    except psutil.NoSuchProcess:
                        pass
        alive = set()
        for pid, process in self.owned_dolphins.items():
            try:
                if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    alive.add(pid)
            except psutil.NoSuchProcess:
                pass
        return alive

    def remember_shared_memory(self):
        for process in psutil.Process().children(recursive=True):
            try:
                if any('ray::SessionRuntime' in arg for arg in process.cmdline()):
                    maps = Path(f'/proc/{process.pid}/maps').read_text()
                    self.owned_shared_memory.update(re.findall(r'/dev/shm/(psm_\w+)', maps))
            except (psutil.NoSuchProcess, FileNotFoundError):
                pass

    async def production_idle(self):
        if self.args.production_host == 'localhost':
            url = f'http://127.0.0.1:{self.config.runtime.activity_port}/activity'
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as client:
                async with client.get(url) as response:
                    response.raise_for_status()
                    require((await response.json())['active_sessions'] == 0,
                            'Production session started. Releasing shared test accounts.')
            return
        if time.monotonic() - self.production_checked < 2:
            return
        result = await asyncio.to_thread(subprocess.run, [
            'ssh', self.args.production_host, 'curl --fail --silent --max-time 3 '
            'http://127.0.0.1:8765/activity'], capture_output=True, text=True, timeout=6, check=True)
        require(json.loads(result.stdout)['active_sessions'] == 0,
                'Production session started; releasing the shared test accounts')
        self.production_checked = time.monotonic()

    async def operation(self, command, **arguments):
        async with asyncio.timeout(5):
            reader, writer = await asyncio.open_unix_connection(str(self.socket))
            try:
                writer.write((json.dumps(dict(version=1, command=command, arguments=arguments)) + '\n').encode())
                await writer.drain()
                response = json.loads(await reader.readline())
            finally:
                writer.close()
                await writer.wait_closed()
        require(response['ok'], f'Operations {command} failed: {response}')
        return response['result']

    async def activity(self):
        host, port = self.operations._http_runner.addresses[0]
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as client:
            async with client.get(f'http://{host}:{port}/activity') as response:
                response.raise_for_status()
                return (await response.json())['active_sessions']

    def events(self):
        path = self.request.with_suffix('.events.jsonl') if self.request else None
        if path is None or not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines(keepends=True)
                if line.endswith('\n')]

    async def wait(self, predicate, description, timeout=60):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            await self.production_idle()
            self.remember_dolphins()
            snapshot = self.service.snapshot()
            (self.artifacts / f'{self.case}-status.json').write_text(
                json.dumps(to_jsonable(snapshot), indent=2) + '\n')
            for session in snapshot.sessions:
                require(not session.phase.terminal and session.terminal_error is None,
                        f'Session failed while {description}: {session.terminal_error}')
            if self.client is not None:
                require(self.client.poll() is None,
                        f'Client exited while {description}; see {self.request.with_suffix(".log")}')
            value = predicate()
            if value:
                return value
            await asyncio.sleep(.1)
        raise TimeoutError(f'{description} did not complete in {timeout}s; see {self.case}-status.json')

    async def rejected(self, awaitable, code):
        try:
            await awaitable
        except CommandError as error:
            require(error.error.code == code, f'Expected {code}, got {error.error}')
        else:
            raise AssertionError(f'Command accepted instead of rejecting with {code}')

    async def clean(self):
        health = await self.operation('health')
        require(not health['sessions'] and health['capacity']['active_bots'] == 0
                and health['capacity']['reserved_sessions'] == 0, f'Leaked capacity: {health}')
        require(await self.activity() == 0, 'Activity endpoint still reports a session')
        stats = await asyncio.to_thread(self.router.stats)
        require(len(stats) == 1 and stats[0]['registered_sessions'] == 0,
                f'Leaked model registrations: {stats}')
        await self.wait(lambda: not self.remember_dolphins(), 'Dolphin process cleanup', timeout=10)
        leaked = [name for name in self.owned_shared_memory if (Path('/dev/shm') / name).exists()]
        require(not leaked, f'Session transport shared memory leaked: {leaked}')
        return stats[0]

    async def start_client(self, session, ending, suffix=''):
        await self.stop_client()
        self.request = self.artifacts / f'{self.case}{suffix}-client.json'
        self.request.write_text(json.dumps(dict(
            dolphin=str(self.config.dolphin.path), iso=str(self.config.dolphin.iso),
            client_account=str(self.args.client_account.resolve()),
            force_lan_ip=self.args.force_lan_ip, connect_code=session.connect_code,
            bots=to_jsonable(session.bot_specs), ending=ending), indent=2) + '\n')
        self.client_log = self.request.with_suffix('.log').open('w')
        self.client = subprocess.Popen([
            sys.executable, '-m', 'slippi_ai.discordbot.tests.live_client', str(self.request)],
            stdout=self.client_log, stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))

    async def stop_client(self):
        if self.client is not None:
            self.remember_dolphins()
            if self.client.poll() is None:
                self.client.send_signal(signal.SIGTERM)
                try:
                    await asyncio.to_thread(self.client.wait, 15)
                except subprocess.TimeoutExpired:
                    self.client.kill()
                    await asyncio.to_thread(self.client.wait, 5)
            self.client = None
            self.client_log.close()
            self.client_log = None

    def playing(self, epoch, frame=240):
        session = self.service.user_session(self.user.discord_id)
        if (session and session.phase.value == 'playing' and session.game_epoch == epoch
                and session.gameplay_frame is not None and session.gameplay_frame >= frame
                and any(event['event'] == 'game_verified' and event['game'] == epoch
                        for event in self.events())):
            return session
        return None

    def check_mapping(self, session):
        self.remember_shared_memory()
        require(self.owned_shared_memory, 'Did not observe real session transport buffers')
        actual = next(event['bots'] for event in self.events()
                      if event['event'] == 'game_verified' and event['game'] == session.game_epoch)
        for worker in session.workers:
            observed = next(bot for bot in actual if bot['bot_slot'] == worker.bot_slot)
            require(worker.player_order[0] == observed['port'],
                    f'Bot {worker.bot_slot} controls wrong player: {worker.player_order}, {observed}')
        require(len({worker.slippi_port for worker in session.workers}) == len(session.bot_specs),
                'Bot Dolphins share a UDP port')
        require(len({worker.dolphin_pid for worker in session.workers}) == len(session.bot_specs),
                'Bot slots do not own independent Dolphin processes')

    def check_replays(self, before, session, method, count):
        paths = sorted(set(self.config.dolphin.replay_dir.rglob('*.slp')) - before)
        # The final in-progress match is intentionally stopped; inspect every
        # preceding, completed replay, which must have an end event.
        require(len(paths) == count + 1, f'Expected {count} completed + 1 live replay, got {paths}')
        expected_codes = [unicodedata.normalize('NFKC', json.loads(Path(spec.account_path).read_text())['connectCode'])
                          for spec in session.bot_specs]
        evidence = []
        for path in paths[:-1]:
            game = peppi_py.read_slippi(str(path))
            require(game.end is not None and int(game.end.method) == method,
                    f'Wrong actual game ending in {path.name}: {game.end}')
            controlled = []
            for player in game.start.players:
                if unicodedata.normalize('NFKC', player.netplay.code) not in expected_codes:
                    continue
                pre = game.frames.ports[int(player.port)].leader.pre
                rows = zip(pre.buttons_physical.to_pylist(), pre.joystick.x.to_pylist(), pre.joystick.y.to_pylist())
                distinct = {row for row in rows if all(value is not None for value in row)}
                require(len(distinct) > 1, f'Bot controller never changed in {path.name}, port {player.port}')
                controlled.append(dict(port=int(player.port) + 1, distinct_inputs=len(distinct)))
            require(len(controlled) == len(session.bot_specs), f'Missing bot inputs in {path.name}')
            evidence.append(dict(replay=str(path), end_method=method, bots=controlled))
        return evidence

    async def admission(self):
        one = specs(('FOX', 0))
        second_model = self.catalog.get(self.args.second_model)
        selection = asyncio.create_task(self.service.select_model(self.other, self.args.second_model))
        await self.wait(lambda: self.service._model_load_task is not None
                        and not self.service._model_load_task.done(), 'real cold-model compilation')
        selection.cancel()
        await asyncio.gather(selection, return_exceptions=True)
        warming = self.service._model_load_task
        require(warming is not None and not warming.done(), 'Missed cancellation during model warmup')
        cancelled = await self.service.launch(next(self.ids), self.user, lobby(), one)
        await asyncio.sleep(.1)
        require(self.service.session(cancelled.session_id).phase.value == 'launching'
                and not self.remember_dolphins(), 'A launch bypassed ongoing GPU compilation')
        await self.operation('stop', session_id=cancelled.session_id)
        await self.wait(lambda: self.router.is_model_loaded(second_model), 'cancelled warmup settling', timeout=120)
        await self.clean()
        for code, bots in [('EC1234', one), ('BAD!CODE', one), (lobby(), specs(('FOX', 9)))]:
            await self.rejected(self.service.launch(next(self.ids), self.user, code, bots), ErrorCode.VALIDATION)
        await self.clean()
        first = await self.service.launch(next(self.ids), self.user, lobby(), one)
        duplicate = await self.service.launch(first.interaction_id, self.user, first.connect_code, one)
        require(first.session_id == duplicate.session_id, 'Duplicate interaction launched another session')
        await self.rejected(self.service.launch(next(self.ids), self.user, lobby(), one), ErrorCode.DUPLICATE_SESSION)
        second = await self.service.launch(next(self.ids), self.other, lobby(True), specs(('FOX', 0), ('FALCO', 1)))
        await self.rejected(self.service.launch(next(self.ids), UserRef(900000000000000003, 'capacity'), lobby(), one), ErrorCode.CAPACITY)
        require(await self.activity() == 2, 'Reservations were missing from activity endpoint')
        await self.wait(lambda: len(self.service.snapshot().sessions) == 2
                        and all(s.phase.value == 'queueing' and len(s.workers) == len(s.bot_specs)
                                   for s in self.service.snapshot().sessions), 'two real sessions queueing')
        self.remember_shared_memory()
        require(self.owned_shared_memory, 'Did not observe real session transport buffers')
        snapshots = self.service.snapshot().sessions
        accounts = [bot.account_path for session in snapshots for bot in session.bot_specs]
        ports = [worker.slippi_port for session in snapshots for worker in session.workers]
        require(len(set(accounts)) == 3 and len(set(ports)) == 3, 'Concurrent sessions shared accounts or ports')
        await self.operation('stop', session_id=first.session_id)
        remaining = await self.operation('status')
        require(len(remaining['sessions']) == 1 and remaining['sessions'][0]['session_id'] == second.session_id,
                'Stopping one session affected its peer')
        require(await self.activity() == 1, 'Activity lost the surviving session')
        stats = await asyncio.to_thread(self.router.stats)
        require(stats[0]['registered_sessions'] == 1, 'Stopping a session affected another policy registration')
        await self.service.stop_user(self.other.discord_id)
        await self.clean()
        # Cancel after a real emulator starts, before its worker reports ready.
        first = await self.service.launch(next(self.ids), self.user, lobby(), one)
        await self.wait(lambda: self.remember_dolphins(), 'Dolphin creation during launch')
        self.remember_shared_memory()
        phase = self.service.session(first.session_id).phase.value
        require(phase == 'launching', f'Missed launch-cancellation boundary: {phase}')
        await self.operation('stop', session_id=first.session_id)
        await self.clean()
        require(await self.service.stop_user(self.user.discord_id) is None, 'Stopped owner retained a session')
        return dict(concurrent_bot_counts=[1, 2], cancelled_phase=phase)

    async def teams(self):
        await self.service.select_model(self.other, self.args.second_model)
        before = set(self.config.dolphin.replay_dir.rglob('*.slp'))
        await self.service.select_model(self.user, self.args.first_model)
        session = await self.service.launch(next(self.ids), self.user, lobby(),
                                            specs(('FOX', 0), ('FOX', 0), ('FOX', 1)))
        await self.start_client(session, 'lras')
        observations = []
        for epoch, current, replacement in (
            (1, self.args.first_model, self.args.second_model),
            (2, self.args.second_model, self.args.first_model),
            (3, self.args.first_model, None),
        ):
            session = await self.wait(lambda: self.playing(epoch), f'game {epoch} on {current}', timeout=75)
            require(session.model_id == current, f'Wrong active model: {session.model_id}, expected {current}')
            require(session.last_error is None, f'Unexpected recovery during normal rematch: {session.last_error}')
            self.check_mapping(session)
            observations.append(to_jsonable(session))
            if replacement is not None:
                result = await self.service.select_model(self.user, replacement)
                require(result['pending'] and result['current_model_id'] == current,
                        f'Switch did not remain pending in current game: {result}')
                self.request.with_suffix(f'.end-{epoch}').touch()
        stats = await asyncio.to_thread(self.router.stats)
        require(stats[0]['batches_processed'] > 600, 'Model inference did not drive the games')
        await self.operation('stop', session_id=session.session_id)
        await self.stop_client()
        await self.clean()
        replays = self.check_replays(before, session, method=7, count=2)
        return dict(games=observations, replays=replays, model_stats=stats)

    async def postgame(self):
        """Let the client leave the lobby after LRAS. Check requeue and idle expiry."""
        from slippi_ai.discordbot.discord_ui.rendering import session_embed

        session = await self.service.launch(next(self.ids), self.user, lobby(True),
                                            specs(('FOX', 0), ('SHEIK', 0)))
        await self.start_client(session, 'lras')
        game = await self.wait(lambda: self.playing(1), 'first game')
        self.check_mapping(game)
        self.request.with_suffix('.end-1').touch()
        await self.wait(lambda: (s := self.service.session(game.session_id))
                        and s.match_phase.value == 'menu' and all(w.menu for w in s.workers),
                        'both bots back in menus')
        # Leave during the rematch countdown and let the live bots return to search.
        await self.wait(lambda: self.service.session(game.session_id).menu_seconds >= 2.5,
                        'postgame lobby')
        await self.stop_client()
        await self.wait(lambda: not self.service.user_session(self.user.discord_id),
                        'idle expiration', timeout=45)
        ended = self.service.session(game.session_id)
        log = Path(game.runtime_log_path).read_text()
        require('Lost player' in log, 'Missing peer disconnect')
        for slot in (1, 2):
            require(len([line for line in log.splitlines()
                         if f'netplay slot={slot} ' in line and 'Search started' in line]) >= 2,
                    f'Bot {slot} did not return to matchmaking')
        require(ended.phase.value == 'stopped' and ended.terminal_error.code == ErrorCode.MENU_TIMEOUT,
                f'Unexpected session ending: {ended.phase}, {ended.terminal_error}')
        require(not any(f.name == 'Error' for f in session_embed(ended).fields),
                'Idle expiration displayed as an error')
        require(not list(self.config.runtime.incident_dir.iterdir()), 'Idle expiry raised an incident')
        await self.clean()
        return dict(game_epoch=ended.game_epoch, menu_seconds=ended.menu_seconds,
                    phase=ended.phase.value, reason=ended.terminal_error.code.value)

    async def rematches(self):
        before = set(self.config.dolphin.replay_dir.rglob('*.slp'))
        await self.service.select_model(self.user, self.args.first_model)
        session = await self.service.launch(next(self.ids), self.user, lobby(True),
                                            specs(('FALCO', 2), ('JIGGLYPUFF', 2)))
        await self.start_client(session, 'stocks')
        observations = []
        for epoch in (1, 2, 3):
            session = await self.wait(lambda: self.playing(epoch), f'natural rematch {epoch}', timeout=120)
            require(session.last_error is None, f'Rematch required recovery: {session.last_error}')
            self.check_mapping(session)
            observations.append(to_jsonable(session))
        boundaries = [e for e in self.events() if e['event'] == 'end_game_boundary']
        require([e['game'] for e in boundaries] == [1, 2], f'Missing actual end-game input boundaries: {boundaries}')
        ends = [e for e in self.events() if e['event'] == 'menu_after_game']
        require(len(ends) == 2 and all(e['client_stocks'] == 0 for e in ends),
                f'Natural endings did not exhaust the client stocks: {ends}')
        # Exercise a real dead emulator with another emulator blocked in I/O.
        self.remember_dolphins()
        old_pids = {worker.dolphin_pid for worker in session.workers}
        blocked, dead = sorted(old_pids)
        os.killpg(blocked, signal.SIGSTOP)
        os.killpg(dead, signal.SIGKILL)
        await self.stop_client()
        await self.wait(lambda: (s := self.service.user_session(self.user.discord_id))
                        and s.last_error is not None and s.workers
                        and all(w.dolphin_pid and w.dolphin_pid not in old_pids for w in s.workers),
                        'replacement of the failed Dolphin group', timeout=45)
        require(not (old_pids & self.remember_dolphins()), 'Failed Dolphin group was not fully killed')
        recovered = self.service.user_session(self.user.discord_id)
        require(recovered.model_id == session.model_id, 'Recovery changed the active model')
        require([(s.character, s.team, s.resolved_playstyle) for s in recovered.bot_specs]
                == [(s.character, s.team, s.resolved_playstyle) for s in session.bot_specs],
                'Recovery changed the requested bot configuration')
        await self.start_client(recovered, 'lras', suffix='-recovered')
        await self.wait(lambda: self.events() and any(e['event'] == 'game_verified' for e in self.events())
                        and (s := self.service.user_session(self.user.discord_id))
                        and s.game_epoch > session.game_epoch and s.gameplay_frame is not None
                        and s.gameplay_frame >= 240,
                        'actual gameplay after reconnect', timeout=75)
        await self.operation('stop', session_id=session.session_id)
        await self.stop_client()
        await self.clean()
        # Recovery also creates partial replays; verify the two complete games
        # before the fault separately from those intentionally interrupted.
        paths = sorted(set(self.config.dolphin.replay_dir.rglob('*.slp')) - before)
        require(len(paths) >= 4, f'Missing rematch/recovery replay artifacts: {paths}')
        for path in paths[:2]:
            game = peppi_py.read_slippi(str(path))
            require(game.end is not None and int(game.end.method) == 3,
                    f'Expected a stock-exhaustion ending, got {game.end}')
        return dict(games=observations, natural_replays=[str(p) for p in paths[:2]],
                    failed_dolphin_pids=sorted(old_pids), recovered=to_jsonable(recovered))

    async def run(self):
        started = time.monotonic()
        try:
            await self.production_idle()
            self.catalog.reload()
            require(not self.catalog.errors, f'Checkpoint metadata failed: {self.catalog.errors}')
            await asyncio.to_thread(self.router.ensure_model, self.catalog.default, 120)
            self.service.start()
            await self.operations.start()
            ui = DiscordServiceBot(self.config, self.service)
            names = {command.name for command in ui.tree.get_commands()}
            require({'play1', 'play2', 'play3', 'agent', 'agents', 'status', 'stop', 'help'} <= names,
                    f'Missing registered Discord commands: {names}')
            source = {}
            for module in (melee.menuhelper, melee.console):
                path = Path(module.__file__)
                source[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            (self.artifacts / 'source.json').write_text(json.dumps(source, indent=2) + '\n')
            for self.case in (('admission', 'teams', 'rematches') if self.args.case == 'all' else (self.args.case,)):
                await self.production_idle()
                print(f'RUN {self.case}', flush=True)
                try:
                    async with asyncio.timeout(self.args.timeout):
                        result = await getattr(self, self.case)()
                except Exception as error:
                    self.results[self.case] = dict(passed=False, error=f'{type(error).__name__}: {error}')
                    (self.artifacts / 'results.json').write_text(json.dumps(self.results, indent=2) + '\n')
                    raise
                self.results[self.case] = dict(passed=True, evidence=result)
                (self.artifacts / 'results.json').write_text(json.dumps(self.results, indent=2) + '\n')
                print(f'PASS {self.case}', flush=True)
        finally:
            await self.stop_client()
            self.remember_dolphins()
            await self.operations.close()
            await self.service.close()
            await asyncio.to_thread(self.router.close)
            # Failed tests still release only processes they actually owned.
            for pid in self.remember_dolphins():
                self.owned_dolphins[pid].kill()
            psutil.wait_procs(list(self.owned_dolphins.values()), timeout=5)
        print(f'PASS integration suite ({time.monotonic() - started:.1f}s): {self.artifacts}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='slippi_ai/discordbot/service.toml')
    parser.add_argument('--first-model', default='rl_doubles_d21_v6_72k')
    parser.add_argument('--second-model', default='imitation_d18_v2')
    parser.add_argument('--client-account', type=Path,
                        default=Path.home() / '.config/SlippiOnline/Slippi/user.json')
    parser.add_argument('--force-lan-ip', default=os.environ.get('SLIPPI_LAN_IP'))
    parser.add_argument('--production-host', default='training-host')
    parser.add_argument('--case', choices=('all', 'postgame', 'admission', 'teams', 'rematches'), default='all')
    parser.add_argument('--timeout', type=float, default=360)
    parser.add_argument('--artifacts', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    os.environ['DISCORDBOT_INTEGRATION_RUN'] = str(args.artifacts.resolve())
    # Keep test sessions apart from service logs and below Ray's socket path limit.
    with tempfile.TemporaryDirectory(prefix='slippi-ray-', dir='/tmp') as directory:
        ray_temp_dir = Path(directory)
        start_ray(ray_temp_dir)
        try:
            asyncio.run(Flows(args, ray_temp_dir).run())
        finally:
            ray.shutdown()


if __name__ == '__main__':
    main()
