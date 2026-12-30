"""Process-isolated Dolphin owner used by one Discordbot bot slot."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from collections import deque
from pathlib import Path
import threading
from typing import Any, Optional

import melee
import numpy as np
import ray
import tree
from melee.slippstream import EnetDisconnected

from slippi_ai import controller_lib, dolphin as dolphin_lib, utils
from slippi_ai.discordbot.config import DolphinSettings
from slippi_ai.discordbot.domain import BotSpec
from slippi_ai.discordbot.inference.protocol import InitialAction, InferenceResult
from slippi_ai.discordbot.inference.shared_memory import ExchangeSpec, SharedExchange
from slippi_ai.discordbot.session.frame_pipeline import (
    FrameActionCache,
    InGameFrameProcessor,
)
from slippi_ai.discordbot.session.state_machine import DolphinFrame
from slippi_ai.types import Game
from slippi_db.parse_libmelee import get_game


PHYSICAL_PORTS = (1, 2, 3, 4)


def build_player_order(
    my_port: int,
    present_ports: list[int],
    teammate_port: Optional[int],
) -> tuple[int, int, int, int]:
    present = [int(port) for port in present_ports]
    if my_port not in present:
        raise ValueError(f'my_port {my_port} not in present ports {present}.')
    if teammate_port is not None and teammate_port not in present:
        raise ValueError(
            f'teammate_port {teammate_port} not in present ports {present}.')

    opponents = [
        port for port in PHYSICAL_PORTS
        if port in present and port not in (my_port, teammate_port)
    ]
    missing = [port for port in PHYSICAL_PORTS if port not in present]
    if teammate_port is None:
        ordered = [my_port]
        if missing:
            ordered.append(missing[0])
        ordered.extend(opponents)
    else:
        ordered = [my_port, teammate_port, *opponents]
    for port in PHYSICAL_PORTS:
        if port not in ordered:
            ordered.append(port)
    return tuple(ordered)


def reorder_game_players(
    game: Game,
    source_order: tuple[int, int, int, int],
    target_order: tuple[int, int, int, int],
) -> Game:
    players = {
        port: getattr(game, f'p{index}')
        for index, port in enumerate(source_order)
    }
    return game._replace(**{
        f'p{index}': players[port] for index, port in enumerate(target_order)
    })


def first_game_mismatch(left: Game, right: Game) -> Optional[tuple[str, Any, Any]]:
    left_paths = tree.flatten_with_path(left)
    right_values = tree.flatten(right)
    for (path, left_value), right_value in zip(left_paths, right_values):
        if not np.array_equal(left_value, right_value, equal_nan=True):
            return '.'.join(map(str, path)), left_value, right_value
    return None


@dataclasses.dataclass(frozen=True)
class WorkerReady:
    bot_slot: int
    temp_dir: str
    dolphin_log_path: str
    slippi_port: int
    account_path: str
    bot_connect_code: str
    dolphin_pid: Optional[int] = None


def validate_action_identity(
    delivery: InferenceResult | InitialAction,
    target_game_epoch: int,
    target_frame: int,
) -> None:
    if isinstance(delivery, InitialAction):
        if (
            delivery.game_epoch != target_game_epoch
            or delivery.frame != target_frame
        ):
            raise RuntimeError('Initial action identity mismatch.')
        return

    token = delivery.action
    valid_frame = token.frame + 1 == target_frame
    if token.game_epoch != target_game_epoch or not valid_frame:
        raise RuntimeError(
            f'Inference action identity mismatch: '
            f'source=({token.game_epoch}, {token.frame}) '
            f'target=({target_game_epoch}, {target_frame}).')


class DolphinWorker:
    def __init__(
        self,
        settings: DolphinSettings,
        bot_spec: BotSpec,
        connect_code: str,
        session_id: str,
        exchange_spec: ExchangeSpec,
        batch_row: int,
        save_replays: bool,
        observation_delay_frames: int,
        ray_log_dir: Optional[Path] = None,
    ):
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        self.bot_slot = int(bot_spec.bot_slot)
        self.batch_row = int(batch_row)
        self._stop_requested = threading.Event()
        self._exchange = SharedExchange.attach(exchange_spec)
        self._processor = InGameFrameProcessor(
            self.bot_slot, observation_delay_frames)
        self._pending_states: deque[melee.GameState] = deque()
        self._last_state: Optional[melee.GameState] = None
        self._player_order: Optional[tuple[int, int, int, int]] = None
        self._teammate_port: Optional[int] = None
        self._team_signature: Any = None
        self._game_epoch = 0
        self._dead_frames = 0
        self._pressed_start = False
        self._action_cache = FrameActionCache()
        self._controller_sender = None
        self._controller_sender_epoch = None

        if not bot_spec.account_path:
            raise ValueError(f'Bot slot {self.bot_slot} has no account path.')
        account_path = Path(bot_spec.account_path)
        with account_path.open() as account_file:
            bot_code = json.load(account_file)['connectCode']
        self._bot_code = str(bot_code)

        replay_dir = settings.replay_dir
        replay_dir.mkdir(parents=True, exist_ok=True)
        config = dolphin_lib.DolphinConfig(
            path=str(settings.path),
            iso=str(settings.iso),
            online_delay=settings.online_delay_frames,
            infinite_time=False,
            save_replays=bool(save_replays),
            replay_dir=str(replay_dir),
            replay_month_folders=True,
            disable_audio=settings.disable_audio,
            log_level=settings.log_level,
            log_types=list(settings.log_types),
            render=settings.render,
            headless=settings.headless,
            custom_headless=settings.custom_headless,
            force_lan_ip=settings.force_lan_ip,
            slippi_port=(
                int(bot_spec.slippi_port)
                if bot_spec.slippi_port is not None
                else utils.find_open_udp_port()
            ),
            connect_code=connect_code,
            teams_connect_code=connect_code,
            user_json_path=str(account_path),
        )
        player = dolphin_lib.AI(character=melee.Character[bot_spec.character])
        kwargs = config.to_kwargs()
        kwargs['headless'] = config.headless
        kwargs['render'] = config.render
        try:
            self._dolphin = dolphin_lib.Dolphin(
                players={1: player},
                desired_teams={1: int(bot_spec.team)},
                **kwargs,
            )
        except BaseException:
            self._exchange.close()
            raise
        self._controller = self._dolphin.controllers[1]
        self._gamestates = self._dolphin.iter_gamestates(
            skip_menu_frames=False)
        log_path = os.path.join(
            self._dolphin.console._get_dolphin_home_path(),
            'Logs',
            'dolphin.log',
        )
        # Headless Dolphin writes to this Ray actor's redirected stderr.
        if ray_log_dir is not None and not os.path.isfile(log_path):
            log_path = str(next(ray_log_dir.glob(f'worker-*-{os.getpid()}.err'), log_path))
        self._ready = WorkerReady(
            bot_slot=self.bot_slot,
            temp_dir=str(self._dolphin.console.temp_dir),
            dolphin_log_path=log_path,
            slippi_port=int(config.slippi_port),
            account_path=str(account_path),
            bot_connect_code=self._bot_code,
            dolphin_pid=(
                self._dolphin.console._process.pid
                if self._dolphin.console._process is not None else None
            ),
        )

    def ready(self) -> WorkerReady:
        return self._ready

    def next_frame(
        self,
        action: Optional[InferenceResult | InitialAction],
        action_game_epoch: Optional[int],
        action_frame: Optional[int],
        observation_slot: int,
        observation_generation: int,
        game_epoch: int,
        observation_delay_frames: int,
    ) -> DolphinFrame:
        if self._stop_requested.is_set():
            return self._disconnected_frame()
        self._game_epoch = int(game_epoch)
        self._processor.set_delay(observation_delay_frames)
        if action is not None:
            if action_game_epoch is None or action_frame is None:
                raise ValueError('Action delivery requires an explicit target frame.')
            self._apply_action_delivery(
                action, int(action_game_epoch), int(action_frame))

        try:
            while not self._stop_requested.is_set():
                if self._pending_states:
                    gamestate = self._pending_states.popleft()
                else:
                    gamestate = next(self._gamestates)
                    if dolphin_lib.is_menu_state(gamestate):
                        self._processor.clear()
                        self._last_state = gamestate
                        self._action_cache.clear()
                        self._dead_frames = 0
                        self._pressed_start = False
                        return DolphinFrame(
                            bot_slot=self.bot_slot,
                            menu=True,
                            frame=int(gamestate.frame),
                            needs_reset=False,
                            raw_frame=int(gamestate.frame),
                            # Rematches briefly report NAME_ENTRY, including during
                            # stage transitions. Real code entry advances the keyboard
                            # before Start can submit even the shortest lobby code.
                            entering_code=(
                                gamestate.menu_state == melee.Menu.SLIPPI_ONLINE_CSS
                                and gamestate.submenu == melee.SubMenu.NAME_ENTRY_SUBMENU
                                and self._dolphin.menu_helper.name_tag_index > 0
                            ),
                        )
                    self._pending_states.extend(
                        self._processor.process(gamestate))
                    if not self._pending_states:
                        continue
                    gamestate = self._pending_states.popleft()

                new_game = int(gamestate.frame) == -123
                self._refresh_player_order(gamestate, new_game)
                if new_game:
                    self._action_cache.clear()
                    self._dead_frames = 0
                    self._pressed_start = False
                game = get_game(
                    gamestate, ports=self._player_order,
                    legacy_observation_compat=False)
                self._exchange.observation_slots[observation_slot].write_row(
                    self.batch_row, game)
                self._last_state = gamestate
                return DolphinFrame(
                    bot_slot=self.bot_slot,
                    menu=False,
                    frame=int(gamestate.frame),
                    needs_reset=new_game,
                    player_order=self._player_order,
                    raw_frame=int(gamestate.frame),
                )
        except EnetDisconnected:
            return self._disconnected_frame()
        return self._disconnected_frame()

    def stop(self) -> None:
        self._stop_requested.set()
        try:
            self._dolphin.stop()
        finally:
            self._exchange.close()

    def _disconnected_frame(self) -> DolphinFrame:
        return DolphinFrame(
            bot_slot=self.bot_slot,
            menu=True,
            frame=-10000,
            needs_reset=False,
            disconnected=True,
        )

    def _apply_action_delivery(
        self,
        delivery: InferenceResult | InitialAction,
        target_game_epoch: int,
        target_frame: int,
    ) -> None:
        gamestate = self._last_state
        if gamestate is None or dolphin_lib.is_menu_state(gamestate):
            return
        validate_action_identity(delivery, target_game_epoch, target_frame)
        if (
            target_game_epoch != self._game_epoch
            or target_frame != int(gamestate.frame)
        ):
            raise RuntimeError(
                f'Controller target mismatch for bot {self.bot_slot}: '
                f'target=({target_game_epoch}, {target_frame}) '
                f'worker=({self._game_epoch}, {gamestate.frame}).')

        if isinstance(delivery, InitialAction):
            config = delivery.controller_nerfs
            if self._controller_sender_epoch != target_game_epoch:
                if self._controller_sender is None or config != self._controller_sender.config:
                    self._controller_sender = controller_lib.ControllerSender(config, seed_offset=self.bot_slot)
                else:
                    self._controller_sender.reset()
                self._controller_sender_epoch = target_game_epoch
            elif config != self._controller_sender.config:
                raise ValueError('Controller execution configuration changed inside a game')
            action = utils.map_single_structure(
                lambda value: value[self.batch_row], delivery.controller)
        else:
            token = delivery.action
            slot = self._exchange.action_slots[token.slot]
            slot.validate(
                token.generation, token.game_epoch, token.frame)
            action = slot.read_row(self.batch_row)

        if self._is_game_over(gamestate):
            self._controller.release_all()
            return
        action = self._action_cache.action_for_frame(
            self._game_epoch, self.bot_slot, int(gamestate.frame), action)
        self._controller_sender.send(self._controller, action, int(gamestate.frame))
        self._maybe_stock_steal(
            self._player_stock(gamestate, self._player_order[0]) == 0,
            gamestate,
        )

    def _local_player_port(self, gamestate: melee.GameState) -> int:
        local_port = getattr(gamestate, 'local_player_port', None)
        if local_port not in gamestate.players:
            matches = [
                port for port, player in gamestate.players.items()
                if player.connectCode == self._bot_code
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f'Could not identify bot {self._bot_code}: {matches}.')
            local_port = matches[0]
        return int(local_port)

    def _refresh_player_order(
        self,
        gamestate: melee.GameState,
        new_game: bool,
    ) -> None:
        try:
            local_port = self._local_player_port(gamestate)
        except RuntimeError:
            if self._player_order is None:
                raise
            return
        signature = (
            local_port,
            tuple(sorted(
                (int(port), int(player.team_id))
                for port, player in gamestate.players.items()
            )),
        )
        if (
            not new_game
            and self._player_order is not None
            and signature == self._team_signature
        ):
            return
        teammate = next((
            int(port) for port, player in gamestate.players.items()
            if int(port) != local_port
            and player.team_id == gamestate.players[local_port].team_id
        ), None)
        self._player_order = build_player_order(
            local_port,
            [int(port) for port in gamestate.players],
            teammate,
        )
        self._teammate_port = teammate
        self._team_signature = signature
        logging.info(
            'discordbot.player_order bot_slot=%s local_port=%s teammate_port=%s order=%s',
            self.bot_slot, local_port, teammate, self._player_order)

    @staticmethod
    def _player_stock(gamestate: melee.GameState, port: int) -> int:
        player = gamestate.players.get(port)
        return int(player.stock) if player is not None else 0

    def _is_game_over(self, gamestate: melee.GameState) -> bool:
        live_teams = {
            player.team_id for player in gamestate.players.values()
            if player.stock > 0
        }
        return len(live_teams) < 2 or int(gamestate.frame) >= 28799

    def _maybe_stock_steal(
        self,
        is_dead: bool,
        gamestate: melee.GameState,
    ) -> None:
        if self._pressed_start:
            self._controller.release_all()
            self._pressed_start = False
            if not is_dead:
                self._dead_frames = 0
            return
        if not is_dead:
            self._dead_frames = 0
            return

        self._dead_frames += 1
        teammate_has_stock = (
            self._teammate_port in gamestate.players
            and gamestate.players[self._teammate_port].stock > 1
        )
        if self._dead_frames >= 120 and teammate_has_stock:
            self._controller.release_all()
            self._controller.press_button(melee.Button.BUTTON_START)
            self._pressed_start = True
            logging.info(
                'discordbot.stock_steal bot_slot=%s teammate_port=%s',
                self.bot_slot, self._teammate_port)


RemoteDolphinWorker = ray.remote(
    num_cpus=1,
    num_gpus=0,
    max_concurrency=2,
)(DolphinWorker)
