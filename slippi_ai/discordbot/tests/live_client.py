"""Real online human-side client for the Discordbot integration suite."""

import argparse
import json
from pathlib import Path
import signal
import sys
import time
import unicodedata

import melee

from slippi_ai import dolphin as dolphin_lib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('request', type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    output = args.request.with_suffix('.events.jsonl')

    def emit(event, **fields):
        with output.open('a') as stream:
            stream.write(json.dumps(dict(event=event, **fields)) + '\n')

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    expected = {}
    for spec in request['bots']:
        code = json.loads(Path(spec['account_path']).read_text())['connectCode']
        expected[unicodedata.normalize('NFKC', code)] = spec
    dolphin = dolphin_lib.Dolphin(
        path=request['dolphin'], iso=request['iso'],
        players={1: dolphin_lib.AI(melee.Character.FOX)},
        online_delay=3, blocking_input=True, console_timeout=10,
        headless=True, custom_headless=True, render=False, disable_audio=True,
        save_replays=False, infinite_time=False,
        teams_connect_code=request['connect_code'],
        user_json_path=request['client_account'], desired_teams={1: 1},
        force_lan_ip=request['force_lan_ip'],
    )
    # Observe real calls and real packets without replacing any transport,
    # Console, menu, or controller method. On a fast LAN an already queued menu
    # packet can otherwise conceal the old input/packet deadlock indefinitely.
    dispatch_code = dolphin.console._slippstream.dispatch.__func__.__code__
    step_code = dolphin.console.step.__func__.__code__
    pending_boundary = False

    def observe_boundary(frame, event, value):
        nonlocal pending_boundary
        if frame.f_code is dispatch_code:
            if event == 'call' and pending_boundary:
                raise AssertionError('Console read another packet after end_game before returning control for input flush')
            if event == 'return' and isinstance(value, dict) and value.get('type') == 'end_game':
                pending_boundary = True
        elif frame.f_code is step_code and event == 'return' and pending_boundary:
            if value is None or not dolphin_lib.is_menu_state(value):
                raise AssertionError('Real end_game packet did not produce a non-game boundary')
            pending_boundary = False
            emit('end_game_boundary', game=game)
            sys.setprofile(None)

    controller = dolphin.controllers[1]
    game = 0
    verified = set()
    ended = set()
    previous_menu = True
    reported_menus = set()
    last_stocks = None
    lras_release = False
    try:
        for state in dolphin.iter_gamestates(skip_menu_frames=False):
            menu = dolphin_lib.is_menu_state(state)
            if menu:
                if not previous_menu and game not in reported_menus:
                    emit('menu_after_game', game=game, client_stocks=last_stocks)
                    reported_menus.add(game)
                previous_menu = True
                continue
            if state.frame == -123:
                game += 1
            previous_menu = False
            local = state.players.get(state.local_player_port)
            if local is not None:
                last_stocks = int(local.stock)
                if request['ending'] == 'stocks' and local.stock == 1:
                    sys.setprofile(observe_boundary)
            if game not in verified and state.frame >= 0:
                actual = []
                for port, player in state.players.items():
                    code = unicodedata.normalize('NFKC', player.connectCode)
                    spec = expected.get(code)
                    if spec is None:
                        continue
                    observed = dict(bot_slot=spec['bot_slot'], port=int(port),
                                    character=player.character.name, team=int(player.team_id))
                    if (observed['character'], observed['team']) != (spec['character'], spec['team']):
                        raise AssertionError(f'Wrong in-game selection: {observed}; requested {spec["character"]}/{spec["team"]}')
                    actual.append(observed)
                if len(actual) != len(expected):
                    raise AssertionError(f'Expected {len(expected)} bots, observed {actual}')
                if local is None or local.character != melee.Character.FOX or local.team_id != 1:
                    raise AssertionError('Human-side client did not enter as blue Fox')
                if len(state.players) != len(expected) + 1:
                    raise AssertionError(f'Unexpected player count: {len(state.players)}')
                emit('game_verified', game=game, frame=int(state.frame), bots=actual)
                verified.add(game)
            controller.release_all()
            if lras_release:
                lras_release = False
            elif request['ending'] == 'stocks':
                controller.tilt_analog(melee.Button.BUTTON_MAIN, 1, .5)
                # Add real network timing variation at the final-stock boundary.
                if local is not None and local.stock == 1 and state.frame % 3 == 0:
                    time.sleep(.055)
            if request['ending'] == 'lras' and game not in ended and state.frame >= 240:
                if args.request.with_suffix(f'.end-{game}').exists():
                    for button in (melee.Button.BUTTON_L, melee.Button.BUTTON_R,
                                   melee.Button.BUTTON_A, melee.Button.BUTTON_START):
                        controller.press_button(button)
                    ended.add(game)
                    lras_release = True
                    emit('lras', game=game, frame=int(state.frame))
    finally:
        sys.setprofile(None)
        dolphin.stop()


if __name__ == '__main__':
    main()
