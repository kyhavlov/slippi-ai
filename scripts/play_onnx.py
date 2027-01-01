"""Play offline doubles with any mix of GameCube adapter ports and bots."""
import argparse
import logging
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import sys


def build_seats(args, status=logging.info):
  import melee
  from scripts import eval_doubles
  from slippi_ai import dolphin
  from slippi_ai.controller_lib import ControllerSender

  ports = tuple(name.lower() for name in args.ports)
  if len(ports) != 4:
    raise ValueError('Choose a human or a character for each of four ports.')
  bots = [port for port, name in enumerate(ports, 1) if name != 'human']
  if not bots:
    return {port: dolphin.Human() for port in range(1, 5)}, [], 'GameCube adapter'
  if not args.model.is_file():
    raise FileNotFoundError(f'Choose an ONNX model. File not found: {args.model}')

  from slippi_ai import onnx_policy
  status('Loading model…')
  model = onnx_policy.session(args.model, args.device, args.threads)
  config = onnx_policy.model_config(model)
  unsupported = [ports[p - 1] for p in bots if ports[p - 1] not in config['characters']]
  if unsupported:
    raise ValueError(f'Choose from {", ".join(config["characters"])}')
  players = {p: dolphin.Human() if name == 'human' else dolphin.AI(melee.Character[name.upper()])
             for p, name in enumerate(ports, 1)}

  # One shared graph. Each group owns its history, attention, RNG and delay queue.
  groups = []
  width = onnx_policy.Agent.width
  for start in range(0, len(bots), width):
    seats = tuple(bots[start:start + width])
    seed = None if args.seed is None else args.seed + start
    agent = onnx_policy.Agent(args.model, seed=seed, runtime=model)
    groups.append(dict(
        ports=seats, agent=agent, queue=eval_doubles._QueuedInference(agent),
        batch_size=width, legacy_observation_compat=False,
        senders={p: ControllerSender.from_checkpoint(config, port=p) for p in seats}))
  provider = model.get_providers()[0].replace('ExecutionProvider', '').replace('Dml', 'DirectML')
  return players, groups, provider


def play(args, status=logging.info, connected=None, session=None):
  # Delay native imports until after freeze_support and GUI setup.
  from melee.slippstream import EnetDisconnected
  from slippi_ai import local_setup
  from slippi_ai.local_session import LocalSession
  from scripts import eval_doubles

  if not args.check:
    for path in (args.dolphin, args.iso):
      if not path or not path.is_file():
        raise ValueError(f'Please check the Slippi and Melee paths. Missing file: {path}')
  players, groups, provider = build_seats(args, status)
  if args.check:
    status(f'Ready for offline doubles on {provider}: {", ".join(args.ports)}')
    return

  if session is None:
    session = LocalSession()
  if session.stopped.is_set():
    raise InterruptedError()
  status(f'{provider}  ·  Starting Slippi Dolphin…')
  with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    sock.bind(('', 0))
    port = sock.getsockname()[1]
  options = dict(slippi_port=port, path=str(args.dolphin.resolve()), iso=str(args.iso.resolve()),
                 blocking_input=True, render=True, infinite_time=False,
                 local_session=session, local_config=local_setup.dolphin_config(args.dolphin),
                 # A paused game can go indefinitely without sending frames.
                 console_timeout=None,
                 disable_audio=os.environ.get('SLIPPI_DOUBLES_NO_AUDIO') == '1')
  frozen = getattr(sys, 'frozen', False)
  if frozen and sys.platform == 'linux':
    # libmelee also runs --version before launching the actual emulator.
    bundle_path = os.environ.get('LD_LIBRARY_PATH')
    os.environ['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH_ORIG', '')
  if os.name == 'nt':
    import ctypes
    if hasattr(ctypes.windll.ntdll, 'wine_get_version'):
      # Avoid the unsupported D3D11 renderer on Wine's virtual display.
      options['gfx_backend'] = 'OGL'
    if frozen:
      ctypes.windll.kernel32.SetDllDirectoryW(None)

  def on_ready():
    if connected:
      connected(provider)

  def start():
    eval_doubles.run_fused(players, groups, options, on_ready=on_ready, monitor_delivery=True,
                            team_colors=getattr(args, 'team_colors', (0, 1)))

  try:
    try:
      start()
    except ValueError as exc:
      if (sys.platform != 'linux' or args.dolphin.suffix.lower() != '.appimage'
          or 'cannot mount appimage' not in str(exc).lower()):
        raise
      # A system without FUSE can run the same AppImage unpacked.
      status('Opening Slippi without FUSE…')
      logging.info('FUSE unavailable, extracting the selected AppImage')
      with tempfile.TemporaryDirectory(prefix='slippi-doubles-') as folder:
        subprocess.run([options['path'], '--appimage-extract'], cwd=folder,
                       check=True, stdout=subprocess.DEVNULL)
        options['path'] = str(Path(folder) / 'squashfs-root' / 'AppRun')
        start()
  except EnetDisconnected:
    logging.info('Dolphin disconnected')
  except InterruptedError:
    if not session.stopped.is_set():
      raise
  finally:
    if frozen and os.name == 'nt':
      ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS)
    if frozen and sys.platform == 'linux':
      if bundle_path is None:
        os.environ.pop('LD_LIBRARY_PATH', None)
      else:
        os.environ['LD_LIBRARY_PATH'] = bundle_path


def main():
  base = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path.cwd()
  if len(sys.argv) == 1:
    from scripts.doubles_gui import launch
    launch(base, play)
    return
  parser = argparse.ArgumentParser(description=__doc__)
  models = parser.add_mutually_exclusive_group()
  models.add_argument('--model', type=Path, help='Path to an ONNX model file')
  models.add_argument('--download', metavar='MODEL_ID',
                      help='Download or reuse a verified model')
  parser.add_argument('--check', action='store_true', help='Test inference without Dolphin')
  parser.add_argument('dolphin', type=Path, nargs='?')
  parser.add_argument('iso', type=Path, nargs='?')
  parser.add_argument('--ports', nargs=4, metavar=('P1', 'P2', 'P3', 'P4'),
                      help='Four controller assignments in port order, each human or a character')
  parser.add_argument('--opponents', nargs=2, default=['fox', 'sheik'])
  parser.add_argument('--teammate', default='sheik')
  parser.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'directml'), default='auto')
  parser.add_argument('--threads', type=int, default=2)
  parser.add_argument('--seed', type=int)
  args = parser.parse_args()
  if args.threads < 1:
    parser.error('--threads must be positive')
  if not args.check and (not args.dolphin or not args.iso):
    parser.error('Supply a Slippi Dolphin executable and Melee ISO')
  logging.basicConfig(level=logging.INFO)
  if args.ports is None:
    args.ports = ['human', *args.opponents, args.teammate]
  if args.download and any(p.lower() != 'human' for p in args.ports):
    from slippi_ai.local_models import cached_catalog, fetch, refresh_catalog
    directory = base / 'models'
    try:
      catalog = refresh_catalog(directory)
    except (OSError, ValueError):
      catalog = cached_catalog(directory)
    if args.download not in catalog:
      parser.error(f'Unknown model ID. Available models: {", ".join(catalog) or "none"}')
    args.model = fetch(catalog[args.download], directory)
  elif not args.model:
    args.model = base / 'model.onnx'
  play(args)


if __name__ == '__main__':
  # A Windows GUI build has no stderr. Give the spawned receiver a place
  # to report failures before multiprocessing tries to print a traceback.
  if sys.stderr is None and getattr(sys, 'frozen', False):
    try:
      sys.stderr = (Path(sys.executable).parent / 'native.log').open('a', encoding='utf-8')
    except OSError:
      sys.stderr = open(os.devnull, 'w')
  # libmelee spawns a receiver. Dispatch it before importing Tk or loading a model.
  multiprocessing.freeze_support()
  main()
