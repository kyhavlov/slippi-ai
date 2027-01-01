"""Discover Slippi and Melee using the user's existing launcher and game list."""
import configparser
import json
import logging
import mmap
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def read_json(path):
  try:
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    return data if isinstance(data, dict) else {}
  except (OSError, ValueError):
    return {}


def is_dolphin(path):
  """Check the filename and executable format without launching candidate files."""
  name = path.name.lower()
  if ('slippi' not in name and 'dolphin' not in name) or any(
      part in name for part in ('launcher', 'playback', 'headless', 'slippidoubles')):
    return False
  try:
    if not path.is_file() or not os.access(path, os.X_OK):
      return False
    with path.open('rb') as stream:
      if os.name == 'nt':
        if path.suffix.lower() != '.exe' or stream.read(2) != b'MZ':
          return False
        stream.seek(0x3c)
        stream.seek(int.from_bytes(stream.read(4), 'little'))
        return stream.read(4) == b'PE\0\0'
      return stream.read(4) == b'\x7fELF'
  except (OSError, ValueError):
    return False


# The bots use the fighter-specific POST fields introduced in Slippi 3.7.0.
MIN_SLIPPI = (3, 7, 0)


def require_slippi(version):
  match = re.search(r'(?<![\d.])(\d+)\.(\d+)\.(\d+)(?![\d.])', version)
  minimum = '.'.join(map(str, MIN_SLIPPI))
  if not match:
    raise ValueError(f'Could not verify Slippi Dolphin. Select version {minimum} or newer.')
  if tuple(map(int, match.groups())) < MIN_SLIPPI:
    raise ValueError(f'Found Slippi Dolphin {match[0]}. Update to {minimum} or newer in Slippi Launcher.')
  return match[0]


def dolphin_version(path):
  """Read Slippi's build string. Only a selected AppImage needs a process."""
  if path.suffix.lower() == '.appimage':
    with path.open('rb') as file:
      header = file.read(11)
    if not header.startswith(b'\x7fELF') or header[8:] != b'AI\x02':
      raise ValueError('Select a Slippi Dolphin AppImage.')
    env = os.environ.copy()
    if getattr(sys, 'frozen', False):
      env['LD_LIBRARY_PATH'] = env.get('LD_LIBRARY_PATH_ORIG', '')
    # Read just the emulator (no FUSE, UI, or persistent AppImage extraction).
    with tempfile.TemporaryDirectory() as folder:
      binary = 'usr/bin/dolphin-emu'
      subprocess.run([str(path.absolute()), '--appimage-extract', binary], env=env,
                     cwd=folder, capture_output=True, timeout=12, check=True)
      return dolphin_version(Path(folder) / 'squashfs-root' / binary)
  # Windows console output varies with the parent process's console, especially
  # under a windowed build. Read the exact release marker without starting it.
  with path.open('rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
    match = re.search(rb'Faster Melee - Slippi \((\d+\.\d+\.\d+)[-+)]', data)
    return require_slippi(match[1].decode() if match else '')


def _windows_config(portable):
  """Follow Slippi Dolphin's non-portable user directory selection."""
  import ctypes
  import winreg

  def setting(name):
    try:
      with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Dolphin Emulator') as key:
        return winreg.QueryValueEx(key, name)[0]
    except FileNotFoundError:
      return None

  if setting('LocalUserConfig'):
    return portable
  custom = setting('UserConfigPath')
  if custom:
    return Path(custom) / 'Config'
  # The user's Documents folder may have been redirected, e.g. to OneDrive.
  documents = ctypes.create_unicode_buffer(260)
  if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, documents) == 0:
    return Path(documents.value) / 'Dolphin Emulator/Config'
  return portable


def dolphin_config(path):
  """Resolve against the original executable, even when running an unpacked AppImage."""
  portable = path.parent / 'User' / 'Config'
  if (path.parent / 'portable.txt').exists():
    return portable
  if os.name == 'nt':
    return _windows_config(portable)
  if (portable / 'Dolphin.ini').is_file():
    return portable
  root = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config'))
  for name in ('SlippiOnline', 'slippi-dolphin'):
    folder = root / name / 'Config'
    if (folder / 'Dolphin.ini').is_file():
      return folder
  return root / 'SlippiOnline/Config'


def apply_preferences(source, destination, *, mute, force_graphics):
  """Use the installed config with just the launcher overrides, in libmelee's -u folder."""
  if source.resolve() == destination.resolve():
    raise ValueError('Expected a separate temporary Dolphin profile')

  # libmelee's copy_home_directory also copies accounts, logs and saves, then
  # rewrites replay and display settings. Instead start from the installed INIs
  # after libmelee has finished configuring the four controller pipes.
  config = configparser.ConfigParser(interpolation=None, strict=False, delimiters=('=',))
  installed = source / 'Dolphin.ini'
  if installed.is_file():
    with installed.open(encoding='utf-8-sig') as file:
      config.read_file(file)
  else:
    logging.info('No installed Dolphin.ini found. Using Dolphin defaults.')
  for path in source.glob('*.ini'):
    if path.name.lower() not in ('dolphin.ini', 'gcpadnew.ini') and path.is_file():
      shutil.copyfile(path, destination / path.name)

  target = destination / 'Dolphin.ini'
  generated = configparser.ConfigParser(interpolation=None)
  with target.open(encoding='utf-8') as file:
    generated.read_file(file)
  overrides = {
      'Core': ['EnableCheats', 'BlockingPipes', 'SlippiEnableSpectator',
               'SlippiSpectatorLocalPort', 'SlippiOnlineDelay',
               'SIDevice0', 'SIDevice1', 'SIDevice2', 'SIDevice3'],
      'Input': ['BackgroundInput'],
      'Slippi': ['BlockingPipes', 'EnableSpectator', 'SpectatorLocalPort', 'OnlineDelay'],
  }
  if force_graphics:
    overrides['Core'].append('GFXBackend')
  if mute:
    overrides['DSP'] = ['Backend']
  for section, keys in overrides.items():
    for key in keys:
      if generated.has_option(section, key):
        if not config.has_section(section):
          config.add_section(section)
        config[section][key] = generated[section][key]
  if mute:
    config['Core']['SlippiJukeboxEnabled'] = 'False'
  with target.open('w', encoding='utf-8') as file:
    config.write(file)
  logging.info('Slippi session settings: save replays=%s, monthly folders=%s',
               config.get('Core', 'SlippiSaveReplays', fallback='default'),
               config.get('Core', 'SlippiReplayMonthFolders', fallback='default'))


DISC_TYPES = ('.iso', '.gcm', '.rvz', '.ciso')


def is_melee(path):
  """Read the GameCube disc header for NTSC 1.02 (libmelee's GALE01r2.ini)."""
  try:
    if path.suffix.lower() not in DISC_TYPES or not path.is_file():
      return False
    with path.open('rb') as f:
      # Dolphin DiscIO stores the original disc header after each container header.
      magic = f.read(4)
      offset = {b'RVZ\x01': 0x48 + 16, b'CISO': 0x8000}.get(magic, 0)
      f.seek(offset)
      header = f.read(32)
    return header[:8] == b'GALE01\x00\x02' and header[28:] == b'\xc2\x33\x9f\x3d'
  except (OSError, ValueError):
    return False


def _disc_paths(ini):
  parser = configparser.ConfigParser(interpolation=None, strict=False)
  try:
    with ini.open(encoding='utf-8-sig') as f:
      parser.read_file(f)
  except (OSError, ValueError, configparser.Error):
    return
  general = parser['General'] if 'General' in parser else {}
  recursive = general.get('recursiveisopaths', '').lower() in ('true', '1', 'yes')
  for name in (parser.get('Core', 'DefaultISO', fallback=''), general.get('lastfilename', '')):
    if name:
      yield name, False
  for key, name in general.items():
    if key.startswith('isopath') and key[7:].isdigit() and name:
      yield name, recursive


def _find_disc(candidates):
  folders = {}
  for name, recursive in candidates:
    if not isinstance(name, str) or not name.strip():
      continue
    try:
      path = Path(name.strip().strip('"')).expanduser()
      if is_melee(path):
        return str(path)
      if path.is_absolute() and path != path.parent and path.is_dir():
        folders[path] = recursive or folders.get(path, False)
    except (OSError, ValueError, RuntimeError):
      continue

  # Only search configured directories. A file explicitly selected above wins.
  for directory, recursive in folders.items():
    for folder, subdirs, names in os.walk(directory):
      for name in sorted(names):
        candidate = Path(folder, name)
        if is_melee(candidate):
          return str(candidate)
      if not recursive:
        break
      subdirs.sort()
  return ''


def detect_paths(saved, *, home=None, roots=None):
  home = home or Path.home()
  if roots is None:
    if os.name == 'nt':
      roots = [Path(os.environ.get(var, home / 'AppData' / folder))
               for var, folder in [('APPDATA', 'Roaming'), ('LOCALAPPDATA', 'Local')]]
    else:
      roots = [Path(os.environ.get('XDG_CONFIG_HOME', home / '.config')),
               Path(os.environ.get('XDG_DATA_HOME', home / '.local/share'))]
  launchers = [root / 'Slippi Launcher' for root in roots]
  filenames = (('Slippi Dolphin.exe', 'Slippi_Dolphin.exe') if os.name == 'nt' else
               ('Slippi_Online-x86_64.AppImage', 'Slippi_Online.AppImage', 'dolphin-emu'))
  programs = [Path(saved.get('dolphin') or '')]
  configs = []
  discs = [(saved.get('iso'), False)]
  for launcher in launchers:
    settings = read_json(launcher / 'Settings').get('settings')
    if isinstance(settings, dict):
      discs.append((settings.get('isoPath'), False))
    folder = launcher / 'netplay'
    programs.extend(folder / name for name in filenames)
    configs.append(folder / 'User/Config/Dolphin.ini')
  dolphin = next((p for p in programs if is_dolphin(p)), None)
  if dolphin:
    configs.insert(0, dolphin.parent / 'User/Config/Dolphin.ini')
  for root in roots:
    configs.extend(root / name / 'Config/Dolphin.ini'
                   for name in ('SlippiOnline', 'slippi-dolphin', 'dolphin-emu'))
  configs.append(home / 'Documents/Dolphin Emulator/Config/Dolphin.ini')
  for ini in dict.fromkeys(configs):
    discs.extend(_disc_paths(ini))
  return str(dolphin or ''), _find_disc(discs)
