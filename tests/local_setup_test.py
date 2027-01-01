"""Offline discovery tests with small file headers instead of real games."""
import configparser
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from slippi_ai import local_setup


def make_disc(path, *, game_id=b'GALE01', revision=2):
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open('wb') as f:
    if path.suffix == '.rvz':
      f.write(b'RVZ\x01')
      f.seek(0x58)
    if path.suffix == '.ciso':
      f.write(b'CISO')
      f.seek(0x8000)
    f.write(game_id + bytes([0, revision]) + bytes(20) + b'\xc2\x33\x9f\x3d')
  return str(path)


class LocalSetupTest(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.home = Path(tmp.name)
    self.launcher = self.home / 'Slippi Launcher'
    self.folder = self.launcher / 'netplay'
    self.folder.mkdir(parents=True)
    self.ini = self.folder / 'User/Config/Dolphin.ini'
    self.ini.parent.mkdir(parents=True)
    self.discs = self.home / 'Games with spaces'
    self.discs.mkdir()

  def detect(self, **saved):
    return local_setup.detect_paths(saved, home=self.home, roots=[self.home])

  def configure(self, iso):
    (self.launcher / 'Settings').write_text(json.dumps({'settings': {'isoPath': str(iso)}}))

  def test_read_version_marker_rather_than_an_unrelated_library_version(self):
    exe = self.folder / 'Slippi Dolphin.exe'
    exe.write_bytes(b'3.7.0\0Faster Melee - Slippi (3.6.4)\0')
    with self.assertRaisesRegex(ValueError, r'3\.6\.4.*3\.7\.0'):
      local_setup.dolphin_version(exe)
    for version in ['3.7.0', '3.10.0', '4.0.0']:
      exe.write_bytes(f'Faster Melee - Slippi ({version})'.encode())
      self.assertEqual(local_setup.dolphin_version(exe), version)
    exe.write_bytes(b'3.7.0')
    with self.assertRaisesRegex(ValueError, 'verify'):
      local_setup.dolphin_version(exe)

  def test_appimage_version_even_without_fuse(self):
    path = self.folder / 'Slippi.AppImage'
    with mock.patch.object(local_setup.subprocess, 'run') as probe:
      path.write_bytes(b'not executable')
      with self.assertRaises(ValueError):
        local_setup.dolphin_version(path)
      probe.assert_not_called()
      path.write_bytes(b'\x7fELF' + bytes(4) + b'AI\x02')

      def extract(args, cwd, **kwargs):
        self.assertEqual(args, [str(path), '--appimage-extract', 'usr/bin/dolphin-emu'])
        binary = Path(cwd) / 'squashfs-root' / args[-1]
        binary.parent.mkdir(parents=True)
        binary.write_bytes(f'Faster Melee - Slippi ({version})'.encode())

      probe.side_effect = extract
      version = '3.7.0'
      self.assertEqual(local_setup.dolphin_version(path), '3.7.0')
      self.assertFalse(Path(probe.call_args.kwargs['cwd']).exists())
      self.assertGreater(probe.call_args.kwargs['timeout'], 0)
      version = '3.6.4'
      with self.assertRaisesRegex(ValueError, 'Update'):
        local_setup.dolphin_version(path)

  def test_profile_overlay_preserves_controller_mapping_and_user_files(self):
    (self.folder / 'portable.txt').touch()
    source = self.ini.parent
    target = self.home / 'temporary'
    target.mkdir()
    self.ini.write_text(
        '[Core]\nAdapterRumble0=False\nAdapterRumble2=True\nGFXBackend=Vulkan\n'
        'SIDevice0=6\nSIDevice1=12\nEnableCheats=False\nBlockingPipes=False\n'
        'SlippiOnlineDelay=2\nSlippiSaveReplays=True\nSlippiSpectatorLocalPort=8\n'
        '[DSP]\nVolume=3\nBackend=Cubeb\n[Display]\nFullscreen=True\n'
        '[Interface]\nThemeName=100%\n[Movie]\nShowInputDisplay=True\n')
    (source / 'GFX.ini').write_text('[Settings]\nEFBScale=4\n')
    (source / 'Hotkeys.ini').write_text('[Hotkeys]\nfoo=bar\n')
    (source / 'GCPadNew.ini').write_text('old')
    before = {f: f.read_bytes() for f in source.iterdir()}
    self.assertEqual(local_setup.dolphin_config(self.folder / 'Slippi Dolphin.exe'), source)
    (target / 'GCPadNew.ini').write_text('pipes')
    for test_mode in [False, True]:
      ini = target / 'Dolphin.ini'
      ini.write_text(
          '[Core]\nSIDevice0=12\nSIDevice1=6\nGFXBackend=OGL\nEnableCheats=True\n'
          'SlippiSpectatorLocalPort=789\nBlockingPipes=True\nSlippiOnlineDelay=0\n'
          'SlippiSaveReplays=False\n[DSP]\nBackend=No audio output\n')
      local_setup.apply_preferences(source, target, mute=test_mode, force_graphics=test_mode)
      session = configparser.ConfigParser(interpolation=None)
      session.read(ini)
      core = session['Core']
      self.assertFalse(core.getboolean('AdapterRumble0'))
      self.assertTrue(core.getboolean('AdapterRumble2'))
      self.assertEqual(core['GFXBackend'], 'OGL' if test_mode else 'Vulkan')
      self.assertEqual(session['DSP']['Backend'], 'No audio output' if test_mode else 'Cubeb')
      self.assertEqual(session['DSP']['Volume'], '3')
      self.assertEqual(session['Interface']['ThemeName'], '100%')
      self.assertTrue(session['Display'].getboolean('Fullscreen'))
      self.assertTrue(session.getboolean('Movie', 'ShowInputDisplay'))
      self.assertEqual([core[k] for k in ('SIDevice0', 'SIDevice1', 'SlippiSpectatorLocalPort',
                                        'SlippiOnlineDelay')], ['12', '6', '789', '0'])
      self.assertTrue(core.getboolean('EnableCheats') and core.getboolean('BlockingPipes'))
      self.assertTrue(core.getboolean('SlippiSaveReplays'))
      for name in ('GFX.ini', 'Hotkeys.ini'):
        self.assertEqual((target / name).read_bytes(), before[source / name])
      self.assertEqual((target / 'GCPadNew.ini').read_text(), 'pipes')
      self.assertEqual({f: f.read_bytes() for f in source.iterdir()}, before)

  def test_profile_uses_replay_preferences_and_slippi_defaults(self):
    source = self.ini.parent
    target = self.home / 'session'
    target.mkdir()
    replay_dir = r'D:\Slippi Games\100% doubles\試合'
    for enabled in (True, False, None):
      with self.subTest(save=enabled):
        if enabled is not None:
          self.ini.write_text(
              f'[Core]\nSlippiSaveReplays={enabled}\nSlippiReplayDir={replay_dir}\n'
              f'SlippiReplayMonthFolders={enabled}\nCPUThread=False\n'
              f'[Slippi]\nSaveReplays={enabled}\nReplayDir={replay_dir}\n'
              f'ReplayMonthFolders={enabled}\n'
              '[General]\nISOPaths=1\n[Input]\nBackgroundInput=False\n',
              encoding='utf-8-sig')
        else:
          self.ini.unlink()
        generated = target / 'Dolphin.ini'
        generated.write_text(
            f'[Core]\nSlippiSaveReplays={not enabled}\nSlippiReplayDir=stale\n'
            f'SlippiReplayMonthFolders={not enabled}\nEnableCheats=True\n'
            f'[Slippi]\nSaveReplays={not enabled}\nReplayDir=stale\n'
            f'ReplayMonthFolders={not enabled}\nSpectatorLocalPort=8123\n'
            '[Input]\nBackgroundInput=True\n')
        local_setup.apply_preferences(source, target, mute=False, force_graphics=False)
        session = configparser.ConfigParser(interpolation=None)
        session.read(generated, encoding='utf-8')
        self.assertTrue(session.getboolean('Input', 'BackgroundInput'))
        self.assertEqual(session.getint('Slippi', 'SpectatorLocalPort'), 8123)
        for section, prefix in [('Core', 'Slippi'), ('Slippi', '')]:
          for key in ['SaveReplays', 'ReplayMonthFolders']:
            self.assertIs(session.getboolean(section, prefix + key, fallback=None), enabled)
          self.assertEqual(session.get(section, prefix + 'ReplayDir', fallback=None),
                           None if enabled is None else replay_dir)
        if enabled is not None:
          self.assertFalse(session.getboolean('Core', 'CPUThread'))
          self.assertEqual(session.getint('General', 'ISOPaths'), 1)

  def test_never_writes_into_installed_profile(self):
    self.ini.write_text('[Core]\nAdapterRumble0=False\n')
    with self.assertRaisesRegex(ValueError, 'separate'):
      local_setup.apply_preferences(
          self.ini.parent, self.ini.parent, mute=False, force_graphics=False)
    self.assertEqual(self.ini.read_text(), '[Core]\nAdapterRumble0=False\n')


  def test_default_install_and_stale_overrides(self):
    if os.name == 'nt':
      exe = self.folder / 'Slippi Dolphin.exe'
      exe.write_bytes(b'MZ' + bytes(58) + b'\x40\0\0\0PE\0\0')
    else:
      exe = self.folder / 'Slippi_Online-x86_64.AppImage'
      exe.write_bytes(b'\x7fELF')
      exe.chmod(0o755)
    iso = make_disc(self.discs / 'renamed.gcm')
    self.configure(iso)
    self.assertEqual(self.detect(dolphin='missing', iso='gone'), (str(exe), iso))
    exe.write_text('broken')
    self.assertEqual(self.detect()[0], '')

  def test_exact_selection_takes_priority(self):
    chosen = make_disc(self.discs / 'alternate.iso')
    configured = make_disc(self.discs / 'default.iso')
    self.configure(configured)
    self.assertEqual(self.detect(iso=chosen)[1], chosen)

  def test_folder_uses_header_not_file_name(self):
    self.configure(self.discs)
    make_disc(self.discs / 'SSBM.iso', game_id=b'GXXX01')
    make_disc(self.discs / 'Melee.iso', revision=1)
    (self.discs / 'Melee USA.iso').write_bytes(b'GALE01')
    self.assertEqual(self.detect()[1], '')
    iso = make_disc(self.discs / 'other.ISO')
    self.assertEqual(self.detect()[1], iso)

  def test_numbered_dolphin_paths_follow_recursion_setting(self):
    (self.launcher / 'Settings').write_text('broken json')
    iso = make_disc(self.discs / 'nested' / 'Game.rvz')
    config = f'[General]\nISOPaths = 2\nISOPath0 = bad\nISOPath1 = "{self.discs}"\n'
    self.ini.write_text(config)
    self.assertEqual(self.detect()[1], '')
    self.ini.write_text(config + 'RecursiveISOPaths = True\n')
    self.assertEqual(self.detect()[1], iso)

  def test_user_config_without_launcher_or_numbered_paths(self):
    iso = make_disc(self.discs / 'Game.ciso')
    ini = self.home / 'SlippiOnline/Config/Dolphin.ini'
    ini.parent.mkdir(parents=True)
    for section, name in [('General', 'LastFilename'), ('Core', 'DefaultISO')]:
      ini.write_text(f'[{section}]\n{name} = {iso}\n')
      self.assertEqual(self.detect()[1], iso)


if __name__ == '__main__':
  unittest.main()
