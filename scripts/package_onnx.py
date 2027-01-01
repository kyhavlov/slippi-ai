"""Build a model-free, one-folder ZIP on the target OS with PyInstaller 6.

Run from a clean Python 3.11 environment with requirements-onnx.txt and
pyinstaller installed, after python setup.py build_ext --inplace.
"""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

import onnxruntime as ort


PACKAGE_NAME = f'PhillipDoubles-{platform.system()}'
DEFAULT_OUTPUT = Path('dist') / f'{PACKAGE_NAME}.zip'


def build(output=DEFAULT_OUTPUT, check_model=None, crt=None):
  root = Path(__file__).resolve().parents[1]
  with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    # PyInstaller otherwise recursively bundles the build machine's CUDA
    # toolkit (over a GB). Copy the Linux ORT plugins after dependency discovery.
    # On Windows keep the stock hook so that DirectML.dll is collected.
    if sys.platform == 'linux':
      (work / 'hook-onnxruntime.py').write_text('binaries = []\n')
    subprocess.run([
        sys.executable, '-m', 'PyInstaller', '--onedir', '--windowed', '--name', 'SlippiDoubles',
        '--paths', str(root), '--additional-hooks-dir', str(work),
        '--collect-data', 'melee', str(root / 'scripts/play_onnx.py'),
    ], cwd=work, check=True)
    app = (work / 'dist/SlippiDoubles').rename(work / 'dist' / PACKAGE_NAME)
    program = app / ('SlippiDoubles.exe' if os.name == 'nt' else 'SlippiDoubles')
    assets = app / '_internal/scripts'
    assets.mkdir(exist_ok=True)
    shutil.copyfile(root / 'scripts/stock_icons.png', assets / 'stock_icons.png')
    runtime = Path(ort.__file__).parent
    bundled = app / '_internal/onnxruntime'
    if sys.platform == 'linux':
      for lib in (runtime / 'capi').glob('libonnxruntime_providers_*.so'):
        if 'tensorrt' not in lib.name:
          shutil.copyfile(lib, bundled / 'capi' / lib.name)
    elif os.name == 'nt':
      # Include the app-local MSVC redistributables needed by ORT and dm-tree.
      if crt is None:
        raise ValueError('Pass --crt pointing at the x64 Microsoft.VC143.CRT redistributable directory')
      for lib in ('msvcp140', 'msvcp140_1', 'vcruntime140', 'vcruntime140_1'):
        shutil.copyfile(crt / (lib + '.dll'), app / '_internal' / (lib + '.dll'))
      if not (bundled / 'capi/DirectML.dll').exists():
        raise FileNotFoundError('Missing DirectML.dll')
    for notice in ('LICENSE', 'ThirdPartyNotices.txt'):
      shutil.copyfile(runtime / notice, bundled / notice)
    shutil.copyfile(root / 'LICENSE', app / 'LICENSE')
    if any(p.suffix.lower() in {'.onnx', '.pkl', '.safetensors'} for p in app.rglob('*')):
      raise ValueError('Refusing to package model weights')
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
      for path in sorted(app.rglob('*')):
        name = path.relative_to(app.parent).as_posix()
        if path.is_symlink():
          # Many desktop ZIP extractors unpack symlinks as short text files.
          # Those shadow the real libraries on the bootloader's search path.
          target = path.resolve(strict=True)
          if os.path.isabs(os.readlink(path)) or not target.is_relative_to(app) or not target.is_file():
            raise ValueError(f'Invalid library link: {name}')
          internal = app / '_internal'
          if (path.parent == internal and path.name == target.name
              and target.parent in (internal / 'pyarrow', internal / 'numpy.libs')):
            # These wheels already locate their own libraries via $ORIGIN.
            continue
          path = target  # Materialize any other required alias as a regular file.
        if path.is_file():
          archive.write(path, name)

    # Test what a plain ZIP reader actually installs, including native imports.
    unpacked = work / 'unpacked'
    with zipfile.ZipFile(output) as archive:
      archive.extractall(unpacked)
    installed = unpacked / app.name / program.name
    if os.name != 'nt':
      installed.chmod(0o755)
    args = ['--help'] if check_model is None else ['--check', '--device', 'cpu',
                                                   '--model', check_model.resolve()]
    subprocess.run([installed, *args], cwd=work, check=True)
    print(f'Wrote {output} ({output.stat().st_size / 2**20:.1f} MiB)')


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('output', nargs='?', type=Path, default=DEFAULT_OUTPUT,
                      help='ZIP output path (default: %(default)s)')
  parser.add_argument('--check-model', type=Path, help='External ONNX model for the smoke test only')
  parser.add_argument('--crt', type=Path, help='Windows x64 MSVC redistributable folder')
  args = parser.parse_args()
  build(args.output, args.check_model, args.crt)
