"""Persistent JAX compilation cache shared by Slippi-AI entry points."""

import os
from pathlib import Path
import sys


def configure():
  # Keep the environment for subprocesses and update JAX if already imported.
  project_root = Path(__file__).resolve().parents[1]
  directory = os.environ.setdefault(
    'JAX_COMPILATION_CACHE_DIR', str(project_root / '.cache' / 'slippi-ai-jax')
  )
  jax = sys.modules.get('jax')
  if jax is not None:
    jax.config.update('jax_compilation_cache_dir', directory)
