"""Train a model using imitation learning - JAX version."""

import os
from pathlib import Path
import tomllib

import jax

from absl import app, flags
import fancyflags as ff

import wandb

from slippi_ai import flag_utils, jax_cache
from slippi_ai.jax import train_lib


CONFIG = ff.DEFINE_dict(
    'config', **flag_utils.get_flags_from_dataclass(train_lib.Config))
RUN = flags.DEFINE_string('run', None, 'TOML run configuration for Arrow corpus training.')
DRY_RUN = flags.DEFINE_bool('dry_run', False, 'Report dataset inclusion and sampling without training.')
DATA_REPORT = flags.DEFINE_string('data_report', None, 'JSON output path for the dry-run report.')

# passed to wandb.init
WANDB = ff.DEFINE_dict(
    'wandb',
    project=ff.String('slippi-ai'),
    mode=ff.Enum('disabled', ['online', 'offline', 'disabled']),
    group=ff.String('imitation-jax'),
    name=ff.String(None),
    notes=ff.String(None),
    dir=ff.String(None, 'directory to save logs'),
)

def train_corpus(path):
  with open(path, 'rb') as stream:
    run = tomllib.load(stream)
  device = run['device']
  jax.config.update('jax_platforms', device['platform'])
  os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = str(device['preallocate']).lower()
  os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = str(device['memory_fraction'])
  settings = dict(run, name_whitelist=','.join(run['name_whitelist']),
                  dataset=dict(allowed_characters=','.join(run['dataset']['allowed_characters'])))
  config = flag_utils.dataclass_from_dict(train_lib.Config, settings)
  wandb.init(config=run, name=config.tag, **run['wandb'])
  train_lib.train(config, corpus_run=run)


def main(_):
  jax_cache.configure()
  if RUN.value:
    if DRY_RUN.value:
      raise app.UsageError('Use python -m slippi_db.corpus_epoch to preview an Arrow run.')
    train_corpus(RUN.value)
    return

  config = flag_utils.dataclass_from_dict(train_lib.Config, CONFIG.value)

  if DRY_RUN.value:
    from slippi_ai import dataset_report
    directory = config.expt_dir or str(Path(config.expt_root) / (config.tag or 'dataset-dry-run'))
    dataset_report.run(config.dataset, config.data,
                       DATA_REPORT.value or str(Path(directory) / 'dataset_report.json'))
    return

  wandb_kwargs = dict(WANDB.value)
  if config.tag:
    wandb_kwargs['name'] = config.tag
  wandb.init(
      config=CONFIG.value,
      **wandb_kwargs,
  )
  train_lib.train(config)

if __name__ == '__main__':
  # https://github.com/python/cpython/issues/87115
  __spec__ = None
  app.run(main)
