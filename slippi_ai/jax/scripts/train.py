"""Train a model using imitation learning - JAX version."""

from pathlib import Path

from absl import app, flags
import fancyflags as ff

import wandb

from slippi_ai import flag_utils
from slippi_ai.jax import train_lib


CONFIG = ff.DEFINE_dict(
    'config', **flag_utils.get_flags_from_dataclass(train_lib.Config))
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

def main(_):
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
