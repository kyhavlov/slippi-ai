# Make sure not to import things unless we're the main module.
# This allows child processes to avoid importing JAX, which uses a lot of memory.
if __name__ == '__main__':
  __spec__ = None  # https://github.com/python/cpython/issues/87115

  import sys

  sys.stdout.reconfigure(line_buffering=True)
  sys.stderr.reconfigure(line_buffering=True)

  from absl import app
  import fancyflags as ff

  import wandb

  from slippi_ai import flag_utils, jax_cache
  from slippi_ai.jax.rl import run_lib

  CONFIG = ff.DEFINE_dict(
      'config',
      **flag_utils.get_flags_from_default(run_lib.DEFAULT_CONFIG))

  WANDB = ff.DEFINE_dict(
      'wandb',
      project=ff.String('slippi-ai'),
      mode=ff.Enum('disabled', ['online', 'offline', 'disabled']),
      group=ff.String('jax-rl'),
      name=ff.String(None),
      notes=ff.String(None),
      dir=ff.String(None, 'directory to save logs'),
      tags=ff.StringList([]),
  )

  def main(_):
    jax_cache.configure()
    config = run_lib.config_from_dict(CONFIG.value)

    wandb_kwargs = dict(WANDB.value)
    wandb.init(
        config=CONFIG.value,
        **wandb_kwargs,
    )
    wandb.config.update(CONFIG.value, allow_val_change=True)

    run_lib.run(config)

  app.run(main)
