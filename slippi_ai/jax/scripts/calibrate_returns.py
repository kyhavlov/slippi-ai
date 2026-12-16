"""Calibrate a fixed live HAL return target on the training draw schedule."""

import argparse
from collections import defaultdict
from contextlib import closing
import copy
import dataclasses
import hashlib
import json
import sqlite3
import tomllib

import numpy as np

from slippi_ai import flag_utils, nametags, offline_returns
from slippi_ai.corpus_data import CorpusSource
from slippi_ai.jax import train_lib
from slippi_db.corpus import read_only


def return_distribution(values):
  values = np.asarray(values)
  finite = values[np.isfinite(values)]
  positive = finite[finite > 0]
  quantiles = (50, 90, 95, 99)

  def percentiles(samples):
    return (
      dict(
        zip(
          (f'p{q}' for q in quantiles), np.percentile(samples, quantiles, method='linear').tolist()
        )
      )
      if len(samples)
      else {}
    )

  return dict(
    windows=len(values),
    available=len(finite),
    positive=len(positive),
    zero=int((finite == 0).sum()),
    finite_percentiles=percentiles(finite),
    positive_percentiles=percentiles(positive),
  )


def calibrate(run, count=offline_returns.CALIBRATION_WINDOWS):
  if not run['policy'].get('offline_rl', {}).get('return_conditioning', False):
    raise ValueError('Enable policy.offline_rl.return_conditioning in the experiment config')
  # Calibration needs only the near labels. The draw order and action masks are unchanged.
  run = copy.deepcopy(run)
  run['policy']['offline_rl']['awr'] = False
  settings = dict(
    run,
    name_whitelist=','.join(run['name_whitelist']),
    dataset=dict(allowed_characters=','.join(run['dataset']['allowed_characters'])),
  )
  config = flag_utils.dataclass_from_dict(train_lib.Config, settings)
  name_map = nametags.create_name_map((), config.max_names, config.name_whitelist)
  values = []
  modes = {}
  by_mode = defaultdict(list)
  digest = hashlib.sha256()
  catalog = read_only(run['dataset']['catalog'])
  with (
    closing(sqlite3.connect(catalog, uri=True)) as db,
    closing(
      CorpusSource(
        run, name_map, config.observation, dataclasses.asdict(config.learner.reward), test=False
      )
    ) as source,
  ):
    while len(values) < count:
      batch, _ = next(source)
      near = batch.frames.offline_returns.near
      # Our scheduler admits partial clips. Use the last supervised prefix.
      valid = batch.frames.action_valid[:, config.policy.delay + config.policy.frame_skip :]
      valid = valid.reshape(near.shape + (config.policy.frame_skip,)).any(axis=-1)
      final = np.where(valid, np.arange(near.shape[1]), -1).max(axis=1)
      sample = near[np.arange(len(near)), final]
      n = min(len(sample), count - len(values))
      values.extend(sample[:n])
      execution = (
        batch.meta.start[:n] + (final[:n] + 1) * config.policy.frame_skip + config.policy.delay
      )
      for key, first_action, port, value in zip(
        batch.meta.info.meta.slp_md5[:n],
        execution,
        batch.meta.info.main_player_index[:n],
        sample[:n],
        strict=True,
      ):
        key = str(key)
        if key not in modes:
          (modes[key],) = db.execute('SELECT mode FROM recordings WHERE key=?', (key,)).fetchone()
        by_mode[modes[key]].append(value)
        row = key, int(first_action), int(port), float(value) if np.isfinite(value) else None
        digest.update(json.dumps(row, separators=(',', ':')).encode() + b'\n')
  overall = return_distribution(values)
  return dict(
    sha256=digest.hexdigest(),
    horizon_frames=offline_returns.HORIZON,
    action_delay_frames=config.policy.delay,
    overall=overall,
    by_mode={mode: return_distribution(samples) for mode, samples in sorted(by_mode.items())},
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--run', required=True, help='Arrow training TOML')
  args = parser.parse_args()
  with open(args.run, 'rb') as stream:
    run = tomllib.load(stream)
  print(json.dumps(calibrate(run), indent=2))


if __name__ == '__main__':
  main()
