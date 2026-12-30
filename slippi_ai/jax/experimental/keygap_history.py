"""Fit the frozen controller-only predictor for continuous Keygap."""

import argparse
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import pickle
import time
import tomllib

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from slippi_ai.action_space import custom_v1
from slippi_ai.jax import jax_utils

HISTORY = 18


def contexts(x, first):
  """Previous 18 inputs for each target in [first, length), batch first."""
  if first < HISTORY or first >= x.shape[1]:
    raise ValueError('Keygap requires 18 real context rows before the first target')
  indices = jnp.arange(first, x.shape[1])[:, None] + jnp.arange(-HISTORY, 0)
  return x[:, indices]


class History(nnx.Module):
  """No observations, character, names or position in the action chunk."""

  def __init__(self, rngs):
    nb, ns = custom_v1.Config.default().create_bucketer().axis_sizes
    self.buttons = nnx.Embed(nb, 32, rngs=rngs)
    self.sticks = nnx.Embed(ns, 32, rngs=rngs)
    self.mlp = jax_utils.MLP(
        rngs, HISTORY * 64, [256, 128], activation=nnx.gelu, activate_final=True)
    self.predict_buttons = nnx.Linear(128, nb, rngs=rngs)
    self.predict_stick = nnx.Linear(128 + 32, ns, rngs=rngs)

  def logits(self, action, first):
    # Match custom_v1's joint factorization. Only the stick head can see
    # the current button target, and neither can see the current stick.
    buttons = self.buttons(action.buttons)
    values = jnp.concatenate((buttons, self.sticks(action.main_stick)), axis=-1)
    history = contexts(values, first)
    hidden = self.mlp(history.reshape(*history.shape[:2], -1))
    stick_context = jnp.concatenate((hidden, buttons[:, first:]), axis=-1)
    return self.predict_buttons(hidden), self.predict_stick(stick_context)

  def nll(self, action, first):
    b, s = self.logits(action, first)
    ce = optax.softmax_cross_entropy_with_integer_labels
    return (ce(b, action.buttons[:, first:].astype(jnp.int32))
            + ce(s, action.main_stick[:, first:].astype(jnp.int32)))


def fit(run, output, batches):
  from slippi_ai import corpus_data, jax_cache, observations
  from slippi_ai.reward import RewardConfig
  jax_cache.configure()
  if run['embed']['controller'] != {'type': 'custom_v1'} or run['max_names']:
    raise ValueError('Expected the untagged custom_v1 baseline')
  first = run['policy']['delay'] + run['policy']['frame_skip']
  bucketer = custom_v1.Config.default().create_bucketer()
  model = History(nnx.Rngs(run['seed']))
  # Split the baseline batches into four updates of 128 independent windows.
  parts = 4
  schedule = optax.warmup_cosine_decay_schedule(0., 0.002, 100, batches * parts, 0.0002)
  optimizer = nnx.Optimizer(model, optax.adamw(schedule), wrt=nnx.Param)

  def measure(net, actions, valid):
    losses = net.nll(actions, first)
    return jnp.where(valid, losses, 0.).sum() / jnp.maximum(valid.sum(), 1)

  evaluate = nnx.jit(measure)

  @nnx.jit
  def update(net, opt, actions, valid):
    loss, grads = nnx.value_and_grad(measure)(net, actions, valid)
    opt.update(net, grads)
    return loss

  def take(src):
    batch, _ = next(src)
    frames = batch.frames
    return (bucketer.bucket(frames.state_action.action),
            frames.action_valid[:, first:])

  def source(test):
    return corpus_data.CorpusSource(
        run, {}, observations.config_from_checkpoint(run),
        asdict(RewardConfig(**run['learner']['reward'])), test=test)

  with closing(source(True)) as test:
    # A small fixed holdout for checking convergence only.
    probe = [take(test) for _ in range(8)]
  with closing(source(False)) as train:
    print('schedule', train.schedule_id, 'windows', train.draws, 'backend', jax.devices())
    start = time.monotonic()
    valid_count = 0
    samples = []
    for i in range(1, batches + 1):
      actions, mask = take(train)
      valid_count += int(mask.sum())
      for part in range(parts):
        lo = part * len(mask) // parts
        hi = (part + 1) * len(mask) // parts
        a = jax.tree.map(lambda x: x[lo:hi], actions)
        samples.append(update(model, optimizer, a, mask[lo:hi]))
      if i in (1, 16, 64, 128, batches) or i % 256 == 0:
        test_loss = float(np.mean([evaluate(model, a, m) for a, m in probe]))
        train_loss = float(np.mean(samples))
        samples.clear()
        print(f'updates={i*parts} valid={valid_count} train={train_loss:.6f} '
              f'holdout={test_loss:.6f} elapsed={time.monotonic()-start:.1f}s', flush=True)
        if not np.isfinite(test_loss + train_loss):
          raise ValueError('Non-finite history model loss')
    with output.open('xb') as f:
      pickle.dump(dict(params=jax_utils.get_module_state(model), schedule=train.schedule_id,
                       updates=int(optimizer.step[...]), valid=valid_count, holdout=test_loss), f)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('run', type=Path)
  parser.add_argument('output', type=Path)
  parser.add_argument('--batches', type=int, default=2048)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError(args.output)
  with args.run.open('rb') as f:
    fit(tomllib.load(f), args.output, args.batches)


if __name__ == '__main__':
  main()
