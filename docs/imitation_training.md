# JAX imitation training

The policy-only and policy-plus-critic entrypoints share one training loop.
`python -m slippi_ai.jax.scripts.train` trains the policy and separate shaped
critic; `slippi_ai.jax.train_policy` and `slippi_ai.jax.train_vf` also expose
the policy-only and standalone critic trainers.

Run workloads on training-host from `/mnt/nvme-data/slippi-ai` with `.venv`,
the Discord-priority wrapper, and JAX preallocation disabled. Choose training
settings explicitly for the experiment. The historical
[v22 recipe](archive/imitation_v22.md) records that run's settings and changes.

## Arrow training

With the current MSL Python package and native reward library available, run
from the Slippi-AI checkout:

```bash
python scripts/with_discord_priority.py -- \
  python -m slippi_ai.jax.scripts.train --run=path/to/run.toml
```

Keep individual run configs in the ignored `runs/imitation/` directory and
save the launch config next to the run's checkpoints. The TOML sets the corpus
mix, model, reward, and runtime. See
[Training corpus](corpus.md) for the matching sampler preview. The critic
uses discounted recorded returns for known match results and bootstraps
unfinished recordings and standalone demos from their last available state.

## Legacy dataset selection and dry run

Preprocessing retains the complete eligible catalog. IL reads its SQLite
records and applies `config.dataset.allowed_characters`,
`config.dataset.singles_blacklist`, and `config.dataset.doubles_whitelist`.
Old export selections and perspective masks do not constrain SQLite IL.
Legacy JSON cannot recover games absent from its snapshot.

Before training, inspect the actual inclusion, whole-game split, and production
sampler without initializing a model, W&B, or loader workers:

```bash
source .venv/bin/activate
export PYTHONPATH=.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/with_discord_priority.py -- \
  python -m slippi_ai.jax.scripts.train \
  --config.dataset.data_dir=data/pretraining_20260909/Parsed \
  --config.dataset.meta_path=data/pretraining_20260909/metadata.sqlite \
  --config.dataset.singles_blacklist=scripts/singles_blacklist.txt \
  --config.dataset.doubles_whitelist=scripts/doubles_whitelist.txt \
  --dry_run=True --data_report=reports/dataset_report.json
```

Add the same character and balancing flags intended for training. The report
includes game, perspective and permutation counts, coverage, file hashes,
expected replay-selection shares, and sampled shares. Replay selection balance
does not guarantee equal frame exposure when games have different lengths.
See [SQLite metadata](sqlite_metadata.md) for catalog details.

## Training and resume semantics

- Arrow windows reset the recurrent state at their start. Workers receive
  window requests from the sampler. The legacy loader keeps fixed recurrent
  batch positions and feeds workers individual replay tasks.
- Checkpoints save the name map, observation configuration, model/optimizer
  state and counted updates. Arrow training resumes from the saved window
  position when the schedule matches. A changed schedule starts a new
  epoch. The legacy loader restarts its replay streams on resume.
- `config.runtime.save_interval` controls periodic atomic `latest.pkl` saves.
  `save_every_n_steps` retains numbered checkpoints; `eval_every_n` selects an
  update-based evaluation cadence. `best.pkl` is selected by NLL over valid controller targets.
- `learner.bf16` and `learner.value_bf16` enable BF16 compute for the policy
  and critic respectively. Master weights and optimizer state stay FP32.
- `config.learner.lr_decay.steps` and `.alpha` configure IL cosine decay and
  its final LR fraction. Policy and critic follow the shared schedule.
- `weight_decay` applies to matrix parameters in both IL optimizers.
  `cautious_weight_decay=True` selects decay using Adam's update direction;
  one-dimensional biases and normalization parameters are excluded.

The retired SGU architectures and experiment-only IL microbatching are archived.
Their source snapshots and reproduction notes are recorded in
[retired experiments](archive/retired_experiments.md); they are not supported
training options in the maintained application.

## Observations and auxiliary outcomes

Observation version 1 masks the first four physical observation frames of
tech/missed-tech, subsequent getup, and ledge options on other player slots,
including present Nana. Self-state and controller targets stay intact.
Unversioned older checkpoints retain their original unfiltered behavior.
Replay, simulator, Dolphin and Discord inference use the same transformation;
actor and teacher observation configurations must match for native JAX RL.

`config.policy.win_probability=True` adds IL outcome supervision. Its
`config.learner.win_loss_weight` defaults to 1 and
`win_trunk_gradient_scale` defaults to 0. Unknown outcomes contribute no win
loss and remain valid action-imitation examples. Outcome labels are separate
from model inputs and use observation time. Reported win metrics distinguish
resolved-label loss from coverage; see [win prediction](win_probability.md).

When starting RL from IL, only policy and critic parameters transfer; RL starts
fresh optimizers. An RL resume restores its own optimizer state. The retired
RL frame-based LR schedule is separate from the retained IL cosine schedule.
