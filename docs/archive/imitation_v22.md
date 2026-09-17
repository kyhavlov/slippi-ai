# Imitation v22 — small JAX baseline

Historical record: settings and status below are dated observations. For current operation, see the [experiment index](../experiment_journal.md) and [imitation training](../imitation_training.md).

Configured September 9, 2026 by copying `scripts/imitation_doubles_v21.sh` to
[`scripts/imitation_doubles_v22.sh`](../../scripts/imitation_doubles_v22.sh).
The revised baseline uses tag `doubles_delay_21_v22_cwd` on training-host in tmux
`imitation-v22`, W&B run `porneiuo`.
It restarted at 00:13 UTC on September 10 from scratch with a 512-wide critic and cautious
weight decay on both networks. The earlier 768-wide-critic run
`slippi-ai/q3r8vyk3` and its `doubles_delay_21_v22` checkpoints
are retained for comparison; see the experiment journal.

## Settings

| Setting | v22 |
| --- | --- |
| Dataset | `data/pretraining_20260909/Parsed` and `metadata.sqlite` on training-host |
| Controlled characters | Fox, Falco, Sheik, Marth; opponents unrestricted |
| Policy | `tx_like`, 512 × 3, feed-forward multiplier 2 |
| Separate shaped critic | `tx_like`, 512 × 1, feed-forward multiplier 2 |
| Precision | BF16 policy compute; FP32 critic, master weights, and optimizer state |
| Weight decay | Cautious decay, `1e-3` on matrix parameters of policy and critic; vectors/scalars excluded |
| Batch / supervised unroll | 1024 / 80 |
| Policy and critic LR | `2e-4`, cosine to `5e-5` over 500,000 updates, then constant; shortened from 1M on September 10 |
| Delay | 21 frames |
| Observation masking | Version 1: four physical startup frames for tech, missed-tech getup, and ledge options |
| Actor win head | Enabled; loss weight 1, trunk gradient scale 0.001 since update 104767; direct state inputs since 148180 |
| Name embeddings | `Master Player,Cody,Dragunov,Darkatma,Ralph` |
| Replay inclusion | Doubles: `scripts/doubles_whitelist.txt`; singles: `scripts/singles_blacklist.txt` |
| Sampling | 50/50 singles/doubles; character balance ratio 1.0 within each mode |
| Split | Whole-replay split, seed 53465365; test ratio 0.1; perspective swapping enabled |
| Loader | Eight processes, prefetch buffer 2, one worker per process |
| Opponent pooling | v21's process-set pooling, k=256, for policy and critic |
| Controller | v21's autoregressive head, depth 2, residual size 128, axis spacing 32 |
| Other embeddings | v21's item MLP 128/32, Randall XY, corrected jumps-left, Nana disabled |
| Evaluation | At step 0 and every 5,000 updates, at most 200 evaluation batches |
| Checkpoints | Latest every 600 seconds; numbered every 100,000 steps; best by evaluated action NLL |
| Runtime cap | 14 days, independently of the annealing horizon |

The name whitelist defines distinct conditioning embeddings, including existing
aliases. Other names use the unknown-name code; their eligible replays remain
in training if permitted by the separate inclusion files. It is not a replay
inclusion filter. The doubles file admits only matching main-player
perspectives; an admitted player's teammates/opponents do not become targets
unless they independently qualify. Both modes also apply the four-character
filter. Singles exclude only identities in their blacklist, in addition to
existing dataset-quality and character requirements.

Only IL loading applies these inclusion files; preprocessing has no player filters. Known name/connect
code aliases and fullwidth hash signs are normalized. Connect codes take
precedence over display names, with the established offline-name fallbacks.
The loader's hard-coded name bans have been removed. The singles blacklist
contains `Platinum Player` and `Phillip AI`; bot connect-code aliases resolve
to the latter. Omitting an inclusion file leaves that mode unfiltered by name.

The actor win predictor initially used detached policy features. Since update
104767, its gradient into the policy trunk is scaled by 0.001; its own head
still receives the full auxiliary gradient. The action head receives no direct
win-loss gradient. The separate critic learns the existing shaped returns.

`policy.win_probability_state=True` adds a direct observation projection to the
win head's existing 128-unit hidden layer. Each player contributes character
one-hot, stocks / 4, percent / 100, and a stocks-remaining mask; eliminated or
absent players have their character and percent zeroed. Stage one-hot and match
mode complete the 209 inputs. Slots retain self/teammate grouping; opponent
slots are ordered by stocks, character, then percent so exchanging opponents
does not change this input. The projection adds 26,752 weights, initialized to
zero. It uses the same delayed observation as the trunk in imitation, PPO, and
replay traces. Older checkpoints default to the original head architecture.

Enabling this on an existing checkpoint requires grafting the projection and
zero Adam moments while preserving all old parameters, optimizer counts, and
the learning-rate schedule. Changing only the launcher flag is insufficient;
resume checks require the checkpoint architecture to match.

The live v22 checkpoint was patched at update 148180 on September 10, 07:05 UTC,
and resumed as the same W&B run with both optimizer counts preserved. A matched
production-shape benchmark measured 139.238 ms per full learner step before
and 139.492 ms after: a 0.1824% throughput cost, paired bootstrap 95% interval
[0.0991%, 0.2666%]. Policy compiled memory increased by 65.62 MiB; critic memory
was unchanged. Initial real-batch metrics matched within 1e-6. The first
scheduled checkpoint at least 5,000 updates later is retained for paired
held-out scoring, direct-input ablation, and the fixed-replay trace. Audit
artifacts are in `reports/triage/direct_win_state_20260910/` on training-host.

## Batch size and annealing

Use `BATCH_SIZE=2048` to select the larger batch. The launcher automatically
changes the default annealing horizon to 250,000 updates, preserving the
40.96-billion supervised-frame budget. `LR_DECAY_STEPS` can override this.
The conversion assumes the 80-frame unroll. Direct CLI overrides of batch size
or unroll length do not recompute the shell's horizon; set both deliberately.

At the default batch size, the next-update LR is `2e-4` at step 0, `1.25e-4`
after 250,000 updates, and `5e-5` at and after 500,000. Both imitation
optimizers follow the schedule; evaluation does not advance it. Optimizer
counts survive resume. W&B logs `learning_rate` for the next update.
The horizon does not stop training. The inherited wall-clock runtime cap also
includes time the process spends paused for Discord.

On September 10 at 09:39 UTC, the live run resumed from update 203916 with
the horizon shortened from 1,000,000 to 500,000. Both optimizer states and
their update counts were restored. This changes the next-update LR from
`1.85129e-4` to `1.46414e-4`; the original `2e-4` initial value and `5e-5`
minimum are unchanged. The same W&B run continues, with replay streams
restarting as on previous resumes. Validation action loss averaged 0.89528
over updates 150k–170k and 0.89005 over 175k–195k, motivating stronger decay
while retaining room for further improvement. Review the trend around 250k–300k.

## Monitoring and remaining settings

Batch size **1024** and character balance ratio **1.0** are the selected baseline.
Each of the four characters receives 25% of replay selections overall, split
12.5% singles / 12.5% doubles. Dataset membership and the train/test split are
unchanged by this sampling adjustment.

Primary monitoring is evaluated action-policy loss and the actor win predictor:

- `eval.policy.loss`: action negative log-likelihood, also used to select `best.pkl`.
- `eval_win.all.bce` and `eval_win.all.brier`: outcome-prediction scores over
  frames with known outcomes; lower is better.
- `eval_win.all.coverage`: resolved-label coverage, to interpret those scores.
- The existing mode, character, and game-time-phase win-metric breakdowns show
  whether aggregate changes are concentrated in one part of the data.

Full evaluations run at step 0 and every 5,000 updates for at most 200 batches; intermediate
logging also reports a test batch every 120 seconds. The actor win loss remains
separate from the reported action loss. Track both metrics after enabling the
small trunk gradient; a runtime benchmark does not establish a learning benefit.
Neither held-out metric alone measures playing strength.

Remaining settings that could be revisited:
- **Critic and pooling size:** retain 512 × 1 and k=256 for the first comparison;
  smaller pooling width remains a possible follow-up experiment.
- **Win-head trunk gradients:** the 0.001 setting lets outcome supervision change
  policy features. It passed the runtime gate described below; its effect on
  held-out outcome and action scores remains an experiment.
- **Delay and mode mix:** 21 frames and 50/50 singles/doubles are inherited choices;
  changing either changes the task or deployment behavior being learned.
- **Run duration:** use held-out action loss and checkpoint evaluation to assess
  continued learning; 1M updates is an initial annealing horizon, not a measured
  convergence point for this smaller model.

## Win-head gradient performance gate — September 10

The existing gradient control required no learner code change. Scale 0.01 gave
a win-loss trunk gradient norm 9.02% of the imitation gradient on the sampled
real batch, so the selected scale is 0.001 (0.902%). Disabled win gradients were
exactly zero; enabled gradients were nonzero and correctly scaled; head parameter
gradients were unchanged. Enabled training also changed actual trunk weights.

The isolated benchmark used checkpoint 101339, the production 1024 × 80 shape,
BF16 policy, FP32 512-wide critic, and both existing CWD optimizers. Four real
32-perspective batches were tiled to production shape and cached on device.
Each block restored the same checkpoint and optimizer state. After compilation
and warmup, 12 alternating A/B pairs each measured 40 synchronized full-learner
updates per variant (480 per variant). This measures learner compute, excluding
replay loading, logging, evaluation and checkpoint saves.

| Win trunk scale | Mean full learner step | Supervised perspective frames/s |
| --- | ---: | ---: |
| 0 | 139.298 ms | 588,090 |
| 0.001 | 139.345 ms | 587,894 |

Measured throughput loss was 0.0332%; the paired bootstrap 95% interval was
-0.0702% to +0.1319%, below the agreed 2% upper limit. Compiled memory requirements
were identical: 9,747,019,122 bytes for the policy step and 8,477,386,444 for the
critic step, which execute sequentially. The process allocator's peak pool
remained 21,472,739,328 bytes across the two variants. These controlled timings
do not establish a learning-quality improvement.

The probe ran in `win-trunk-benchmark` while the live trainer was suspended.
The completed comparison paused training for 304.46 seconds; two earlier
attempts added 55.54 seconds (a probe signature fix and rejection of scale 0.01).
All probes spent zero time paused for Discord. GPU power remained capped at
300 W. The old trainer then saved a fresh checkpoint at update 104767 and was
stopped. W&B run `porneiuo` resumed from that checkpoint with only the gradient
scale changed, preserving weights, moments, counters and the LR schedule;
replay streams restart on resume.

Resume verification: update 104768 was saved with scale 0.001 and both optimizer
counters at 104768. Evaluation at 105000 saved a new best action NLL of 0.904657.
The first ordinary logging interval ended at update 106069: 6.68 updates/s,
152.07 supervised game-minutes/s, versus roughly 150–151 before the change.
There were no Discord pauses after this restart. Initial throughput windows
included compilation and full evaluation and are not steady-state comparisons.

Private benchmark scripts, raw timings, XLA memory reports, JSON results and the
pre-change checkpoint are under `reports/triage/win_trunk_gradient_20260910/`
on training-host. Small results are also copied locally. The pre-change checkpoint
is `before_enable.pkl`; it is separate from the production checkpoint.

## Imitation weight decay

`config.learner.weight_decay` controls both the policy and separate critic.
Its default is zero. `config.learner.cautious_weight_decay=True` enables
[CWD](https://arxiv.org/abs/2510.12402), selecting decay where the Adam update
before learning-rate scaling has the same sign as the parameter (including a
zero product). The mask uses the preconditioned momentum update, not the raw
gradient, and is not normalized. The learning-rate schedule scales both the
Adam step and decay. Parameters with fewer than two dimensions, including this
model's biases and normalization parameters, are excluded from decay.

With cautious decay disabled, the same coefficient and parameter exclusions
apply to ordinary AdamW. Previously the critic ignored this flag and inherited
Optax's implicit `1e-4`; it now follows the explicit shared coefficient. This
change is specific to imitation; RL optimizer behavior is unchanged.

The new critic width requires a fresh run or an explicit checkpoint conversion.
The revised launcher selects a new tag so it cannot accidentally resume the old
768-wide critic. The GPU power cap stays at 300 W.

## RL annealing support

Native JAX RL accepts `config.learner.lr_decay.frames` and
`config.learner.lr_decay.alpha` (default 0.25). With no frame horizon, existing
constant-rate behavior remains. Choose the RL horizon separately when creating
that run; v22 does not start or configure an RL experiment.

The schedule counts physical frames from rollouts submitted to the learner,
including initial learner burnin. It does not multiply by player perspectives,
PPO epochs, or critic updates. Extra environment warmup/reset rollouts outside
learner updates do not advance it. All optimizer updates for one outer PPO call
share its scheduled rate; policy LR remains zero during configured burnin.
Both active rates are logged under `learner/learning_rate`.

Starting RL from an imitation teacher loads policy and critic parameters with
fresh optimizer state and schedule progress. This also avoids importing an IL
AdamW/cosine state into a differently structured RL optimizer. Resuming an RL
checkpoint retains its optimizer and frame counter; keep its schedule enabled
or disabled consistently. Retrofitting decay onto an existing constant-rate RL
checkpoint is not an automatic optimizer-state migration.

## Validation and launch environment

Thirteen focused unit tests pass, including actual policy/critic optimizer
updates through the cosine floor, checkpoint restoration, RL burnin and frame
accounting, and changing rates through an already compiled optimizer update.
The complete launcher flags parse at batch 1024 and 2048; shell syntax passes.

A training-host GPU smoke test used 16 real replays, BF16 policy / FP32 critic,
two loader processes, three counted training updates, and a two-step decay
horizon. It verified evaluations at steps 0/1/2/3, numbered checkpoints at
1/2/3, optimizer resume, exact zero-update resume, and live checkpoint loading.
It finished in 52.27 seconds including initialization/compilation, with zero
Discord pause time. This is a correctness check, not baseline throughput data.
Artifacts: `reports/triage/imitation_v22_20260909/` on training-host.

Run from the NVMe install in a named tmux session. The launcher activates
`.venv`, pins the validated native reward library, requires CUDA, disables JAX
preallocation, sets its allocator fraction to 0.85, and uses the Discord-priority
wrapper. It records pause events in
`experiments/jax/doubles_delay_21_v22_cwd/discord_priority.jsonl` by default.
A same-tag relaunch resumes `latest.pkl`; use a new `TAG` for a fresh experiment.

## Dataset dry run

After synchronizing this source and launcher to training-host, use the same launcher
and overrides as training, adding:

```bash
./scripts/imitation_doubles_v22.sh --dry_run=True
```

It returns before model construction, data-loader workers, W&B initialization,
or optimizer updates. The Discord-priority wrapper still applies. The report
uses the exact loader selection, checks every referenced Parquet path, and
partitions whole games with the configured seed. No dataset selection is
rewritten. Output defaults to
`experiments/jax/doubles_delay_21_v22_cwd/dataset_report.json`; use
`--data_report=/path/report.json` to choose another path.

The terminal summary and full JSON distinguish unique games, eligible
main-player perspectives, and swapped opponent views. They include train/test
and mode/character breakdowns, complete player/character counts, inclusion-file
hashes and normalized entries, whitelist identities with zero matching
perspectives, and full catalog totals before IL filters.
A 100,000-selection preview per split exercises the production sampler alongside
its long-run expected probabilities.

These percentages describe **replay selections**, not training frames or a fixed
number of batch lanes. Longer replays generate more chunks; the current sampler
does not guarantee 50/50 training frames by mode or uniform character frames.
The metadata-only report does not decode every frame file, so corrupt files or
replays too short for the configured unroll remain a loader-time check.

SQLite IL reads every `is_training=1` record in the parsed catalog, ignoring the
legacy `dataset` selection table and old `allowed_main_player_indices` masks.
Changing the inclusion files therefore takes effect on the next loader/dry-run
invocation without preprocessing again. The parser's existing format and basic
game-quality checks still determine `is_training`; player identity is not one
of those checks. An old JSON snapshot can only supply the games it contains;
use the complete SQLite catalog to recover previously excluded games.

### September 9 inclusion audit

The final v22 dry run reads 1,751,216 training-eligible catalog records before
IL selection. Of these, 382 have unsupported player/team layouts and are
excluded by IL. Four-player non-team games and malformed team layouts cannot
be treated as doubles or bypass the doubles whitelist.

| Split | Unique games | Main-player perspectives | Opponent-order views |
| --- | ---: | ---: | ---: |
| Train | 1,041,586 | 1,499,456 | 2,998,912 |
| Test | 115,731 | 166,598 | 333,196 |
| Total | 1,157,317 | 1,666,054 | 3,332,108 |

Totals include 989,314 singles and 168,003 doubles games. The explicit singles
blacklist contains `Platinum Player` and `Phillip AI`. The final full report
was checked for zero blacklisted singles perspectives, zero non-whitelisted
doubles identities, and only Fox/Falco/Sheik/Marth target perspectives.
`FREN#129`, `S2J`, and `TK` have zero matching doubles perspectives for this pool.

The earlier audit measured these fractions of **all training replay selections**
with character balance ratio 0.5 (superseded by the selected ratio 1.0):

| Character | Singles | Doubles | Combined |
| --- | ---: | ---: | ---: |
| Fox | 17.51% | 16.85% | 34.36% |
| Falco | 12.67% | 9.22% | 21.89% |
| Sheik | 8.94% | 13.53% | 22.47% |
| Marth | 10.88% | 10.40% | 21.27% |

Each mode receives 50% of replay selections. The subsequently selected ratio
1.0 gives each character 12.5% per mode (25% combined), while still balancing
selections rather than training frames. The 100,000-selection
production-sampler previews agreed with the expected shares to within 0.10
percentage points in the training split.

The full JSON includes every player/character cell; the text log shows compact
tables. Both are under `reports/triage/imitation_v22_20260909/` locally and on
training-host as `dataset_report.json` and `dataset_dry_run.log`. Final read-only
runtime: 73.91 seconds, zero Discord pauses. No IL training was launched.
Twenty focused tests passed. A broader legacy data-test attempt also found two
unavailable replay-fixture tests: `test_singles_game.slp` and
`test_doubles_game.slp` are absent. No test skips were added.

## Startup correction

The MP loader retains the full replay catalog only in the parent. Workers
receive bounded replay tasks and their epoch progress; startup does not serialize
the catalog once per worker or build an entire epoch's task list. The full-v22
relaunch measured train/validation worker spawning at 0.03/0.01 seconds, down
from roughly seven minutes for the old train-worker construction. Catalog
selection, worker imports, first replay loading, and compilation are separate
startup costs.

The launcher now captures its own log with unbuffered Python output. Start it
directly from `/mnt/nvme-data/slippi-ai`:

```bash
tmux new-session -s imitation-v22 './scripts/imitation_doubles_v22.sh'
```

Log: `experiments/jax/doubles_delay_21_v22_cwd/train.log`. A same-tag relaunch resumes
an existing checkpoint; the September 9 startup-only attempt had none.

## Replay win-probability trace

`scripts/win_probability_trace.py` graphs the JAX policy win head for each
player in a doubles replay, with separate team panels and team stock counts.
Run on training-host with the same native simulator environment as training:

```bash
python scripts/with_discord_priority.py -- python scripts/win_probability_trace.py \
  --model_path=experiments/jax/doubles_delay_21_v22_cwd/best.pkl \
  --replay_path=/path/to/game.slp \
  --output_dir=reports/win_trace
```

Outputs are PNG, SVG, raw per-frame CSV, and `trace.json` with checkpoint and
replay metadata. The trace preserves recurrent history across chunks, uses
recorded controllers and checkpoint name embeddings, and removes superseded
rollback frames. Time is controller decision time; observations are older by
the checkpoint's configured delay. Plots use a one-second trailing average.
The thick team curve averages its two player forecasts; the teams' predictions
are independent and need not sum to 100%.
