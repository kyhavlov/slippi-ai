# Slippi-AI Agents Guide

> **Environment setup reminder:** on Linux machines use the project virtual
> environment at `.linuxvenv` (`source .linuxvenv/bin/activate`) before running
> scripts or tests so TensorFlow, portpicker, fancyflags, etc. resolve
> correctly.

## Rules
- Keep it simple. Use the fewest conditions that express the requested gameplay behavior. Keep analysis labels separate from reward rules. Check known examples including misses, and ask the user before adding assumptions about what makes a play good.
- Never add or enable mid-run evaluations, calibration/holdout passes, periodic model-wide hashes or scans, or other extra assessment work in PPO/training runs without explicit user approval. Disclose the expected training overhead before asking. Do not silently insert diagnostic work into the training loop; ordinary training metrics, existing numerical guards, and checkpoint saves are distinct from added assessments.
- Do not ever add 'skip' annotations to tests, for any reason (dependencies missing or otherwise). If you can't figure out a dependency error, ask me to help resolve it.
- Do not ever add try/except around imports. Imports MUST succeed, period. If they don't we will fix that root problem. Adding conditionals around import success is UNACCEPTABLE.

## Mission & Scope
- This is a SSBM ai project started by vladfi1 and forked by me with modifications to support 2v2.
- Goal: keep pipeline maintainable for human + LLM contributors spanning data prep, imitation, RL, evaluation, and analytics.
- Currently targets the doubles extension; legacy singles code remains but may diverge.

## Systems Overview
- **Data ingestion** – Slippi recordings and curated clips live in the Arrow corpus with a SQLite catalog. See [the corpus workflow](docs/corpus.md).
- **Imitation learning** – JAX training runs through `slippi_ai/jax/scripts/train.py`. `slippi_db/corpus_epoch.py` plans the sampling distribution.
- **Reinforcement learning** – native MSL rollouts feed JAX PPO in `slippi_ai/jax/rl/`. See [simulator scenarios](docs/sim_scenarios.md).
- **Evaluation & deployment** – local eval (`scripts/eval_doubles.py:1`), online netplay (`scripts/netplay_doubles.py:1`), Discord/Twitch hooks under `scripts/`.
- **Analytics & reporting** – match summaries emitted through `slippi_ai/match_reporting.py:1` into the Flask dashboard (`dashboard/dashboard.py:1`).

## Repository Map (high-value dirs)
- `slippi_ai/` – Core models, policies, environments, saving, match reporting, utilities.
- `slippi_ai/jax/` – JAX policy, imitation and RL. Keep optional experiments isolated in their own modules under `experimental/` when possible.
- `slippi_ai/sim_env/` – MSL observation adapters, actor workers, scenarios and replay practice.
- `slippi_db/` – Replay parsing, preprocessing, Ray cluster configs, S3 helpers for datasets.
- `scripts/` – Launchers for imitation, RL, evaluation, profiling, live services, sync helpers.
- `dashboard/` – Flask app + static assets for match analytics; writes JSONL to `dashboard/melee_data/`.
- `data/` – Local dataset cache (Raw/Parsed/meta). Treat as large, mostly-generated artifacts.
- `tests/` – Smoke/unit tests for core libs plus shell harnesses (`tests/unit_tests.py:1`, `tests/train_two.sh:1`).
- `discordbot/`, `bot*-user.json` – Netplay and streaming integration assets; keep credentials out of version control.

## Tooling & Dependencies
- Current training uses JAX, Flax, Optax, fancyflags/absl and W&B. Older tools may require TensorFlow or Sonnet.
- JAX compilation defaults to `.cache/slippi-ai-jax` under the project. Use `slippi_ai.jax_cache.configure()` in new entry points.
- External binaries kept in repo (Slippi AppImages, `SSBM.iso`) – do not redistribute; avoid accidental commits.
- Set `PYTHONPATH=.` when running scripts; wandb requires `WANDB_API_KEY`.

## Data & Asset Management
- The Arrow catalog owns sampling eligibility. Preserve full recordings and clips when changing run filters. Older Parquet workflows are documented separately.
- Keep checkpoints, generated data and machine-specific run TOMLs out of commits. Preserve the original config after launch unless explicitly resuming a run.
- Sync scripts (`sync_to_vast.sh`, `sync_to_d2.sh`) push/pull to remote storage—verify credentials and dry-run.

## Core Workflows
### Workload host and Discord priority
- The training workspace is `/mnt/nvme-data/slippi-ai`. See the
  [runtime setup](docs/nvme_migration.md) for paths and environment details.
- Use the public simulator checkout at `/mnt/nvme0/projects/melee-sim-light`.
  Keep training state, reward logic and practice scenarios in `slippi_ai/msl`.
  Deploy both trees together with `SYNC_MSL=1 ./sync_to_d2.sh`. Server copies
  and archived run snapshots are build inputs only. From the Slippi-AI root,
  run `bash scripts/build_msl.sh`, then `source scripts/msl_env.sh`.
  Rebuild replay banks with the exact library used for their rollouts.
- Launch long-running workloads in named tmux sessions. Provide the session
  attach command and log path when reporting that a run has started.
  Stream output visibly in the attached pane while retaining the log file
  (for example, unbuffered output through `tee` with `pipefail`); do not launch
  into a blank pane that requires the user to tail a separate file.
  Leave `remain-on-exit` off and remove completed sessions/panes created for
  the task before finishing. Retain the log files, not dead tmux panes.
- While a training run is active on `training-host`, do not add workloads there.
  Run short, modest evaluation/validation workloads locally; do not start a
  long or intensive additional workload under that local allowance.
- When training-host is available or the user explicitly authorizes it, run
  training, evaluation, conversion, and performance workloads there in
  `/mnt/nvme-data/slippi-ai`, using its `.venv` environment. The authorized local
  checkpoint league also runs on the workstation's 4090s; see
  `docs/checkpoint_league.md`.
- Launch workloads through `python scripts/with_discord_priority.py -- COMMAND`.
  It pauses the workload process group when `http://127.0.0.1:8765/activity`
  reports active sessions. An unavailable endpoint is logged and the workload
  continues. Keep workers in the same process group so they pause together.
  This guard applies to workloads sharing training-host with Discordbot. Local
  checkpoint-league evaluations on the workstation's 4090s run independently;
  do not gate them on training-host's Discord activity.
- Disable JAX's default preallocation. Reserve GPU memory for Discordbot
  when it shares the GPU. Report end-to-end RL throughput and Discord pause time.

- For long evaluations, preflight the actual stop conditions and budget before
  launch. Use a 1% tail cutoff per matchup across all shards and both sides
  for large game batches unless the user explicitly requests the full clock.
  Adjudicate remaining games from stocks and percent at the next barrier,
  log the count and keep them in results. Confirm the worker implements the
  cutoff. Never copy a zero cutoff into a large panel from a small test.
  Report the decision as soon as missing results cannot change it. For other
  long tasks, bound the workload and check measured progress and ETA early.
- Use the persistent checkpoint league for strength comparisons; register
  immutable checkpoints and retain completed games for future historical
  matchups. See `docs/checkpoint_league.md`. Compare ratings within compatible
  evaluation profiles, and use fresh shared-protocol games across generations.
- Batch requested matchups together in one inference process. Group checkpoints
  with compatible input layouts on each GPU; older and newer layouts can run on
  separate GPUs while sharing simulation workers. Do not silently serialize
  evaluations or launch independent inference processes. Report a batching
  blocker to the user before changing the requested execution plan.
- Before launching a multi-GPU evaluation, check player-row allocation and
  expected inference work per GPU, alongside memory and input compatibility.
  Balance the workload; do not accept a strongly uneven slot distribution just
  because checkpoints have different input layouts. If the evaluator cannot
  express a balanced assignment while preserving compatible joined batches,
  report that limitation before launching rather than silently underusing a GPU.

### 1. Build / Update Dataset
Use [the corpus workflow](docs/corpus.md) to preprocess replay archives or import
reviewed Arrow recordings and clips. Training eligibility filters are applied at
sampling time. Older runs that read Parquet and their original metadata remain
documented in [SQLite metadata](docs/sqlite_metadata.md).

### 2. Imitation Training
1. Copy a prior TOML under `runs/imitation/` for a fresh experiment. Preview the plan with `python -m slippi_db.corpus_epoch RUN.toml`.
2. The training entry point is `python -m slippi_ai.jax.scripts.train --run=RUN.toml`. Apply the workload and host rules above.
3. For new full imitation runs, set `runtime.max_eval_steps = 250` for scheduled validation. Keep ablation limits matched to their control and preserve historical configs.
4. Monitor W&B and checkpoint saves. Use game and scenario evaluations to judge strength.

### 3. Reinforcement Learning

Optimize for long-run strength while retaining useful human options from IL.
Treat 1,000-update comparisons as early screens; higher teacher KL or early
win rate alone does not justify raising LR. Assess retention and longer-run
learning before rejecting slower starts or favoring more aggressive updates.

1. Use a TOML under `runs/rl/`. Set the teacher checkpoint, policy roles, learner and runtime settings. Preserve timing and precision unless the experiment explicitly changes them.
   Before repeating critic burn-in, check for a compatible pre-policy checkpoint
   from the same teacher, reward, horizon and critic architecture. Verify the
   actor is unchanged at optimizer step zero and the critic has completed its
   warmup. Use `restore` and keep the completed burn-in threshold when reusing it.
2. Source `scripts/msl_env.sh` and use `python -m slippi_ai.jax.rl.run --run=RUN.toml` under the workload rules above.
3. Check [scenarios](docs/sim_scenarios.md), [rewards](docs/rewards.md) and [native RL](docs/decomp_fp16_rl.md) before changing the mix or build.
- On RL resumes with fresh simulator games, use the [V53 resume warmup](docs/experiment_history/2026-09-26.md#v53-resume-recovery-audit)
  unless the user specifies otherwise. Set `runtime.burnin_steps_after_reset`
  to 128 and verify both optimizer counters stay fixed while games and
  recurrent states advance. The launch setting `policy_warmup_updates` uses
  lifetime optimizer steps. A separate restart LR ramp needs explicit controls.
- Specify `learner.reward_halflife` in the run TOML. Check the horizon and
  reward settings against the intended baseline before warming the critic.
- Exclude Fountain of Dreams from every training scenario, including singles
  and practice. Use the other five stages; the training objective is doubles strength.
- Size native RL batches using full PPO measurements, including any
  co-resident workloads. Keep an integer number of microbatches and preserve
  learning seats and curriculum proportions when changing game formats.
- For frameskip PPO, verify the checkpoint's timing, observation history,
  action alignment and reset handling on the chosen mix. Keep async workers,
  simulation and inference overlap, shared buffers, contiguous learner rows
  where possible and the project JAX cache. Measure warm live learning-player
  frames/s excluding recorded lead-ins. Report total wall time separately.
- When settings or runtime changes can affect throughput or memory, compare
  against recent successful runs using the same FPS definition and full-loop
  timings. Unchanged configurations reuse verified capacity/throughput results;
  do not repeat benchmarks on every run or for changes that do not affect compute.
  Before reducing microbatch size or changing simulator worker counts, inspect
  prior capacity results and current memory headroom, then test only a small,
  reasoned set of full-PPO candidates. Report worker count
  separately from environments per worker. Investigate material regressions in
  both rollout and learner cost; do not dismiss them as curriculum/frame-count
  effects. Report changed settings and measured throughput before long-run launch.
  Preserve objectives, numerical guards, GPU headroom and frame accounting.
- For native JAX RL, retain numbered checkpoints every **1,000 policy updates**
  (`config.runtime.save_every_policy_updates=1000`) on new runs and the next
  restart of existing runs. Keep the rolling `latest.pkl` save separate; do not
  restart a live run solely to change this retention interval.

### 4. Evaluation & Deployment
- `scripts/eval_doubles.py:1` pits agents vs each other/humans using `DOLPHIN_PATH`/`ISO_PATH`.
- Evaluation defaults to `platform=auto`, selecting TensorFlow or JAX from the
  checkpoint's policy parameters. Explicit backend overrides remain available.
- `scripts/netplay_doubles.py:1` drives live online matches; needs `teams_connect_code` and Slippi user JSON.
- Match results post to dashboard via `slippi_ai/match_reporting.py:38`; ensure Flask app running (`dashboard/dashboard.py:19`).

### 5. Analytics & Dashboard
- Launch Flask app (`python dashboard/dashboard.py`) to visualize JSONL stats; data auto-appends per match submission.
- `dashboard/static/` + `templates/` hold frontend; keep CSS/JS minimal for LLM diffs.
- `python scripts/value_trace.py --model_path=... --replay_path=...` plots value-function predictions vs. realized rewards for a replay (outputs PNG + CSV).

## Testing & Validation
- Discordbot flow coverage must use a lean set of real integration tests with actual checkpoints and Dolphin sessions. Do not add unit/mock flow tests or replace the menu, controller, worker, or inference behavior being checked. Run `slippi_ai.discordbot.tests.test_flows` as documented in its README and verify observed game outcomes and resource cleanup.
- Run focused Python tests with the project environment, e.g.
  `python -m pytest tests/shared_critic_test.py`. Use `python -m unittest`
  for modules that require that runner.
- Prefer CPU-only smoke tests before long jobs when applicable. Set
  `CUDA_VISIBLE_DEVICES=""` for those checks.
- Dev installs currently rely on Vlad’s `peppi`/`peppi-py` `dev` branches (Rust nightly, edition2024). On a fresh env:
  1. `rustup toolchain install nightly` (once) and either `export RUSTUP_TOOLCHAIN=nightly` for your shell or `rustup override set nightly` in a temp build dir.
  2. Clone both repos:
     * `git clone https://github.com/vladfi1/peppi.git` && `git checkout dev`
     * `git clone https://github.com/vladfi1/peppi-py.git` && `git checkout dev`
  3. From the venv: `pip install --upgrade /path/to/peppi-py` (the build uses the sibling `peppi` repo).
  4. Verify with `python -m pip show peppi-py` (should report 0.8.2).

## Contribution Practices for LLMs
### Experiment journal
- Read [docs/experiment_journal.md](docs/experiment_journal.md) before planning,
  launching, changing, or interpreting experiments. Keep it updated proactively
  during relevant work, without waiting for the user to request an entry.
- Record launches, material configuration changes, results, stops, and decisions
  in the same work session. Include the hypothesis, baseline, run/checkpoint IDs,
  important settings, evidence/artifact paths, throughput and Discord pauses when
  measured, limitations, and the next unresolved question. Date observations;
  distinguish proposed, implemented, running, completed, and rejected work.
- Do not switch mining policies, opponents, or checkpoint sources to obtain more
  curriculum examples without explicit user instruction. In particular, a
  fresh-imitation self-play experiment must not be supplemented with captures
  mined by a stronger policy merely because examples are scarce.
- Keep measured outcomes, interpretations, and user gameplay observations
  distinct. Ask targeted questions when the user's gameplay perspective would
  change a conclusion; do not infer playing strength or variety from loss, KL,
  entropy, or prediction accuracy alone. Mark missing feedback as unassessed.
- Preserve negative results and superseded interpretations with dated corrections.
  Link detailed reports instead of copying raw logs or checkpoints into the journal.
  Updating this journal does not authorize new runs or training changes.

### General practices
1. **Start with reconnaissance** – use `find`, `rg`, `python -m compileall` to confirm context before editing.
2. **Prefer ripgrep** – use `rg` for repo-wide searches; avoid raw `grep -R` so traversals stay fast.
3. **Favor minimal, well-scoped diffs** – touch smallest module slice; update comments/docstrings sparingly.
4. **Respect configs & flags** – new options should integrate with fancyflags/absl conventions; update example scripts.
5. **Document large-impact changes** – extend this guide, adjust README, annotate scripts when altering workflows.
6. **Validate** – run unit/smoke tests relevant to touched modules; note skipped tests and why.
   For loader changes, also check startup at realistic catalog size: small replay
   fixtures do not validate serialization costs. Keep large catalogs in their
   owning process and send workers only the tasks/data they need.
7. **Preserve data hygiene** – never commit regenerated parquet/checkpoints; add `.gitignore` rules when needed.
8. **W&B exports reference** – see `agent_tools/wandb_export_notes.md` for the API export commands and run IDs used on 2025-11-20.

## Native RL references
- See [mixed simulator training](docs/mixed_sim_training.md) for live formats
  and natural endgame starts. Check the selected policy's rollout support
  before using practice scenarios or recorded openings.
- Configure native match and practice groups with the explicit scenario list;
  see [scenario ownership, configuration and migration](docs/sim_scenarios.md).
  Keep final reward arithmetic in the Slippi-AI adapter’s C kernel and preserve existing live
  adjustment controls when extending it.
- Native JAX RL supports dynamic character/name allowlists with reset-time exposure balancing; see [character/name sampling](docs/dynamic_character_names.md). Checkpoint league `--trained-names` evaluates each model with its own trained pairings.
- Native JAX RL can graft a team-win predictor onto existing checkpoints; see
  [win-probability training](docs/win_probability.md) for actor auxiliary
  gradients, multi-rollout targets, opening calibration, and optional win advantages.
