# Slippi-AI Agents Guide

> **Environment setup reminder:** on Linux machines use the project virtual
> environment at `.linuxvenv` (`source .linuxvenv/bin/activate`) before running
> scripts or tests so TensorFlow, portpicker, fancyflags, etc. resolve
> correctly.

## Rules
- Never add or enable mid-run evaluations, calibration/holdout passes, periodic model-wide hashes or scans, or other extra assessment work in PPO/training runs without explicit user approval. Disclose the expected training overhead before asking. Do not silently insert diagnostic work into the training loop; ordinary training metrics, existing numerical guards, and checkpoint saves are distinct from added assessments.
- Do not ever add 'skip' annotations to tests, for any reason (dependencies missing or otherwise). If you can't figure out a dependency error, ask me to help resolve it.
- Do not ever add try/except around imports. Imports MUST succeed, period. If they don't we will fix that root problem. Adding conditionals around import success is UNACCEPTABLE.

## Mission & Scope
- This is a SSBM ai project started by vladfi1 and forked by me with modifications to support 2v2.
- Goal: keep pipeline maintainable for human + LLM contributors spanning data prep, imitation, RL, evaluation, and analytics.
- Currently targets the doubles extension; legacy singles code remains but may diverge.

## Systems Overview
- **Data ingestion** – parse Slippi replays into parquet + metadata (`slippi_db/parse_local.py:1`) feeding imitation datasets in `data/`.
- **Imitation learning** – supervised training loop driven by `slippi_ai/train_lib.py:2` and launched via `scripts/imitation_doubles.sh:1` / `scripts/train.py`.
- **Reinforcement learning** – PPO-style self-play pipeline (`slippi_ai/rl/run_lib.py:1`, `slippi_ai/rl/train_two.py`) launched with `scripts/rl_doubles.sh:1`.
- **Evaluation & deployment** – local eval (`scripts/eval_doubles.py:1`), online netplay (`scripts/netplay_doubles.py:1`), Discord/Twitch hooks under `scripts/`.
- **Analytics & reporting** – match summaries emitted through `slippi_ai/match_reporting.py:1` into the Flask dashboard (`dashboard/dashboard.py:1`).

## Repository Map (high-value dirs)
- `slippi_ai/` – Core models, policies, environments, saving, match reporting, utilities.
- `slippi_ai/rl/` – RL configs, learner loop, actor wiring; self-play logic centralized here.
- `slippi_db/` – Replay parsing, preprocessing, Ray cluster configs, S3 helpers for datasets.
- `scripts/` – Launchers for imitation, RL, evaluation, profiling, live services, sync helpers.
- `dashboard/` – Flask app + static assets for match analytics; writes JSONL to `dashboard/melee_data/`.
- `data/` – Local dataset cache (Raw/Parsed/meta). Treat as large, mostly-generated artifacts.
- `tests/` – Smoke/unit tests for core libs plus shell harnesses (`tests/unit_tests.py:1`, `tests/train_two.sh:1`).
- `discordbot/`, `bot*-user.json` – Netplay and streaming integration assets; keep credentials out of version control.

## Tooling & Dependencies
- Python environment, TensorFlow + Sonnet, ray, fancyflags/absl, wandb.
- GPU access assumed for training; RL scripts tuned for RTX 3080Ti but configurable via CLI.
- External binaries kept in repo (Slippi AppImages, `SSBM.iso`) – do not redistribute; avoid accidental commits.
- Set `PYTHONPATH=.` when running scripts; wandb requires `WANDB_API_KEY`.

## Data & Asset Management
- Replay pipeline expects `data/Raw`, `data/Parsed`, `data/meta.json` per `slippi_db/parse_local.py:1`.
- Singles replays can be folded into doubles training (`slippi_ai/data.py:159`); ensure metadata marks `is_singles`.
- Large checkpoints live under `experiments/` and `models/`; prune before committing.
- Sync scripts (`sync_to_vast.sh`, `sync_to_d2.sh`) push/pull to remote storage—verify credentials and dry-run.

## Core Workflows
### Workload host and Discord priority
- A verified initial NVMe copy is staged at `/mnt/nvme-data/slippi-ai` on
  training-host, with the original install retained. Read
  [migration status and runtime setup](docs/nvme_migration.md) before selecting
  launch paths or retiring the original directory.
- Use `/mnt/nvme0/projects/melee-sim-light` for simulator development, sharing
  that checkout with character work instead of creating separate worktrees.
  Its server checkout is `~/git/melee-sim-light-decomp`.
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
  It polls `http://127.0.0.1:8765/activity` and pauses the workload process group
  whenever a Discord session is active or the endpoint is unavailable. Keep
  worker processes in the inherited process group so they pause together.
  This guard applies to workloads sharing training-host with Discordbot. Local
  checkpoint-league evaluations on the workstation's 4090s run independently;
  do not gate them on training-host's Discord activity.
- Reserve GPU memory for the Discordbot; disable JAX's default preallocation.
  Report both end-to-end RL throughput and any time spent paused for Discord.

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
1. Drop .slp archives into `data/Raw`.
2. Run `python slippi_db/parse_local.py --root=data` for parquet generation.
3. Optionally publish/export all eligible metadata with
   `python -m slippi_db.scripts.make_local_dataset`. Preprocessing never applies
   player whitelists/blacklists. Pass `metadata.sqlite` as `config.dataset.meta_path`;
   IL reads its full eligible catalog and applies `config.dataset.doubles_whitelist`,
   `config.dataset.singles_blacklist`, and character filters at load time. Old
   selection tables and perspective masks do not constrain IL. Existing JSON
   snapshots remain readable but cannot recover games absent from that snapshot. See [SQLite metadata](docs/sqlite_metadata.md) for migration, queries,
   and mixed singles/doubles selection flags.

### 2. Imitation Training
1. Configure dataset + filters via CLI (`scripts/imitation_doubles.sh:1`) or `scripts/train.py`.
   - Set `BALANCE_CHARACTERS=1` (or pass `--config.data.balance_characters=True`) when you need replay sampling to be even across characters. Leaving it unset preserves raw dataset frequency.
2. Monitor wandb (`eval.policy.loss` plateau indicates convergence).
3. Outputs land in `experiments/<tag>/latest.pkl`; optionally sync to S3 via `Config.save_to_s3`.

### 3. Reinforcement Learning

Optimize for long-run strength while retaining useful human options from IL.
Treat 1,000-update comparisons as early screens; higher teacher KL or early
win rate alone does not justify raising LR. Assess retention and longer-run
learning before rejecting slower starts or favoring more aggressive updates.

1. Start from imitation checkpoint (`--config.teacher` in `scripts/rl_doubles.sh:28`).
2. Tune env counts / rollout length according to hardware; optional singles mix via `--config.actor.enable_singles`.
3. Self-play stats stream to wandb; checkpoints rotate under `experiments/rl/<tag>`.
- For decomp/JAX training on training-host, use `scripts/rl_decomp_demo.sh` and
  `scripts/eval_decomp_demo.sh`. See `docs/decomp_fp16_rl.md` for native source
  requirements, TensorFlow conversion, measured throughput, and validation.
- Use a four-second reward half-life for new RL experiments unless explicitly overridden.
- Exclude Fountain of Dreams from every training scenario, including singles
  and practice. Use the other five stages; the training objective is doubles strength.
- Size native RL batches around measured large microbatches with Discord memory
  reserved, then choose the total learning batch as an integer multiple. Do not
  assume four accumulated microbatches or copy a critic-only batch into joint RL
  without checking prior capacity results and full-PPO end-to-end throughput.
- When settings or runtime changes can affect throughput or memory, compare
  against recent successful runs using the same FPS definition and full-loop
  timings. Unchanged configurations reuse verified capacity/throughput results;
  do not repeat benchmarks on every run or for changes that do not affect compute.
  Before reducing microbatch size or changing simulator worker counts, inspect
  prior capacity results and current memory headroom, then test only a small,
  reasoned set of full-PPO candidates. Size the learning batch around a measured
  large microbatch and preserve curriculum proportions. Report worker count
  separately from environments per worker. Investigate material regressions in
  both rollout and learner cost; do not dismiss them as curriculum/frame-count
  effects. Report changed settings and measured throughput before long-run launch.
  Preserve objectives, numerical guards, and Discord memory reserve; never gain
  apparent FPS by removing required work or changing accounting.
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
- Python tests under `tests/` (e.g., `tests/networks_test.py:1`, `tests/rl_lib_test.py:1`); run via `pytest` or targeted scripts.
- Shell harnesses (`tests/train_two.sh:1`, `tests/training_test.sh:1`) sanity-check CLI entrypoints.
- `test_output.sh` and `test_imports.py` help verify environment imports without full training.
- Prefer GPU-offline smoke runs before long jobs; set `CUDA_VISIBLE_DEVICES=""` for CPU-only sanity tests.
- Test harnesses use `python -m unittest`, not `pytest`; keep that in mind when adding new tests or giving run instructions.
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

## Observed Opportunities / TODO Seeds
- Consolidate singles/doubles env handling (feature flags in `slippi_ai/envs.py:80`).
- Expand automated tests for doubles RL (currently sparse beyond smoke tests).
- Normalize script duplication (`scripts/online_doubles*.sh`) into param-driven templates.
- Document dashboard API contract and hard-coded URL in `slippi_ai/match_reporting.py:6`.
- Evaluate migrating from TensorFlow to JAX/PyTorch if long-term maintenance demands (requires major refactor).

## Upstream Imitation-Dev Audit (2025-09-25)
- Items, FoD platforms, and Randall data now flow end-to-end (types, parsers, embeddings) with optional MLP processing for item slots; see upstream commits `5bf25ba`, `ecd9811`, `c728ffe`, `339380e`, `98466c5`, `fef74f8`.
- Ice Climbers coverage includes Nana parsing/embedding and jump one-hot fixes plus config upgrades (`c6b2277`, `855d535`, `d750a33`, `ae587b2`).
- Data pipeline adds character-balanced sampling, cached reward computation, dataset metrics, and per-character eval logging (`02e6f09`, `a88636a`, `2f10a2f`, `d988fa2`, `27c8fcf`).
- Replay parsing tightens rollback handling, processed buttons, FoD platform exposure, and upgrade tooling (`f5208b0`, `d0e1607`, `862647c`, `596f847`, `ee2d7dc`).
- New observation and config plumbing (e.g., `slippi_ai/observations.py`, `saving.py` v5 upgrades) would need reconciliation with doubles-specific structures before merging.

## Roadmap (done)
- Pull in some of the upstream improvements from https://github.com/vladfi1/slippi-ai on the imitation-dev branch: item/projectile embeddings, nana embedding per-player, randall embedding (have one currently but it's probably incorrectly done/suboptimal), support for balancing replay data per-character during imitation learning. Probably other small improvements as well in the history of that branch. When adding new embeddings or changing existing ones, follow the existing conventions of adding them as optional, configurable fields to maintain backwards compatibility with running older versions of models. See [Upstream Imitation-Dev Audit (2025-09-25)](#upstream-imitation-dev-audit-2025-09-25) for commit-level notes before starting integration work.
- Minor upstream improvement: pull changes to enable kirby and update our local libmelee fork to get upstream changes there for it too.
- Double check that the player embeddings are properly voided for the singles games we use for imitation training. This would be in both the replay pre-processing and the IL code to double check the gamestate the model gets makes it obvious in some way that the player is not there/eliminated. I added an 'is_teams' embedding at some point but i'm not sure it's well done.
- Add support for splitting training between some % singles and some % doubles games during RL. Last time i looked into this it was tricky because of how the batches from the envs are lined up/prepared, and having envs of different sizes (2 vs 4 players each) seemed to present complications. This should be doable though, but it will take some care and testing.
- Set up a script to load a trained model and run a replay through it in order to log its value function from one player's perspective throughout the game. Emit a readable graph as well. (done, in scripts/value_trace.py)

## Roadmap (TODO)
- Experiment with smaller network size for faster inference/training.
- Add a moderate penalty (0.002 per frame or so) for existing as Zelda instead of Sheik, to hard incentivize transforming off Zelda when able.
- Look at adding a win probability head to the model (possibly with shared trunk or separate, idk which is better). Ideally we would incorporate this in RL in some way to surface the true game win signal/reward to the model so it's able to think long term better for things like beneficial trades or stock 1-for-1s. Not sure how exactly this should work.
- Equalize all character-env balance during RL, dont need separate per-character distribution
- Comprehensive review of reward function.
  - Full audit of how it works, pitfalls, bugs, inconsistencies, potential improvements.
  - Begin by adding a bunch of tests to verify current behavior
  - look into optimizing its performance (some work done in upstream for this i think, should review that and potentially apply gains)
  - add a 'Zelda penalty' for existing as zelda per-frame to incentivize it to switch back to sheik quickly. 
  - Normalize reward between singles/doubles games somehow, not sure exactly how this should work.
- Native JAX RL now supports mixed 1v1/2v1/2v2 groups and natural endgame starts; see [mixed simulator training](docs/mixed_sim_training.md). The older Dolphin mixed-env plan remains in docs/rl_mixed_envs_plan.md.
- Configure native match and practice groups with the explicit scenario list;
  see [scenario ownership, configuration and migration](docs/sim_scenarios.md).
  Keep final reward arithmetic in the MSL C kernel and preserve existing live
  adjustment controls when extending it.
- Native JAX RL supports dynamic character/name allowlists with reset-time exposure balancing; see [character/name sampling](docs/dynamic_character_names.md). Checkpoint league `--trained-names` evaluates each model with its own trained pairings.
- Native team-save practice (refresh a hogged teammate, scripted Fox hog, escape reward, self-play): see [team-save practice](docs/team_save_practice.md).
- Native JAX RL can graft a team-win predictor onto existing checkpoints; see
  [win-probability training](docs/win_probability.md) for actor auxiliary
  gradients, multi-rollout targets, opening calibration, and optional win advantages.

## Quick Reference
- Launch imitation: `./scripts/imitation_doubles.sh --config.dataset.meta_path=data/meta.json`
- Launch RL: `./scripts/rl_doubles.sh --config.teacher=/path/to/latest.pkl`
- Local eval: `python scripts/eval_doubles.py --p1.ai.path=... --p2.ai.path=...`
- Netplay: `python scripts/netplay_doubles.py --dolphin.user_json_path=bot1-user.json --dolphin.teams_connect_code=ABCD#123`
- Dashboard: `python dashboard/dashboard.py` (serves on `http://127.0.0.1:5000` by default)
