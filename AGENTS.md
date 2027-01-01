# Slippi-AI

This fork focuses on Melee doubles. Keep gameplay rules simple. Check successes
and misses against known examples, keep analysis labels separate from rewards,
and ask before adding assumptions about what constitutes good play.

## Development

- Work from the repo root with `source .venv/bin/activate` and `PYTHONPATH=.`.
  Use `slippi_ai.jax_cache.configure()` in JAX entry points. Keep optional JAX
  experiments in `slippi_ai/jax/experimental/`.
- Run focused tests with `python -m pytest tests/<file>.py` or the module's
  unittest command. Prefer CPU smoke tests with `CUDA_VISIBLE_DEVICES=""`.
  Never add test skips or catch import failures. Fix dependencies or ask for help.
- Keep credentials, ISOs, Dolphin binaries, generated data, models and local
  run configs out of Git. Leave launched configs intact unless explicitly
  authorized to change one for a resume.
- Mute Dolphin during tests. Set `SLIPPI_DOUBLES_NO_AUDIO=1` for the portable
  launcher or `disable_audio=True` for direct console tests.
- For local play use `scripts/play_doubles.sh` (P1 human, P4 teammate).
  For Discordbot flows use the [real integration tests](slippi_ai/discordbot/README.md)
  with checkpoints and Dolphin. Verify gameplay and cleanup. Do not substitute
  mocks or add unit tests for those flows.

## Experiments

- Read the [experiment journal](docs/experiment_journal.md) before planning,
  launching, changing or interpreting experiments. Update it in the same session
  with dated launches, changes, stops, results and decisions. Include the
  hypothesis, baseline, IDs, important settings, measured costs, limitations,
  next question and links to evidence. Preserve negative results and date corrections.
- Separate measurements, interpretations and user observations. Judge strength
  and retained options in games and scenarios. Loss, KL, entropy and early wins
  alone are insufficient to change LR or reject slower starts.
- Get explicit approval before adding assessments to training, including periodic
  scans, hashes, calibration and holdouts. Disclose overhead first. Keep existing
  validation, normal metrics, guards and saves.
- Preserve recordings and clips. Apply filters at sampling time. Never change
  mining policies, opponents or checkpoint sources to fill a quota without approval.
  Check loader changes at realistic catalog size. Keep catalogs in the owning
  process and send workers just their tasks.

## Workloads

- The training workspace is `/mnt/nvme-data/slippi-ai`. While training runs,
  keep other workloads off that host unless explicitly authorized.
  When it is free, use it for training, evaluation, conversion and benchmarks.
  Keep local checks short, apart from authorized checkpoint league work.
- On the shared host use `python scripts/with_discord_priority.py -- COMMAND`.
  Keep workers in its process group. Active Discord sessions pause the group.
  If the endpoint is unavailable the wrapper logs it and continues. Set
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` and reserve GPU headroom for Discordbot.
  Local evaluations run independently.
- Use named tmux sessions with live output and saved logs (`pipefail`, unbuffered
  output and `tee`). Report the attach command and log path. Check progress and
  ETA early. Keep logs and remove finished task panes.
- Edit locally. The public simulator lives at `/mnt/nvme0/projects/melee-sim-light`.
  Training state, rewards and practice scenarios belong in `slippi_ai/msl`.
  Deploy both trees with `SYNC_MSL=1 ./sync_to_d2.sh`. Treat remote sources and
  archived snapshots as build inputs. Run `bash scripts/build_msl.sh`, then
  `source scripts/msl_env.sh`. Replay banks must match the exact rollout library.

## Training

**Imitation.** Follow [Arrow preprocessing](docs/arrow_preprocessing.md) and
[corpus sampling](docs/corpus.md). Copy the baseline TOML under `runs/imitation/`.
Preview with `python -m slippi_db.corpus_epoch RUN.toml` and use
`python -m slippi_ai.jax.scripts.train --run=RUN.toml`. Set
`runtime.max_eval_steps = 250` for full runs. Match the control for ablations.
Monitor W&B and checkpoint saves.

**Native PPO.** Use `runs/rl/` and `python -m slippi_ai.jax.rl.run --run=RUN.toml`.
Check [scenarios](docs/sim_scenarios.md), [rewards](docs/rewards.md) and
[mixed training](docs/mixed_sim_training.md) when changing the setup.

- Verify teacher, roles, precision, observation history, action timing, resets
  and support for the selected scenarios. Exclude Fountain of Dreams from all
  training scenarios, including singles and practice.
- Set `learner.reward_halflife` explicitly. Before warming a critic, check for a
  compatible pre-policy checkpoint with the same teacher, rewards, horizon and
  critic architecture. Verify the actor is untouched at step zero and critic
  warmup finished. Use `restore` with the completed burn-in threshold.
- On resume with fresh games set `runtime.burnin_steps_after_reset = 128` unless
  instructed otherwise. Verify both optimizer counters stay fixed while games
  and recurrent states advance. `policy_warmup_updates` counts lifetime steps.
  No restart LR ramp unless requested.
- Keep rolling saves separate from numbered saves. Follow the run config.
  V72b and V73 use `config.runtime.save_every_policy_updates = 5000`.
- Reuse verified capacity for unchanged setups. For material changes, inspect
  headroom and measure a small set of full PPO configurations under realistic
  load. Preserve learning seats, curriculum proportions, whole microbatches,
  overlap, shared buffers, guards and objectives. Investigate rollout and learner
  regressions before launching. Report workers, environments per worker, warm
  live learning-player frames/s excluding recorded lead-ins, wall time and
  Discord pauses. Compare using the same accounting.

## Evaluations

- Use the [checkpoint league](docs/checkpoint_league.md) for strength comparisons.
  Register immutable checkpoints and retain the bank and completed games. Compare
  ratings within compatible profiles. Use fresh matched games across generations.
- Respect the requested game budget. Include mirrors in roster panels and swap
  sides. Batch requested matchups in one inference process. Group compatible
  inputs and balance actual player rows and work across GPUs. Flag batching or
  allocation problems before changing the plan.
- Before large panels, verify the actual worker stops at a **1% tail per matchup**
  across shards and both sides unless the user requests the full clock. Adjudicate
  remaining games by stocks and percent at the next barrier, include them and
  report the count. Report the decision as soon as the tail cannot change it.
