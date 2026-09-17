# training-host NVMe copy — 2026-09-09

The full server install has been copied and validated at
`/mnt/nvme-data/slippi-ai`. The original `~/git/slippi-ai` is retained.
This completes the requested initial copy/verification phase; production
services and the main RL run have not been restarted. Local training-host sync
and match-data pull scripts now default to the new directory, as do current
workflow instructions. Historical experiment records retain their original paths.

## Copy and environment

- Copied 123,493 filesystem entries, including experiments, models, data,
  reports, assets, dot directories, and all three virtual environments.
- Approximately 490 GB logical data / 455 GiB disk usage. Copy took 597 seconds;
  approximately 3.2 TiB remains free on the new filesystem.
- A subsequent complete `rsync -aHAXnc` checksum comparison reported no changes
  before relocation. Hard links, symlinks, modes, and extended attributes were
  included. Non-root copying changed ownership of 30 previously root/tcpdump-owned
  historical entries to the local user; their content and modes are preserved. Details are
  in the ownership audit.
- Retargeted 371 internal absolute symlinks and updated 68 venv entry-point,
  activation, and metadata files. No internal symlinks still target the old install.
- All 164 main-environment package versions and the TensorFlow build configuration
  match the original. No packages were reinstalled. All three venvs activate with
  the new prefix and resolve their own pip installations.

The main environment retains Python 3.11.11, custom TensorFlow
`2.20.0.dev0+selfbuilt` (CUDA 12.8.1, including Blackwell `compute_120`), and
JAX/jaxlib 0.10.0 with CUDA 12.9 packages. The machine's default CUDA symlink
points at 13.0, but that does not describe the versions used by these packages.

## Verified operation

- 3 JAX learner tests and 30 native reward tests passed.
- TensorFlow GPU forward/gradient computation and JAX GPU FP16 compiled
  forward/gradient computation passed. Neither process mapped files from the
  old Slippi-AI install.
- TensorFlow LSTM imitation ran its 10-second training window on the copied toy
  data, logging through step 333. Its periodic checkpoint at step 1 reloads with
  finite parameters. The fixture needed a temporary sharded view because the
  existing toy file layout predates the loader's sharding convention; copied
  dataset files were not altered.
- Native JAX RL restored the copied current checkpoint and completed exactly
  three policy updates, step 13795 → 13798. Policy optimizer count advanced by 3,
  value optimizer count by 9; all 794 floating-point state arrays are finite.
  Both the teacher and the active source snapshot were loaded from the new drive.
- The production checkpoint in the new copy remains byte-identical to the original
  after validation. Only a disposable canary checkpoint's path metadata was rebased.

The RL canary used 80 environments (32 singles, 48 doubles), FP16 and the pinned
September 7 native library. It processed 57,600 physical environment frames in
approximately 172 seconds including initialization, compilation, and saves
(335 environment frames/s). This short, small-batch canary is not a production
throughput measurement. There were no Discord pauses: the user explicitly
authorized bounded validation with Discordbot offline after the reboot.

## Runtime setup

For a new shell on training-host:

```bash
cd /mnt/nvme-data/slippi-ai
source .venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_FORCE_GPU_ALLOW_GROWTH=true
```

For compiled TensorFlow imitation, use the CUDA 12.8 toolkit selected by the
existing user shell configuration:

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
```

Fresh noninteractive shells otherwise selected `/usr/bin/ptxas` from CUDA 12.0,
which failed Blackwell compilation. The successful LSTM test used the explicit
12.8 setup above. An earlier tiny GRU configuration with the bundled 12.9 compiler
stalled and was stopped; that configuration is not validated by this migration.
The test changed both model shape and toolkit, so it does not isolate the cause
of that stall.

The JAX RL validation used its normal bundled CUDA toolchain, with that
TensorFlow-specific `XLA_FLAGS` override unset. Its native dependencies remain:

```bash
export MSL_ROOT=~/git/melee-sim-light-decomp
export MSL_DATA_DIR="$MSL_ROOT/data"
export MSL_CORE_LIBRARY="$MSL_ROOT/build/melee_core/rewards_20260907/python-release/libmelee_core.so"
```

The actual actor-head run uses the preserved source snapshot at
`reports/triage/policy_win_probability_20260909/source`, which is newer than the
server install's top-level application sources. Validation used that snapshot
for current-checkpoint RL, as the original launcher did.

## Before retiring the original directory

Historical launch scripts and checkpoint metadata still contain absolute
`~/git/slippi-ai` paths. The runtime symlinks and venv launchers were
relocated, but historical records and production checkpoints were preserved.
A later cutover should either retain the old pathname as a compatibility symlink
to the NVMe install, with the old directory retained under a backup name, or
retarget the selected launchers/checkpoint metadata explicitly. Validate the
chosen production launch before deleting any backup. The server Samba
`botreplays` share also still exports the original directory; its server-side
share path must be changed at service cutover for the local replay mount to
follow new recordings.

External dependencies outside this install were not moved: the pyenv interpreter,
libmelee and simulator checkouts, system CUDA toolkits, and W&B cache logs. Two
already unresolved external W&B log links remain as they were. Both environments
also retain the same pre-existing pip metadata warning: `tf-keras` 2.19 declares
TensorFlow <2.20 while the installed TensorFlow is the custom 2.20 development
build. The functional checks above pass without replacing that build.

The September 10 Discordbot repair corrected the NVMe venv's editable
`melee-sim-light` install from `melee-sim-light-alt` to the canonical checkout:

```bash
cd /mnt/nvme-data/slippi-ai
.venv/bin/python -m pip install --no-deps --no-build-isolation \
  -e ~/git/melee-sim-light-decomp
```

The old package lacked `melee_sim.reward`: the service could log into Discord
and load its default model, but every session's Ray actor failed to import.
Preflight now imports the session runtime in a Ray worker before Discord login.
Check that deployment path as well as model inference after moving an install.

Audit scripts, package inventories, checksum results, relocation manifest, and
validation logs are on training-host at `~/slippi-ai-migration-20260909/`.
`validation_results.json` records final checkpoint/counter checks. Disposable
smoke checkpoints are in that audit directory, not in the production experiment.


## Experiment archive and raw dataset — September 9 follow-up

Experiment archiving, replay ZIP publication, and the mass dataset copy are
complete. The copy finished at 19:24 UTC on September 9: 205 archives and
1,446,587,988,281 bytes, verified by normal rsync transfer checksums and matching
file sizes. Completion is recorded in
`~/slippi-ai-data-20260909/raw_sync.completed` and `raw_sync_result.json`.
Local `sync_to_d2.sh` and `pull_match_data.sh` now use the NVMe
root, and their shell syntax plus the sync dry run pass. Non-training-host paths
and historical experiment records remain unchanged.

The approved NVMe keep list is:

- `experiments/jax/rl/v21_rewards_20260907` — current JAX run.
- `experiments/doubles_delay_21_v21` — imitation source.
- `experiments/rl/rl_doubles_delay_21_v31` — comparison run.
- The separate `discordbot/models` files and dependencies outside `experiments`.

The other 111 run directories were moved to
`/mnt/bulk-public/media/melee-ai/experiments/slippi-ai-nvme-20260909/`.
Each network copy uses normal rsync transfer verification, followed by file-size
and unchanged-source checks before removing its NVMe files. At the user's
request, the additional full checksum rereads were removed from both the
experiment archive and dataset transfer jobs. A symlink at the original experiment path preserves
existing references. The archive reclaimed 200,011,441,599 bytes (about 186 GiB);
experiments now occupy about 111 GiB on the NVMe. All 111 archive links resolve,
the three kept run directories remain local, and all 19 Discordbot model files
remain in place. The older network backup and original home-drive install
are retained.

All 204 existing ZIPs (1,427,221,898,636 bytes) from
`/mnt/bulk-public/media/melee-replays/Raw/` were copied recursively to
`/mnt/nvme-data/slippi-ai/data/Raw/`, preserving the `Player/` hierarchy.
`Slippi_Public_Dataset_v3.zip` is explicitly excluded. No extraction or parsing
has been launched.

The two requested replay folders contain 7,470 server and 6,000 local `.slp`
files, 80,820,848,847 bytes in total. `phillip_doubles_sep_2026.zip` combines
these with exact-content deduplication and separate source prefixes. The verified
19,366,089,645-byte ZIP contains 13,424 unique replays (46 exact duplicates
removed) and is now at the top level of both Raw directories. Each published
copy matches SHA-256
`1e77c72b36cdc04ea47730d9e051b115984ea2d45136acf55e92aecc33f76d50`. Original
replays are retained; the source-to-member SHA-256 manifest is in the audit.

Server audit: `~/slippi-ai-data-20260909/`. Server tmux sessions:
`nvme-experiment-archive` (`archive_experiments.log`) and `nvme-raw-sync`
(`sync_raw_parallel.log`; per-stream progress in `raw_shard_0.log` through
`raw_shard_3.log`). Local audit: `reports/triage/nvme_data_20260909/`; sessions
`phillip-replay-zip` (`build_replays.log`) and `phillip-replay-publish`
(`publish_replays.log`). Completion markers and JSON results distinguish a
finished stage from a stopped process.
