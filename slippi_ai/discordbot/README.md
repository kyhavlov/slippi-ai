# Discordbot Rewrite

This package is the independent clean rewrite of `scripts/discordbot.py`.
The old implementation is not imported or modified.

See the [runtime design](../../docs/discordbot_rewrite_design.md) for frame
invariants, recovery, and [remaining work](../../docs/discordbot_rewrite_design.md#remaining-work).

## Start On training-host

Stop the old Discordbot first so the two services do not share the Discord
token, bot accounts, matchmaking identities, or GPU allocation.

From the local repository root, use the normal training-host sync workflow. It
includes the complete rewrite package while excluding its local token and
runtime artifacts:

```bash
./sync_to_d2.sh
```

Then, from the repository root on training-host:

```bash
export DISCORD_BOT_TOKEN='...'
./slippi_ai/discordbot/start_discordbot.sh --preflight-only
./slippi_ai/discordbot/start_discordbot.sh
```

The preflight imports the session runtime in a Ray worker and validates every
checkpoint's metadata, model delay plan, GPU
availability, Dolphin and ISO paths, bot identities, UDP allocation, writable
directories, and token presence. It does not start a model host, compile a
model, log in to Discord, or begin Dolphin matchmaking.

Normal startup creates one shared GPU process and loads/JIT-compiles
only the configured default checkpoint before logging in to Discord. Additional
checkpoints are loaded into the same process only when requested and remain
available for later sessions and game-boundary switches. Selecting a model with
`/agent` also loads it immediately when the service is idle. Models are never
run on CPU.

The host selects TensorFlow or JAX from each checkpoint's saved policy parameters.
Both backends share the session protocol and fixed maximum batch shape. Each JAX
session owns its recurrent state, previous controller, and RNG key. JAX uses FP16
computation and recurrent state with FP32 master weights, matching simulator
training, and JIT when `models.compile` is enabled; `models.jit_compile` controls TensorFlow
XLA compilation. `models.gpu_memory_limit_mb` caps each backend's allocator
separately, so serving both can use twice that budget plus GPU context overhead.
JAX preallocation is disabled before GPU initialization.

All checkpoints receive full live observations, including projectiles and
Randall coordinates (`legacy_observation_compat=False`). Each checkpoint's
embedding configuration determines which fields its policy consumes.

A cold checkpoint is loaded only when no other session is active. This avoids
blocking the shared GPU with compilation while an existing game needs real-time
inference. Once a checkpoint is resident, any session can use or switch to it.

Alternatively, put `DISCORD_BOT_TOKEN=...` in the untracked file
`slippi_ai/discordbot/.env`. The launcher reads that file automatically.

The default configuration is [service.toml](service.toml). It matches the
training-host setup: the doublesbot AppImage, online delay 15, three bot accounts,
one shared GPU model process with a prewarmed default model, JIT compilation,
headless custom mode and rendering/audio disabled. Set `force_lan_ip` locally when required.

The service permits at most two sessions and leases the three bot accounts
exclusively across them. A session requesting two bots can coexist with one
requesting one bot; another launch is rejected until enough identities are
released. Slippi UDP ports are reserved by the same launch transaction.

Service output is written to `discordbot/logs-v2/service.log`, structured
events to `discordbot/logs-v2/events.jsonl`, cached status to
`discordbot/runtime-v2/status.json`, and failure captures to
`discordbot/incidents-v2/`.

## Inspect A Running Service

Other GPU workloads can check session activity over HTTP:

```bash
curl --fail --silent http://127.0.0.1:8765/activity
# {"active_sessions": 0}
```

Pause while `active_sessions > 0`; resume when it returns to zero. The count
changes as soon as a session is reserved and remains positive through launch,
matchmaking, gameplay, recovery, and cleanup, including failed launches. It is
read directly from the registry, with no status-poll delay or response caching.
Polling every 100 ms gives roughly that detection latency; this is not a push
notification. Workloads are responsible for actually pausing and resuming, and
should stay paused on request failure if bot priority must be guaranteed.

The endpoint starts with the Discord service and defaults to loopback only.
Set `[runtime].activity_host` and `activity_port` in `service.toml` to change
the bind address. HTTP exposes only the count; administrative operations stay
on the local Unix socket.

```bash
python -m slippi_ai.discordbot.ctl status
python -m slippi_ai.discordbot.ctl models
python -m slippi_ai.discordbot.ctl session SESSION_ID
python -m slippi_ai.discordbot.ctl explain SESSION_ID
python -m slippi_ai.discordbot.ctl events SESSION_ID --limit 200
python -m slippi_ai.discordbot.ctl capture SESSION_ID
python -m slippi_ai.discordbot.ctl stop SESSION_ID
```

Every command accepts the global `--json` option before the command name.
Read operations use cached coordinator state and do not probe Dolphin or model
workers synchronously.

When adding a checkpoint, keep the existing default model unless the user
explicitly requests changing it. Configure the new checkpoint's own entry in
`models.character_defaults` and verify both default-name resolution and dropdown
labels for each character. Copying the selectable name list does not carry these
defaults forward. `reload-models` reloads checkpoint metadata and the model ID
default; changes to the TOML character-default mapping require a service restart.
Each character accepts a single name or an ordered list, such as
`JIGGLYPUFF = ["Dragunov", "Darkatma"]`: the first name is the default and the
remaining names appear next in the playstyle choices, ahead of other names.

Offline preflight uses the same deployment and model metadata checks as normal
startup:

```bash
python -m slippi_ai.discordbot.ctl preflight \
  --config slippi_ai/discordbot/service.toml
```

## Source Map

- `domain.py` defines stable values, phases, snapshots, and errors.
- `config.py` owns strict TOML parsing and validation.
- `model_catalog.py` scans checkpoint metadata in an isolated process.
- `coordinator.py` owns admission, sessions, preferences, and cached status.
- `resources.py` owns atomic capacity leases.
- `session/state_machine.py` owns menu, drain, reset, and gameplay transitions.
- `session/frame_pipeline.py` owns finalization and rollback action identity.
- `session/dolphin_worker.py` owns one Dolphin process and controller hot path.
- `session/runtime.py` supervises one complete session.
- `inference/model_host.py` owns loaded models and per-session recurrent states.
- `inference/shared_memory.py` transports observations and actions.
- `discord_ui/` translates Discord interactions and renders snapshots.
- `operations.py` and `ctl.py` provide the local machine-readable control path.
- `telemetry.py` owns structured events, status files, and incident captures.

## Validate Locally

```bash
source .linuxvenv/bin/activate
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python -m unittest discover \
  -s slippi_ai/discordbot/tests -t .
```

The end-to-end local exercise uses the production coordinator, real model
checkpoints, three production bot Dolphins, one model-controlled client Dolphin,
and four consecutive games. It switches among three checkpoints in the shared
GPU process and verifies final process, capacity, and session cleanup:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .linuxvenv/bin/python \
  -m slippi_ai.discordbot.real_dolphin_check \
  --force-lan-ip="$SLIPPI_LAN_IP"
```

The command prints the artifact directory on success. It contains all replay
files, the client log, the per-session orchestration log, and Dolphin logs.

The production data plane retains one process per bot Dolphin. Bot Dolphins
run unthrottled until the custom build reaches its configured future-input
target; Python never paces them to the human client or mistakes that intentional
runahead pause for a stall.

Recoverable Dolphin failures restart that session's bot group and resume
matchmaking with the same settings. The stall deadline bounds blocked workers
and incomplete game boundaries. The menu timeout still expires unattended
sessions, including time spent retrying; GPU failures remain terminal.
