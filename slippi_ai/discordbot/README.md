# Discordbot Rewrite

This package is the independent clean rewrite of `scripts/discordbot.py`.
The old implementation is not imported or modified.

See the [runtime design](../../docs/discordbot_rewrite_design.md) for frame
invariants, recovery, and [remaining work](../../docs/discordbot_rewrite_design.md#remaining-work).

## Start On Training-host

Stop the old Discordbot first so the two services do not share the Discord
token, bot accounts, matchmaking identities, or GPU allocation.

On a fresh checkout, copy [service.example.toml](service.example.toml) to
`slippi_ai/discordbot/service.toml` and set machine-specific options there.
The service reads the same local path on subsequent launches. Keep this
file out of Git. Set `SLIPPI_LAN_IP` for integration tests on a LAN.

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

The host serves native JAX policy checkpoints. Each session owns its recurrent
state, previous controller, and RNG key. Inference uses FP16 weights and
recurrent state, and JIT packs observations when `models.compile` is enabled.
`models.gpu_memory_limit_mb` caps the JAX allocator; preallocation is disabled.
TensorFlow is not required by the service.
The shared JAX cache is `.cache/slippi-ai-jax` in the project root.
Set `JAX_COMPILATION_CACHE_DIR` to override the location.

Export training checkpoints before placing them in `discordbot/models`:

```bash
PYTHONPATH=. python scripts/convert_tf_checkpoint_to_jax.py SOURCE OUTPUT --policy-only
```

This converts legacy TensorFlow policies and strips optimizer, teacher, and value
weights from both legacy and native JAX checkpoints. Names, character support,
delay, and training metadata are retained. Keep training originals elsewhere;
the exported files are for inference only.

Before publishing a new model, run its GPU warmup and a real Dolphin game using
the server's actual code and environment. Catalog reload and preflight do not
execute each model; service startup warms only the default model.
Deploy required observation support alongside newer checkpoints, including their
match-clock and ledge-limit inputs. Check older models still work after such an
update.

All checkpoints receive full live observations, including projectiles and
Randall coordinates (`legacy_observation_compat=False`). Each checkpoint's
embedding configuration determines which fields its policy consumes.

A cold checkpoint is loaded only when no other session is active. This avoids
blocking the shared GPU with compilation while an existing game needs real-time
inference. Once a checkpoint is resident, any session can use or switch to it.

Alternatively, put `DISCORD_BOT_TOKEN=...` in the untracked file
`slippi_ai/discordbot/.env`. The launcher reads that file automatically.

The default configuration is `service.toml`. It matches the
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

Ray uses eight logical CPUs and starts workers on demand. Periodic internal
statistics and per-task timeline recording are disabled; warnings and errors
remain enabled. Native/system Ray logs rotate at 8 MiB with two backups. The
service log rotates at 16 MiB with two backups. Once a minute, service maintenance
also rolls over oversized raw worker stdout/stderr, retaining an 8 MiB tail and
two backups. These streams use copytruncate, so concurrent diagnostic lines can
be lost at rollover. Worker output stays in these files instead of being copied
to the driver console; Ray task exceptions still propagate to the service.
Avoid per-frame prints in workers.

The Training-host configuration puts Ray sessions on NVMe at
`/mnt/nvme-data/ray-discordbot`, not the root filesystem's `/tmp`. Set
`runtime.ray_temp_dir` to a short, writable path on other hosts (Ray's Unix socket
paths have a length limit). Startup retains the two newest stopped Discordbot
Ray sessions, plus any still-running sessions. Cleanup only removes directories
marked as belonging to Discordbot; other Ray jobs and their logs are untouched.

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

## Integration tests

Discordbot flow coverage uses real checkpoints, the production coordinator,
Ray model/session/worker actors, real shared-memory transport, the installed
libmelee, and online headless Dolphin. Do not add mocked workers, model hosts,
menu helpers, controller methods, or isolated unit tests for these flows.

Run from the repository root on a local machine with one available GPU, the
custom doubles Dolphin, the Melee ISO, the selected checkpoint files, and four
Slippi accounts (three configured bot accounts plus the client account):

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .linuxvenv/bin/python \
  -m slippi_ai.discordbot.tests.test_flows \
  --artifacts=/tmp/discordbot-integration-$(date +%s) \
  --force-lan-ip="$SLIPPI_LAN_IP"
```

The default checkpoint pair is `rl_doubles_d21_v6_72k` and `imitation_d18_v2`.
Override it with `--first-model` and `--second-model`; files must exist in the
configured model directory. The suite creates an isolated catalog and runtime
under the artifact directory. Missing dependencies or accounts fail the run;
there are no skips or substitutes. Run `--help` for account and host options.

The three scenarios are:

| Scenario | Actual behavior checked |
| --- | --- |
| `admission` | Invalid requests, duplicate interaction delivery, duplicate ownership, capacity, simultaneous one- and two-bot sessions with separate accounts/ports, responsive operations socket/HTTP activity, cancellation during real cold-model compilation, stopping one session without stopping its peer, and cancellation after a real Dolphin starts during launch. |
| `teams` | Three Fox bots enter with red/red/blue teams; a separate online Dolphin checks each bot's identity, character, and physical team in all three games. Real checkpoints switch only at game boundaries, then switch back. Completed LRAS replays must contain changing controller inputs for every bot. |
| `rematches` | Green Falco/Puff bots play two normal stock-exhaustion endings and enter a third game without recovery masking a stall. A real emulator is then killed while its peer is suspended; the entire group must be replaced, preserve configuration, and play again. |

Use `--case=admission`, `--case=teams`, or `--case=rematches` for a focused
failure. The human-side client sends real controller input to end games;
none of the bot behavior is replaced. During the last stock, a Python profile
callback observes real Slippstream returns and Console calls in the client. It
requires an actual end-game packet to return a non-game state before another
packet read, preventing fast LAN timing from hiding the postgame regression.
No transport or controller method is patched. The fault case shortens the real stall
deadline to ten seconds. Each scenario has a deadline and checks final account
capacity, policy registrations, transport shared memory, and actual emulator process cleanup.

`results.json` contains assertions' evidence, `source.json` identifies the
installed libmelee files, and the directory retains client observations,
replays, runtime logs, and final status. A run only passes after its assertions
and cleanup checks pass. Run against the exact dependency versions being
deployed; loading a different menu helper invalidates that evidence.

The suite checks training-host's activity endpoint before using shared accounts
and during each scenario, and aborts if production becomes active. It does not
reserve accounts in the separate production process; dedicated test accounts
are preferable when production is busy. Do not run it concurrently with another
suite using the same accounts. It never sends Discord messages. Discord command
registration is inspected locally, while command behavior is exercised through
the real service coordinator and operations API; gateway delivery and message
editing are outside this suite. Stock stealing, sudden death, and GPU actor
failure are also not established by these scenarios.

The production data plane retains one process per bot Dolphin. Bot Dolphins
run unthrottled until the custom build reaches its configured future-input
target; Python never paces them to the human client or mistakes that intentional
runahead pause for a stall.

Recoverable Dolphin failures restart that session's bot group and resume
matchmaking with the same settings. The stall deadline bounds blocked workers
and incomplete game boundaries. The menu timeout still expires unattended
sessions, including time spent retrying; GPU failures remain terminal.
