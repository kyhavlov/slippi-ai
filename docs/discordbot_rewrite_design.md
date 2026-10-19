# Discordbot runtime design

This describes the implementation in `slippi_ai/discordbot`. See the
[README](../slippi_ai/discordbot/README.md) for deployment and commands, the
[requirements](discordbot_rewrite_requirements.md) for the Discord contract, and
[remaining work](#remaining-work) for follow-up opportunities.

## Process ownership

| Owner | Responsibility |
| --- | --- |
| Discord process / `ServiceCoordinator` | User preferences, model catalog, account leases, launch tasks, cached status |
| `SessionRuntime` Ray actor | One lobby's frame loop, game boundaries, model switches, Dolphin recovery |
| `DolphinWorker` Ray actor, one per bot | Dolphin I/O, menuing, finalized observations, controller output |
| `ModelHost` Ray actor | All resident GPU checkpoints, compiled runners, isolated policy state per session |
| Temporary metadata actor | Read exported checkpoint metadata outside Discord |

Ray is the current transport and process manager. Each session has a supervisor
thread so status and stop RPCs can run while Dolphin reads block. Independent
Dolphins step concurrently. Observations and actions use shared memory; Ray
messages carry frame identities and slot references.

The coordinator owns admission on the asyncio event loop. Reserve the session,
accounts, and UDP ports before any slow launch work. A repeated interaction ID
returns the existing session. Release leases only after teardown.

## Models and warmup

Startup scans `discordbot/models` through the configured directory, validates
metadata and deployment resources, then loads and warms the default model on
the GPU before Discord login. Other checkpoints load on request while idle.
Loaded checkpoints remain resident, and active sessions may switch to a
resident checkpoint at a game boundary.

A service-owned warmup task gates subsequent launches, including launches of
already resident models. Cancelling the command that requested warmup does not
cancel its background compilation or release that gate. Admission is checked
again before starting another cold load.

The GPU host currently compiles one runner shape per checkpoint: the maximum
configured bot count. Smaller sessions are padded to that shape. Model weights
are shared; hidden state, previous controllers, and playstyle codes belong to
individual policy registrations.

An accepted switch stores a pending request. During menus the runtime registers
the replacement; at the next reset barrier it swaps registrations and retires
the old one. Preparation errors retain the current registration. Resolved
playstyles are recalculated against the destination checkpoint.

## Timing and frame identity

The custom doublesbot Dolphin sends local inputs early using its high online
buffer. All players need the compatible custom build. Python must allow bot
Dolphins to run ahead until Dolphin throttles at that target; ordinary throttled
60 FPS is not a measurement of available recovery headroom.

The implemented pipeline requires:

```text
checkpoint delay = online input delay + finalized-observation delay + 1
```

With policy delay 21 and online delay 15, the observation delay is 5 frames.
Reject a checkpoint whose delay cannot accommodate the one-frame pipeline.

For gameplay frame N:

1. Each worker publishes its own perspective of the same finalized frame.
2. The supervisor verifies equal frame numbers and marks the observation slot.
3. Workers receive the preceding inference result and advance independently.
4. GPU inference reads frame N while the workers produce frame N+1.

There is at most one inference result pending per session and one advance
pending per worker. Two observation slots and two action slots prevent readers
and writers from sharing an active slot. Tokens contain generation, game epoch,
and frame; consumers reject mismatched identities.

The finalized buffer replaces unpublished speculative frames with rollback
corrections. It emits contiguous frames only when both the delay and that
event's finalization boundary allow them. Missing gameplay metadata, missing
finalized frames, and excessive retained history are errors, never permission
to give predicted or discontinuous states to a model. Negative reset/countdown
frames are accepted without gameplay finalization metadata.

Controller actions are cached by epoch, bot, and frame so repeated frames retain
their first action. Menu and game boundaries clear delayed and rollback state.

## Match lifecycle and recovery

`MatchCoordinator` owns four phases:

| Phase | Advance rule |
| --- | --- |
| Menu | Advance ready workers independently |
| Reset barrier | Hold workers at frame -123 until every bot reaches the new game |
| Gameplay | Collect one frame from every bot and enforce equal finalized frames |
| Postgame drain | Advance menu peers while lagging workers finish the old game; hold only next-game reset frames |

Transient old-game frames in menus are drained without inference. A new game
increments the epoch and starts with safe initial controls. Stock stealing
neutralizes input, presses Start for one frame, then releases it even if revival
happens immediately. Game completion uses physical team stocks.

An explicit Slippstream `end_game` message returns a neutral non-game state
immediately, discarding any partial old-game observation. The worker can then
advance and flush controller input before waiting for the first menu packet.
Without this boundary, a final-frame rollback can leave Dolphin waiting for
input while libmelee waits for a menu packet, wedging one peer in postgame drain.
The repair is in the editable libmelee `console.py` dependency. The real
integration suite covers consecutive normal endings with final-stock timing
variation and rejects rematches that require recovery to escape a stall.

The libmelee menu helper checks the current online character selection on every
menu observation, rather than trusting a selection cached before a rematch.
A mismatch invalidates the cache; matching observations must still let
`choose_character` finish and release A before team setup. Promoting the cache
early can turn that inherited A release into a false team-color toggle.
Once selection and team setup are complete, autostart sends neutralized
Start press/release pulses based on the previously sent input. Online Ready
must not depend on the offline Ready-to-Fight banner or menu-frame parity:
spectator menu observations may skip frames. Error dismissal (Z) and the
postgame scores screen use the same pulse helper. Name entry, team setup,
and the offline banner gate remain distinct prerequisites.

The implementation is in the editable `libmelee/melee/menuhelper.py` dependency;
deployment must include that dependency change. The regression suite is
`slippi_ai.discordbot.tests.test_flows`, using online Dolphin games and actual
in-game character/team observations across consecutive games. The October 13 repair was validated in local headless online
rematches and deployed to training-host on October 13, 2026 (PDT). Production
startup and the installed regression tests passed.
The October 14 team-color regression was corrected and deployed after real
headless online Dolphin runs reproduced a requested blue bot entering red with
the broken helper and entering blue with the correction. The normal character
and team-selection methods ran in both checks.

If a worker disconnects, fails, stops advancing, or fails to complete a reset or
drain barrier, the runtime stops the entire lobby's Dolphin group and re-searches
with the same accounts, connect code, model, characters, teams, and playstyles.
It drains outstanding inference before reusing transport slots. A replacement
lobby enters a new epoch; normal reset handling resets recurrent state.

Recovery waits one interruptible second between attempts. The existing
`stall_timeout_s` bounds Dolphin waits and incomplete game boundaries; it is
not a frame-rate target. `menu_timeout_s` still expires an unattended session
and continues counting across failed recovery attempts. Stop remains available.
GPU failures and internal supervisor errors remain terminal and are recorded.

Workers stop Dolphin through libmelee. The supervisor also retains Dolphin
process identities and kills surviving process groups if a ready worker cannot
clean up. Startup collects readiness individually so completed workers remain
visible while another is starting. An initial launch has one deadline covering
warmup and runtime startup.

## Discord and diagnostics

Commands, autocomplete, embeds, message formatting, and launch-message retirement
live in `discord_ui/`. Runtime refactors should not change that interface.
The launch message stops updating after its first Playing state. Status and stop
use coordinator snapshots and do not depend on successful Discord message edits.

Telemetry writes structured events and coalesced status snapshots on a separate
thread. The local operations socket reads cached state. Session logs record
worker waits, recoveries, frame disagreement, model switches, and timing samples.

## Validation boundaries

Run the real integration suite documented in the package README. It uses the
production coordinator, model catalog and GPU host, real checkpoints, online
Dolphin workers, and an independent client observing actual game state. It
covers admission/cancellation, concurrent session isolation, all team colors,
character persistence, normal endings, LRAS, model switching, and forced
Dolphin-group recovery. Completed replays verify game endings and controller
output; final assertions verify resource release. Mocked flow tests were
removed on October 14, 2026 because they did not establish these behaviors.

Discord gateway delivery/message editing, stock stealing, sudden death, GPU
actor failure, and production runahead performance remain outside this suite.
Those properties require their own real integration scenarios; passing these
three scenarios must not be reported as coverage of them.

## Remaining work

| Size | Location | Opportunity and required evidence |
| --- | --- | --- |
| Medium | `inference/router.py` | Resident-model bookkeeping survives GPU actor death. Subsequent launches can reuse a dead handle. Add explicit host invalidation/recreation, with a two-session actor-death test proving a healthy host is never killed for an ordinary session error. |
| Medium | `inference/model_host.py` | Every session is padded to the maximum bot count. Benchmark warming exact batch sizes while idle, then serving each session's actual size. Include concurrent 1+2-bot sessions, compilation time, memory, and sampling correctness. No throughput improvement has been measured here. |
| Medium | `session/runtime.py` | Several policy registration/unregistration calls still wait synchronously, and retired registration references accumulate until teardown. Bound these calls and reap completed retirements, testing cancellation during a model switch and a hung GPU host. |
| Large | Ray actors and Dolphin construction | A Dolphin can start before its constructor returns readiness. The supervisor cannot yet identify that process if construction then wedges. Establish process ownership before launch, or use per-session OS process containment; test death at each construction stage before relying on forced cleanup. |
| Large | `session/runtime.py`, `inference/*` | Ray coordinates several RPCs per frame on one machine. A local process/pipe transport could reduce scheduling cost and process count, but must retain independent Dolphin readers, shared GPU inference, bounded slots, and the current overlap. Profile first; replacing Ray without measured headroom and fault-injection coverage would add risk. |

The action cache also scans its retained keys and copies controller structures
each frame. Profile it alongside observation conversion and Ray overhead before
changing eviction or rollback behavior. A faster loop is useful only if it does
the same work and preserves input identity.
