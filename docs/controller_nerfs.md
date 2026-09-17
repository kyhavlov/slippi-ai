# Controller nerfs v1 — implemented September 14, 2026

The configurable executor is implemented and validated in the workspace.
The running v48 restricted-17 job remains unchanged, with execution nerfs disabled.
See [validation results](controller_nerfs_validation.md) and the earlier
[Cody calibration](research/cody_execution_calibration.md). The original proposal remains
in `reports/triage/cody_execution_20260914/original_v1_proposal.md`.

## Configuration and activation

`slippi_ai/controller_nerfs.py` owns the versioned configuration and shared
C implementation. The authoritative value is
`checkpoint['config']['controller_nerfs']`. Missing metadata means disabled;
evaluation and Discord automatically honor each model's saved configuration.
Unsupported versions and invalid values raise errors.

New RL training opts in with:

```bash
--config.controller_nerfs.enabled=True
```

The TensorFlow and JAX `run_lib` entrypoints expose the same fields. Their
`train_two_lib` entrypoints use `--config.p1.controller_nerfs.enabled=True`
and the corresponding `p2` flag. Unspecified fields inherit the restored model's
configuration; an explicit field override changes only that field. All effective
values are saved in the model config and preserved by TF-to-JAX conversion.

| Field | Enabled v1 default | Meaning |
| --- | ---: | --- |
| `shared_delay_probability` | 0.02 | Shared chance of one extra frame |
| `independent_delay_probability` | 0.02 | Per-channel chance of one extra frame |
| `placement_units` | 1 | Main-stick error in signed raw units |
| `placement_correlation_frames` | 4 | Minimum interval between placement draws |
| `sdi_repeat_frames` | 6 | Directional re-entry interval; zero disables guard |

For a guard-only configuration, set both delay probabilities and
`placement_units` to zero. For noise only, set `sdi_repeat_frames=0`. Setting
`enabled=False` bypasses executor construction and its RNG/history allocations.
These are starting parameters, not an identified human-equivalent fit.

## Build

Build the CPython extension after changing its C source, using the project's
Python environment:

```bash
python setup.py build_ext --inplace
```

This requires a C compiler and Python development headers. The extension is
also declared in `setup.py` for package builds. There is no runtime compilation
or Python fallback. Linux builds are verified; the Windows compiler settings
are supplied but were not exercised in this validation.

## Shared execution boundary

The executor consumes decoded requests after the existing policy action delay,
at the actual environment step. Native `SimBatchedEnvironment.advance` owns
execution and actual-reset handling, including multiprocess workers. Every
policy-driven Dolphin send now goes through `controller_lib.ControllerSender`:
local evaluation, instant-match testing, `eval_lib.Agent`, rollout environments,
and both Discord implementations. That sender uses the same batched core with
one lane. Only it calls the raw `send_controller` transport.

Discord sends model configuration once in registration/game-start metadata.
The sender caches 512 executed frames for rollback and reuses those exact
outputs. Rollback beyond retained history raises an error. Game starts reset
queues and pattern history; stock changes and rollout boundaries do not. Native
held/reset-pending lanes freeze. Random streams are private to each player,
consistent across worker partitioning, and retained across fresh-game resets.

`slippi_ai/_controller_nerfs.c` owns one state machine for timing, placement,
RNG and SDI. The simulator writer combines input encoding, optional intent
capture, and executed-controller history writes in one call. The same writer
handles legacy models with the nerf state machine bypassed. Dolphin uses the
same state machine through the existing `ControllerSender` adapter. Stable
holds avoid redundant calculation while preserving RNG progression, queued
deliveries and blocked-target retries. Snapshot layout remains unchanged.
The old NumPy algorithm is retained only as an equivalence-test oracle.

There are no added per-frame IPC payloads, GPU calls, or device transfers.
Equal configurations are batched. The compiled kernel updates numeric state in place; a
three-slot ring handles the bounded extra delay. Simulator interface subclasses
forward base constructor options instead of repeating configuration signatures.

## Event timing and placement

Channels are main-stick XY, C-stick XY, shield (analog shoulder and digital L/R
jointly), and A/B/X/Y/Z individually. D-up passes through. Each changed channel
creates an event; unchanged holds create none. Each frame draws shared
`G ~ Bernoulli(p_shared)` and per-channel `I ~ Bernoulli(p_independent)`.
Schedule the entire channel at `max(frame + G + I, previous_due_time)`.
Later requests win equal-time collisions. Press/release events can therefore
collapse into an unobserved tap. There is no separate drop or minimum-hold rule.
At defaults the nominal extra delays are 96.04% / 3.92% / 0.04% for 0/1/2 frames.
Queue ordering also affects realized timing.

Main-stick coordinates become signed raw units using
`clip(floor(160 * axis + 0.5) - 80, -80, 80)`. On a target change, each error
component is -1/0/+1 with probabilities 0.25/0.50/0.25, scaled by
`placement_units`. Reuse the vector until at least four frames have elapsed
since its draw. A held target never drifts or redraws. Axis targets at zero or
+/-80 stay exact. Convert back with `(raw + 80) / 160`; do not re-bucket through
policy bins. C-stick and shoulder have timing variability but no placement noise.
No movement-load multiplier is implemented: the earlier proposal lacked a
calibrated relationship between input activity and execution errors.

## SDI repeat guard

The guard runs after timing and placement. It uses controller history only,
without character, action-state, or hitlag access. Game radial clamping and
axis deadzones define four cardinal and four diagonal strong-input zones.
The guard tracks tilt activation, short UCF activation history, zone re-entry,
and signed strong-axis returns after retreat. A repeated eligible entry within
six frames is attenuated along its requested direction to radius at most 55
raw units, below the SDI magnitude threshold. The latest held target is retried
on subsequent frames; it becomes available when its cooldown expires.

This preserves the first cardinal-to-diagonal pair and first reversal. A return
from a diagonal to its shared cardinal does not consume a new activation.
Signed-axis history catches returns that change zone while repeating the same
strong axis. There is no global neutral-exit cooldown or ban on the first
transition between adjacent diagonals. Those broader candidates were rejected
for excessive interference with completed Cody movement techniques.

This is a targeted repeated-input restriction, not a global SDI speed cap or
controller-firmware equivalence claim. Synthetic patterns and historical native
callback tests validate the measured cases; novel patterns and gameplay effects
remain possible. The filter can affect movement/DI outside hitlag.

## Learning feedback and replay continuation

Previous-action conditioning and sampled PPO actions/log-probabilities remain
requested inputs. Executed output is recorded separately at full controller
precision. Teacher KL keeps its existing meaning. The actual enabled-rollout
test verifies matching actor/learner likelihoods while requests and executed
controls differ.

The current v48 policy has `with_controller=false`, three 1,536-wide LSTM layers,
and an autoregressive controller head. It receives one explicit previous request
and older history through recurrent state; its 21-frame action queue is not an
input stack. Writing executed controls into environment history does not add
explicit execution feedback to that policy. No new input feature or model shape
change is included. It can learn consequences through subsequent game states.
A future explicit feedback feature would need a separate optional self-only,
observed-frame-aligned input and checkpoint migration.

Natural-endgame captures retain requested history, executed history, and final
executor state (including pending events and RNG). Survivor remapping restores
that state. Historical warmup uses executed controls without applying noise
again; forced policy history uses requests. Tests verify identical continuation
with pending policy/executor queues and a remapped natural 2v1 start.

Surviving models must have matching execution configurations in donor and
receiver slots. Mixed legacy/enabled captures are supported, including when the
only enabled donor player is eliminated. Static curriculum captures lack intent
and executor state, so enabling execution with that older bank format raises an
explicit error. Fresh games and natural-endgame starts are supported.

Executor snapshots provide deterministic local continuation. Ordinary training
checkpoints do not save every live environment, so this does not establish
bitwise whole-training resume.
