# Controller execution limits and human-like inconsistency

Historical record: settings and status below are dated observations. For current operation, see the [experiment index](../experiment_journal.md) and [imitation training](../imitation_training.md).

Reference updated September 14, 2026. This document preserves the original input
study. The subsequent [v1 executor](../controller_nerfs.md) is now
implemented; see its [validation results](../controller_nerfs_validation.md).
It is opt-in and remains disabled in the running v48 job.

## Evidence and artifacts

The [full input study](../../reports/triage/controller_audit_20260914/report.md)
contains definitions, three figures, representative controller traces, per-character
results, limitations, and offline cap comparisons. The adjacent
[execution-noise proposal](../../reports/triage/controller_audit_20260914/execution_noise_proposal.md)
records the follow-up design discussion. Dated decisions and corrections are in
[the experiment journal](../experiment_journal.md).

The subsequent [Cody repeated-execution study](../research/cody_execution_calibration.md)
uses 768 identity-verified games to measure wavedash, shine–wavedash and ledgedash
timing. It challenges the original noise magnitudes and retires the blanket
six-frame SDI-zone guard as the default candidate because of ordinary-movement
interference. Its numbers and caveats supersede uncalibrated recommendations
below; no controller restrictions are active.

Detailed reports are ignored artifacts retained on the workstation and at
`/mnt/nvme-data/slippi-ai/reports/triage/controller_audit_20260914/` on training-host.
Raw human replay files and compact human/AI input traces remain on training-host.
Manifests retain the original replay identities, hashes, model, native library,
settings and source paths. This document preserves the essentials for a fresh
checkout where the detailed artifacts are absent.

The study compared 96 historical v31-20000 simulator self-play doubles games
with 96 human doubles and 64 human singles replays. There were 896 player-games:
1,113 active AI player-minutes, 1,055 human doubles minutes and 298 human singles
minutes. The doubles comparisons share initial character rosters and stages,
not team assignments or opening positions. Seven doubles characters were sampled;
Yoshi appears only in the human singles sensitivity sample. Human hardware and
intended actions are unknown. These are input observations, not a calibrated
human execution model or a measured attribution of playing strength.

| Final metric | v31 20k | Human doubles | Human singles |
|---|---:|---:|---:|
| Thresholded global APM | 679.0 | 649.5 | 656.5 |
| Main-stick movements of at least 0.3 per minute | 475.3 | 440.0 | 465.0 |
| Deep same-direction returns within 3 frames, total | 438 | 13 | 1 |
| Those returns during damage hitlag, total | 54 | 0 | 0 |
| Sharp turns of at least 90 degrees per damage-hitlag minute | 21.6 | 4.1 | 7.2 |
| Physical button presses per active minute | 130.3 | 124.7 | 118.9 |

Coordinates are −1 to +1. A deep return requires a signed axis to retreat to
at most 0.3 and re-enter at least 0.7 within three frames of its previous entry.
This excludes small threshold chatter; it is not the complete SDI acceptance
rule. The active-time-adjusted AI/human-doubles return ratio was 31.9x and the
excess appeared in every sampled doubles character. Zero observed human events
in hitlag does not establish impossibility. Shield hitlag did not show broad
AI overactivity. Near-opposite reversal peaks were sometimes higher in human
traces; the AI did not sustain every-frame alternating opposite directions.

| Offline candidate | AI impact | Human doubles impact | Human singles impact |
|---|---:|---:|---:|
| Three-frame main-stick update cooldown | 14.135% of frames | 13.512% | 14.869% |
| Main-stick travel capped at 1.5/frame | 0.154% of frames | 0.074% | 0.151% |
| Same-button presses at least four frames apart | 0.625% of presses | 0.063% | 0.042% |

These are independent causal filters over fixed traces, not closed-loop strength
results. Main-stick travel limits were more selective during damage hitlag.
Broad holds affect ordinary human inputs almost as much as AI inputs. Prefer
investigating narrow retrigger limits, travel limits and button cooldowns
separately. A production retrigger rule must account for actual tilt resets,
controller quantization and UCF, including possible diagonal bypasses.

Analysis resolves rollback by keeping final frame occurrences, aligns input t
with post-state t−1, excludes inactive/respawn/reset transitions, maps native
observation slots to physical ports, and compares physical analog triggers on
both sides. The preliminary human APM of about 661 was superseded by 649.5 after
trigger parity was corrected; stick findings were unchanged. Full checks and
corrections are retained in the report and journal.

## Desired system

The user wants restrictions that also work in Dolphin without changing the game
engine. Some reduction in dash-dance and aerial-control precision is desirable.
The broader target is execution inconsistency approximating strong humans,
even after substantial policy training.

Use a stateful executor per player between decoded policy commands and the
Dolphin/native controller boundary. The same executor should run during training,
evaluation and deployment. Its state and timing advance with simulation frames,
not wall-clock time. Keep requested and executed controls distinct and recorded.

Suggested components, all uncalibrated:

- **Transition timing variation:** small fresh variation in button presses,
  releases and stick movement onset. Preserve event ordering and causality;
  an early execution requires an already queued command. Keep predictable base
  reaction delay separate from motor variability.
- **Stick placement variation:** correlated angle/magnitude error when moving to
  a target. Neutral, long holds and full cardinal positions should remain more
  stable than rapid movements to precise intermediate angles.
- **Movement-dependent error:** increase variation during fast travel, abrupt
  reversals and repeated movement. Do not shake every held input with independent
  frame noise; that could create extra threshold crossings or SDI taps.
- **Coordination variation:** combine shared timing variation across components
  with smaller independent residuals. A shared delay alone preserves all relative
  button/stick timing, whereas fully independent jitter can destroy easy chords.
- **Hard physical limits:** enforce retrigger, press-rate and travel constraints
  on final output so stochastic perturbations cannot generate prohibited patterns.
  Consider equivalent input families such as X/Y and L/R without conflating
  different legitimate uses of those buttons.

Fixed bias or delay can be compensated for with training. Fresh residual
variation should remain unpredictable to the policy, with reproducible seeds
for audits but no exposed foreknowledge. Learning safer timing and more forgiving
techniques under the constraints is desirable. This does not establish a specific
human-equivalent success ceiling in advance.

The conceptual motivation for movement-dependent noise is supported by
[Harris and Wolpert (1998)](https://doi.org/10.1038/29528); this work does not
supply Melee-specific parameter values. Higher policy sampling temperature or
random wrong-button substitutions would change decisions as well as execution
and are not the preferred starting point.

## Calibration and next questions

Start with three ingredients: transition timing variation, correlated
movement-dependent stick placement error, and hard input limits. Measure each
independently before combining them. No noise magnitude, correlation duration
or human-equivalent difficulty profile has been selected.

Calibrate conditional execution success and timing/angle spread across
techniques and difficulty levels: short hops, wavedashes, repeated movement,
shield drops, precise recoveries, SDI and button–stick coordination. Use strong
human reference data with reasonably identifiable intended actions. Ordinary
replay input frequency does not identify intent or the reason for a failure.

Validate in Dolphin and the persistent checkpoint league, including escapes,
repeated-hit survival, recovery failures, and strength. Human gameplay feedback
is still needed. A training integration must keep intent, executed controller
history, rollout actions and policy probabilities consistent. It must not use
privileged current game state to bypass the model's reaction delay.

## September 14 ruleset review — revised proposal, not implemented

Reviewed the [Genesis controller FAQ](https://www.genesis.gg/meleerules), its
[technical rules](https://github.com/CarVac/MeleeConchRuleset/blob/0ffc24db9f604d2ef26e09ac1b50c12bf3ab6030/ruleset.md),
the linked [summary and rationale](https://docs.google.com/document/d/1abMqoatAGh_ZhQD1qJaQx6YqFAppCjU5KyF3mgvDQVw/edit),
and the [New England alternative](https://docs.google.com/document/d/1iZ_bNQijCFqsMoNB_i6f39LuzU_9tFfbC157RfVP-AM/edit).
The Genesis FAQ is dated February 10, 2026; the technical file's latest commit
is December 9, 2025. Adoption is event-specific. These documents are references
for controller restrictions, not measured expert execution-success curves.

Revised recommendation: prioritize targeted SDI transition handling and small
destination fuzzing; investigate restricted coordinate access and input-history
rules before choosing broader movement noise. Defer the previously suggested
generic four-frame button cooldown and simple travel-speed cap as defaults.
Keep human timing/coordination uncertainty as a separate proposed component.
The observed AI retrigger excess supports prioritization, but the study's
deep-return metric is not identical to the ruleset's SDI-zone definitions.

Implementation questions remain: a sub-frame travel filter can disappear if
every command reaches its target before the next game poll; account for command
onset and sampling phase without granting earlier reaction. Compare requested
coordinates, actual firmware output, game quantization, and policy discretization.
Do not blindly add travel noise to both sticks or translate physical button
placement rules into arbitrary global cooldowns. A policy controls combinations
without human finger coordination costs even when every output is legal.

The proposed experiment would separate controller restrictions from motor
uncertainty, then evaluate their combination after adaptation. No controller
implementation, training change, or new evaluation was authorized or launched.

The subsequent request for exact implementation details is captured in
[the v1 proposal](../controller_nerfs.md): causal event queues,
specified noise distributions, a numerical movement-load rule, and explicit
SDI rejection behavior. Its conservative SDI guard is a candidate approximation,
not a claim of tournament-firmware equivalence or calibrated human execution.

## Cody follow-up — retain targeted SDI restrictions

User supports calibrating execution variability toward Cody's observed timing,
and reports that the model's SDI is an especially egregious non-human gameplay
behavior. This observation is distinct from the historical v31 input measurements.
Rejecting the broad zone cooldown does not reject a hard SDI restriction.

Retain two targeted candidate families: rapid deep returns to the same direction,
and repeated cardinal/diagonal or adjacent-diagonal oscillations that can retrigger
SDI without a full neutral return. A same-axis threshold alone is insufficient
because diagonal SDI also depends on magnitude and orthogonal tilt history.
Keep this in the controller executor for both backends, using input history.

Use the ruleset's 5.5-frame repeating-pattern restriction as a reference; a
six-frame repeat interval is the initial integer-frame candidate. It is not a
global six-frame cooldown on all direction changes, and is not Cody-calibrated.
Preserve an initial directional entry and the explicitly permitted initial
cardinal-to-diagonal pair. Ordinary one-way motion/reversals must not consume
a shared neutral-exit budget. Compare pattern-specific output transformations
instead of reusing the rejected hold-last-vector algorithm for every zone entry.
This is a mechanism recommendation, not a completed firmware-equivalent state
machine or a guarantee that no novel rapid SDI pattern can bypass it.

Validate the final controller output after timing/placement noise against native
SDI acceptance, tilt history and the enabled UCF profile, including diagonal
bypasses. Human motif/controller-change rates and actual SDI counts/displacement
must both be assessed. An input-only filter can also affect DI and movement;
do not promise that all non-SDI behavior is untouched. Timing noise is a separate
consistency cost and cannot replace a hard defense against repeated retriggers.
