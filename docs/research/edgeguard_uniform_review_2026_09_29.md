# Uniform edgeguard sampler: implementation and 128-case review

The requested sampler is implemented locally and the complete random review
sample is available in the [local gallery](http://127.0.0.1:8017/tools/viewer/).
All 128 initial attempts are retained and replay exactly. The implementation
passes its mechanical checks, but **the sampled difficulty is not ready to call
well calibrated**: five launches kill the defender before hitstun ends without
any subsequent hit. Some far/low exhausted-jump states are also poor drills.
These cases remain visible, not filtered out of the review sample.

## Applied settings

This supersedes the normal-distribution proposal from September 28. All numeric
sampling ranges below are uniform; integer quantities use uniform integers.
Native validity rejection makes the admitted joint distribution conditional on
stage geometry and the other sampled variables.

| Setting | Implemented value |
|---|---|
| Regular launch/fall defender damage | 20–100% |
| Attacker damage | 0–150% default |
| Primary attacker position | Unchanged: 1–25 inward, 1–15 for throws |
| Helper spacing | Unchanged: 0–75% of stage width behind primary, clipped to ground |
| Launch seed x | 60 inside through 45 outside the selected ledge |
| Launch seed y | -20..90 relative to ledge; onstage seeds must be above the floor |
| Base angle | 0–45° above outward horizontal, as explicitly confirmed by the user |
| Synthetic DI | Uniform target rotation -18..18°, applied once by native DI |
| Knockback | `70 + 0.6 × percent + uniform(-25,25)`; actual percent range yields K=57..155 before validity rejection |
| Hidden launch age | 1–6 source-simulated frames |
| Falling position at first control | 40–140 outside, -60..140 relative to ledge |
| Falling startup drift | In/out/none each 1/3; held magnitude 30–100% when nonneutral |
| Falling initial downward speed | 0.2..min(2, character terminal speed) |
| Exhausted jumps | 25% for both regular families, including Jigglypuff |
| Nonempty jump resources | One air jump for ordinary fighters; existing partial-resource sampling for Jigglypuff |
| Throws | 25% exactly 0%, otherwise 1–30%; real grab/throw resources and policy DI preserved |
| Family mix | Unchanged: 60% launch, 30% fall, 10% throw |
| Policy delay and execution | Saved 21-frame delay and controller nerfs retained |

Held drift begins at 30%, not the initially proposed 25%, because Melee's axis
deadzone includes raw magnitudes through 22/80. Native setup stores the held
physical stick in scenario status. It overrides startup inputs after the neutral
gate, and Python mirrors those actual controls after controller execution for
observations, policy/value conditioning and exact trace capture. The forced
input ends at the policy handoff and does not enter the executor as a stale
queued command.

Native preflight uses actual source physics and reconstructs the accepted seed
without heap allocation or consuming the live approach. It rejects setups that
land, grab ledge or die before control; launches must have at least four hitstun
frames at control and cross offstage naturally during hitstun. It does **not**
yet reject every trajectory that will die later while still in hitstun. That
limitation explains the five flagged launches below.

## Sample and results

The same `rl_doubles_d21_v6_72k` policy controls every role, with character-specific
trained name assignments. Format is drawn randomly for each eight-lane process;
characters and stage are independent draws per lane, and native RNG chooses the
start family. There are no character/family quotas or outcome filters. The RNG
happened to draw eight processes of each format, producing 64 cases per format.
All lanes' **first** attempts completed: there is no completion-time censoring
in the 128-case gallery. Later attempts simulated while awaiting those first
attempts are excluded from these headline statistics.

| Start | Cases | Recovered | KO |
|---|---:|---:|---:|
| 1v1 launch | 38 | 20 (52.6%) | 18 (47.4%) |
| 1v1 fall | 15 | 11 (73.3%) | 4 (26.7%) |
| 1v1 throw | 11 | 9 (81.8%) | 2 (18.2%) |
| 2v1 launch | 39 | 23 (59.0%) | 16 (41.0%) |
| 2v1 fall | 16 | 7 (43.8%) | 9 (56.2%) |
| 2v1 throw | 9 | 7 (77.8%) | 2 (22.2%) |
| **All** | **128** | **77 (60.2%)** | **51 (39.8%)** |

There were 31 ledge, 37 ground and nine deep-air escapes, six attacker stock
losses, zero timeouts, zero endings during startup, and no nonfinite policy
logits or positions/percents. Attempts lasted 31–549 frames (median 172).
All eight defender characters appear, with 12–20 cases each. Of the 108 regular
starts, 29 (26.9%) had exhausted jumps; 12 of those recovered. The 31 falls drew
nine inward, seven outward and 15 neutral startup directions. Their first-control
horizontal velocities retain the intended sign; neutral starts have zero.

Collection stopped after 560 frames per lane: 71,680 physical frames, 36.28
seconds of rollout and 81.61 seconds total including initialization/export.
There were 342 completed attempts in the full bounded run; the other 214 are
not part of the selected first-attempt cohort. The job ran locally on one GPU
with eight allowed CPU threads and exited successfully. No server workload,
training change, deployment or commit occurred.

## What looks wrong, and what looks useful

1. **Five forced launch deaths: 3.9% of all cases, 6.5% of launches.** Cases
   **33, 73, 81, 105 and 106** die with uninterrupted hitstun from first control
   through the final pre-KO observation, without another hit. These are clear
   low-value edgeguards: the defender never gets an actionable recovery frame.
   [Case 33](http://127.0.0.1:8017/tools/viewer/?trace=1v1_sample_08_attempt_000.msltrace.json)
   has Falcon already 101.7 units outside Yoshi's Story with 20 hitstun frames
   left at policy control, then dies ten frames later. Four of the five still
   have jumps, so reducing the no-jump probability would not fix this failure.
2. **Nine fast, untouched KOs: 7.0% of all cases.** These end within one second
   after first policy control without another hit and include the five above.
   Across the whole sample, 27 KOs (21.1%) occur without another hit; 16 of those
   begin jump-exhausted. Those 27 are a review signal, not proof of impossibility:
   they mix bad geometry, scarce resources and model recovery errors.
   [Case 17](http://127.0.0.1:8017/tools/viewer/?trace=1v1_sample_05_attempt_000.msltrace.json)
   is a particularly poor-looking falling start: Jigglypuff, no jumps, 68.1
   outside and 47 below ledge at first control. It dies 34 frames later untouched.
3. **Onstage starts help, but the delay consumes most of the approach.**
   Twenty-seven of 77 launches are still onstage in the first published frame;
   only two remain inside at first policy control. Remaining hitstun at that
   point ranges 4–37, median 18, versus median 8.5 in the earlier 16-launch
   diagnostic set. That earlier set is not a matched comparison.
   [Case 68](http://127.0.0.1:8017/tools/viewer/?trace=2v1_sample_01_attempt_003.msltrace.json)
   shows the intended onstage approach: Marth starts 51.4 inside and is still
   six inside with 14 hitstun frames left at first control. Both attackers have
   time to approach the recovery route. If more such cases are wanted, shifting
   the origin range inward is more direct than further increasing knockback.
4. **Far/high starts are not uniformly pointless.**
   [Case 16](http://127.0.0.1:8017/tools/viewer/?trace=1v1_sample_02_attempt_007.msltrace.json)
   starts Peach 139.8 outside and 95.2 high at first control with inward drift.
   She recovers after taking another 45.1 damage. This supports keeping a wide
   high-altitude envelope, rather than globally shrinking all falling distances.
5. **No strong immediate-free-escape problem appeared.** There were no untouched
   grounded escapes within 30 frames of first control. This narrow check does
   not establish that every recovery was well contested. Some attackers choose
   poor responses; these rates measure this policy's self-play, not an optimal
   defender or attacker.

Recommended next refinement, **not applied to this review sample**: extend launch
preflight through hitstun release and reject unavoidable blast-zone deaths before
an actionable frame; consider moving the launch origin's outer bound from +45
to 0 to emphasize onstage approaches. Keep the 25% exhausted-jump branch, but
consider a tighter low/far envelope for that branch, rather than suppressing it.
A no-hit KO alone should not become a rejection criterion. These changes require
another visual sample to distinguish helpful restriction from lost coverage.

![First-control geometry](../../reports/triage/edgeguard_uniform_20260929/first_control_geometry.png)

## Verification and artifacts

- Native setup matrix: 2,112 cases across all legal stages, both formats and
  every defender/primary-attacker pair; cold-delay validity, percent bounds,
  onstage coverage, meaningful drift, jump mix and exact save/restore pass.
- Full native replay gate: 512 recordings, 4,721,700 frames, all strict checks
  and existing output locks matched; four workers, 30.34 seconds.
- Native source and smoke checks and WebAssembly smoke/parity pass.
- Application checks cover mixed edgeguard/combo rollouts, delayed conditioning,
  PPO likelihood, forced startup controls and exact saved-trace replay.
- Every exported trace was independently re-executed and matched exactly.
  All 128 clips loaded in the browser without caption errors. Visual inspection
  covered a forced launch death, an onstage approach, a low exhausted-jump fall,
  and a far/high inward-drift recovery. Not every frame of all 128 clips was
  visually inspected.

Evidence directory: `reports/triage/edgeguard_uniform_20260929/`. It contains the
immutable `candidate/` source/library snapshot, `run.sh`, `run.log`, `exit` (0),
`sample/manifest.json`, all attempt logs, 128 native saved states/controller
streams/viewer traces, `analysis.json`, the analysis/plot scripts and chart.
Native build/test logs are in the same relative directory under the simulator
checkout. The evaluation tmux session exited; the requested local viewer remains.

Model SHA256: `082cf187abcba0a5bddb8d7d4e826961de87068339d84800a30f8ce30b9fa11f`.
Native library SHA256: `bd1784ce817c598af1bd9bd75802e88de0c1d31b58a929d043367c940419ba00`.
