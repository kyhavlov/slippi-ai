# Controller nerfs validation — September 14, 2026

Implemented shared simulator/Dolphin executor; opt-in configuration and behavior
are documented in the [v1 specification](controller_nerfs.md).
The existing v48 restricted-17 training run was not changed or restarted.

## Scope and evidence

The fixed-trace study compared baseline, guard only, noise only, and combined
v1 defaults. Sources are the existing 96 historical v31-20000 simulator games,
96 human doubles games, 64 human singles games, and 768 identity-verified Cody
games from 2023/2024. No new mining policy or opponent was introduced.

Artifacts are retained locally and on training-host under
`reports/triage/controller_execution_implementation_20260914/`:
`guard_study.json`, `remaining_deep_returns.json`, `native_study.json`,
`native_historical.json`, `replay_study.json`, `microbench_core.json`,
`microbench_env.json`, and `rollout_bench_*.json`, with source scripts and logs.
The replay JSON includes the measured executor source hash. Detailed inputs and
source manifests remain in the preceding controller audit/Cody study directories.

The replay comparison first canonicalizes human main-stick input to the game's
80-unit radial range, so hardware normalization is not counted as a nerf.
42 of 128 older human-singles player traces require raw-stick reconstruction
from processed coordinates; the other cohorts have raw inputs. Active-frame
masks use the preceding game state. The separate guard study also tests physical
raw ADC coordinates. These are fixed-input sensitivity tests, not complete
counterfactual matches or observations of adapted play.

## Pathological SDI cases

The historical sample consists of 96 complete doubles games, or 384 player
traces. The deep-return heuristic originally flagged 54 damage-hitlag examples
across 36 games. Filtering leaves eight coarse flags. Of the original 54,
21 examples across 17 games (18 player traces) reproduce
a rapid same-axis SDI pair in the isolated native callback test; the guard leaves
**zero of those 21 pairs**, under all four combinations of UCF SDI and cardinal
snapping off/on. Fourteen original examples also have motion compatible with
the pair in the recorded game. None of the eight remaining coarse flags has
such an observed pair or reproduces a native pair. They are threshold,
direction-transition, or hitlag-boundary artifacts of the initial heuristic.
The 21→0 result is a regression check for that narrowly selected pattern;
it is not a count of all excessive SDI in those games or a comprehensive
demonstration that all pathological bot inputs are prevented.

The probe calls the actual compiled damage-hitlag SDI callback and UCF check.
It explicitly advances controller timers/clamping, using recorded damage-hitlag
masks for historical examples and constant hitlag for synthetic cases. It does
not recreate complete fighter/world physics or counterfactual hitlag duration.

Representative synthetic native acceptance counts (30 frames):

| Pattern | Original SDIs | Guarded SDIs |
| --- | ---: | ---: |
| Right / neutral | 15 | 5 |
| Right / up-right | 16 | 6 |
| Adjacent diagonals | 30 | 10 |
| Opposite cardinals | 30 | 10 |
| First cardinal / diagonal pair only | 2 | 2 |
| First reversal only | 2 | 2 |

The final two rows make their initial transition then hold for the remaining
frames. Results match
across all four UCF profiles. Additional cases cover shallow/near-axis diagonals,
rotations, and magnitude changes without tilt rearming. Repeated patterns still
permit their initial directional pair and later legal returns. This establishes
suppression of tested patterns, not prevention of every possible SDI exploit.

## Human input effects

Guard-only changed active frames:

| Cohort | Active player-frames | Changed | Rate |
| --- | ---: | ---: | ---: |
| Cody | 6,294,498 | 3,792 | 0.0602% |
| Human doubles | 3,798,659 | 2,354 | 0.0620% |
| Human singles | 1,073,932 | 791 | 0.0737% |
| Historical AI | 4,008,223 | 8,584 | 0.2142% |

Among 14,208 selected completed Cody techniques:

| Technique | Examples | Guard changed any input in window | Main stick changed at original dodge frame |
| --- | ---: | ---: | ---: |
| Wavedash | 10,268 | 51 | 12 |
| Shine wavedash | 1,401 | 0 | 0 |
| Ledgedash | 2,539 | 6 | 6 |
| Total | 14,208 | 57 (0.401%) | 18 (0.127%) |

These input changes are not technique failures. Successful original techniques
are a useful sensitivity set but cannot reveal what would happen after a changed
input. The filter's interference is small on these selected windows, not zero.

Intentional timing/placement noise has a much larger exact-change rate: noise
alone changes some raw control on 48.80% of Cody active frames and the processed
main stick on 29.73%. Persistent one-unit placement differences account for much
of this. Main-stick changes greater than two raw units occur on 1.452% of active
frames for noise alone and 1.515% combined. At the original dodge frame, those
larger changes occur in 231/14,208 (1.626%) noise-only and 255/14,208 (1.795%)
combined examples.

Jump-to-shield relative timing remains unchanged in 13,109/14,208 examples
(92.265%) with noise or combined execution. Thus 7.735% of measured intervals
shift, mostly by one frame. All selected Y/R press edges remain detectable
within two frames. This does not mean no events can ever collapse: equal-time
queue compression is intentional and separately unit-tested.

Rejected candidates are preserved in earlier logs/journal entries. A global
neutral-exit rule affected 69.8% of Cody ledgedashes; charging the first adjacent
diagonal transition affected roughly 10% of wavedash windows. The final guard
preserves those first transitions. Timing noise alone does not close the target
repeat patterns. Placement magnitude/correlation remain starting parameters,
without a uniquely identified human motor-noise interpretation.

## Compiled implementation: final performance

The shared C implementation supersedes the NumPy runtime described below.
All 94 targeted tests pass, including native input/history writing, mixed
legacy/enabled models, queue/RNG continuation and actual JAX rollout likelihoods.
Every output and complete state matched the NumPy oracle across 4,931,000
historical controller frames (384 streams, stopping each at its first reset).

The final 64-doubles-worker comparison uses identical executed controls,
128 warmup steps and 2,048 measured steps per run, six runs per condition:

| Worker implementation | Mean ms per batch step |
| --- | ---: |
| Old transport, precomputed controls, no nerfs | 1.10780 |
| Old transport and NumPy nerfs | 1.68981 |
| New C transport, precomputed controls, no nerfs | 1.09392 |
| New C transport and C nerfs | 1.10896 |

The complete enabled path is 0.10% above the old disabled transport, within run
variation. **The nerfs themselves add 15.03 microseconds / 1.37% relative to the
new disabled transport.** This distinction prevents counting transport savings
as free nerf computation. The original half-millisecond penalty is removed;
this is small measured overhead, not a proven zero-cost or strict <1% bound.
All final native frames and enabled executor states match their reference.

Standalone core at 256 player streams: 366.68 → 8.80 microseconds (41.7× faster).
Generic controller adapter including the core: 386.35 → 14.80 microseconds
(26.1× faster). Scalar core: 194.78 → 2.16 microseconds. No minimum holds,
restricted-pattern checks, random progression or queue work were removed.

Final benchmark plus historical equivalence ran on training-host with Discord
priority: 121.68 seconds active, zero paused, exit 0. Artifacts and source hashes:
`reports/triage/controller_nerfs_native_20260914/benchmark_native_writer.json`,
`benchmark_native_writer.log`, `trace_equivalence.json`, source and before copies.
Earlier C versions and diagnostic logs are retained. The previous full actor
benchmark below is historical; it was not rerun to claim additional precision.
The production training process remains unchanged.

## Original NumPy performance (superseded)

All replay/native/performance workloads ran on training-host through the Discord
priority guard. The final analysis took 193.87 seconds active, zero paused. The
four-run actor benchmark sequence, including startup and its environment
microbenchmark, took 133.94 seconds active, zero paused.

Standalone executor core, median across five repeats (adapter/transport excluded):

| Batched player streams | Core time per frame | Persistent state |
| --- | ---: | ---: |
| 1 | 0.194 ms | 568 bytes |
| 128 | 0.287 ms | 72,704 bytes |
| 192 | 0.327 ms | 109,056 bytes |
| 256 (64 doubles environments) | 0.365 ms | 145,408 bytes |
| 7,936 | 3.993 ms | 4,507,648 bytes |

A standalone CPU worker advancing 64 doubles environments one frame at a time
measured 1.217 ms disabled versus 1.802 ms enabled: **0.585 ms added per batch
step, 48.08% more time, or 32.47% lower standalone throughput**. This times
`SimBatchedEnvironment.advance`, including packing, native simulation and
observation bookkeeping, with no model inference, training, or multiprocessing.
Each of two runs per condition warms for 128 steps then measures 512 steps,
in disabled/enabled/enabled/disabled order.

Follow-up on September 14 isolates physical input differences: record the
enabled stream once, then compare online nerfs against disabled execution fed
those precomputed controls. Four runs per condition give 1.20462 ms precomputed
versus 1.76181 ms online: **0.55719 ms / 46.25% overhead** for matching executed
inputs. Every final native game frame matches byte-for-byte. The raw unmodified
condition averages 1.21675 ms. Thus differing game inputs do not explain away
the large cost in this test.

An independent nested CPU profile at 256 player streams measures approximately:

| Component | ms per batch frame |
| --- | ---: |
| SDI guard | 0.172 |
| Remaining queues, placement and state updates | 0.177 |
| Private random draws | 0.018 |
| Controller adapter outside the core | 0.018 |
| Total | 0.385 |

The shared NumPy implementation performs many small array operations, temporary
allocations and indexed state updates on every frame, even though only 2% of
delay draws add a frame. That probability is not a 2% compute duty cycle.
The standalone profile does not fully attribute the ~0.557 ms integrated cost;
the remaining ~0.172 ms is unresolved integration/interleaving overhead, not an
established simulator-physics effect. Further optimization is needed before
calling this cheap on the CPU. Follow-up artifacts are in
`reports/triage/controller_nerfs_followup_20260914/`; the profile and matched-input
runs took 2.43 and 19.92 seconds active respectively, with zero Discord pauses.

The complete actor benchmark used the same frozen 16,000-update v48 weights,
FP16 inference, 2,560 environments (1,024 singles / 256 natural 2v1 / 1,280
doubles), 7,936 player perspectives, 64 environments per worker, 80-frame
rollouts, eight-step inference, the same 17-name configuration and seed, and
natural-endgame bank capacity/warmup of 32/128. Each fresh process had four
warmup and eight measured rollouts, in disabled/enabled/enabled/disabled order.

| Actor execution | Mean seconds per rollout (16 measurements each) |
| --- | ---: |
| Disabled | 1.26597 |
| Enabled | 1.26152 |

The 0.35% difference is within observed run variation; there is no resolved actor
slowdown or established speedup. Production training continued concurrently.
The benchmark used a task-owned copy of its frozen source with only executor
integration changes, avoiding unrelated workspace/native-package differences.
No new endgame admission occurred during these short timings, although capture
and continuation correctness are tested. This measures the full actor pipeline,
not learner-update throughput, and does not certify a strict <1% full-training
overhead bound. Overlap can hide CPU cost in an inference-bound actor workload.

## Correctness and remaining questions

All 89 targeted unit/integration tests passed with `python -m unittest` in the
local `.linuxvenv`, CPU backends, and the configured native simulator library.
Coverage includes event ordering/collision cases, held/paused lanes, independent
resets, placement anchors/correlation, raw processing, scalar/batch and worker
partition consistency, saved RNG continuation, native/Dolphin adapter parity,
rollback reuse, game-boundary model metadata, natural 2v1 continuation with
pending queues, mixed legacy survivors, disabled compatibility, config
conversion, and actual enabled JAX actor/learner likelihood consistency.

No test skips or import fallbacks were added. Native probe and replay analysis
are complementary evidence; isolated callback acceptance is not a match outcome.
Playing strength, adaptation, technique success after perturbation, and user
post-change gameplay feedback are unassessed. The next experiment question is
whether training with the saved configuration retains useful human techniques
while reducing pathological execution. No adaptation run was launched here.
