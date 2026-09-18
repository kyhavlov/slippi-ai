# Revised SGU architecture proposal — September 17, 2026

Status: **archived September 18; the initial matched screen did not beat LSTM**.
The source is removed from the maintained application; use its frozen study
snapshot for historical reproduction. See [retired experiments](../archive/retired_experiments.md).
The original v23 run was subsequently stopped at the user's request. The user requested a redesign
after the initial candidate was slower and roughly 3% worse in early action NLL.
The preceding [audit](sgu_v23_architecture.md#september-17-audit-after-the-early-regression)
identified a weak initial opponent path in the new player encoder, unnecessary
general reset masking for imitation, and large expanded-channel histories.

The external anecdote describes a custom roughly 24M SGU network and a similarly
sized three-layer feedforward/RNN baseline. Its exact recipe is unavailable.
This proposal defines a controlled, conventional causal gMLP candidate; it does
not claim to reproduce that model or guarantee its reported superiority.

## Preserve the working Melee representation

One token represents one complete permitted game frame for the controlled
player's perspective. The token axis mixed by the SGU is time. Preserve v22's
input embedding and process-set opponent encoder:

- Separate 448-feature self and teammate records.
- Two individually encoded opponent records, processed with their shared
  mean/max context and combined into the existing 768 symmetric features.
- Existing stage, mode, Randall, item, controller and name features.
- The complete 2,361 features feed the existing-sized 512-wide frame projection.

There is no player-SGU stage or 128-wide all-player readout in this candidate.
Current self, teammate and both opponents have a direct path into the temporal
residual stream even while temporal mixing weights are near zero. The existing
opponent encoder binds each opponent's properties before its symmetric pooling;
the joint frame projection and channel MLPs can then learn cross-player relations.
This retains a working representation rather than asserting that it is optimal.

Preserve the 21-frame observation delay and animation masks, same-frame
autoregressive component ordering, action discretization and every-frame action
generation. Do not add velocity, hitstun timers, new item features, future-action
targets or a different observation protocol to this comparison. Preserve the
existing absent/eliminated-player and stock features. Stock loss does not flush
history; replay or match reset does. Validate singles, 2v1 and doubles layouts
without changing their conventions.

## Conventional causal gMLP blocks

For each block, with learned linear projections and LayerNorms:

```text
u, v = split(GELU(W_in(LayerNorm(x))))
g[t] = b + sum(k[j] * LayerNorm(v[t-j]), j=0..K-1)
x[t] = x[t] + W_out(u[t] * g[t])
```

Use a shift-invariant causal filter shared across gate channels, as in the
Toeplitz variant of the original gMLP approach. Position in a training chunk
must not change the model's response to the same history. This is not attention
and uses a shared-channel filter in the primary candidate. A per-channel
filter is implemented as the reviewer-requested controlled ablation.

Use explicit initialization: channel projections Xavier-uniform with zero
biases, gate weights near zero (standard deviation .001), gate bias one,
LayerNorm scale one/bias zero/epsilon 1e-6. Add a final LayerNorm after the
temporal stack and before the existing heads. The residual stream supplies the
full current-frame information while the temporal branch learns to use history.
No extra residual gates, auxiliary losses, dropout or positional embeddings.

The block form and near-zero gate initialization come from the
[gMLP paper](https://arxiv.org/html/2105.08050); the final normalization and
Xavier-style channel initialization follow the conventional
[timm gMLP implementation](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/mlp_mixer.py).
The causal short-filter restriction and dimensions below are explicit choices
for this online-control candidate, not claims established by those sources.

## Initial size and context budget

| Component | Actor | Independent shaped critic |
| --- | ---: | ---: |
| Residual width | 512 | 512 |
| SGU blocks | 6 | 4 |
| Expansion before split | 2,048 | 1,024 |
| Gate channels | 1,024 | 512 |
| Causal taps per block | 32 | 48 |
| Maximum direct lookback | 186 frames | 188 frames |
| Total parameters, final norm included | 11,674,872 | 4,719,461 |
| v22 total parameters | 11,653,682 | 4,708,513 |
| One history cache at B=1,024 | 372 MiB BF16 | 376 MiB FP32 |

Counts were checked by constructing the existing module shapes without training;
the proposed final LayerNorm contributes 2*width parameters analytically. Changing
initializers does not change these counts. Sizing evidence is retained at
`reports/triage/sgu_v23_20260917/revised_design/sizing.json`.

The actor's six regular 512/2,048 blocks match the channel-matrix budget of the
three LSTM+FFN blocks closely. Four narrower critic blocks replace the old
two wide critic blocks: this distributes its capacity across more layers while
reducing the expanded history width and avoiding K=96 histories. This particular
depth/width allocation is an engineering starting point that must pass a
performance screen, not an empirically selected optimum.

The combined cache is 748 MiB (0.7305 GiB), approximately 45% below v23's
1,356.875 MiB. It is still much larger than an LSTM's 10 MiB state. These are
single-cache footprints, not total training memory or allocator reservation.
Activations, master weights, optimizer state and duplicate train/eval/teacher
caches must be measured separately. A claim of lower total memory remains open.

The roughly three-second context is a maximum receptive field. It is not
evidence of effective three-second memory: distant inputs require multiple
mixing hops. Check frozen-prefix counterfactuals on real mid-game sequences and
context-length ablations before attributing benefits or failures to long memory.
Do not treat either a random Jacobian probe or a receptive-field calculation as
a playing-strength result.

For a later size comparison near the external anecdote, widen the actor to 768
with expansion 3,072 and keep six blocks. This yields approximately 24.159M
parameters versus 24.127M for a three-block 768-wide LSTM/FFN control with the
same frontend and heads. Compare those models against each other; a larger SGU
beating the small 11.65M LSTM would not isolate the architecture. This is not a
second launch request or a prerequisite for the small controlled comparison.

## Execution is part of the design

Keep tensors batch-major inside the temporal stack. Apply the channel projections
over all B*T positions at once. The local causal filter should use a measured
convolution or structured linear implementation, preserving the exact equation.
Benchmark alternatives: fewer multiply positions do not guarantee faster GPU
execution than a dense matrix operation.

For imitation, resets occur only at chunk starts. Measurements overturned the
proposed conditional fast path: shared filters run faster with the segmented
batched matrix operation, including its B*T*(T+K-1) episode mask, than with a
conditional shared matrix or depthwise convolution. The retained implementation
uses that measured matrix path. Channelwise filters use direct Pallas kernels
with explicit input and weight adjoints; CPU execution uses the same masked sums
and adjoints in JAX. Both handle internal RL resets and zero missing history
after gate normalization. No reset or padding semantics were removed for speed.

Streaming uses the same filters and a rolling cache. Inspect generated code and
allocation behavior before claiming an indexed update avoids copying the full
cache. Do not optimize IL at the expense of batch-1 netplay latency or bulk RL
inference. Actor, critic and any SGU teacher remain parallel over the training
sequence; environment interaction remains sequential in time.

Start the performance screen with the full effective batch. Test microbatching
only as a measured scheduling choice for both architectures, with one optimizer
update per full batch. Do not present serial accumulation as demonstrated batch
scaling. Profile actual forward, backward and optimizer costs and all memory
traffic, not just the temporal filter or FLOP estimates.

## Training history and evaluation contract — review clarification

The initial proposed training screen retains the existing carried-state,
80-frame truncated-backpropagation contract. Each lane continues the same replay
until reset; multiprocessing partitions fixed lane subsets. Returned SGU histories
are produced before the optimizer update and become detached inputs to the next
learner call. They are not recomputed under the new weights, and higher-layer
features can depend on still older caches. Thus 186/188-frame forward context
does not mean end-to-end gradients across that entire history.

At actor observation index t, the current delay protocol consumes game[t] and
action[t+21] and predicts action[t+22]. Cache progression covers exactly 80
network inputs; the extra 22 fetched raw frames serve delay/overlap, not burn-in.
The separate critic keeps its original undelayed-action alignment; its additional
bootstrap step does not replace the carried state with one advanced twice.

Before interpreting a longer learning comparison, compare three cases on the
same supervised 80-frame chunk with current parameters: (A) actual carried caches
retained from preceding optimizer updates, (B) current-weight reconstructed
history with the entire per-layer cache detached at the boundary, and (C) the
identical fresh prefix with gradients through its construction. A/B isolates
stale history values; B/C isolates truncated gradients and must have identical
forward predictions. Report policy KL, NLL and gradient differences by position,
including temporal filters and gate-producing projections separately from the
aggregate. Compare staleness alongside history sensitivity at later checkpoints;
near-zero initial temporal gates can hide sensitivity. Stream/chunk gradient
comparisons must use matching detach boundaries. Frozen-weight
streaming equivalence remains an exact correctness check; across updates,
staleness differences are an approximation to measure, not an expected equality.
SGU reconstruction can use its full finite receptive field. Reconstructing an
LSTM reference with all available history requires replaying from the actual
boundary. The later 5k screen completed the eight-lane staleness and gradient
diagnostics summarized below; their causal impact on learning remains unproven. Recomputed prefixes,
longer unrolls, or allowing gradients through prefixes are explicit changes with
additional costs, not silent repairs to the same benchmark.

Primary fixed-checkpoint evaluation should run both models from the actual replay
boundary with frozen weights and score fixed subsequent frame cohorts. Do not
reuse the existing online test manager's state across checkpoints: it can contain
features from earlier weights. A separate limited-history comparison supplies
the same 188 preceding network-input frames to both models and then scores the
same following frames. That completely supplies SGU dependencies, but need not
reproduce the LSTM's full-match state. Thirty-one warm-up frames only fill local
actor buffers and are insufficient for the six-layer actor's full context.
Prefix actions, names, perspective and causal observation masking must be aligned
consistently. True episode starts use the available prefix and real reset; unseen
past must not be invented. Prefix work counts toward runtime, not scored frames.

Independently sampled training windows are not the initial training method and
require an explicit prefix/gradient contract if introduced. Drills with recorded
history can reconstruct it; snapshots lacking prehistory are cold-start cases
for both architectures. Advancing neutral inputs changes the drill state and
is not reconstruction of its missing history.

The review also correctly identifies channel sharing as an architectural choice,
not a history-memory requirement. Channel-specific actor tap weights would add
196,416 parameters with scalar gate biases retained; per-channel biases add
6,138 more. The critic's tap-weight increment would be 98,112. History shapes
are unchanged. A bounded shared-versus-per-channel comparison is a useful proposed
ablation under one fixed training/evaluation contract. Both implementations now
exist; per-channel taps initialize as tiled copies of shared taps, with identical
common weights and initial predictions. The bounded comparison is complete;
its results appear below.

## Keep the critic objective separate initially

Retain separate actor and shaped-value trunks in the first controlled SGU test.
The existing actor win predictor remains attached with the same direct state
input and .001 trunk-gradient scale in both fresh comparison runs.

A shared critic trunk may improve wall time, but it changes supervision as well
as compute. Current actor/critic inputs are aligned differently around the
21-frame action delay. Sharing the weights while still doing two unrolls saves
little compute; sharing one unroll requires an explicit value-target/decision-time
alignment. Treat shared value prediction as the next independent experiment,
with its own gradient weighting and delayed-rollout correctness checks.

## Acceptance before a long run

1. Verify the causal equation against an independent reference, including
   gradients, streaming versus parallel outputs, chunk boundaries, internal
   resets, padding and production precision. Retain symmetry/layout checks on
   the unchanged Melee frontend.
2. Benchmark complete actor+critic learner updates at B=128/256/512/1,024 with
   the same 80 supervised frames, hardware power limit and objective. Report
   peak live/allocated memory, end-to-end training throughput and Discord pauses.
   Also measure batch-1/4 live-play and larger RL inference batches. Alternative
   unroll lengths are a later explicitly accounted tuning dimension.
3. Run a bounded paired learning screen with fresh v22 and SGU models using the
   same current recipe, including direct win-head inputs, trunk gradient and
   500k LR horizon from initialization. Historical early v22 used different
   settings. Use fixed held-out evaluation cohorts with identical valid prefixes
   and inspect action loss by character/mode, not isolated noisy test batches.
4. Select a longer run based on the observed learning/speed tradeoff. Compare
   gameplay strength in the persistent league and assess human-option retention
   separately. Better NLL is useful evidence, not a substitute for those checks.

If a player-interaction SGU is revisited later, retain all roles in an invariant
readout or add its features through a residual branch alongside the baseline
frame representation. It should have its own ablation, with explicit tests of
opponent/teammate influence; it must not be the sole narrow route by which those
players reach the policy.

## Implementation validation — September 17

The revised frontend, final normalization, explicit channel initialization and
shared/per-channel temporal variants are implemented. All 28 focused CPU checks
and 22 GPU checks pass. They cover an independent FIR reference and gradients,
reset and precision behavior, streaming/chunk equivalence, full-prefix versus 188-input predictions,
identical initial shared/per-channel functions, the detached/differentiable
prefix distinction, real policy/critic updates and checkpoint resume.
Complete-learner benchmarks and learning diagnostics are retained in
`reports/triage/sgu_revised_20260917/`; these tests alone do not establish speed
or learning quality.

### Measured execution choice

At effective B1024/T80, the retained shared-filter SGU uses four 256-example
gradient accumulations and one optimizer update. It measured 116.2 ms against
the LSTM's best full-batch 109.1 ms at the same 450 W power limit and objectives.
Thus it remains about 6.5% slower at the production batch. At full batches
128/256/512, SGU measured 16.5/30.6/62.1 ms versus LSTM's 28.7/39.2/64.6 ms.
The per-channel control measured 148.5 ms at effective B1024. These are cached
complete-learner timings, excluding data loading and compilation; quality and
end-to-end learning results are separate measurements.

The retained channel split uses the same expansion weights and biases in two
projections to reduce activation copying. Shared temporal mixing uses a batched
matrix operation; per-channel mixing uses direct kernels. Convolution, a
conditional shared-matrix path, static lag unrolling and a fused LayerNorm
prototype were slower and were not retained. The per-channel kernels use the
Pallas support bundled with the existing JAX installation, with no new package
dependency. Explicit manual-axis annotations and gradient reductions preserve
checked `shard_map`; a two-device CPU update comparison covers both implicit
and explicit gradient averaging.

### Matched learning screen

The fresh models completed 5,000 updates on identical B1024/T80 batches with
the current v22 recipe. Each frozen checkpoint was evaluated from the starts
of the same 128 held-out replay lanes, scoring 174,080 frames after context
warm-up. The cohort is balanced across the four trained characters and
singles/doubles, but covers replay openings and only one training seed.

| Update | LSTM action NLL | Shared SGU | Per-channel SGU |
| --- | ---: | ---: | ---: |
| 1,000 | 1.43016 | 1.37097 | 1.36051 |
| 5,000 | 1.18497 | 1.20248 | 1.18532 |

The early SGU advantage did not persist. Shared SGU finishes 1.48% worse across
all four characters and both modes; per-channel SGU effectively ties (+0.03%)
while costing about 36% more compute than LSTM. These results do not support
replacing the LSTM with either variant. They also do not establish the ranking
after longer training or in gameplay. No replacement long run was launched.

At 5,000 updates, KL(fresh history || actual carried history) is .000125/.000491
for shared/per-channel SGU, versus KL(fresh || cold) of .0467/.0461 on the eight
diagnostic lanes. Both variants now use history. Fresh detached and
differentiable prefixes still produce identical forward losses, but their
gradients differ by 11.6%/13.9% overall, 13.4%/22.4% for temporal taps and
26.1%/34.4% for gate-producing projections. Small staleness therefore does not
establish harmless truncation. This probe measures a computational difference;
it does not show that truncation caused the observed learning results.

Frozen FP32/highest-precision prefix checks agree within 7.5e-5 in the worst
logit for both SGUs. Shared-filter BF16 evaluation has small rounding differences
across temporal matrix shapes (mean policy KL 5.6e-7 at 5,000 updates), while the
per-channel BF16 result is exact. This resolves the finite-context consistency
check without changing the model or its training precision.

The screen finished in 2,567 seconds including startup and diagnostics, with
zero Discord pauses. Isolated production-manager measurements, including data
handling and normal metrics, give 117.4 ms/update for LSTM, 124.6 ms for shared
SGU and 155.7 ms for per-channel SGU. All three 5,000-update checkpoints restore
finite state and resume both optimizers through update 5,220. Peak live GPU
memory is 9.31 / 4.21 / 4.24 GiB under the selected schedules. Detailed evidence
is retained in `reports/triage/sgu_revised_20260917/report.md`.


Trained FP16 agent calls use the deployment wrappers' `pack_args=True` setting.
Batch-1/4 latency is approximately 2.1–2.2 ms for all three models. At B1024,
LSTM takes 2.477 ms versus 3.905/3.984 ms for shared/per-channel SGU. Sampled
80-frame trajectories, including resets, agree with parallel teacher logits:
mean KL is at most 2.64e-6. These are agent-inference measurements, not complete
RL throughput or gameplay results. All completed guards recorded zero Discord
pauses, and the temporary workload sessions have exited. Source/runtime hashes
and complete 5,000-update resume exports are retained in the study directory.
