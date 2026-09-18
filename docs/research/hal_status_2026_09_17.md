# HAL status and training-speed comparison — 2026-09-17

Read-only review of `ericyuegu/hal` main at
[`018c9905cad162d33c175b7e0af1e9c4e17903c8`](https://github.com/ericyuegu/hal/commit/018c9905cad162d33c175b7e0af1e9c4e17903c8),
committed September 15, 2026, 11:42 PDT. Also inspected the repository at
`d7a2247`, the February 24, 2025 commit adding the original blog link.
Local source/history and arithmetic are retained under
`reports/triage/hal_review_20260917/`. No HAL code was executed or training
changed. Public W&B querying returned no accessible project, so run outcomes
below are attributed to checked-in reports, not independently fetched telemetry.

## Current public work

HAL is actively developed. September changes include compiled netplay,
player-conditioned head-to-head evaluation, optimizer comparisons, and new
capacity/latency and history-access experiments. The author's
[home page](https://ericyuegu.com/) lists part 2 as in progress and self-play RL
as planned. The [netplay implementation](https://github.com/ericyuegu/hal/blob/018c990/deploy/netplay/README.md)
is present; the draft article's public service/weight links are still TODOs.
This review does not establish that a public service or any particular cloud
job is currently running.

The [current architecture draft](https://github.com/ericyuegu/hal/blob/018c990/docs/policy_anatomy_draft.md)
describes a 216.5M-parameter policy, much larger than the original 20M example.
It uses 256 frames of context, an autoregressive future-action decoder, and
within-frame controller conditioning. The full run uses 8.59B supervised
positions. A later all-AdamW checkpoint is identified as `tgpuo1be`; reported
gameplay is still primarily evaluated against level-9 CPUs. These evaluations
do not establish strength against our models or humans. Its earlier Muon run
had improving validation NLL alongside non-monotonic gameplay scores.

The [O54 study](https://github.com/ericyuegu/hal/blob/018c990/docs/experiments/054_bc_capacity_latency.md)
scales pure BC from 5.44M to 288.85M parameters and evaluates the latency each
model can meet on an RTX 3060. Its September 14 record says B200 training
launched, with the largest arm needing a smaller execution microbatch after
OOM. The projected study duration is not a completed measurement. The new
[O55 study](https://github.com/ericyuegu/hal/blob/018c990/experiments/o55/preregistration.md)
tests whether the action decoder benefits from direct access to earlier trunk
states; its new arms and registered comparisons are not completed results.

## Delay and observation coverage

HAL now implements genuine buffered action release and conditions plans on
already committed actions. Its flagship settings are prediction 4, delay 2,
replan 2. Those address execution latency and are not our 21-frame reaction
constraint. The separate [O44 fixed-delay experiment](https://github.com/ericyuegu/hal/blob/018c990/docs/experiments/044_fixed_prediction_delay.md)
explicitly trains first-action offsets 3, 12 and 18 and releases predictions at
their absolute target frames. Thus the old assertion that HAL has no delay
support is obsolete; parity with our chosen delay is not established.

The [current feature projection](https://github.com/ericyuegu/hal/blob/018c990/hal/training/features.py)
includes both players' Nana states and four projectile slots, addressing two
limitations of the first blog. It remains a two-player policy layout, with ego
and opponent followers; these four records are not four doubles participants.
The flagship projection contains stage identity but no moving-platform/Randall
fields or equivalent to our animation-option masking was found in the inspected
path. Controller representation also differs: grouped button combinations and
coarse joint stick vocabularies versus our per-button/per-axis autoregressive
head. These are task/representation choices, not equivalent speed optimizations.

## What the time claims establish

The [February 2025 blog](https://ericyuegu.com/melee-pt1/) reports a 20M
Transformer trained on 3B Fox demonstration frames in five hours on two 3090s,
with 95% wins against the level-9 CPU. This is a useful feasibility result, not
a matched time-to-strength comparison. Dataset size alone does not specify
total sampled positions or optimizer updates. The blog-era source defaults to
16,777,216 sampled windows of length 256 (4.295B positions), but that default
cannot be assigned to the exact published checkpoint without its run config.
Consequently, 3B / five hours = 166,667 frames/s is only headline arithmetic,
not recovered benchmark telemetry.

Reported measurements with their units preserved:

| Workload | Hardware | Timing / rate | Interpretation |
| --- | --- | --- | --- |
| HAL E0, approximately 6.8M BC model, batch 512 × 256 | One RTX 4090 | 0.343 s/update; 0.209 s loader wait | About 382k frame positions/s during a 256-update gate; includes loading, excludes later gameplay evaluation |
| HAL O51, 16-layer proxy | B200 | 11.264 updates/s at 512 × 128 supervised positions | About 738k supervised positions/s, compute-only; separate loader probe was 2,426 windows/s, about 311k supervised positions/s |
| HAL O50, 216.5M earlier Muon production run | Exact run device not independently verified here | Reported 1,377 windows/s | 176k supervised positions/s; 353k input-context positions/s; multiple future-action losses per supervised position |
| Our v23, 11.72M actor + 4.66M critic | RTX PRO 6000 Blackwell | 151.4 ms per 1,024 × 80 update | 541k training frames/s, learner-only |
| Our v23 live IL | Same GPU, Discord guard | Recent clean interval 5.90 updates/s | About 483k training frames/s with loading/logging; periodic evaluation/save intervals are slower |

HAL E0's [gate report](https://github.com/ericyuegu/hal/blob/018c990/docs/experiments/e0_normalized_aux_bc.md)
includes startup and loader limitations rather than claiming all time is GPU
compute. O51's [raw benchmark](https://github.com/ericyuegu/hal/blob/018c990/experiments/o51/preflight-proxy-b512-w16-p64.json)
and [hardware/protocol note](https://github.com/ericyuegu/hal/blob/018c990/experiments/o51/preflight-proxy-b512-w16-p64.md)
separate compute and loader probes. They are not one measured end-to-end rate.
The O50 conversion uses its code's 128 supervised suffix positions per
256-frame window; the reported window rate is not a frame rate.

No row supports a hardware-normalized framework ranking. Sizes, heads, future
targets, optimizers, precision and evaluation schedules differ. Our 500,000
update LR schedule spans 40.96B positions, far above a 3B-position budget; the
14-day launcher limit is a safety cap, not measured time to convergence. At
483k positions/s, processing 3B positions would take about 1.7 hours of those
training intervals. That says nothing about equal gameplay quality. HAL's
reported NLLs also use bits and different target aggregation, unlike our summed
controller-component NLL in nats.

## Relevant engineering lessons

The [flagship implementation](https://github.com/ericyuegu/hal/blob/018c990/experiments/050_scaled_temporal_awr.py)
has a particularly relevant value path: it detaches the shared policy features,
then trains a small FP32 value head on those features. Its advantage estimate
reweights offline action imitation. This removes a separate critic trunk while
preventing direct value-loss gradients into the policy trunk. It is a third
candidate alongside fully separate critics and joint-gradient sharing; offline
AWR success would not establish that it is sufficient for our PPO critic.

Other concrete candidates worth isolated comparisons are learned categorical
embeddings, auxiliary future-action targets, and attention kernels chosen for
the actual sequence shape. HAL uses fused attention in its long context trunk,
but explicitly reports that dense attention beat cuDNN flash attention for its
very short action-decoder sequence. That reinforces profiling exact shapes
rather than choosing kernels from their names.

Its replay ring enforces distinct replays within each batch and separation
before resampling. That is worth considering as a learning/diversity change.
Our current loader already has negligible uncovered wait, so changing storage
formats is not justified as a measured v23 throughput fix.

Recommended next comparison remains shared policy/value features, with detached
and joint-gradient value heads assessed separately. A mature causal Transformer
is also a useful architecture baseline. Compare at fixed processed-position and
elapsed-time budgets, followed by a shared league protocol with the same delay
and observation restrictions. No new experiment is authorized by this review.

## Architecture changes worth adapting

The follow-up discussion focuses on architecture, not the speed comparison.
The main evolution is a hierarchy: a history Transformer summarizes past game
states and own controls, then a smaller causal decoder generates a sequence of
future actions from that summary. Within each action, controller groups are
also conditional. The existing next-frame controller head already supplied
within-frame dependence in the old blog; the additional future-action decoder
is the more substantial new distinction.

The [controlled O37 study](https://github.com/ericyuegu/hal/blob/018c990/docs/experiments/037_factorization_matrix.md)
separates future-action conditioning from within-frame group conditioning.
Future tokens get the observed action followed by prior selected target actions
during training, and prior sampled actions in inference. Sparse offset 9 follows
offset 6 in this chain. Causal masks permit parallel teacher-forced training.
Its recorded four-frame-execution results favor both kinds of conditioning.
This supports their use in chunked control, not a demonstrated gain for our
existing every-frame feedback policy. We could first add future-action
supervision while retaining every-frame execution. Extra targets must extend
our existing delay-aligned target; they must not silently move it closer to the
observation or leak future state.

The [controller codec](https://github.com/ericyuegu/hal/blob/018c990/hal/training/controller_codec.py)
adds a learned class embedding to a learned projection of physical controller
values, then normalizes the sum. Stick tokens contain x/y semantics and button
tokens contain their bit pattern. This is more interesting than simply adding
categorical embeddings, which were already in HAL's old architecture. We can
test equivalent physical inputs while retaining our present controller bins.
Smaller learned embeddings for game-state categories are a separate capacity
choice: a one-hot followed by a linear layer already implements a lookup table
mathematically. Gather kernels or lower-dimensional tables are not guaranteed
speedups; our own controller code documents a poor FP16 scatter-gradient case.

The current future decoder also has a direct linear trunk-to-logit path added
to its nonlinear conditioned head. This gives immediate context a short route
to each action component. A corresponding skip around our 128-wide controller
residual is a small, plausible ablation; it does not bypass the separate
128-wide player summary. No isolated HAL result proves the skip's individual
contribution. Within-frame HAL conditioning uses bounded multiplicative scales
plus additive shifts from earlier groups; our current head instead adds
earlier-component embeddings to a residual. Both capture same-frame dependence.

HAL's four projectiles pass through a shared per-item encoder, presence gating
and sum pooling, making the output insensitive to slot ordering. Our item MLP
currently retains 15 flattened slots. An invariant pool could reduce slot-churn
sensitivity and feature width; retain our item coverage and test whether the
pool loses simultaneous-projectile information relevant to doubles.

The detached shared-feature value head remains the most direct compute-saving
candidate. Assess it separately from a value head whose gradients also train
the trunk. Future-action supervision is the strongest learning-oriented
candidate; physical controller embeddings and a trunk-to-logit skip are smaller
isolated follow-ups. All can be explored with either our LSTM or SGU trunk.

The new [O55 history cross-attention study](https://github.com/ericyuegu/hal/blob/018c990/experiments/o55/preregistration.md)
lets action-decoder tokens read earlier history-trunk outputs directly. It is
not yet a demonstrated improvement in the inspected snapshot. The
[polar-codec study](https://github.com/ericyuegu/hal/blob/018c990/experiments/o53/preregistration.md)
explicitly derives its stick layout from Slippi-AI; that is useful evidence to
watch, rather than an entirely new external representation.

## Evidence strength clarification

Follow-up question asks whether the newer work beats the original blog model.
No controlled published old-versus-new result was found in the inspected
repository evidence. The author reports historical +1.227 net stocks/min and
current +0.494 under different evaluation protocols; these cannot rank models.
The O37 matched comparison provides narrower support: keeping within-frame
conditioning enabled, future-action conditioning changes mean net stocks/min
from +0.1326 to +0.0530 at H1, -0.3129 to -0.0956 at H4, and -0.4670 to
-0.0212 at H6. This supports resistance to chunk-execution degradation, not a
demonstrated benefit to our every-frame policy. Scores are against CPUs, one
training seed, and point estimates rather than pairwise significance claims.
The future-action auxiliary recommendation remains a hypothesis. Direct skips,
projectile pooling and detached shared values should not be described as
individually proven improvements without their own controlled evidence.
