# SGU v23 architecture review — 2026-09-17

Status: **original candidate stopped at the user's request, September 17 at 15:11 UTC**.
Its implementation was archived September 18 and removed from maintained code;
see [retired experiments](../archive/retired_experiments.md).
Its checkpoint and frozen source are retained. The later
[revised SGU comparison](sgu_revised_design.md) preserves v22's frontend.
The user selected the 128-wide summary and the reviewed defaults were retained.
Validation resumed after architecture approval. Serial, parallel and chunked
execution, gradients, resets, opponent symmetry, sampled-action logits and
actor/critic checkpoint restoration pass the targeted checks. The measured
learner is slower than v22; sequence parallelism has not produced a speed win.
The finished combo RL run was stopped after its next atomic checkpoint at 10:55:05 UTC;
its checkpoint is retained on training-host under
`reports/triage/sgu_v23_20260917/completed_combo_rl.pkl`.

This is the implementation proposal following the
[SGU research discussion](sgu_architecture_research.md). The original review,
implementation and launch are complete; this document preserves their design
and measured outcomes.

## Complete model

Both actor and critic use their own independently learned instance of:

```text
four role-tagged player records
  -> shared 456 -> 128 projection + GELU
  -> two player SGU blocks (128 -> 512 -> split 256/256 -> 128)
  -> contextualized self token (128)
  -> append globals/items (547), previous controller (145), name (5)
  -> 825 -> 512 linear projection
  -> causal temporal SGU stack
  -> existing task-specific heads
```

The player and temporal stages are separately configurable, allowing future
controlled comparisons. v23 enables both. There are no shared actor/critic
parameters and no recurrent LSTM/GRU in either network.

## Player inputs and interaction

Order is self, teammate, opponent A, opponent B. Every slot retains the existing
448-feature v22 embedding: action (399-way), character (33-way), jumps left
(7-way), and nine numerical/boolean features: percent, facing, x, y,
invulnerability, shield strength, on-ground, death state, and remaining stocks.
Nana and explicit speeds/timers remain disabled in this recipe.

Each record additionally receives:

- Three role indicators: self, teammate, opponent. Both opponents have the same role.
- Four coordinates: x/y relative to self, and x/y relative to teammate. These use
  the existing scaled/clipped coordinate features, not an additional raw sensor.
- One `stocks_left > 0` indicator.

Relative coordinates are zero when either involved player has no stocks. This
does not zero the original record or the learned token. Respawning players with
stocks retain geometry and their original action/death state. There is no new
explicit participant-exists field: absent and eliminated slots retain whatever
distinction the existing observation/history supports. The new stocked bit is
not claimed to distinguish those states by itself.

A shared affine 456 -> 128 projection followed by GELU creates four tokens.
Each of the two player blocks performs:

```text
u, v = split(GELU(Linear_128_to_512(LayerNorm(x))))
g = W_players @ LayerNorm(v) + player_role_bias
x = x + Linear_256_to_128(u * g)
```

Every channel projection and normalization is shared across slots. Each block
learns its own role-tied player matrix and three biases:

```text
W = [ a b c c ]       bias = [self, teammate, opponent, opponent]
    [ d e f f ]
    [ g h i j ]
    [ g h j i ]
```

There are ten matrix parameters and three gate biases per player block, shared
across the 256 gate channels. The structure preserves opponent exchange symmetry
mathematically; targeted floating-point and whole-policy tests also pass.
Weights initialize from N(0, .001²), and gate biases initialize to one.
All four tokens participate in both blocks; only the resulting self token is
read out. No opponent pooling or additional concatenation of the other tokens.

Stage, items, controller and name enter after player interaction. Thus the two
player blocks see only current player records/geometry, not stage identity,
items, historical context, name, or previous action. Temporal layers combine
the contextualized player summary with those remaining inputs.

## Frame assembly

The 825-dimensional temporal input consists of:

| Input | Features |
| --- | ---: |
| Contextualized self token | 128 |
| Stage | 64 |
| Is teams | 1 |
| Randall x/y | 2 |
| 15 item slots, shared 252 -> 128 -> 32 ReLU MLP | 480 |
| Previous controller: 8 buttons, four 33-bin axes, 5-bin shoulder | 145 |
| Name | 5 |
| Total | 825 |

The item MLP and flattening are the existing v22 implementation. No extra item
token mixer or item sum is introduced. The following 825 -> 512 projection is
affine, with no extra activation.

## Temporal cores

| Setting | Actor | Critic |
| --- | ---: | ---: |
| Residual width | 512 | 512 |
| Blocks | 6 | 2 |
| Expansion before split | 2,240 | 2,560 |
| Each split half | 1,120 | 1,280 |
| Per-block causal kernel length | 32 | 96 |
| Maximum direct observation lookback | 186 frames | 190 frames |
| Receptive field including current observation | 187 frames | 191 frames |
| Maximum lookback at 60 Hz | 3.10 seconds | 3.17 seconds |

Each block computes:

```text
u_t, v_t = split(GELU(Linear_expand(LayerNorm(x_t))))
g_t = b + sum(k[j] * LayerNorm(v_(t-j)), j=0..K-1)
x_t = x_t + Linear_project(u_t * g_t)
```

Every block has a separate learned causal lag kernel. Within a block, that
kernel and its scalar gate bias are shared across channels. The kernel is
position-independent (Toeplitz), with stride one and no dilation. Its weights
initialize from N(0, .001²); gate bias initializes to one. Standard Flax NNX
linear/LayerNorm initialization and approximate GELU are otherwise used.
There is no extra final LayerNorm, dropout, or positional embedding.

Parallel unroll computes projections over the complete batch/time tensor and
uses a masked banded temporal matrix multiplication, one block after another.
It does not scan the heavy model over the 80 learner frames. Reset masks block
connections between episodes; missing history is zero after normalization.
The dense masked matmul is the validated initial implementation, not a measured
optimum. Layers keep batch-major layouts to reduce repeated tensor transposes.

Streaming inference caches the preceding K-1 normalized gate vectors for each
block. It uses the same causal expression for each arriving frame. Caches carry
across 80-frame training chunks and reset at replay/environment boundaries,
not at every stock loss. As with existing truncated backpropagation, gradients
stop at the incoming chunk cache. Direct observation context is finite; feeding
previous actions can carry indirect dependence on earlier policy decisions.

The actor cache is 208,320 values per perspective (406.875 KiB in BF16).
The critic cache is 243,200 values (950 KiB in the FP32 IL critic). At batch
1,024 one copy of both caches is about 1.325 GiB, before activations, duplicate
train/eval buffers, optimizer state, or future teacher caches.

## Heads and learning contract

- Actor: existing autoregressive controller head, 512 -> residual128, component
  depth2. Eight button components, four stick axes and shoulder retain their
  existing order and discretization. During learning, recorded component targets
  permit processing all frames together; components remain autoregressive.
- Actor auxiliary: existing 512 -> 128 -> 1 win head, plus its 209 -> 128 compact
  state projection. Its state features canonicalize opponents. Win loss weight1
  and trunk-gradient scale.001 remain as in v22.
- Critic: independent network ending in a 512 -> 1 shaped-value head. No critic
  win head in this recipe. Different gate length compensates for its smaller depth.
- Preserve action delay21, observation/animation masking version1, BF16 actor
  compute with FP32 master weights/optimizer, and FP32 IL critic.
- Preserve v22 data selection, batch1,024, unroll80, Cautious AdamW, LR2e-4
  decaying to5e-5, decay1e-3, and eight-second IL reward half-life.

## Parameter budgets and design choices

Instantiating the full actor and critic confirmed these counts, calculated from
the declared shapes and v22 embedding/head definitions.

| Component | Actor | Critic |
| --- | ---: | ---: |
| Shared item MLP | 36,512 | 36,512 |
| Player projection and two SGUs | 257,946 | 257,946 |
| Frame projection | 422,912 | 422,912 |
| Temporal SGUs | 10,358,214 | 3,945,666 |
| Controller head | 552,465 | — |
| Win head and direct state projection | 92,545 | — |
| Value head | — | 513 |
| **Total** | **11,720,594** | **4,663,549** |
| v22 measured total | 11,653,682 | 4,708,513 |
| Difference | +0.57% | -0.95% |

The actor expansion changed from the research sketch's2,048 to2,240 because
the new self-token encoder saves parameters: leaving2,048 would yield10,833,554
actor parameters, about7% below v22. Width512, six layers and K32 stay fixed.
The2,240 expansion is divisible by64 and its1,120-channel half by32. These
aligned dimensions do not guarantee a performance improvement over the LSTM.

Review choices: the128-wide self-token readout is the player-information
bottleneck; the player interactions are per-frame with history added after
compression; each temporal block uses one shared lag kernel; the shallower
critic uses a longer kernel; relative geometry is suppressed for zero-stock
participants while original state is retained. These are architectural/domain
choices, not conclusions from loss or gameplay measurements.

## Follow-up: working LSTM baseline and practical SGUs

On September 17 the user asked whether explicit per-player history was actually
necessary, given that the current LSTM works well in general, and requested
practical SGU examples. This remains architecture research; no code changes,
tests, performance workloads or launch were made in this follow-up.

Reading the v22 implementation clarifies the baseline. Within each frame, the
opponents receive shared 448 -> 256 encodings, then each is processed with their
joint mean/max context. Sum, product and maximum of the resulting vectors form
768 invariant opponent features. Self and teammate retain 448 features each.
These are concatenated with globals, controller and name, forming 2,361 inputs,
projected to 512 before three residual LSTM512 + FFN512/1024/512 blocks. The
critic has one such recurrent block. There are no separate player memories;
the joint recurrent state learns whatever player/history associations are useful.
See `slippi_ai/jax/opponent_pooling.py` and `networks.py`.

The earlier discussion overstated explicit per-player histories as a prerequisite.
The user's gameplay observation supports retaining a joint temporal architecture;
it does not establish that the proposed 128-wide readout is sufficient. That is
a new bottleneck: v22 retains separate self/team inputs and wider opponent
features until its joint 512 projection. Also, recurrent LSTM memory has no fixed
age cutoff, whereas the proposed direct observation receptive field is finite.
These are more concrete differences to watch than lack of per-player caches.

Practical primary-source examples:

- Original gMLP uses token-by-channel arrays, alternating learned channel
  projections and token mixing inside residual gated blocks. Its vision base
  model uses 30 blocks, width 512 and expansion 3,072. Its language experiments
  constrain token mixing to shared-channel Toeplitz matrices. Tokens represent
  image patches or text positions, not tracked semantic entities.
  [Paper](https://proceedings.neurips.cc/paper_files/paper/2021/file/4cc05b35c2f937c5bd9e7d41d3686fff-Paper.pdf),
  [timm implementation](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/mlp_mixer.py).
- MLP-ASR builds a sequence of acoustic feature vectors and replaces fixed-size
  SGU token projections with temporal operations, including depthwise
  convolution, to support variable sequence lengths. It evaluates pure MLP
  encoders with 18 layers and 15-position convolutional gates. This is useful
  precedent for temporal SGUs over combined frame features, though acoustic
  features are not independent moving players.
  [Paper](https://arxiv.org/pdf/2202.08456).
- Branchformer uses cgMLP as its local temporal branch alongside an attention
  branch. Its recipes use width 256/512, expansion 2,048/3,072 and kernel 31.
  [Paper](https://proceedings.mlr.press/v162/peng22a/peng22a.pdf).
  [ESPnet's gate](https://github.com/espnet/espnet/blob/master/espnet2/asr/layers/cgmlp.py)
  has separate temporal filters per learned channel; our current draft instead
  follows the original SGU's shared-channel filter. Neither implies one history
  per physical entity. The cited implementation uses symmetric padding, so it
  cannot be copied unchanged for causal play.
- STAMP (EEG) retains an electrode-by-time grid, processes spatial and temporal
  axes with separate SGUs inside each block, and pools afterward. Its adapter
  defaults to 8 blocks, width128 and expansion256. This demonstrates a valid
  alternative when preserving both axes is desirable, rather than a universal
  SGU requirement. Its fixed electrode positions and window classification do
  not establish the best design for interchangeable Melee opponents.
  [Paper](https://arxiv.org/html/2511.10848v1),
  [author implementation](https://github.com/autonlab/STAMP).

Recommendation from this review: retain per-frame player interaction followed
by one joint temporal sequence for the first candidate. Do not add explicit
per-player histories merely to resolve a hypothetical issue the working LSTM
also leaves to joint features. The 128-wide player readout remains an empirical
capacity choice. Shared versus channel-specific temporal filters is a distinct,
well-motivated SGU variant to consider, without changing the entity/history
layout. The causal finite window, episode masking, opponent-role tying and
contextualized-self readout remain our application-specific choices; these
references supply construction examples, not Melee strength validation.

## Validation and first launch — September 17 UTC

Fresh run `doubles_delay_21_v23_cwd`, W&B
`9mpfai14` (W&B `9mpfai14`),
started at 12:13:50 UTC on training-host through the Discord priority guard.
The source and detailed evidence live at
`/mnt/nvme-data/slippi-ai/reports/triage/sgu_v23_20260917`.
The launcher preserves v22's data selection, optimization, 80-frame unroll and
1,024-example effective batch. Microbatches of 128 accumulate FP32 gradients
before a single Adam update. This changes execution and rounding, not the
intended loss or batch size. Defaults for other recipes remain unchanged.

Twenty-five CPU regression tests passed. Seven SGU GPU tests cover temporal
equivalence/gradients, causality, episode isolation, tied player projections,
opponent symmetry, sampled-action teacher logits and checkpoint continuation.
The final microbatch path passed additional GPU integration checks; two virtual
CPU devices also verified explicit/implicit gradient averaging and two Adam
updates against full-batch execution. Strict FP32 equation checks use full
matmul precision; production timings retain normal GPU precision. Initial
numerical failures and their precision settings remain in the evidence logs.

The real launch recipes select 1,157,317 games, with 1,041,586 train and
115,731 test. Full-catalog startup plus two batches took 54.7 seconds. Both
prepared batches contain 512 singles and 512 doubles perspectives. Compatible
native bindings reproduced the previous reward library exactly across 206,848
replay transitions.

Full actor+critic learner measurements on the same GPU and real batches:

| Implementation | Update time | Training frames/s | Peak live JAX memory |
| --- | ---: | ---: | ---: |
| v22 LSTM | 107.85 ms | 759,539 | 9.92 GB |
| Initial SGU, full batch | 195.51 ms | 418,999 | 19.94 GB |
| SGU, batch-major layers/direct tied player mixing | 180.92 ms | 452,806 | 20.08 GB |
| SGU, final microbatch 128 | 151.40 ms | 541,076 | 4.82 GB |
| SGU, microbatch 64 | 166.53 ms | 491,926 | 3.80 GB |

Each measurement averages 30 updates after compilation and warmup, including
both optimizers. Memory is JAX's live-allocation peak, not total GPU memory or
allocator reservation. A preliminary microbatch-256 prototype measured
163.67 ms. The production 128 path was selected for speed. It remains 40.4%
longer per learner update than v22 (28.8% fewer training frames/s).

FP16 streaming inference at 1,024 perspectives measured 8.10 ms per frame batch
for optimized SGU versus 6.57 ms for v22. Over 80 sampled frames with resets,
mean streaming/parallel KL was 2.56e-6 for SGU versus 1.20e-6 for v22. These are
policy compute timings, not simulator or end-to-end RL throughput. All completed
validation guards reported zero Discord pause time. No SGU RL run was launched.
Repeated-batch action loss fell from 21.98 to 3.62 in 36 SGU updates; this only
establishes a finite learning path. Generalization, strength and behavioral
retention require subsequent evaluation and user gameplay feedback.

Live launch verification at 12:18 UTC: 723 updates, train/test batch NLL
1.4147/1.4489 and approximately 492,000 training frames/s end to end over the
first post-initialization logging interval. No Discord pause was observed.
The initial 200-batch evaluation and first saves completed; all 753 numeric
leaves in the step-1 actor/critic/optimizer checkpoint are finite. Both optimizer
counters and the saved settings match the launch. This early batch report is
not a held-out v22 comparison or evidence of playing strength.

## Follow-up: shared policy/value trunk (proposal only)

The user asks whether sharing the actor and critic would improve learning per
wall-clock hour, citing OpenAI Five and PufferLib. Both references support the
construction: [OpenAI Five, section 3.2](https://arxiv.org/pdf/1912.06680)
uses a shared LSTM feeding policy and value outputs; [PufferLib's policy and
default decoder](https://github.com/PufferAI/PufferLib/blob/4.0/pufferlib/models.py)
compute common hidden features and project them to actions and a scalar value.
OpenAI Five also normalizes rewards by a running standard deviation before
applying its value-loss weight; its coefficient is not directly transferable
to this project's shaped-return scale.

A strong next candidate is the current actor encoder/temporal trunk with
separate controller, shaped-value and existing win-probability heads, one
combined backward pass and one shared-trunk optimizer. This can remove the
separate critic's encoder, temporal passes and cache, and let value supervision
teach useful policy features. There is no measured shared-trunk speedup yet.
The initial component profile (actor 97.7 ms, critic 100.4 ms) predates the
optimizations; it cannot determine the split of the final 151.4 ms total.
Full RL savings would also depend on rollout, frozen-teacher and other costs.

Two project-specific issues require explicit treatment. IL actor inputs pair
observations with controller history shifted by the 21-frame delay, while the
separate value function uses unshifted controller history. RL also shifts value
advantages against delayed policy actions. Reusing one activation sequence
requires a consistent definition of decision-time value, reward/advantage
alignment and bootstrap/reset handling. Sharing weights with two input streams
would retain duplicate trunk computation. Second, value gradients would now
change action features. Reward scale/value-loss weight and the resulting
policy-gradient balance need measurement; PPO clipping alone does not bound
critic-driven policy changes. Shared features can help or interfere, as discussed
in [Phasic Policy Gradient](https://arxiv.org/abs/2009.04416).

Recommended assessment: compare held-out imitation learning per elapsed hour,
then persistent-league strength and behavioral retention per elapsed RL hour,
alongside value quality and action KL. This is a proposed experiment, not an
architecture change to the running v23. No additional workload was launched.

### Repository prior art

The user points out existing shared-trunk code. Current TensorFlow
`slippi_ai/policies.py` provides the direct pattern: `Policy.value_head` reads
the same unrolled outputs as the controller head, `_value_outputs` bootstraps
with one final network step, and `imitation_loss` combines action NLL with
`value_cost * value_loss`. Its delayed IL path shifts both controller history
and rewards by D, preserving observations at their original times. This is a
concrete delayed-policy value convention to port and test, not a reason to
invent a second input pass.

An older JAX implementation exists immediately before commit `7f5a6e66`
("Remove value function from policy", available in repository history). It
contains the same shared head, delayed IL alignment, stopped bootstrap targets,
and zero discounts at episode resets. Current JAX policy loading explicitly
removes legacy `value_head` parameters, so the retained `train_value_head`
configuration field does not enable that behavior today.

These references are not drop-in complete trainers. The old TF learner and
historical JAX learner pass positional `value_cost, discount` to a policy
signature expecting `discount, value_cost`; a port should use explicit keywords
and test both numerical settings. The oldest shared TF RL learner, before
`ecfa5e5a`, explicitly rejects delayed actions. Modern shared RL would still
need correct delayed advantages, existing combat-return semantics, episode
masking and bootstrap tests. No legacy bug fix or live configuration change
was made during this inspection.

## September 17 audit after the early regression

The first 30k-update comparison is consistently about 3% worse in action NLL
than v22 and slower. A follow-up audit identifies the new player frontend as
a confound with a concrete initialization weakness: tiny inter-player mixing
combined with a self-only readout makes initial opponent-to-self frame-projection
sensitivity roughly 700–800x weaker than in v22 on a small real-frame derivative
probe. The paths learn by 30k; this is not proof of the entire loss-gap cause.
The test that merely required nonzero player gradients was insufficient to
assess this design. A clean temporal comparison should preserve v22's frontend.

The temporal gate is a short shared filter executed as a dense masked matmul.
IL resets occur only at chunk starts, making the general per-frame episode mask
unnecessary for this workload. Expanded-channel histories use 1.325 GiB per
combined batch-1024 cache versus 10 MiB for v22; eight serial microbatches reduce
activation pressure but do not establish favorable batch scaling. An equivalent
convolution/structured-mixing implementation still needs a measured comparison.
The quoted external SGU is a custom roughly 24M network with unavailable recipe;
this 11.72M actor is not its reproduction. Shared-channel mixing and near-zero
gate initialization are valid gMLP choices, not independently proven bugs.

Read-only CPU diagnostics and initial-profile accounting are retained at
`reports/triage/sgu_v23_20260917/audit_20260917/report.md`. No new architecture,
training change or restart was made during the audit.
