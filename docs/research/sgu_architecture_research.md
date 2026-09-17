# Spatial Gating Unit / gMLP investigation — 2026-09-15

**Corrected scope:** the user means **Spatial Gating Unit**, from gMLP. The
previous version centered on the unrelated recurrent Simple Gated Unit. Its
cell-swap recommendation, instability warning, and 616–624-wide parameter
estimates do **not** apply to this request. That correction is retained in the
experiment journal. This document now addresses the intended architecture.

Research only: no model implementation, training change, benchmark, or new run.


**Latest design decisions:** the user accepts approximately3seconds of direct
history, corresponding to the proposed six-layer temporal actor withK32
(186-frame maximum lookback at60Hz). The user also specifies parallel sequence
training for the **whole model**, not just one module: all80 recorded frames
should be processed together in each learner forward/backward pass. The target
therefore includes a parallel SGU policy, a parallel SGU critic, and a parallel
frozen teacher when that teacher is used. Keeping an LSTM critic is an optional
isolation control, not the requested whole-model design. Critic width/depth/gate
length must be sized separately to preserve its chosen parameter/context budget;
the actor's six-layer receptive-field calculation does not apply to a different
critic depth unchanged.

Within-frame player SGUs operate across batch×time. Temporal SGUs use bulk causal
mixing across time with cached prefixes/reset masks. The controller head uses
recorded previous actions and recorded component targets during IL/PPO, so its
autoregressive sampling dependency does not force serial frame generation during
learning. Controller-component order and network-layer order remain dependencies.
Return/advantage computations and reductions may still use lightweight scans;
this is removal of the model's heavy80-step hidden-state chain, not a claim that
every operation is independent. LSTM already accepts an80-frame tensor in one
compiled call; the meaningful distinction is its serial recurrence inside that
call. Live environment/action generation remains sequential through time, with
parallelism across environments. No throughput multiplier is measured or promised.

## Current scope and practical player encoder

The user wants to refine the SGU architecture, not switch to attention or another
family. Keep **four player tokens → small player SGU encoder → combined frame
representation → causal temporal gMLP → current controller head** as the working
design. The unrestricted-architecture aside is archived below; it does not replace
this recommendation. No implementation or run has been authorized.

For each controlled-player perspective, form four records: self, teammate,
opponentA and opponentB. Apply a shared learned encoder to their permitted state
features and role/presence information, producing four128-dimensional tokens.
Character/action categories and numerical state become channels in each vector;
they are not four policies, four independent recurrent states, or necessarily
one separately interpretable channel per feature.

Use two small residual gMLP blocks within that single frame as an initial design.
Each can expand128→512 channels, split into two256-channel halves, normalize one
half, mix it along the four-player axis, multiply by the other half, and project
back to128. The result is still four128-dimensional vectors, now conditioned on
other players. All four observations are from the permitted current input; this
stage needs no temporal cache. Parameter choices remain hypotheses to validate.

Use the **contextualized self token** as the frame readout. After the SGU blocks,
it already depends on teammate and opponent tokens; a separate opponent-sum/max
pooling stage is unnecessary. Append existing stage/item/global information,
previous controller and name conditioning, then project to the temporal core's
width. This is a learned/compressed representation, not a handcrafted threat or
combo score. Width128 is a starting hypothesis, not a proven sufficient bottleneck;
it can be widened if needed. Recount the complete actor for the selected encoder.
Role labels tell the network what a token represents, but do not alone enforce
opponent-swap invariance in an SGU with arbitrary slot-mixing weights. Preserve
the role-tied matrix and shared opponent-role code described below.

This representation can express the user's example: one opponent's position and
ability to intervene jointly with that opponent's teammate being in a vulnerable
state at a particular position/percent. Each token binds a player's own properties;
channel projections learn conjunctions within it, and SGU products combine features
from different tokens. Schematic learned terms resemble `u(opponentA) * v(opponentB)`.
Fixed mixing coefficients do not make these products state-independent. Two blocks
provide another round of conditioning before the self-token readout. This expresses capacity and
an inductive bias, not proof that training will discover or value the relation.

Explicit shared opponent roles and own-versus-other-opponent mixing distinguish
the two enemy teammates without arbitrary opponent numbering. Include already
permitted relative geometry as well as absolute stage position; retain tokens
through the interaction blocks. Do not begin by averaging opponent states into
one vector, which would discard the initial binding of percent/action/position.
The current input carries action IDs/history but does not embed an explicit hitstun
timer. Exact stun timing would require a deliberate, consistently delayed and
masked replay/runtime feature addition; it is not supplied merely by tokenization.
Imitation, RL and optional value/win supervision determine which representable
relations become behaviorally important. No extra auxiliary loss is required
merely for the SGU to be capable of representing this example.

Small design refinements:

- Share opponent role codes and tie SGU mixing weights as described below, so
  opponent renumbering cannot change the policy's output.
- Include positions relative to self/teammate using already permitted coordinates,
  alongside absolute stage geometry. Keep feature additions separate from new
  raw-information experiments such as velocity/timer inputs.
- Preserve absence, elimination and respawn/life-state distinctions in tokens;
  symmetric presence masking must not erase strategically relevant stock state.
- Begin with two within-frame SGU blocks and read out the self token. Keep all history in
  the causal temporal core, avoiding four expanded temporal caches.
- Check the32-frame temporal gate first for operating cost, with64 as the planned
  context comparison; neither is selected as best without measurements.

## SGU experiment design

The user subsequently clarified that attention-like modeling of four-player
relationships is a central motivation, alongside faster IL. The temporal-only
proposal below addresses the speed hypothesis but does not directly test that
relational representation. The fuller candidate is **a small player-token SGU
encoder followed by a causal gMLP temporal core**, retaining the autoregressive
action head. Keep these as independently selectable experimental changes so
their contributions can be measured. Leave the critic parameter budget fixed while giving it a parallel SGU core too.

For the temporal-only control, retain existing opponent pooling and represent
each delayed game frame as one token. Use a finite, causal, shift-invariant gate
over frame history, with cached activations for live play.

A good initial size target is **width512, six gMLP blocks, channel expansion2048**.
Its calculated actor size is about **11.67M**, matching v22's measured11.65M.
Screen per-layer gate widths32 and64 for cache cost and actual performance before
selecting the long-run configuration. This is an engineering proposal for Melee,
not an already validated model or a claim that gMLP outperforms LSTM.
The11.67M estimate retains the existing encoder; recount and adjust the complete
actor when replacing it with player-token SGU blocks.

## Two distinct benefits and token axes

**IL speed:** a causal gMLP temporal core can compute a known, teacher-forced
sequence using parallel channel projections and temporal mixing. The LSTM retains
state-dependent work across80 sequential steps despite preprojecting its inputs.
Removing that dependency plausibly improves training throughput. Large batch1024,
shorter sequence80, the head/optimizer and the chosen critic implementation, replay loading, and cache
traffic limit the inference we can make from parallelism alone. No speed factor
or equal-quality training-time gain is established. Player-only SGU preserves
the LSTM dependency and therefore does not provide this particular speed benefit.

**Relationships:** assign one token to each player before interaction processing. A shared player
encoder includes permitted state features plus self/teammate/opponent role labels.
One or two small SGU blocks mix those four tokens within each frame. Their gated
feature products can encode joint conditions such as one player's position/action
relative to another's opportunity to hit. Derived relative positions can make the
geometry explicit without new information, but count that as an encoder change;
do not quietly add currently unavailable velocity fields to just one arm.

The token-mixing weights themselves are static after training. SGU's nonlinear
features and multiplicative outputs still depend on the state, so static weights
do not mean fixed behavior. However, vanilla SGU does not directly recompute
query/key attention scores for each player pair. A small four-token attention
block is a useful eventual relational control; its16 pair scores are cheap, though
its channel projections and activations still cost work. No need to change the
whole temporal model merely to test this encoder hypothesis.

The current process-set path already learns opponent interactions: shared opponent
features, mean/max context, then symmetric sum/product/max. Self and teammate
enter after this opponent-specific processing. An all-player SGU would move
cross-player interaction processing before that compression; it is an inductive
bias hypothesis, not a claim that the current model cannot represent geometry.

Preserve opponent exchange symmetry explicitly. For token order
`[self, teammate, opponentA, opponentB]`, a shared per-token channel network and
role-tied mixing weights can use the following example form:

```text
W = [ a b c c ]      bias = [bs, bt, bo, bo]
    [ d e f f ]
    [ g h i j ]
    [ g h j i ]
```

This commutes with swapping the opponent tokens; the opponents share role codes.
Handle presence masks symmetrically and distinguish absent from eliminated players.
Then read out the contextualized self token into the temporal core. Its output
is invariant to swapping the opponents under these weight/role constraints.
Keep absolute stage geometry alongside relative positions. Avoid carrying
four separate expanded temporal streams initially: mixing players per frame then
compressing preserves a much smaller temporal cache.

The useful ablation set is current-encoder+LSTM, player-SGU+LSTM,
current-encoder+temporal-gMLP, and player-SGU+temporal-gMLP. These are proposed
comparisons, not authorization for four long runs. Bounded checks can precede a
chosen main candidate/control comparison. Parameter-match complete actors and
measure relational behavior, throughput and action NLL separately.

## What the paper supplies

The gMLP block normalizes and expands token features, applies GELU, splits the
channels, normalizes one half, mixes it across token positions, multiplies that
gate with the other half, then projects back with a residual connection. The
spatial projection is learned but input-independent; the gated output remains
input-dependent. Gate weights start near zero and gate bias at one. The authors
also use Toeplitz spatial weights for shift-invariant language modeling. Their
experiments concern vision and masked language modeling, not causal Melee RL.
[Paper, sections2.1 and4](https://proceedings.neurips.cc/paper_files/paper/2021/file/4cc05b35c2f937c5bd9e7d41d3686fff-Paper.pdf).

Our proposed causal adaptation uses a shared lag kernel in each block:

```text
u_t, v_t = split(GELU(project_in(norm(x_t))))
g_t = b + sum over lags j=0..K-1 of k[j] * norm(v_(t-j))
y_t = x_t + project_out(u_t * g_t)
```

Only observations already available under the existing delay contract enter
this expression. The finite causal lag restriction and position-independent
bias are our streaming choices; the paper's language-model mixer is bidirectional.

## Why use the Toeplitz form here?

An unconstrained token matrix assigns weights to absolute positions inside a
fixed chunk. Advancing a rolling window changes the positions of old tokens;
previous layers' cached activations generally cannot be reused unchanged.
Resetting the window every80frames would also create artificial memory breaks.
A causal lag kernel makes the operation independent of chunk placement and
supports equivalent full-sequence, chunked and one-frame evaluation.

A lower-triangular matrix alone prevents future access but does not solve these
streaming-position issues. The independently authored
[labml autoregressive gMLP implementation](https://nn.labml.ai/transformers/gmlp/index.html)
is useful as a causal-mask reference. Its fixed-position weights and shared
batch mask are not a ready solution for our per-environment resets and caches.

Applying SGU across players and across time solves different representation
problems. The player-token encoder described above can precede either LSTM or
temporal gMLP; its per-frame mixing needs no future-frame access. The temporal
component supplies history, with causal masking and cache requirements.

## Baseline verified from saved weights

The most recent imitation lineage is `doubles_delay_21_v22_cwd`, W&B `porneiuo`.
training-host's `latest.pkl` is update343106; `best.pkl` is update270000.
The active combo run instead uses the older, larger v21 architecture.

| Component | Verified v22 baseline |
| --- | --- |
| Actor | `tx_like`, LSTM512×3, FF multiplier2 |
| Actor parameters, including embeddings/heads | 11,653,682 |
| Separate critic | LSTM512×1; 4,708,513 parameters |
| Opponent encoder | Process-set pooling, k256 |
| Action head | Autoregressive, residual128, component depth2 |
| Observation contract | Delay21, animation maskv1, item MLP128/32, RandallXY |
| Dataset | `data/pretraining_20260909/Parsed` and `metadata.sqlite` |
| Target characters | Fox, Falco, Sheik, Marth |
| Conditioning names | Master Player, Cody, Dragunov, Darkatma, Ralph |
| Sampling | Equal singles/doubles replay selections, full character balance |
| Batch / supervised chunk | 1024 / 80frames |
| Precision | BF16 actor; FP32 master parameters, optimizer and critic |
| Final optimization recipe | Cautious decay1e-3; LR2e-4→5e-5 over500k updates |

The historical run changed its win-head trunk gradient, direct-state input and
LR schedule partway through. Its checkpoints are useful external references;
a fresh LSTM control under the same fixed recipe is needed for a controlled
architecture comparison. Balanced replay selections are not balanced frame counts.

## Parameter and cache estimates

The3–6second range is **an unvalidated test range**, not a Melee-derived optimum.
It comes from choosing32/64lags per layer in six layers. The direct maximum
lookback is `6*(K-1)` frames:186/378frames, or3.1/6.3seconds at60Hz. Counting
the current frame gives the187/379-frame receptive fields below. Information at
the oldest lag passes through multiple layers; this is not a flat attention
window with equal one-hop access to every past frame.

For B sequences of T supervised frames, L layers and H gated channels, the
proposed finite causal mixer costs `O(B*T*L*K*H)` using direct convolution/lag
reduction, plus channel projections `O(B*T*L*d*e)`. Its rolling cache costs
`B*L*(K-1)*H` scalar values. Thus doubling K at fixed T roughly doubles the
mixing work and cache, not necessarily the whole learner time. A dense original
SGU matrix is quadratic in its token length; Toeplitz parameter tying alone does
not make a dense matrix implementation linear. If K grows with T, direct mixing
is quadratic in T as well. Cached attention also has linear per-new-token window
cost; compare it with cached SGU, not with an entire attention training matrix.

Melee hypotheses for useful history, not claimed timing bounds:

- Subsecond history can supply motion and recent action/hit timing omitted from
  the instantaneous embedding.
- Roughly1–3seconds may retain a local pressure, punish, landing or recovery
  sequence when its recent history changes the best decision.
- Roughly3–6seconds may retain the preceding exchange or escape response, but
  useful gain beyond the current state/recent frames is unmeasured.

A long combo does not imply equally long memory is necessary: the current
state and most recent hit may already explain the next action. History matters
only when older events provide additional decision-relevant information. Match-
long habit adaptation is a different requirement from a6second direct window.
Compare shorter1.5second and middle3.1second candidates with6.3seconds, using
matched IL screens and held-out history-prefix ablations before selecting a
budget. Such prefix ablations must reconstruct caches, not retain higher-layer
activations that already contain excluded history. The existing80-frame gradient
truncation remains1.33seconds; longer forward context alone does not extend BPTT.

At the IL batch1024, the K16/K32/K64 BF16 live caches are180/372/756MiB,
respectively. The RL8192-player figures below are eight times larger. Existing
LSTM carry is6MiB at batch1024. These are state-only calculations; no measured
runtime or memory peak is implied. IncreasingK32→64 adds only192 shared lag
parameters across six layers; activation storage/traffic is the more substantial
window-length cost in this design.

For residual width d and expanded width e, the two gMLP projections contain
`d*e + (e/2)*d` weights. With e=4d this is6d² per block. Six such blocks match
the leading36d² weights of v22's three LSTM+FF2 blocks. Keeping d512 also
preserves the input projection and head dimensions.

Assuming affine LayerNorms, biased channel projections, and one shared lag kernel
plus scalar gate bias per block, the complete actor calculation is:

```text
P(d,K) = 36d² + 2684d + 862258 + 6(K+1)
```

This is arithmetic from verified baseline shapes, **not an instantiated candidate
or performance measurement**. Verify the implementation's actual parameter tree.

| Gate width per layer | Actor parameters | Direct input receptive field | BF16 cache/player | Cache for8192players |
| --- | ---: | ---: | ---: | ---: |
| K16 | 11,673,752 | 91frames /1.52s | 180KiB | 1.41GiB |
| K32 | 11,673,848 | 187frames /3.12s | 372KiB | 2.91GiB |
| K64 | 11,674,040 | 379frames /6.32s | 756KiB | 5.91GiB |

The stack's direct receptive field is `1 + 6*(K-1)` with stride1 and no dilation.
History crosses80-frame chunk boundaries via caches. This finite field replaces
LSTM's continuing latent memory; neither architecture is guaranteed to use its
available history effectively. The existing80-frame gradient truncation remains
separate from forward context length.

These cache figures retain only the pastK-1 normalized gate vectors per layer,
1024channels each. They exclude indices, activations, optimizer state, gradients,
and cache copies. V22's LSTM carry is only6KiB/player in BF16. In current code,
`BasicAgent.hidden_state` copies the carry at each rollout start and the trajectory
retains it for PPO. One liveK64 cache plus one such copy already approaches11.8GiB
at8192players; teacher caches can add more if the teacher is also gMLP. Repeated
training passes, microbatch casts and auxiliary scans require a memory audit.

## Clean implementation boundary

Add a `GMLP` family through the existing `SIMPLE_CONSTRUCTORS` registry and the
normal config/checkpoint factory in `slippi_ai/jax/networks.py`. Do not label it
an LSTM-cell replacement: each gMLP block includes its channel processing and
temporal mixer, so it replaces the existing recurrent/FF stack as a core.

Reuse the `Network.initial_state`, `step`, `unroll` and reset interface, with a
batch-first history-cache pytree as state. Implement one-frame inference with
per-layer ring buffers and sequence training with an equivalent causal operation.
Use standard JAX contractions/convolutions initially; optimize kernels only after
measuring the actual path. Preserve old checkpoint defaults and train fresh;
there is no exact LSTM-weight conversion.

Important requirements before a long run:

- Apply causality to already delay-aligned inputs; leave previous-controller,
  action targets and21-frame execution alignment unchanged.
- Carry history across ordinary chunks; clear it only for each lane's true reset.
  Packed sequence mixing must mask cross-episode pairs, not just future frames.
- Invalid history contributes zero after normalization, preventing learned norm
  biases from turning missing history into artificial observations.
- Require one-frame, arbitrary-chunk and full-sequence output/gradient agreement
  within the chosen precision tolerance, including partial and mid-chunk resets.
- Keep activation caches batch-first so current slicing/sharding works. Avoid
  retaining a full cache at every frame where only the rollout-start cache is needed.
- Check PPO actor/learner log-probability agreement, state copying/donation,
  precision casts, checkpoint round trips and next-update optimizer continuity.
- Current restored-endgame history defaults to128frames. Exact reconstruction
  from a zero cache requires up to186 prior input frames forK32 or378 forK64,
  respecting resets. Audit delayed-action alignment too; do not silently reuse
  the128-frame setting as if it fully reconstructs these models.

The model's sequence computation can be parallel across time during supervised
training, subject to layer order and reset masking. Online environment feedback
and autoregressive controller sampling remain sequential. In particular, the
current agent's multi-step sampling path scans sampled previous actions; a fast
training unroll does not automatically accelerate that path.

## Proposed experiment

1. Build and validate the causal model, then screenK32/K64 at equal width/depth
   for complete learner cost, peak memory, RL-sized inference and batch1–4 live
   inference. Compare with the current optimized LSTM implementation. Choose
   one configuration before the main comparison; do not assume larger context
   or a faster isolated matrix multiply means a better complete agent.
2. Freeze the replay catalog, whitelist/blacklist contents, alias/loader versions
   and train/test IDs. Historical selection was1,157,317games, of which1,041,586
   train and115,731test; those counts are an audit reference. Use SQLite backup
   semantics when snapshotting a WAL database.
3. Train fresh LSTM512×3 and gMLP512×6 under identical final-v22 input, head,
   critic parameter budget/targets and optimization settings, including80 supervised frames per chunk.
   Same initial LR is the first control; give both equal tuning budgets if needed.
4. Compare action-NLL curves by character/mode at equal supervised frames and
   equal active GPU time.100k is an early screen; predeclare evaluations around
   100k/200k/270k/343k, with the same maximum budget for both. A500k budget would
   reach the final recipe's40.96B-frame annealing horizon. Add seeds before
   interpreting small differences as an architectural win.
5. Use matched full-game checkpoint-league evaluation and human inspection of
   neutral/defense/recovery, then matched RL adaptation. The combo environment
   remains a useful conversion diagnostic but cannot decide general model quality.

Tests involving early/midgame context, resets and situations with multi-second
history are particularly relevant because gMLP changes memory semantics. Report
name-conditioned variety separately from entropy or aggregate prediction loss.

All future performance/training workloads belong on training-host under Discord
priority with retained logs and active/total wall-time accounting. Isolate timing
comparisons from concurrent combo training when scheduling is authorized. Nothing
was paused or launched as part of this research.

## Assessment

Spatial SGU is a reasonable architecture experiment here. The most direct fit is
player-token mixing followed by causal, shift-invariant mixing over frame tokens
when both relational representation and IL speed are objectives. Retain the
existing encoder as the temporal-only control and the existing temporal core as
the encoder-only control. A near-exact temporal-core parameter match is available
without widening the model; the combined design must be recounted. The main
engineering risks are opponent symmetry, cache memory/bandwidth,
reset-correct sequence processing and the move from continuing recurrent memory
to a finite direct history window. Actual training speed and playing quality
remain unmeasured; the earlier recurrent-SGU conclusions are withdrawn.

## Archived aside: unrestricted architecture discussion

The user subsequently clarified that this detour was outside the requested scope.
It is retained as research context, not the recommendation for this SGU experiment.

For the user's broader objective—better doubles relationships, retained useful
behavior and practical IL/RL/deployment cost—the first candidate I would favor is
**a small relation-aware player-attention encoder feeding the existing recurrent
core**. This is an engineering judgment, not a measured winner. The SGU designs
below remain useful experiments; choosing SGU for both player and temporal mixing
was too strongly driven by the requested module rather than the overall objective.

Use shared player encoders at roughly128–192 channels, explicit self/teammate/
opponent roles and presence states, and one or two small attention blocks with
relative-position features or pairwise biases. Preserve stage geometry, existing
item handling and opponent-order symmetry. Read out the controlled player's
representation plus team/global context into LSTM and the existing action head.
The attention score matrix has only16 entries per head for four players; channel
projections still cost compute, but avoiding attention's large-token quadratic
cost is not a strong reason by itself to use a static SGU mixer here.

Dynamic pair weighting is well matched to hypotheses such as an opponent being
able to interrupt a teammate's punish, a teammate being positioned to receive a
launch, or a recovery changing which player is the immediate threat. Existing
relational-RL and set-attention research supports this representation direction,
not a guaranteed Melee improvement. [Relational RL](https://arxiv.org/abs/1806.01830),
[Set Transformer](https://arxiv.org/abs/1810.00825).

Keep temporal memory as a separate experiment. LSTM provides the operational
control; a compact recurrence such as MinGRU or S5 is a candidate when IL speed
is the priority. Those alternatives can offer sequence-training parallelism
without the same explicit activation-window cache, but require local performance
and behavior validation. A full temporal-SGU replacement trades away continuing
latent memory for a finite direct receptive field, which is relevant to longer
opponent habits and setup history even when immediate physics is well observed.

Audit the input information before attributing deficits to the core: v22 disables
velocity embeddings, and the simple player embedding omits action-frame and
hitlag/hitstun timers. History can infer some of this, but that is not costless.
Any feature experiment must verify replay/runtime availability and preserve the
21-frame delay and animation-masking contract; do not add simulator-only privileged
information or leak a masked option through another feature. Geometry derived
from already permitted positions can be tested separately from new information.

The first full comparison should isolate the relational encoder against the
current process-set encoder, with the same recurrent core and approximately the
same complete actor budget. Then test temporal replacements. Retained neutral
variety still needs the explicit retention/evaluation strategy discussed earlier;
neither attention nor SGU alone guarantees it. No implementation or run is implied.
