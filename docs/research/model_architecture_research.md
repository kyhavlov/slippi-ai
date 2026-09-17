# Model architecture options for Slippi-AI

The best first experiments are a cheaper recurrent core and a better representation of
interactions between players. **MinGRU is the strongest practical speed candidate; a small
relational encoder is the strongest hypothesis for improving doubles behavior at a fixed
parameter budget.** S5 and Hawk's RG-LRU deserve a second round. Gated DeltaNet-2 and
Mamba-3 are credible experimental candidates, but their implementation cost and much larger
recurrent states make them less obvious fits.

There is no demonstrated architecture that dominates the current model on both speed and
behavior. The current residual LSTM is a substantial baseline, and none of the alternatives
reviewed here has established superiority on this project's replay distribution, delayed
observations, controller head, or mixed-mode RL. Recommendations below balance likely
benefit, evidence relevant to control, and integration effort.

## The actual baseline

The useful comparison is against the current JAX v22 configuration, with the older v21 actor
treated separately.

| Component | Current v22 configuration | Consequence for architecture selection |
| --- | --- | --- |
| Actor | Three width-512 `tx_like` blocks, LSTM recurrence, feed-forward multiplier 2 | Already a residual recurrent network with substantial per-frame computation |
| Critic | Separate one-block, width-768 `tx_like` network | Now large relative to the actor |
| Training | Batch 1024, 80 supervised frames per chunk | Shorter sequences than most modern sequence-model benchmarks |
| Precision | BF16 policy compute; FP32 critic, master weights and optimizer state | Recurrent numerical accuracy needs separate attention |
| Observation timing | Delay 21, plus next-action prediction; four-frame startup masking for specified other-player animations | Temporal alignment and causality are part of the model contract |
| Players | Self, teammate and two opponents; process-set opponent pooling, width 256 | Opponent-order invariance is already implemented |
| Other inputs | Previous controller, player-name conditioning, item MLP, Randall XY; Nana disabled in this launcher | These should remain fixed during initial temporal-core comparisons |
| Actions | Autoregressive controller head, depth 2 per component, residual width 128, axis spacing 32 | Joint controller modeling is already more expressive than independent outputs |
| Win prediction | Actor auxiliary head with zero trunk-gradient scale | Its loss currently trains the predictor, not the actor representation |
| Distribution | Fox/Falco/Sheik/Marth targets, 50/50 singles/doubles, full character balance, whole-replay split | Aggregate action loss alone can obscure mode-specific regressions |

Sources: [v22 launcher](../../scripts/imitation_doubles_v22.sh), [v22
settings](../archive/imitation_v22.md), [network implementations](../../slippi_ai/jax/networks.py),
[opponent pooling](../../slippi_ai/jax/opponent_pooling.py), [controller
heads](../../slippi_ai/jax/controller_heads.py), [observation
transforms](../../slippi_ai/observations.py), and [policy
alignment](../../slippi_ai/jax/policies.py).

The training hardware reference is training-host's RTX PRO 6000 Blackwell with 96 GB. Kernel
results on H100, B200 or TPU need validation on this actual device and at the deployment
batch sizes. [Hardware reference](../decomp_fp16_rl.md).

The name `TransformerLike` is potentially misleading: these blocks contain recurrence and
feed-forward layers, without temporal self-attention. Their feed-forward branch is
normalized and begins with a zero-initialized output projection. The local LSTM
implementation already combines gate matrix multiplications and projects the whole training
sequence before the recurrent loop. A proposal to “batch the LSTM input projections” would
duplicate work already present.

The 80-frame supervised window is about 1.33 seconds at 60 frames/s. **It is a gradient
window, not a hard memory limit:** recurrent state carries between contiguous chunks. A more
efficient recurrence could make longer differentiable histories affordable, but changing the
cell without changing the training window does not itself extend gradient credit through
previous chunks.

Upstream's current main branch still provides the same basic LSTM/GRU `tx_like` family,
alongside enhanced embeddings. This is therefore a search beyond the upstream default,
rather than a missing architecture switch in the current launcher. [Upstream network source,
pinned
revision](https://github.com/vladfi1/slippi-ai/blob/577965a7731dc53e3472ea63d9e9853a4e9d65fa/slippi_ai/jax/networks.py).

## Recommended order

These rankings are engineering judgments, not measured Slippi-AI results.

| Priority | Candidate | Most plausible benefit | Main uncertainty | Effort |
| --- | --- | --- | --- | --- |
| First | MinGRU inside the existing residual/FF stack; separately test Puffer-style highway mixing | Lower actor and learner compute; smaller state; budget available for more width or depth | Whether simplified memory retains the behaviors LSTM learns | Low–medium |
| First | Shared player encoder plus one small relational attention block | Better allocation of parameters to doubles interactions and generalization | Improvement over the existing process-set pooling | Medium |
| Low-cost companion | Parameter-matched SwiGLU feed-forward branches | Better feature interactions per parameter | Transfer of language-model gains to this policy | Low |
| Second | S5 or Hawk-style RG-LRU | Efficient training over longer histories with compact recurrence | Which memory bias suits Melee; GPU kernel performance | Medium |
| Second, if profiling supports it | Smaller critic or carefully shared policy/value features | Lower total training cost | Changed value quality, gradient interference and timing | Medium–high |
| Experimental | Small-head Gated DeltaNet family, including Gated DeltaNet-2 | Selective associative memory and opponent adaptation | Matrix-state cost and JAX GPU training integration | High |
| Experimental | Mamba-3, with Mamba-2 as an implementation reference | Richer state dynamics and efficient sequential inference | Transfer from large language models to small control policies | High |
| Conditional | One short-window attention layer over a recurrent model | Retrieval of recent specific events | Cache and inference costs; whether exact recall is a bottleneck | Medium–high |
| Later | xLSTM, RWKV-7, slow/fast hierarchy, latent behavioral modes | Alternative memory and behavioral structure | More moving parts than the first comparisons justify | Medium–high |

A sensible eventual composition is:

```mermaid
flowchart LR
    O["Causal game observations"] --> E["Shared player encoding and small relational block"]
    E --> R["Compact recurrent stack"]
    A["Previous controller and name conditioning"] --> R
    R --> H["Autoregressive controller head"]
    R --> W["Optional prediction heads"]
```

The encoder, temporal core and action head are distinct decisions. Test their contributions
separately before combining them.

## MinGRU and PufferLib 5.0

### Why this is the best initial speed experiment

A conventional LSTM computes gates using both the current input and a dense projection of
the previous hidden state. MinGRU removes that dense recurrent dependence:

```text
z_t = sigmoid(W_z x_t + b_z)
u_t = g(W_u x_t + b_u)
h_t = (1 - z_t) * h_(t-1) + z_t * u_t
g(u) = u + 0.5 if u >= 0, otherwise sigmoid(u)
```

Here multiplication is elementwise. Once a training sequence is available, its projections
and gates can be calculated together. The remaining recurrence is an affine scan. During
environment interaction, the model still acts sequentially, but the recurrent update no
longer needs a hidden-to-hidden matrix multiply. The paper reports competitive
sequence-modeling results and offline D4RL control results; its RL experiments use a
Decision-Transformer-style formulation, not this project's online PPO setup. [Feng et al.,
*Were RNNs All We Needed?*](https://arxiv.org/html/2410.01201v3).

The practical hypothesis is stronger than “a simpler cell is more expressive.” It is that
**removing expensive recurrent mixing leaves enough capacity for Melee, while freeing
parameters and compute for other useful processing**. At a fixed width this is a compression
experiment; at a fixed total parameter count it becomes an architecture-efficiency
experiment.

### What the requested Puffer branch actually does

PufferLib `5.0` was inspected at commit `b73e684536901c253b582610dd2abc2da26380a6`. Its
recurrent stack combines the positive MinGRU candidate activation with a highway output
gate:

```text
s_t = sigmoid(W_s x_t)
y_t = s_t * h_t + (1 - s_t) * x_t
```

The recurrent stack uses three input projections per layer and does not contain Slippi-AI's
separate FF2 branches. The current CUDA implementation precomputes projections and uses
fused forward/reverse scans with serial recurrence through time; its tiled variant also
retains serial state updates. It explicitly handles resets and rounds carried state to the
configured precision between steps. [Pinned Puffer
implementation](https://github.com/PufferAI/PufferLib/blob/b73e684536901c253b582610dd2abc2da26380a6/src/algo.cu).

The distinction matters: theoretical parallelizability is not a measured JAX kernel speedup.
Evaluate the architecture and its implementation separately.

For Slippi-AI, compare a plain residual MinGRU replacement first, and a highway recurrent
subblock separately. If implementing the highway version, it should replace the existing
recurrent residual combination; wrapping a highway output in another unconditional residual
addition would change that intended block. Retain the existing feed-forward branches
initially. Copying the entire Puffer stack would simultaneously change recurrence, residual
mixing, normalization and feed-forward capacity.

### Parameter arithmetic

For equal input and hidden width `d`, ignoring biases and normalization:

| Block | Recurrent weights | FF2 weights | Total leading term | Three blocks at d=512 |
| --- | ---: | ---: | ---: | ---: |
| Current LSTM + FF2 | 8d² | 4d² | 12d² | 9.44M |
| Plain MinGRU + FF2 | 2d² | 4d² | 6d² | 4.72M |
| Highway MinGRU + FF2 | 3d² | 4d² | 7d² | 5.51M |

These are **block weights**, excluding embeddings, the input projection and output heads.
They are neither whole-policy parameter counts nor throughput measurements. A three-layer
highway candidate around width 672 has 9.48M block weights, close to the baseline's 9.44M;
match the actual total count before drawing a fixed-parameter conclusion.

A useful comparison therefore includes both a width-512 candidate and a larger candidate
matched to the baseline's total parameters. A cheap candidate that loses slightly at equal
data but wins at equal training time could still be valuable.

The already-implemented conventional GRU is a useful inexpensive control: its recurrent
projections use about 6d² weights, versus the LSTM's 8d², but retain dense dependence on the
previous hidden state. Include a smaller LSTM matched to the cheap candidate's total
parameters before attributing an advantage specifically to MinGRU. At matched parameter
counts, faster one-step inference is not guaranteed; much of the arithmetic has been
reallocated rather than removed.

### What could go wrong

Input-only gates restrict how old memory changes the current write/forget decision. Stacking
layers restores some useful interactions, but does not prove equivalence to LSTM. Research
on negative eigenvalues and state tracking shows that some common linear-recurrence
restrictions matter on synthetic tasks. That is a reason to test memory-sensitive behaviors,
not evidence that MinGRU cannot play Melee: much of the physical state is already observed.
[Grazzi et al., *Unlocking State-Tracking in Linear RNNs Through Negative
Eigenvalues*](https://arxiv.org/abs/2411.12537).

A second risk is assuming that a generic parallel scan wins at batch 1024 and length 80.
Large batch/width already provides considerable parallelism. Compare a JAX sequential scan
with an associative scan before investing in a fused kernel. Griffin's authors similarly
found that a custom linear scan beat an associative scan on their TPU setup; their
hardware-specific result reinforces the need to measure locally. [Griffin, section
4.2](https://arxiv.org/html/2402.19427v1).

## A relational encoder for doubles

### The opportunity beyond existing pooling

The current `process_set` path applies a shared opponent encoder, combines each opponent
with mean/max opponent context, and emits symmetric sum/product/max features. Self and
teammate features are concatenated separately. The opponent interaction processing therefore
happens before it has explicit self/teammate context; later dense layers must integrate
those relationships.

That is a reasonable baseline. The proposed improvement is a more direct representation of
questions such as which opponent threatens the teammate, where an attack would place someone
relative to the other player, and which opponent is reachable during a teammate's hitstun
sequence. These are hypotheses about useful inductive bias, not claims that the current
network cannot represent such decisions.

A minimal candidate would:

1. Apply a shared player encoder with explicit self/teammate/opponent roles and presence/life-state features.
2. Include relative positions and velocities derived from the same permitted observations, while retaining stage-relative information.
3. Run one small attention block over the four player tokens, initially at width 128 or 192.
4. Read out the self token plus a compact team/global summary into the unchanged width-512 temporal stack.
5. Retain current item handling for the first comparison, so player interaction modeling is the only new structural variable.

Relational RL uses attention to represent interactions between entities, and Set
Transformers provide a principled way to preserve set symmetry while modeling interactions.
Those results support the design direction, not a guaranteed benefit for four-player Melee.
[Zambaldi et al., *Relational Deep Reinforcement
Learning*](https://arxiv.org/abs/1806.01830), [Lee et al., *Set
Transformer*](https://arxiv.org/abs/1810.00825).

With four player tokens, the attention matrix has only 16 entries per head per frame.
Projection and feed-forward work still matter; the encoder is not free. Its main attraction
is allocating a small amount of shared computation to relationships before compressing
everything into recurrent memory.

### Important representation details

Preserve opponent-swap invariance by using shared weights and the same opponent-role code,
rather than arbitrary positional labels for opponent slots. Any future per-entity recurrent
state must move with its entity. Distinguish missing/padded players from temporarily dead
players and eliminated players; masking an absent slot should not erase strategically
relevant stock or team-state information.

The local `EnhancedEmbedModule` already contains learned character/action and joint
character-action embeddings. It is not a ready doubles encoder: its inspected `__call__`
explicitly assembles `p0` and `p1`, while the existing pooling preprocessor assumes the
original four-player embedding layout. Borrowing its component ideas is reasonable; simply
switching v22 to `enhanced` would not implement the proposed representation. [Local
embedding modules and factory](../../slippi_ai/jax/networks.py).

Replacing a one-hot linear projection with a lookup alone is an equivalent linear map.
Parameter-efficiency gains would come from shared/factored representations or changed
bottlenecks. Start with small shared character/action embeddings; a large
character-by-action table can spend the savings again.

Later, common entity features might be reused for several controlled players in one
environment. Each player would still need its own role-conditioned readout, controller
history and recurrent state. The observation filter exempts self: shared features must not
expose one player's unmasked self animation to another perspective. Reuse must respect that
distinction. There is no basis for a fourfold overall inference-speed claim.

## S5, LRU and Hawk/RG-LRU

**S5 is the most directly RL-grounded next temporal alternative.** It has an affine
state-space recurrence with parallel training and a compact online state. Lu et al.
specifically adapted resets and initial states for RL and evaluated partially observable
control tasks; their reported speed improvement is for those experiments. Their accompanying
implementation is JAX, although its old dependency instructions should be treated as a
reference implementation rather than a package to install unchanged. [S5 RL
paper](https://arxiv.org/abs/2303.03982), [POPJaxRL
code](https://github.com/luchris429/popjaxrl).

The simpler LRU work is also useful: it isolates linear/diagonal recurrence, initialization
and signal normalization as important ingredients. It supports testing a compact recurrence
rather than importing an entire large-model stack. S5/LRU use different dynamics from
input-gated MinGRU, making them informative comparisons. [Orvieto et al., *Resurrecting
Recurrent Neural Networks for Long Sequences*](https://arxiv.org/abs/2303.06349).

**Hawk-style RG-LRU is the more input-adaptive alternative I would consider alongside S5.**
Hawk interleaves gated linear recurrence with feed-forward blocks; Griffin adds local
attention. The recurrent block includes short causal convolution and learned memory gating.
The official RecurrentGemma repository has a Flax implementation and optimized scan code,
with optimization focused on TPU. It requires adaptation to this NNX model interface and
validation on the actual GPU. [Griffin paper](https://arxiv.org/abs/2402.19427),
[RecurrentGemma implementation](https://github.com/google-deepmind/recurrentgemma).

For Melee, a short causal convolution could help encode local motion and input transitions
before recurrence. Begin with a small kernel, such as four frames, and clear its cache at
resets. That is a separate architectural variable from the recurrence itself. The policy
should continue observing and producing actions every frame.

If the budget permits only one of these after MinGRU, favor **S5 for the direct RL
precedent**, or **RG-LRU for input-dependent memory control and a route to a small attention
hybrid**. Neither has evidence sufficient to replace the baseline immediately.

## More experimental memory architectures

### Gated DeltaNet and Gated DeltaNet-2

These maintain a matrix that stores associations between keys and values. A delta update can
correct a selected association, while a decay gate controls forgetting. This is a different
memory mechanism from a collection of independently decaying channels. Original Gated
DeltaNet improves retrieval in its language-model experiments, but its reported training
throughput is slightly below Mamba-2 in that comparison. [Yang et al., *Gated Delta
Networks*](https://arxiv.org/html/2412.06464v3).

The May 2026 Gated DeltaNet-2 paper separates erase and write gates and uses channel-wise
control. It reports improvements over GDN, KDA and Mamba variants at 1.3B parameters trained
on 100B tokens. That is promising recent evidence, with a substantial scale and domain gap
to Slippi-AI. [Gated DeltaNet-2 paper](https://arxiv.org/abs/2605.22791), [official
implementation](https://github.com/NVlabs/GatedDeltaNet-2).

A possible Melee benefit is remembering different opponents' tendencies or context-dependent
responses without every new frame disturbing all prior associations. Whether the replay data
and loss teach such adaptation remains unassessed.

Start with few, small heads. Eight 64×64 state matrices contain 32,768 scalars per layer,
versus 1,024 for the hidden and cell states of a width-512 LSTM: **32 times as much carried
state in this illustrative comparison**. FP32 accumulation doubles the byte ratio against
BF16 state. This multiplies across actors, layers, teacher states and any stored
intermediate states.

The strongest readily available kernel ecosystem is PyTorch/Triton, including FLA. JAX
implementations exist, but existence is not proof of an appropriate GPU training path. For
example, the inspected Tokamax GDN directory contains a Mosaic TPU implementation and
references; it does not establish a matching optimized Blackwell GPU forward/backward path.
[FLA GDN
layer](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py),
[Tokamax GDN directory, pinned
revision](https://github.com/openxla/tokamax/tree/87188961149792a4f79f7c913d7bbbf529a2338a/tokamax/_src/ops/causal_conv1d_gated_delta_rule).

A naive associative scan over dense transition matrices can be expensive. Use a simple
reference to establish correctness, then assess the specialized chunkwise algorithm. Do not
assume that the MinGRU scan implementation generalizes efficiently to matrix memory.

### Opponent adaptation in this pipeline

The proposed adaptation is a change in match-specific recurrent memory while the trained
network weights remain fixed. An opponent's observed responses would change the information
available to later decisions. This is also possible with an LSTM; Gated DeltaNet offers a
different memory mechanism, not an automatic opponent-modeling capability. Recurrent
meta-RL provides precedent for learning adaptive behavior through recurrent state.
[RL²](https://arxiv.org/abs/1611.02779).

An illustrative use is remembering that a particular opponent repeatedly rolls inward after
comparable knockdowns, while another tends to stay in place. A later decision could query
that history and adjust positioning. The memory should represent a conditional tendency,
including pressure, stage position and teammate involvement, rather than a blanket rule
that the player always chooses one option. Confidence should remain limited when there have
been few relevant observations or circumstances have changed.

Delta-rule memory can update an association using the discrepancy between a new value and
the memory's current read for its key. Mapping that mechanism to opponent habits is an
application hypothesis. The keys and values are learned vectors; ordinary GDN training does
not label them as opponents, situations or response probabilities.
[Gated DeltaNet](https://arxiv.org/html/2412.06464v3).

For a targeted experiment, a small dedicated opponent-model branch is more informative than
replacing the entire actor:

1. A shared encoder processes each opponent with the permitted self/teammate/stage context
   and recent interaction history.
2. Each opponent has a separate small memory state, updated with shared network weights.
3. A query derived from the current situation reads that opponent's memory; the readout is
   attached to their current features before symmetric aggregation and policy conditioning.

The existing process-set pooling happens before temporal recurrence. A separate memory
before pooling would preserve an explicit player-to-history association, including when two
opponents use the same character. Bind memory to physical player identity within the match,
and swap it with the player during perspective permutations. This does not require exposing
a persistent opponent username or a privileged policy identifier. The current name code
conditions the controlled player's behavior and is not an opponent identity input.

A writer must associate an observed response with the situation that preceded it. That
requires causal recent-history features or a retained pending context; simply writing the
current animation under an unrelated key would not do this. The existing opponent
controller embedding is disabled. The first implementation could use observed movement and
revealed action-state transitions, with all existing delays and startup masks respected.
Replay controllers can supply training labels without becoming inference inputs.

The current IL objective might learn this implicitly when human demonstrations contain
history-dependent counterplay, but it mainly rewards predicting the controlled player's
actions. A more direct objective would predict an opponent's future choice at meaningful
decision opportunities, such as a missed-tech escape or a ledge option. Predict before the
answer is observed, and attach the eventual outcome only as a training target. Compare
against the same predictor without opponent history, and measure event decisions rather
than counting every frame of a continuing animation as independent evidence. Latent agent
modeling from local observation histories has direct multi-agent precedent.
[LIAM](https://proceedings.neurips.cc/paper_files/paper/2021/file/a03caec56cd82478bf197475b48c05f9-Paper.pdf).

Using that information to improve play is a separate learning problem. RL would need
opponents with distinguishable, persistent behaviors and enough repeat encounters within a
match for a history-conditioned response to pay off. Preserve opponent identity for the
adaptation horizon, hide policy IDs, and include held-out styles or checkpoints when
evaluating. A same-policy self-play population may provide much less signal for identifying
different persistent tendencies.

The 80-frame gradient window is a practical limitation: state can persist much longer, but
a later loss cannot directly train writes beyond the truncation boundary. Longer unrolls or
a dedicated differentiable context/query training objective would be candidates if habits
recur seconds apart. Memory should normally survive stock losses within a game and reset
for a new match; carrying it across games against the same person is a separate session
identity and training decision.

A convincing test holds the immediate game situation and fast actor context fixed, varies
only earlier opponent evidence, and checks whether predictions and choices change in the
appropriate direction. Compare correct history with mismatched history and a memory-free
baseline, test a controlled change of opponent habit, and measure actual return as well as
prediction accuracy. Include an equal-budget LSTM/GRU opponent branch and a simple
conditional-frequency baseline. This separates the benefit of opponent modeling from the
benefit of the GDN cell itself. No adaptation benefit has been measured here.

### Mamba-2 and Mamba-3

Mamba-2 reorganizes selective state-space computation to use hardware efficiently. Mamba-3
adds a richer discretization, complex state dynamics and a multi-input/multi-output
formulation aimed at inference efficiency. Its paper reports improved state tracking and
language-model results, including similar perplexity to Mamba-2 with half the state size in
its experiments. These claims compare specific SSM configurations, not Mamba-3 against this
LSTM policy. [Mamba-2](https://arxiv.org/abs/2405.21060),
[Mamba-3](https://arxiv.org/abs/2603.15569).

Mamba-3 is worth including in an exploratory second wave because state dynamics and online
inference matter here. Its complex updates could provide a different representation of
evolving context. There is no evidence that this specifically improves combos, recovery or
strategic adaptation.

The official implementation is PyTorch with specialized kernels. A JAX port must preserve
all recurrent caches, resets and derivatives, and must be measured on short learner
sequences as well as one-step inference. Avoid bringing language-model defaults for state
expansion into thousands of game actors without a memory budget. [Official Mamba
implementation](https://github.com/state-spaces/mamba).

### xLSTM and RWKV-7

xLSTM is two materially different ideas: sLSTM retains nonlinear recurrent memory mixing,
while mLSTM uses parallelizable matrix memory. Exponential gates require their stabilization
machinery. An official JAX implementation and Triton kernels exist, so dismissing it as
PyTorch-only would be incorrect. Their large-scale language-model optimization does not
settle performance at this project's shapes. [xLSTM
paper](https://arxiv.org/abs/2405.04517), [official JAX
implementation](https://github.com/NX-AI/xlstm-jax).

sLSTM is interesting if MinGRU loses behaviors that require memory-dependent updates; mLSTM
competes more directly with the matrix-memory candidates. The xLSTM name by itself is not a
promise of faster LSTM replacement.

RWKV-7 uses a generalized delta update and richer dynamic state evolution. Its theoretical
and synthetic state-tracking results are useful evidence that modern efficient recurrence
need not have all the limitations of simpler decay-only models. It remains a more involved
port with less direct evidence for this control setting than S5. [RWKV-7
paper](https://arxiv.org/abs/2503.14456).

## Attention, longer memory and multiple timescales

A full temporal Transformer should not be the default replacement. It is a reasonable
hypothesis if the policy needs to retrieve particular recent events, but it introduces
per-actor caches and different recurrent training semantics. GTrXL supplies direct RL
evidence for gated residual design and improved optimization relative to an ordinary
Transformer; it is a more relevant starting point than an unmodified language-model decoder.
[Parisotto et al., *Stabilizing Transformers for Reinforcement
Learning*](https://arxiv.org/abs/1910.06764).

If history diagnostics justify attention, first try one causal local-attention layer over
compact per-frame embeddings, with a 64–128-frame window, plus recurrent memory. A 128-frame
full multi-head K/V cache at width 512 holds 131,072 scalars per layer, before other state.
Grouped or multi-query attention reduces that cost. This is a quality experiment with an
explicit memory budget.

Long memory and long-term credit assignment are different problems. Controlled RL
experiments find that Transformers can improve recall without resolving delayed credit
assignment. A larger context does not automatically teach stock conservation or beneficial
trades. [Ni et al., *When Do Transformers Shine in RL?*](https://arxiv.org/abs/2307.03864).

The Memoroids work is especially relevant to training design: it formalizes resettable scans
and shows how segmentation and truncated gradients affect recurrent RL. Its main lesson here
is to test training history length as its own variable. It does not imply that this
project's existing carried-state loader should be replaced with full-episode training
immediately. [Morad et al., *Recurrent Reinforcement Learning with
Memoroids*](https://proceedings.neurips.cc/paper_files/paper/2024/file/19f7f755908372efb25826d61959cdf9-Paper-Conference.pdf).

A later experiment could use a small fast core every frame and a larger slow core every 4–8
frames. Clockwork RNNs provide precedent for recurrent modules with different update
periods. The proposed Melee adaptation would retain per-frame decisions while reducing the
slow core's update frequency. That changes model computation and potentially behavior; it is
not an equivalent-computation optimization. [Koutník et al., *A Clockwork
RNN*](https://arxiv.org/abs/1402.3511).

Fast and Forgetful Memory is another compact, specifically RL-motivated reference. It
belongs in the broader comparison set, but S5 and MinGRU already cover the most useful first
questions about efficient recurrence. [Morad et al., *Fast and Forgetful
Memory*](https://arxiv.org/abs/2310.04128).

## Improvements that do not require a new memory family

### Parameter-matched gated feed-forward layers

Replace GELU FF2 with SwiGLU as a small isolated experiment. Gated feed-forward variants
have shown quality gains in Transformer experiments; the transfer to Melee is a hypothesis.
[Shazeer, *GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202).

Match parameters: the current two matrices with intermediate width 2d use about 4d² weights.
SwiGLU has three matrices, so use an intermediate width near 4d/3, rounded appropriately,
rather than keeping 2d and silently adding 50% more feed-forward weights. Test normalization
changes separately. The baseline already has normalization and residual branches.

### Critic size and shared features

The older actor had roughly 84.93M LSTM/FF block weights against 7.08M in its critic. V22
has approximately 9.44M actor block weights and retains that 7.08M critic. The critic's
share of these block weights therefore rises from about 7.7% to 42.9%.

**That is not a prediction of wall-time savings.** It does make a smaller critic a
worthwhile independent comparison and makes the old shared-trunk savings estimate
inapplicable to v22 without new profiling. The policy and value function use differently
aligned controller inputs, and RL currently performs multiple value updates per actor
update. Shared parameters alone do not eliminate duplicate recurrent computation. [Learner
alignment](../../slippi_ai/jax/learner.py), [RL learner](../../slippi_ai/jax/rl/learner.py),
[earlier cost discussion](../experiment_journal.md).

A width-512 single-block critic is a simple first sizing hypothesis. Sharing the game
encoder while keeping different recurrent histories is a possible later compromise. Full
trunk sharing also changes how value gradients affect the actor and should receive a
learning-quality comparison.

### Controller-head scheduling before controller-head replacement

The current autoregressive head already models correlations between controls. Independent
outputs would discard that capacity.

There is a potentially useful exact-computation optimization in the existing code: during
teacher forcing, component `i` receives a residual consisting of the original projection
plus the sum of decoder embeddings of earlier target components. Those target-dependent
increments do not depend on the component encoders. They can be prepared as prefixes,
potentially allowing more parallel evaluation of the component MLPs. Floating-point order
and heterogeneous component shapes still need validation; inference remains autoregressive.
[Current component and head implementations](../../slippi_ai/jax/controller_heads.py).

If the head remains a bottleneck, a MADE-style masked network offers an alternative
autoregressive parameterization with parallel likelihood evaluation. It would still require
sequential conditional sampling, so it is not automatically an inference improvement.
[Germain et al., *MADE*](https://arxiv.org/abs/1502.03509).

### Distillation, auxiliary prediction and behavioral modes

Distillation can transfer soft action preferences from an existing strong policy into a
smaller or different recurrent architecture. Keep the current action vocabulary, action
ordering and observation timing, and combine demonstration loss with an explicitly chosen
teacher objective. It is a practical migration route, not proof that the student's
architecture learns better from scratch. [Hinton et al., *Distilling the Knowledge in a
Neural Network*](https://arxiv.org/abs/1503.02531).

Small training-only heads could predict future hit events, stock changes or other useful
outcomes from actor features. Auxiliary-task RL provides precedent, but appropriate targets
and loss weights require an ablation. The detached v22 win head currently cannot improve the
actor representation through its gradients. Enabling such gradients is a separate learning
change, even if it adds almost no inference cost. [Jaderberg et al., *Reinforcement Learning
with Unsupervised Auxiliary Tasks*](https://arxiv.org/abs/1611.05397).

A slowly varying latent behavioral mode is more relevant to coherent style than simply
increasing action entropy. BeT demonstrates multimodal imitation, but the existing name
conditioning and autoregressive controls mean Slippi-AI already models some multimodality. A
learned mode introduces inference and PPO likelihood questions and belongs after the simpler
experiments. [Shafiullah et al., *Behavior Transformers*](https://arxiv.org/abs/2206.11251).

Diffusion policies are compelling for robot manipulation, but iterative action generation
and a different likelihood formulation would complicate the current per-frame PPO/KL
pipeline. Likewise, blindly executing action chunks would alter reactivity. Neither is my
first recommendation for this project. [Chi et al., *Diffusion
Policy*](https://arxiv.org/abs/2303.04137).

## A bounded comparison that would answer the useful questions

No experiments below were launched as part of this review.

### First comparison

Start from the same finalized data, observation rules and training implementation:

| Arm | Change | Question |
| --- | --- | --- |
| A | Current v22 LSTM configuration | Reference |
| B | Width-512 plain MinGRU replacement, preserving FF2 and existing encoder/head | How much compute can be removed before quality suffers? |
| C | One small relational player encoder with LSTM retained; match total actor parameters | Does interaction structure improve doubles learning? |
| D | LSTM with parameter-matched SwiGLU, otherwise unchanged | Is there an inexpensive feature-capacity gain? |

B deliberately has fewer parameters and must be reported that way. If it is promising, add a
highway variant and a candidate matched to A's total parameters. Evaluate S5 or RG-LRU next;
combine the best encoder and temporal core only after their independent effects are
understood. Do not launch every experimental family in a large sweep initially.

Use a small, equal hyperparameter tuning allowance for each family. Holding every LSTM
hyperparameter fixed can unfairly reject a different recurrence; giving one candidate a much
larger tuning budget is equally misleading.

### Correctness and timing before extended training

For each new temporal implementation, compare `step`, `unroll` and `scan` outputs, final
states and gradients with a simple reference. Include nonzero initial states, resets within
chunks, adjacent resets, masked observations, padding where relevant, and chunked versus
uninterrupted evaluation. Verify causality by perturbing future inputs and checking that
earlier outputs are unaffected.

Define recurrent accumulation precision deliberately. BF16 projections with FP32 state
accumulation are a sensible candidate for long recurrences, but they change state bytes and
numerics relative to BF16 state. Carry the same convention across acting, learner unrolls
and resume. Parallel and serial scans need tolerance-based agreement, not a promise of
bitwise identity.

Measure these distinct paths on training-host:

| Measurement | What it answers |
| --- | --- |
| Policy learner forward/backward at the actual 80-frame shape | IL and PPO-update cost |
| Full IL including critic, loader and normal logging | Useful replay learning per unit time |
| One-step inference at small batches, including the controller head | Live deployment latency; include p50/p95 |
| One-step inference at the actual actor batches | RL rollout policy cost |
| Complete RL updates with teacher, value updates and evaluations retained | Physical environment frames per elapsed second |
| Parameters, activation memory, carried-state bytes and peak device memory | Whether an apparent efficiency gain spends a different resource |
| Compile/startup and evaluation/checkpoint costs | Experiment turnaround and amortized training cost |

Synchronize at timing boundaries for standalone GPU measurements; use a profiler for GPU
phase attribution. Report active-work and elapsed throughput separately, along with Discord
pause time. A faster policy cannot accelerate data loading, simulator work or unchanged
teacher/critic passes beyond their contribution to total time.

The simple bound is `overall speedup = 1 / ((1 - p) + p / s)`, where `p` is the fraction
actually accelerated and `s` is its speedup. For example, doubling a component that occupies
half the time improves the whole pipeline by only 1.33×. This is an illustration, not an
estimate of the current phase split.

### Learning quality and behavior

Compare learning at both equal supervised-frame exposure and equal elapsed compute budget.
Track action NLL by mode, character and controller component, with specific slices around
action changes, tech/getup/ledge responses, recoveries, team interactions and endgames. A
repeat-previous-controller reference helps expose how much ordinary action persistence
contributes to aggregate predictability.

For memory candidates, first evaluate sensitivity to available history: for example 16, 80
and 320 preceding frames under the same observation transform. Then test longer
differentiable unrolls with total supervised frames per update held approximately fixed.
These experiments distinguish useful memory from merely larger state.

Carry promising IL models through matched RL comparisons. Keep reward version, environment
mix, delay, action interface, PPO update budget and teacher strategy explicit. For the
initial core comparison, a common frozen teacher isolates architecture more cleanly; a later
deployment comparison can evaluate each candidate with its intended teacher/distillation
setup.

Use multiple training seeds for finalists, paired matchups with sides/ports exchanged, and a
diverse checkpoint league rather than only a weak imitation opponent. Report uncertainty at
the appropriate replay or match level; frames within a replay are correlated. Better NLL,
KL, entropy or win-head calibration does not establish stronger or more varied gameplay.

The relevant human review is specific: team-combo continuation, spacing around a teammate,
recoveries, targeting, stock preservation, and repetition of identifiable habits. No new
gameplay feedback for these candidates is available; their behavior remains unassessed.

### Integration boundaries

The existing `Network` interface is a useful insertion point. New cores need
`initial_state`, `step`, `unroll` and `scan`, plus config construction, serialization and a
JAX deployment path. Keeping the controller head unchanged preserves much of the
likelihood/KL plumbing.

Changing the recurrence is not an exact tensor conversion of an LSTM checkpoint. Existing
models should keep their saved architecture/configuration; new models require training or an
explicit distillation procedure. Encoder changes must also preserve four-player,
singles-padding, item and observation-mask semantics.

Any future training or performance run should follow the existing training-host/.venv,
named-tmux and Discord-priority workflow. This report proposes comparisons; it does not
change an active run.

## Evidence limits and source versions

The evidence cutoff is September 9, 2026. Local observations refer to the working checkout
based on `e1bfee88781f60021d5bbec95d872c4d56040ca8`, including ongoing modernization
changes. The inspected Puffer 5.0 revision is pinned above; upstream main was
`577965a7731dc53e3472ea63d9e9853a4e9d65fa`.

The journal records v22's launch, a startup fix and authorized relaunch, followed by early
learning at about 5.33 updates/s, or 436k supervised frames/s at batch 1024. These are dated
run-log observations, not a synchronized architecture benchmark or a completed learning
comparison. Use the full-configuration logs when establishing the baseline. The opening of
the v22 settings document still describes its earlier unlaunched state. [V22 run
observations](../experiment_journal.md).

The documented small-pretraining probe measured 334,415 supervised frames/s for a BF16
policy with eight loader processes, batch 128 and 80-frame unrolls. It excluded the shaped
critic, compilation, validation and checkpoint writes. It is useful context for the existing
implementation, **not a full-v22 throughput baseline**. [Bounded pretraining
measurements](../archive/small_pretraining_implementation.md).

Published speed numbers are also scope-dependent:

| Evidence | What it supports | What it does not establish |
| --- | --- | --- |
| MinGRU paper | Simple recurrences can train efficiently and perform competitively on its tasks | Its headline speed ratios on longer sequences/T4 transfer to this optimized JAX LSTM |
| Puffer 5.0 code | A concrete MinGRU/highway architecture and fused recurrent implementation | The cell alone explains the complete framework's performance |
| S5 RL / Memoroids | Efficient recurrence, reset handling and training segmentation matter in RL | Melee strength or the best training horizon here |
| Griffin / RecurrentGemma | Practical gated recurrence and hybrid attention, with JAX references | TPU scan gains reproduce on the RTX PRO 6000 |
| GDN-2 / Mamba-3 / RWKV-7 | Newer memory mechanisms improve particular sequence-model capabilities | Billion-parameter language-model rankings predict small-policy rankings |
| Existing project reports | Actual historical pipeline behavior under their stated configurations | Controlled comparisons of the architectures proposed here |

The literature also supports retaining a well-tuned recurrent baseline: careful recurrent
architecture and hyperparameter choices have beaten more specialized methods across many
POMDP benchmarks. Novelty alone is weak evidence. [Ni et al., *Recurrent Model-Free RL Can
Be a Strong Baseline for Many POMDPs*](https://arxiv.org/abs/2110.05038).

## Sources

Primary papers and author/project implementations used for the recommendations:

1. Feng, Tung, Ahmed, Bengio and Hajimirsadeghi. [*Were RNNs All We Needed?*](https://arxiv.org/html/2410.01201v3), 2024, revision 3. MinGRU equations, experiments and limitations.
2. PufferAI. [*PufferLib 5.0, src/algo.cu*](https://github.com/PufferAI/PufferLib/blob/b73e684536901c253b582610dd2abc2da26380a6/src/algo.cu), inspected September 2026. Highway recurrence and CUDA training/acting implementation.
3. Grazzi et al. [*Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*](https://arxiv.org/abs/2411.12537), 2024/2025. Expressivity restrictions and alternative transitions.
4. Zambaldi et al. [*Relational Deep Reinforcement Learning*](https://arxiv.org/abs/1806.01830), 2018/2019. Entity interactions in RL.
5. Lee et al. [*Set Transformer*](https://arxiv.org/abs/1810.00825), 2018/2019. Attention over sets.
6. Lu et al. [*Structured State Space Models for In-Context Reinforcement Learning*](https://arxiv.org/abs/2303.03982), NeurIPS 2023; [POPJaxRL](https://github.com/luchris429/popjaxrl). RL resets, experiments and implementation.
7. Orvieto et al. [*Resurrecting Recurrent Neural Networks for Long Sequences*](https://arxiv.org/abs/2303.06349), ICML 2023. LRU design and initialization.
8. De et al. [*Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models*](https://arxiv.org/html/2402.19427v1), 2024. RG-LRU, hybrids and scan performance.
9. Google DeepMind. [*RecurrentGemma implementation*](https://github.com/google-deepmind/recurrentgemma), inspected September 2026. Flax implementation and hardware scope.
10. Yang, Kautz and Hatamizadeh. [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/html/2412.06464v3), ICLR 2025. Associative memory and throughput comparisons.
11. Hatamizadeh, Choi and Kautz. [*Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention*](https://arxiv.org/abs/2605.22791), May 2026; [official code](https://github.com/NVlabs/GatedDeltaNet-2).
12. FLA contributors. [*GatedDeltaNet layer*](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py), inspected September 2026. Practical kernel interfaces and state dimensions.
13. OpenXLA/Tokamax contributors. [*GDN kernel directory*](https://github.com/openxla/tokamax/tree/87188961149792a4f79f7c913d7bbbf529a2338a/tokamax/_src/ops/causal_conv1d_gated_delta_rule), pinned September 2026 revision. JAX implementation/hardware scope.
14. Dao and Gu. [*Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*](https://arxiv.org/abs/2405.21060), ICML 2024. Mamba-2.
15. Lahoti et al. [*Mamba-3: Improved Sequence Modeling using State Space Principles*](https://arxiv.org/abs/2603.15569), ICLR 2026; [official Mamba code](https://github.com/state-spaces/mamba).
16. Beck et al. [*xLSTM: Extended Long Short-Term Memory*](https://arxiv.org/abs/2405.04517), 2024; [NX-AI JAX implementation](https://github.com/NX-AI/xlstm-jax).
17. Peng et al. [*RWKV-7 “Goose” with Expressive Dynamic State Evolution*](https://arxiv.org/abs/2503.14456), 2025.
18. Parisotto et al. [*Stabilizing Transformers for Reinforcement Learning*](https://arxiv.org/abs/1910.06764), 2019/ICML 2020. GTrXL.
19. Ni, Ma, Eysenbach and Bacon. [*When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment*](https://arxiv.org/abs/2307.03864), NeurIPS 2023.
20. Morad et al. [*Recurrent Reinforcement Learning with Memoroids*](https://proceedings.neurips.cc/paper_files/paper/2024/file/19f7f755908372efb25826d61959cdf9-Paper-Conference.pdf), NeurIPS 2024.
21. Koutník, Greff, Gomez and Schmidhuber. [*A Clockwork RNN*](https://arxiv.org/abs/1402.3511), ICML 2014.
22. Morad et al. [*Reinforcement Learning with Fast and Forgetful Memory*](https://arxiv.org/abs/2310.04128), NeurIPS 2023.
23. Shazeer. [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202), 2020.
24. Germain et al. [*MADE: Masked Autoencoder for Distribution Estimation*](https://arxiv.org/abs/1502.03509), ICML 2015.
25. Hinton, Vinyals and Dean. [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531), 2015.
26. Jaderberg et al. [*Reinforcement Learning with Unsupervised Auxiliary Tasks*](https://arxiv.org/abs/1611.05397), 2016/ICLR 2017.
27. Shafiullah et al. [*Behavior Transformers: Cloning k Modes with One Stone*](https://arxiv.org/abs/2206.11251), NeurIPS 2022.
28. Chi et al. [*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*](https://arxiv.org/abs/2303.04137), 2023.
29. Ni, Eysenbach and Salakhutdinov. [*Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs*](https://arxiv.org/abs/2110.05038), 2021/ICML 2022.
30. vladfi1/slippi-ai. [*JAX networks at upstream main revision 577965a*](https://github.com/vladfi1/slippi-ai/blob/577965a7731dc53e3472ea63d9e9853a4e9d65fa/slippi_ai/jax/networks.py), inspected September 2026.
31. Duan et al. [*RL²: Fast Reinforcement Learning via Slow Reinforcement Learning*](https://arxiv.org/abs/1611.02779), 2016. Adaptation through recurrent state with fixed trained parameters.
32. Papoudakis, Christianos and Albrecht. [*Agent Modelling under Partial Observability for Deep Reinforcement Learning*](https://proceedings.neurips.cc/paper_files/paper/2021/file/a03caec56cd82478bf197475b48c05f9-Paper.pdf), NeurIPS 2021. LIAM, agent representations inferred from local histories.

Local configuration, implementation and measurement sources are linked alongside the
corresponding findings above.
