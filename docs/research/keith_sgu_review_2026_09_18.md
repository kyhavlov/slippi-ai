# Review of newly supplied SGU evidence — September 18, 2026

**Later user decision:** return to RL, decline a precision study, and stop/archive
the current architecture work. The experiment priorities below preserve the
review's recommendations at the time; they are not authorized or queued work.

The user supplies the author's correction, three performance screenshots, a
pinned Melee implementation, and an older chess implementation. Treat the
reported measurements as external evidence, not measurements of our pipeline.
The original claim of an established SGU architecture win is now withdrawn by
its author pending longer FP32 LSTM training.

## What the code establishes

The [Melee SGUBlock](https://github.com/KeithG33/SmashBot/blob/d8dae01170a6f8a175527e6c11409989b47ada51/smashbot/networks.py#L444)
combines a causal channelwise convolution with single-head 64-dimensional
attention inside a multiplicative gate. A separate residual SwiGLU FFN follows.
It uses FP32 RMSNorm statistics, zero convolution weights/unit bias, and zero
attention, mixer and FFN output projections. Its input projection splits into
two width-d branches without our cgMLP's expansion GELU/gate LayerNorm. It caches
both convolution features and attention keys/values, and has a final RMSNorm.
These are substantive differences from the active pure cgMLP+FFN experiment.

The 256-frame setting is per layer. With six layers the theoretical receptive
field is 1 + 6×255 = 1,531 frames; this is not evidence that the model uses or
needs that full history. Our three 22-tap blocks cover 64 total frames.

The [older chess code](https://github.com/KeithG33/ChessBot-Battleground/blob/14ea85dbdb68fd8f541d81d6a024c3e278895aaa/models/sgu_chessbot/sgu_chessbot.py#L98)
also adds attention inside the gate and follows it with an MLP. Its sequence
axis represents 64 simultaneous board squares. Dense mixing, sequence-axis
normalization and unmasked attention are appropriate to that setting but would
leak future frames if copied directly into a temporal policy. It is explanatory
history; the actual Melee implementation is the relevant reproduction target.

## What the supplied measurements establish

- The supplied 100k table reports action NLL .829 for SGU versus .904 for
  LSTM: 8.30% lower. Both rows use BF16. The author reports that FP32 LSTM is
  catching up, but provides no completed matched FP32 result here.
- The same table reports batch-400 serving latency 4.85 ms for SGU and
  2.53 ms for LSTM. SGU takes 1.92 times as long on that benchmark. These are
  not complete actor/critic optimizer updates and cannot be substituted for
  our learner timings.
- The topology table reports 3×768 SGU at 3.67 ms versus 6×576 at 5.01 ms
  for batch 400, a 26.75% latency reduction, with fewer parameters and less
  state memory. It supports measuring shallower/wider layouts; it supplies no
  accuracy comparison establishing their learning quality.
- The two tables show slightly different 6×576 latency numbers. Keep their
  within-table comparisons separate. Hardware, timing boundaries, footnotes,
  training seeds and complete recipes are not established by the screenshots.

## Relevance to our implementation

Our BF16 actor setting casts compute parameters and initial recurrent state to
BF16 (`slippi_ai/jax/policy_learner.py`, `slippi_ai/jax/learner.py:132`). The
LSTM scan casts each returned cell/hidden state to that state dtype
(`slippi_ai/jax/networks.py:558`). FP32 master parameters and Adam moments
therefore do not protect the recurrent carry from BF16 rounding. The suggested
precision mechanism is applicable; a material accuracy penalty is unmeasured.

Our LSTM already combines the four gate projections and projects the entire
input sequence before its recurrent scan. The external LSTM instead uses
segmented PyTorch/cuDNN calls. Its speed changes do not establish another
specific speedup in our JAX implementation. Compare actual complete workloads.

Recommended interpretation and next experiment priorities:

1. Finish the already authorized cgMLP+FFN comparison as a fixed-recipe test.
   Label it accurately; neither a win nor a loss settles the supplied hybrid.
2. Before attributing a gap to architecture, test LSTM precision directly:
   unchanged BF16 control, BF16 dense operations with FP32 recurrent arithmetic/
   state, and full FP32 as appropriate. A frozen-checkpoint dtype switch can
   diagnose execution sensitivity but cannot establish an FP32 training result.
   Longer matched learning is needed for the latter.
3. If reproducing the external result, start from the pinned Melee hybrid and
   preserve its attention contribution, FFN, norms and actual initialization.
   Context/depth/width changes must be explicit adaptations within our budget.
   The user's 32–64-frame hypothesis remains untested; this evidence does not
   justify silently replacing it with 256 frames per layer.

These are proposals, not new runs. No precision change, attention insertion or
additional architecture search was launched during this review. Gameplay
strength and the contribution of each external block component remain unassessed.
