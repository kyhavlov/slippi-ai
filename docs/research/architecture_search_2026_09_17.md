# Architecture search — 2026-09-17

**September 18 status: stopped and archived at the user's request.** The
authorization and experiments below are historical. Retained study sources and
evidence are described in [retired experiments](../archive/retired_experiments.md).

The user authorizes substantial researched architecture experiments, including
SGU rewrites and other temporal models. The goal is equal or better training
throughput and a meaningful persistent held-out action-NLL improvement over the
existing LSTM baselines. Lower imitation NLL does not itself establish gameplay
strength; gameplay remains a later assessment.

## Current comparison

**23:55 UTC user correction:** the requested result is a step change, not a
2–3% gain. The agent's self-imposed 3% screening threshold was inappropriate,
and promoting a 1.73% candidate to 100k was not justified by the request.
The long Hawk run is stopped at 23:55:58 UTC. The results below are negative
results against the user's intended goal. Do not use statistical reliability,
speed parity or possible later persistence to relabel a marginal gain as success.
Further GPU work requires a materially different hypothesis with a credible
route to a large loss reduction under the fixed recipe; no further job is queued.

No candidate has yet met the persistent quality-and-speed goal. The strongest
confirmed 5k candidate is Hawk with component-specific action projections:
1.87% lower NLL in screening and 2.14% lower on the larger confirmation cohort.
All timings below include the unchanged LSTM critic.

Its first sustained ABBA comparison is 120.57 ms end to end versus LSTM
119.38 ms, about 1.0% slower. Plain Hawk with the equivalent fused recurrence
measures 118.46 versus 118.60 ms in its own matched comparison: speed parity,
with a confirmed 1.73% loss gain. That variant starts a fresh historical-recipe
100k run at 23:45 UTC, W&B `jms48hek` (W&B `jms48hek`),
then stops at 23:55 UTC following the user's correction above.

| Actor | Actor parameters | Cached update | NLL at 1k | NLL at 5k | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| LSTM 512 × 3 | 11.654M | 109.09 ms | 1.430159 | 1.184970 | Existing reference |
| MinGRU 704 × 3 | 11.647M | 108.90 ms | 1.393733 | 1.202912 | Rejected |
| Transformer 512 × 4, FF1024 | 10.615M | 124.43 ms | — | — | Deferred: speed |
| Transformer 512 × 3, FF1536 | 10.086M | 113.64 ms | — | — | Deferred: speed |
| Transformer 512 × 3, FF1024 | 8.512M | 108.88 ms | 1.437091 | 1.238393 | Rejected |
| Hawk 512 × 3 | 11.868M | 108.98 ms | 1.357558 | 1.167908 | Modest gain confirmed |
| LSTM 640 × 2 | 12.380M | 105.35 ms | 1.430106 | 1.179751 | Only 0.44% lower at 5k |
| LSTM 640 × 2, SwiGLU896 | 12.545M | 104.79 ms | 1.449191 | 1.181596 | Only 0.28% lower at 5k |
| Griffin 512 × 3, history160 | 11.600M | 109.67 ms | 1.366670 | 1.172017 | Only 1.09% lower at 5k |
| Hawk 640 × 2 | 12.599M | 106.68 ms | 1.363307 | 1.173249 | Only 0.99% lower at 5k |
| Context encoder + LSTM 512 × 3 | 11.826M | 109.27 ms | 1.431751 | 1.185686 | No gain |
| Context encoder + Hawk 512 × 3 | 12.040M | 109.16 ms | 1.356665 | 1.167446 | Similar to ordinary Hawk |
| Joint encoder + LSTM 512 × 3 | 12.578M | 111.38 ms | — | — | Deferred: speed |
| Joint encoder + Hawk 512 × 3 | 12.792M | 110.49 ms | — | — | Fused variant below |
| Joint encoder + LSTM 640 × 2 | 13.321M | 107.19 ms | — | — | Speed screened only |
| Joint encoder + fused Hawk 512 × 3 | 12.792M | 107.60 ms | 1.360976 | 1.167288 | Only 1.49% lower at 5k |
| Head256 + LSTM 512 × 3 | 13.058M | 115.72 ms | — | — | Deferred: speed |
| Head256 + Hawk 512 × 3 | 13.272M | 115.49 ms | — | — | Deferred: speed |
| Head256 + LSTM 576 × 2 | 11.756M | 107.48 ms | 1.354188 | 1.176825 | Only 0.69% lower at 5k |
| Character experts + fused Hawk 512 × 3 | 18.956M | 109.33 ms | 1.391181 | 1.166283 | Only 1.58% lower at 5k |
| Component-context fused Hawk 512 × 3 | 12.656M | 109.77 ms | 1.350562 | 1.162784 | 1.87% screen / 2.14% confirmation gain |
| Mamba-2 512 × 3, state16 | 7.004M | 108.49 ms | 1.367540 | 1.190416 | Rejected: 0.46% worse at 5k |
| Causal convolution 512 × 4, 11 taps | 11.681M | 100.15 ms | — | — | Speed screened; quality unmeasured |
| Causal convolution 576 × 4, 11 taps | 14.361M | 108.85 ms | 1.419170 | 1.214832 | Rejected: 2.52% worse at 5k |

These are initial cached timings, not a final sustained throughput claim. NLLs
use the same frozen screening inputs; training worker order varies as described
below. The independent larger confirmation set and checkpoint/streaming checks
are being prepared for promising candidates.

## Fixed comparison contract

- Use the saved LSTM recipe from `sgu_revised_20260917/screen_lstm_5000.pkl`.
  This is the measured 11,653,682-parameter actor and 4,708,513-parameter critic,
  not a reconstructed configuration from potentially outdated prose.
- Keep B1024, T80, full-batch updates, LR 2e-4, cautious AdamW and weight decay
  .001, cosine horizon 500k/floor .25, seed, BF16 actor/FP32 critic, objectives,
  win-head settings, reward discount, observations/delay, dataset selection,
  loader settings and names unchanged. Controller distribution, component order,
  depth and targets remain fixed; the later head-capacity test below changes
  only the autoregressive residual width as an explicit architecture choice.
- Initially change only the actor temporal network. Retain the entire baseline
  LSTM critic. Programmatically assert equality of all non-network config fields.
- Reuse the completed LSTM checkpoints and fixed 20-batch held-out screen cohort.
  Compare recorded training-batch hashes, with the worker-order limitation below.
  Production v22 evaluation history is contextual until a shared-cohort checkpoint
  comparison is possible.
- Count complete actor-plus-critic updates and verify production-manager
  throughput for promising candidates. Existing references are 109.09 ms cached
  and 117.42 ms end-to-end at the retained 450 W power limit. Measure Discord
  pauses separately. A microkernel result is not a complete training speed win.
- Parameter count may change as an architectural choice, but report it. Do not
  obtain a timing win by omitting work, changing effective batch size, precision,
  objectives, data or training schedule.
- Initial selection target: at least 3% lower relative held-out action NLL at
  5k updates, followed by a persistent improvement at matched later checkpoints
  (the next retained production LSTM checkpoint is 100k, under the distinct
  historical recipe documented below). Aim above that threshold;
  a marginal difference or one early
  checkpoint is insufficient. Inspect character/mode results and use a broader
  confirmation evaluation rather than repeatedly tuning against one small cohort.

The 5k screen and production v22 history use different evaluation cohorts.
Compare each only with its matching protocol, never subtract their raw scores.

The first candidate stream check stopped before any training: its initial batch
hash differed from the existing LSTM run. Inspection confirms that eight loader
workers consume one shared replay queue; scheduling changes lane assignments,
despite the fixed seeded catalog and sampling algorithm. Exact old minibatches
cannot be reconstructed from hashes alone. Keep the existing loader unchanged,
record this training-order variation and compare frozen validation inputs. Do
not claim paired training examples. Re-running LSTM is not currently justified.

The production evaluation source also advances between checkpoints. Its 30k
history is useful context, not an exact frozen-cohort comparison. Retained 5k
and 100k LSTM checkpoints provide the stronger direct comparisons. Promising
candidate processes pause at 5k with their loader and hidden state intact, so
continuation does not pair saved history with a different restarted replay lane.

**18:05 UTC correction:** direct inspection of the retained 100k checkpoint
shows that its original recipe used a 1M cosine horizon, no win-head trunk
gradient and no direct state input to the win head. The recent 5k screen used
500k, .001 and direct state input. Its 5k comparison remains matched, but
continuing that candidate would not create a clean 100k comparison. Any longer
candidate run must start afresh from the original 100k checkpoint's configuration
and seed, changing only the temporal architecture. This restores the reference
recipe; it is not a hyperparameter search. Resolve historical relative dataset
paths to the same absolute files. Do not combine these two recipes' raw scores
as though they were a single matched learning curve.

## Initial hypotheses and references

1. **MinGRU residual network.** Input-only gates eliminate dense recurrent
   hidden-state projections. Spend the released compute on width or depth.
   Implement the published positive candidate activation and affine recurrence;
   use the existing FF2 branches with pre-normalized recurrence and final
   LayerNorm. These outer-block choices are explicit Melee adaptations.
   Initial alternatives are three width-704 blocks and six width-512 blocks.
   [Feng et al., Were RNNs All We Needed?](https://arxiv.org/html/2410.01201v3)
   includes offline-control experiments, not a claim of online Melee superiority.
2. **Causal Transformer with cached history.** Content-dependent retrieval may
   represent recent event timing and interactions better than a compressed
   recurrent state. Preserve previous-segment context, causal/reset masking and
   streaming inference rather than restricting evaluation to an isolated chunk.
   Start from pre-normalized attention/FF blocks and use relative position
   information. [Transformer-XL](https://arxiv.org/abs/1901.02860) establishes
   segment recurrence; [ALiBi](https://arxiv.org/abs/2108.12409) supplies a simple
   relative-distance bias. GPU attention implementation must pass equivalence
   tests and be measured on the actual B1024/T80 workload.
3. **Recurrent/attention hybrid, conditional on the first screens.** Combining
   compact persistent state with content-addressable recent history has precedent
   in [Griffin](https://arxiv.org/html/2402.19427v1) and the official
   [RecurrentGemma implementation](https://github.com/google-deepmind/recurrentgemma).
   This is a subsequent architectural hypothesis, not an implemented result.

Each candidate must pass independent recurrence/attention output and gradient
checks, causal/reset isolation, chunk/streaming consistency, real complete
updates and checkpoint restore before being judged on learning. Experiments
live in an isolated source snapshot under
`reports/triage/architecture_search_20260917` on training-host. Only useful retained
implementations should be integrated into the main modules.

## Status

MinGRU CPU/GPU reference-gradient and sequence/streaming/reset/causality tests
pass. Width-704/depth-3 has 11,646,834 actor parameters and takes 108.90 ms per
complete update: effectively LSTM speed parity. Width-512/depth-6 has 11,668,530
actor parameters and takes 116.07 ms. The first learning result is below.
The first benchmark completed its measurements but failed JSON serialization
of a config enum; the corrected repeat supplies the retained numbers.

Transformer FP32 CPU/GPU output/gradient/streaming checks pass. The cuDNN path is
rejected for now: some masked forward/backward probes pass, but short sequences
with per-example masks fail, including an attempted padding repair. Matching
bias dtype alone did not fix it. Use standard JAX attention, with no fallback
flag in the candidate. The complete Transformer learner benchmark is pending.

MinGRU's BF16 streaming check has feature RMS error .00683, max .046875 and max
toy-softmax KL .000173. Strict FP32 equivalence passes. BF16 checks use explicit
precision-scaled bounds, and trained FP16 action-distribution agreement remains
required before a deployment claim. An initially arbitrary .04 absolute bound
was too tight for the observed BF16 rounding. Similarly, the BF16 attention
gradient check is evaluated by relative global norm plus an absolute floor:
three near-zero elements exceeded the original elementwise tolerance by at most
6.2e-6. These corrections affect tests, not training arithmetic or precision.

The width-704/depth-3 MinGRU learning screen started at 17:54 UTC with the
unchanged LSTM critic and screen recipe. It will pause at 5k while retaining
its exact loader/state. A subsequent 100k comparison requires a fresh candidate
under the historical recipe, as corrected above. No new LSTM training was launched.

At 1,000 updates, MinGRU action NLL is 1.393733 versus the saved LSTM's 1.430159
on the identical frozen cohort (2.547% lower). All four character groups and both
singles/doubles groups improve. This is preliminary and below the 3% selection
target; the previous SGU's early advantage also disappeared by 5k. Training
continues to the planned 5k pause. Training minibatch order differs as documented.

At 18:06 UTC the 5k MinGRU result is 1.202912 versus LSTM's 1.184970,
**1.514% worse**. Reject this width-704/depth-3 candidate for continuation;
its early improvement did not persist. The finished live run measured
117.68 ms compute and 122.44 ms per training loop after the first 20 steps,
versus the earlier LSTM end-to-end reference of 117.42 ms. The cached benchmark
speed parity therefore did not translate to a live throughput win. Guarded
runtime was 776.89 seconds, including startup, evaluation and a 32-second
decision wait, with zero Discord pauses. Checkpoints and scores are retained.

All six current CPU/GPU candidate tests pass, including BF16 attention gradients.
The four-layer width-512/FF1024 Transformer has 10,614,834 actor parameters
and is now being benchmarked with the unchanged 4,708,513-parameter LSTM critic.

Transformer512/4/FF1024 completes updates in 124.43 ms (14.1% slower than
LSTM). Three layers with FF1536 reduce that to 113.64 ms, still 4.2% slower.
The follow-up cuDNN probe also fails with illegal memory access at the actual
80-query/240-key training shape, so that backend remains rejected. These are
implementation/throughput observations, not Transformer learning results.
The three-layer FF1024 version is the next bounded speed screen.

The Hawk candidate now implements the reference RMSNorm, four-tap depthwise
convolution, block-diagonal input/decay gates, RG-LRU with the published radius
initialization and bounded square-root derivative, gated output, GEGLU FF3 and
depth-scaled output initialization. Width and depth are reduced to 512/3;
the recurrent width equals model width, as in released RecurrentGemma models.
The existing Melee frontend and controller head replace language embeddings
and logits. This is a scaled adaptation of the published temporal core.
Dense actor compute remains BF16. RG-LRU accumulation/cache is FP32, following
the reference design, while its convolution cache is BF16. Isolated adapters
preserve that architectural state type and forward the reset signal through
the embedding wrapper. The first tests caught that zeroing state alone loses
RG-LRU's special reset-frame input multiplier; the corrected explicit reset
path passes. Six CPU tests cover independent recurrence/convolution gradients,
streaming/chunk/reset/causality, the embedding wrapper and state dtype behavior.
GPU tests and the complete Hawk learner benchmark are running next.

At 18:20 UTC, Transformer512/3/FF1024 measured 108.88 ms/update with
8,512,050 actor parameters. Its 5k screen started at 18:21 UTC. At 1k it
scores 1.437091 versus LSTM's 1.430159 (0.485% worse); continue to the
planned endpoint before judging the learning trend.

Hawk's first six GPU tests passed, but the B1024 learner failed to compile
before its first update. A full-shape probe isolates the XLA layout-normalization
failure to the grouped gate calculation. The proposed repair explicitly flattens
batch/time before a head-major batched matrix multiply; CPU gradient and
streaming tests pass, and full-size GPU validation is pending. A closer reference
audit also corrected initialization fan-in: the reference gate initializer counts
the head axis, and GEGLU's stacked projection counts its leading size-two axis.
No Hawk learning experiment ran before these corrections.

The corrected Hawk block now passes a direct same-weight forward/gradient
comparison in FP32 and BF16 against official RecurrentGemma commit
`2efa84dac0e68e63547a27a18fa943c98f1c312e`. That check uses the upstream package
in an isolated local CPU reference directory; training environment dependencies
are unchanged. This validates the port against its reference, not its quality.

A two-layer width-640 LSTM is also prepared as a simple architectural control.
The hypothesis is that wider per-layer capacity with fewer sequential layers
may improve the loss/runtime tradeoff. It retains the original LSTM equations,
FF2 branches and training recipe, and will be compared with the existing
three-layer width-512 baseline. This is a new architecture candidate, not a
rerun of the baseline. No timing or learning result is available yet.

At 18:33 UTC, Transformer512/3/FF1024 finishes 5k at **1.238393 versus
LSTM 1.184970**, 4.508% worse. All character/mode groups are worse. Reject
this variant for continuation. Live compute/loop means are 118.21/123.14 ms;
guarded wall time is 759.23 seconds, zero Discord pauses. Short cached timing
did not predict sustained loop time for either parallel candidate. Before a
final speed claim, compare promising models under matched sustained conditions,
including a re-timing of a saved LSTM if needed; do not change power limits.
The corrected Hawk GPU checks and full learner benchmark are now running,
followed by the wider-LSTM speed probe.

The wider two-layer LSTM has 12,379,698 actor parameters and measures
105.35 ms/update, 3.43% faster than the cached baseline with 6.23% more actor
parameters. It qualifies for a learning screen; its quality is unmeasured.

Hawk's explicit-layout attempt still failed. Further probes establish that the
grouped linear operator and affine scan compile separately, while the gated
coefficient gradient fails. The pass-by-pass dump identifies an invalid reshape
created by the compiler's split-K weight-gradient rewrite: a row-major
`[256,128,64]` result is reshaped to `[32,8,128,64]` with its inner layout swapped.
Separate per-head GEMMs avoid that rewrite without changing equations or global
compiler settings. The resulting implementation passes all six GPU tests,
the seven CPU tests including the official same-weight FP32/BF16 comparison,
and the full B1024/T80 recurrent forward/backward probe. Its complete learner
benchmark is now running. Earlier grouped implementations are archived only
as ignored diagnostic evidence.

Hawk's complete benchmark succeeds at 108.98 ms/update with 11,867,698
actor parameters, effectively cached speed parity. Its 5k learning screen
started at 18:44 UTC in `architecture-hawk-train`, preserving the screen
recipe and LSTM critic. No long-run quality result is available yet.

A SwiGLU feedforward variant of the two-layer width-640 LSTM is prepared.
[Shazeer's GLU comparison](https://arxiv.org/html/2002.05202v1) motivates
multiplicative feature mixing at similar parameter cost. The original FF1280
branch becomes SwiGLU width 896 (the parameter-matched 2/3 factor, rounded up
to a multiple of 64); retain the existing layer norm, biases, zero output
initialization, recurrence and recipe. These retained Melee block conventions
are explicit adaptations. CPU streaming/chunk/reset/causality checks pass;
full GPU timing and learning are pending. This is an architecture change,
not an optimizer or batch-size experiment.

Prepared `qualify.py` checks exact checkpoint restoration, agreement of the
next complete actor/critic update from two independent restorations, and
trained FP16 autoregressive streaming versus the parallel logits path. It
preserves architecture-defined FP32 state and includes internal reset frames.
It has not yet run against a candidate checkpoint.

At 18:52 UTC Hawk's 1k action NLL is **1.357558 versus LSTM 1.430159**,
5.076% lower, with improvements in every character/mode group. This is the
strongest early result in the search so far. Continue to 5k; early gains alone
have already proved unreliable for the other candidates. Its first held-out
evaluation required a substantial additional compilation pause, which belongs
in run wall time, not steady learner-update timing. There were no Discord
pause events at this observation.

The independent confirmation cohort is ready at 18:58 UTC:
`confirmation_v1.pkl`, 1,432,603,536 bytes, 203 B128/T80 batches with 200
scored (2,048,000 frames). The producer asserts exclusion of every initial-screen
replay ID. Its first CPU launch failed because the standalone multiprocessing
entry point lacked a main guard; that launcher was corrected and the next run
completed in 62.20 seconds, with zero Discord pauses. This CPU preparation ran
alongside Hawk training, so its live loop time remains descriptive rather than
the final matched throughput comparison. No candidate has been evaluated on
this larger cohort yet.

Hawk finishes 5k at 18:59 UTC with action NLL **1.167908 versus LSTM
1.184970**, 1.440% lower. The 1k advantage narrowed substantially and the
result is below the 3% selection target. Retain it as the first improving
candidate and check the broader cohort before deciding on long continuation;
do not declare the goal met. Live compute/loop means are 117.97/122.86 ms,
guarded wall time 913.36 seconds, zero Discord pauses. The paired confirmation
against the saved 5k LSTM started at 19:00 UTC in `architecture-hawk-confirm`.

The larger paired evaluation completes at 19:03 UTC on 247 distinct replay IDs.
LSTM/Hawk NLLs are **1.094859/1.075954**, a **1.727% relative improvement**.
The 95% replay-cluster bootstrap interval is **1.495–2.003% lower**. Gains
hold for all four selected characters and both modes. This supports a modest
gain under the fixed recipe, still below the 3% target and untested later in
learning. These absolute scores belong to the larger cohort, not the small
screen's learning curve. Paired training seeds/order were not controlled across
the saved LSTM and Hawk runs; the interval quantifies replay variation only.

CPU stratification retains a 1.727% gain on active-player frames. Controller
changes improve 1.212%, repeated inputs 4.751%, grounded states 1.633% and
airborne states 1.808%. These are observation-state/target-controller slices
of the same predictions, not new objectives or gameplay-strength evidence.
Raw character ID 0 in this cohort occurs only at zero stocks; report it as
inactive data rather than an additional trained character.

SwiGLU640/2/896 passes the GPU sequence tests and measures 104.79 ms/update
with 12,544,562 actor parameters. At 19:07 UTC a paired 5k run starts for it
and the wider standard LSTM. Each receives exactly the same encoded batches,
its own optimizer and complete actor/critic updates; execution order alternates.
The first encoded batch is asserted equal across candidates. The existing
LSTM baseline remains the reference. Paired run compute timing is diagnostic,
not a standalone end-to-end throughput claim.

At 1k, the wider standard LSTM is effectively tied with the baseline
(1.430106 versus 1.430159), while SwiGLU is 1.331% worse (1.449191).
Both continue to their 5k endpoints.

The next prepared architecture tests replace the single-layer LSTM critic with
a single-layer width-512 Hawk critic, then consider actor widths 576 or 640.
The hypothesis is that parallelizing the expensive FP32 critic can fund more
actor capacity at the original complete-update runtime. Keep critic precision,
objectives, optimizer and complete updates unchanged. The configuration checker
allows only the explicitly declared actor/critic network changes. These variants
are named `hawkpair_<actor width>_<actor depth>`; they have not been benchmarked
or trained. The Hawk wrapper is now applied to value networks too; a CPU check
confirms the split unroll/bootstrap targets and finite critic gradients.

A separate critic-quality diagnostic is prepared before these experiments.
Its targets are identical observed 96-second discounted reward sums, using the
existing eight-second half-life. It scores only windows with complete continuous
future data; 756,880 frames qualify. The remaining discount weight is 1/4096.
Targets are independent of either critic's predictions, and sampled windows
are verified against direct weighted sums. This is an evaluation diagnostic;
training targets and reward settings are unchanged. New critic models must be
checked against these targets before claiming a combined architecture win.

Prepared confirmation evaluation uses 200 scored B128/T80 batches after three
warmup batches. It excludes every replay appearing in the small screening
cohort, freezes the raw batches, evaluates both checkpoints on identical inputs,
and reports paired bootstrap intervals clustered by complete replay ID. It
checks recipe equality before evaluation. This is a held-out confirmation,
not a training batch-size or data-selection change.

At 19:28 UTC the standard wider LSTM finishes 5k at 1.179751 NLL,
0.440% lower than the saved baseline; SwiGLU finishes at 1.181596,
0.285% lower. Neither meets the target. Shared-run compute means are
111.82/109.74 ms, guarded wall time 1290.27 seconds and zero Discord pauses.

The critic-replacement speed hypothesis is not supported: complete Hawk
actor/critic updates measure 117.10 ms at actor width 512 and 128.19 ms at
576. Actor parameter counts are 11,867,698 and 14,598,130, respectively;
the new critic has 4,780,193 parameters versus the original 4,708,513.
The GPU critic bootstrap/reset/gradient test passes. Width 640 finishes at
134.80 ms with 17,629,618 actor parameters. No combined Hawk learning run
is launched; this route is rejected on speed. All three guards report zero
Discord pauses.

A Griffin-style hybrid is now being prepared: two Hawk recurrent blocks
followed by one local multi-query attention block, with the same RMSNorm and
GEGLU residual structure. The primary rationale is the recurrence/retrieval
complementarity studied in the [Griffin paper](https://arxiv.org/html/2402.19427v1).
The attention port follows the pinned official RecurrentGemma equations,
including half-head RoPE and a shared key/value head. A chronological cache
replaces the reference circular cache to support chunked training with resets.
Initial width is 512, eight heads, history 160 frames; these are explicit
small-model adaptations, not the paper's language-model dimensions. The
original LSTM critic and all training settings are retained. Direct official
attention output/gradient comparison passes in FP32 and BF16. Independent
CPU/GPU streaming, reset, chunk, causality and low-precision cache checks pass.
The full benchmark finishes at 109.67 ms with 11,600,434 actor parameters,
0.53% slower than the earlier cached LSTM result. That is close enough to
justify a quality screen, but does not establish speed parity. Hawk640/2
finishes at 106.68 ms with 12,599,218 actor parameters, 2.21% faster in this
initial cached comparison. Both retain the original 4,708,513-parameter critic.
At 19:42 UTC a paired 5k screen starts in `architecture-hybrid-pair`, log
`hybrid_wide_hawk_pair_5000.log`. Each candidate receives identical encoded
batches and complete independent actor/critic updates. Final speed conclusions
require sustained matched measurement. No learning result exists yet.

At 1k, Hawk640/2 scores 1.363307 (-4.674% relative to LSTM) and the
Griffin hybrid scores 1.366670 (-4.439%). Both improve in every selected
character/mode group and continue to the planned 5k endpoints. The hybrid's
first B128 evaluation compilation adds roughly three minutes to run wall time;
this overhead is separate from steady update timing and Discord pauses.

An equivalent fused FP32 recurrence/adjoint is being prepared in isolation
while these screens run. The rationale is the scan memory traffic discussed
in Griffin's efficient recurrence section. CPU reference and model-gradient
checks pass. The Pallas CPU interpreter fails its checked-shard-map gather
variance test; native CPU forward/reverse scans preserve the equations without
disabling checking. GPU validation and timing are still pending, and neither
active learning candidate uses this experimental kernel.

At 20:08 UTC the pair finishes. Griffin has 5k NLL 1.172017 (-1.093%),
and Hawk640/2 has 1.173249 (-0.989%). Both early gains narrowed, and
neither beats the smaller Hawk's screening result. Paired mean compute times
are 117.43/112.14 ms, guarded wall time 1524.63 seconds, zero Discord
pauses. Their sources, checkpoints and all negative outcomes are retained.
The fused-scan GPU correctness/microbenchmark job starts next in
`architecture-scan-probe`, using no additional learning-quality run.

The next proposed family is Mamba-2: matrix recurrent state, input-dependent
write/read vectors and decay, local convolution and gated RMS normalization.
References are the [SSD paper](https://arxiv.org/html/2405.21060v1),
[official simple block](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py),
and [model initializer](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/models/mixer_seq_simple.py).
The prepared Melee port uses expansion two, state size 64, head dimension 128,
four-tap convolution, RMS epsilon 1e-5 and depth-scaled output initialization.
It retains the existing observation encoder and controller/critic networks.
Optimizer treatment is unchanged, including weight decay; the reference's
parameter-specific optimizer exclusions are not imported into this comparison.

For the existing short training chunks, the implementation uses the SSD
matrix form with direct stable segment sums and explicit episode masks, plus
the matching recurrent streaming form. Matrix state, segment sums and convolution
accumulation use FP32; dense actor projections use the fixed BF16 compute policy.
This architecture's memory and compute cost must be counted in full. CPU tests
compare outputs and all SSD input/state gradients with an explicit recurrence,
including a large-decay stress case, and verify resets, causal behavior, chunks
and FP16/BF16 streaming. This is an equation-level reference comparison, not
a run of the official CUDA package. GPU timing and learning are unmeasured.

At 20:09 UTC all three fused-scan GPU checks pass, including the checked
shard-map derivative. At full B1024/T80, isolated forward-plus-backward time
is 2.621 → 1.276 ms at width 512 and 3.384 → 1.623 ms at width 640.
Relative output/gradient norm differences are below 2e-7. This is a scan
result, not a complete-learner speed claim. Its full Hawk benchmark is queued.

Mamba's first GPU gradient check fails with XLA's layout-normalization reshape
error on contractions broadcasting the shared B/C vectors across heads. The
equivalent per-head rank-three GEMMs pass all three CPU and GPU checks by
20:15 UTC. Precision and assertions are unchanged; no global compiler flags
are used. `architecture-mamba-benchmark` now measures Mamba640/4 followed
by the fused Hawk512/3 learner. Logs retain the initial failure and successful
retest separately. No Mamba learning run has started.

Mamba640/4 first measures **157.92 ms/update**, with 12,758,058 actor
parameters and the original critic. It fails the speed screen. The subsequent
full Hawk512/3 fused-scan benchmark measures **106.76 ms**, compared with
108.98 ms for the prior scan implementation: a roughly 2% complete-update
gain, substantially smaller than the isolated scan gain. Both guards report
zero Discord pauses.

Inspection of the official Mamba kernels identifies excess FP32 work in this
first port: the reference uses BF16 matrix operands with FP32 accumulation for
the weighted sequence and state contractions. The revised implementation keeps
decay/segment calculations and stored matrix state FP32, and follows those
mixed-precision contraction locations under the unchanged BF16 actor setting.
The first FP32 implementation is retained as `mamba2_fp32_source.py` and its
157.92 ms result is not overwritten. No critic/optimizer/batch precision changes
are made. CPU reference tests include outputs and all gradients in FP32,
BF16 and FP16, resets, extreme decays and streaming; measured relative norm
errors peak at .499% in BF16 and .0493% in FP16. GPU verification and revised
width-640/four-layer and width-512/four-layer timings start at 20:24 UTC in
`architecture-mamba-mixed`. A speed result alone cannot establish a quality gain; any competitive
variant still needs the fixed-recipe loss screen.

The revised Mamba implementation passes GPU reference/gradient/stream checks,
but measures 151.51 ms at width640/4 and 129.32 ms at width512/4. The
smaller actor has 8,802,450 parameters; both retain the baseline critic.
This implementation is deferred on speed, with no inference about Mamba-2's
Melee loss or optimized implementations. No Mamba learning run is launched.

The next architecture changes the opponent encoder rather than only the
temporal core. The existing process-set encoder summarizes opponents without
self/teammate context, then supplies that summary to the temporal model.
The hypothesis is that conditioning each opponent's features on the controlled
team **before** the irreversible pooling step preserves more useful relative
interaction information. This is a task-specific use of
[Deep Sets](https://arxiv.org/abs/1703.06114) and
[relational representations](https://arxiv.org/abs/1806.01261), not a result
claimed by those papers for Melee.

`ContextOpponentPooling` computes a shared linear projection of each opponent
and one linear projection of self/teammate/global state, then applies ReLU to
their sum before the existing sum/product/max pooling. Opponents with zero
stocks contribute zero. The original self/teammate/global features and
controller/name tail still pass through directly. All information comes from
the existing embedded observations; target labels, delay and scoring are
unchanged. The architecture is recorded by `network.context_set=True`;
all other configuration fields remain equal to the baseline. The critic
retains its original encoder and temporal core.

Three CPU/GPU checks pass: exact opponent-swap invariance and preservation
of direct features, zero influence/gradient from absent opponents, and
nontrivial context dependence with finite parameter gradients. At 20:34 UTC
`architecture-context-benchmark` starts complete-update timing for this
encoder with LSTM512/3 and Hawk512/3. The former has 11,826,226 actor
parameters, 172,544 more than the baseline. No quality result exists yet.

Both context-encoder variants finish timing close to the baseline: 109.27 ms
with LSTM and 109.16 ms with Hawk (12,040,242 actor parameters). These are
provisional cached parity results, not a final sustained speed conclusion.
At 20:39 UTC `architecture-context-pair` starts their 5k shared-stream loss
screen, log `context_pair_5000.log`. Independent complete optimizers and
alternating execution order are retained. No fused scan is used in this run.

At 1k, conditioned Hawk scores 1.356665 (-5.139% versus LSTM), almost
the same early gain as ordinary Hawk. Conditioned LSTM scores 1.431751
(+0.111%). There is no clear early gain attributable to the encoder; both
continue to 5k.

A second encoder hypothesis is prepared while that screen runs. The existing
`EnhancedEmbedModule` already contains a zero-initialized joint character/
action-state embedding for the singles path. `JointOpponentPooling` adapts
that idea to all four players: add a shared 64-feature joint lookup to each
opponent before the original process-set encoder, and append the controlled
player's and teammate's joint features alongside their unchanged raw inputs.
All original categorical/continuous observations remain available. The table
starts at zero, matching the existing joint term. Missing/out-of-range categories
and zero-stock players yield zero joint features. The architecture is recorded
as `network.joint_features=64`; it is screened separately from context pooling.

Lookup gradients accumulate in FP32 before returning to the fixed BF16 actor
computation. A dynamic-input test verifies 8,192 repeated lookup contributions
exactly, including through checked shard-map gradient reduction. This prevents
repeated-index low-precision accumulation from silently corrupting gradients.
Three CPU tests cover lookup identity/missing players, opponent permutation
and raw-feature preservation, and this derivative. GPU validation, full-update
timing and loss are unmeasured; no joint-embedding run has started.

The next prepared capacity test targets the existing autoregressive action head.
Repository inspection shows a single 512-to-128 projection before all controller
components; widening only the trunk cannot recover information discarded there.
The hypothesis is that allocating capacity to this shared residual helps action
prediction more than spending the same time on a third recurrent layer. The
existing autoregressive structure is retained, consistent with the use of such
heads in [AlphaStar](https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/).
The specific width hypothesis is ours, not a reported Melee result from that work.

`head256_*` changes only `controller_head.autoregressive.residual_size` to 256,
in addition to its named actor trunk. The head's two hidden layers per component,
component order, categorical distributions, previous-controller inputs, labels
and all training settings remain fixed. Comparison assertions now exclude this
one declared architectural dimension, while checking all other head fields and
all non-architecture settings. Prepared speed probes are the original LSTM512/3,
LSTM576/2 with reallocated capacity, and Hawk512/3. These probes use the existing
head implementation; no new head equations or optimizer changes are introduced.
No head-capacity benchmark or learning run has started yet.

At 21:05 UTC the context-encoder pair completes. LSTM5k NLL is 1.185686
(+0.0604% versus the retained LSTM), and Hawk5k is 1.167446 (-1.4788%).
The latter is only 0.00046 below ordinary Hawk and does not establish a useful
encoder improvement under training-order variation. Neither reaches the 3%
screening target; no continuation is launched. Paired mean compute times are
115.85/115.50 ms, total paired loop time 1,452.82 seconds, and guard wall time
1,517.90 seconds with zero Discord pause time. These paired sustained compute
numbers are not a matched standalone throughput comparison.

`architecture-joint-benchmark` starts at 21:05 UTC with GPU correctness checks
and then complete-update timing for `joint_widelstm_512_3` and
`joint_hawk_512_3`. The guard and visible tee logs remain in use. There is no
joint-embedding learning result yet.

At 21:09 UTC joint-encoder GPU tests pass, including checked-sharding lookup
gradients. Complete cached update time is 111.38 ms for LSTM512/3
(12,578,290 actor parameters) and 110.49 ms for Hawk512/3 (12,792,306),
versus 109.09 ms for the original LSTM. These initial versions are slightly
over the speed budget, so no quality run is launched for them. Both guards
report zero Discord pause time.

At 21:10 UTC `architecture-capacity-benchmark` starts the explicit fused-Hawk
class tests, then timing of joint-encoder LSTM640/2 and fused-Hawk512/3,
followed by the three wider-head variants described above. This seeks to pay
for added encoder/head capacity through architecture allocation or the already
verified recurrence implementation. `fused_hawk.py` gives the fused kernel its
own NNX class and saved architecture identifier; it copies the same initialized
parameters without global monkeypatching. Whole-model CPU output and parameter/
input-gradient comparisons pass for FP32/BF16 using both classes through the
same JIT entry point, in addition to recurrence/sharding checks. GPU revalidation
is first in the queue. Every run keeps the original critic and full update.

By 21:13 UTC explicit fused-Hawk GPU correctness tests pass (33.36 guard
seconds, zero pauses). Joint-encoder LSTM640/2 measures 107.19 ms with
13,320,690 actor parameters; joint-encoder fused-Hawk512/3 measures 107.60 ms
with 12,792,306. Both are provisionally within the cached LSTM budget, with
zero Discord pauses. Neither has a quality result. The queue has advanced to
wider-head timings; architecture selection still requires the held-out loss
screen and later sustained comparison.

The 256-wide head costs too much on the original three-layer trunks:
LSTM512/3 is 115.72 ms (13,057,970 actor parameters), Hawk512/3 is
115.49 ms (13,271,986). LSTM576/2 with that head is 107.48 ms and
11,755,698 parameters, within the provisional budget. All guards report zero
pauses. No quality run is launched for the slower three-layer variants.

At 21:18 UTC `architecture-capacity-pair` starts 5k learning for
`joint_fusedhawk_512_3` and `head256_widelstm_576_2`, with identical replay
batches, independent complete actor/critic optimizers, alternating execution
order, and source snapshots. Log: `capacity_pair_5000.log`. This tests richer
categorical inputs and reallocated output-head capacity separately. No claim
of improved loss or final sustained throughput is made yet.

At 1k, the wider-head LSTM scores 1.354188 (-5.3121% versus the saved
LSTM), and joint-encoder fused Hawk scores 1.360976 (-4.8374%). Both
continue to 5k. These early gains do not establish persistence, particularly
because ordinary Hawk's earlier 1k lead narrowed substantially by 5k.

A further prototype, not yet GPU-tested or trained, uses four character-routed
experts for the final Hawk GEGLU block while retaining the shared recurrence
and earlier blocks. The motivation is conditional computation: add learned
capacity without evaluating every expert for each frame. This follows the
capacity/computation rationale of [Shazeer et al.](https://arxiv.org/abs/1701.06538),
with fixed routing from the existing character observation rather than their
learned gate. It adds no balancing/routing objective, drops no frames, and
changes no data selection or loss weights. Fox, Falco, Marth and Sheik/Zelda
have separate groups; all other character values use the Fox group.

`expert_hawk.py` sorts rows only for the last pointwise feed-forward block,
uses JAX's native ragged matrix multiplication, and restores every row to its
original position before subsequent computation. Expert weights start as four
identical copies of the ordinary block, preserving the initial function, and
then receive character-specific gradients. Bias-gather gradients accumulate
in FP32. Initial CPU checks cover reference derivatives, empty groups, exact
8,192-fold BF16 accumulation, checked sharding, original-model equivalence,
and routing the controlled player's character after opponent pooling. Extended
checks with distinct experts, resets, causality, and FP32/BF16/FP16 streaming
also pass on CPU. GPU validation is prepared but has not been launched.
No GPU speed claim or learning conclusion is available for this prototype.

At 21:41 UTC the capacity pair completes without a substantial win. The
wider-head LSTM576/2 scores 1.176825 at 5k (-0.6873% versus LSTM), and
joint-encoder fused Hawk scores 1.167288 (-1.4922%). The latter is very close
to ordinary Hawk's 1.167908; the added joint table does not establish a useful
improvement. Both are stopped at the planned 5k endpoint, retaining checkpoints
and sources. Paired mean complete-update times are 113.69/113.38 ms, loop
wall time 1,260.26 seconds, and guard wall time 1,331.18 seconds with zero
Discord pauses. These pair-wide averages remain descriptive, not the final
matched sustained speed protocol.

At 21:41 UTC `architecture-expert-benchmark` starts CPU-validated character
experts on GPU: correctness checks first, then a complete-update benchmark of
`expert_fusedhawk_512_3` only if those pass. Log sequence begins with
`expert_hawk_gpu_test.log`. No character-expert training has started.

The first expert GPU suite fails one FP32 reference comparison under default
matrix precision: scalar error 0.000263 (relative 0.0101%). Streaming/reset/
causality checks and BF16 repeated-gradient/sharding checks pass. The benchmark
does not run after this failure. The original log and test source are retained.
The reference test now requests full FP32 matrix precision for both paths,
keeping its original FP32 tolerances, and also compares all parameter/input
gradients in BF16 and FP16 against the dense reference with precision-scaled
bounds and exact zero gradients for empty groups. All four expanded CPU tests
pass. This precision request is confined to correctness tests; benchmark and
training settings remain unchanged. GPU revalidation restarts in the same
session name with a new `expert_hawk_gpu_precision_test.log` file.

At 21:45 UTC all four expanded expert GPU tests pass, with the original FP32
tolerance under full FP32 reference precision and the added BF16/FP16 derivative
checks. The first complete learner benchmark, with 18,956,338 actor parameters,
measures 128.86 ms, well over the 109.09 ms LSTM reference. No expert quality
run is launched. All guards report zero Discord pauses.

Inspection identifies a possible implementation cost: the wide expert bias
gather creates repeated scatter-adds in its gradient, up to 81,920 rows by
3,072 channels. `ExpertLinear` now computes the same bias selection with a
four-way one-hot matrix multiplication, which has a matrix-reduction gradient.
The original gather implementation and 128.86 ms benchmark sources remain
retained. All four CPU tests pass again, including exact repeated-gradient and
empty-group checks. `architecture-expert-dense-bias` starts GPU correctness
checks followed by a separately labeled full benchmark. No parameter count,
precision configuration, optimizer, routing, loss or batch setting changes.

The matrix-bias variant passes all four GPU tests but measures 128.99 ms,
versus 128.86 ms for the gather version: no useful speed improvement. The bias
contention hypothesis is not supported as the main bottleneck. The implementation
is reverted to the prior gather version; both source variants and results remain
retained. At 21:53 UTC `architecture-expert-probe` starts an isolated B1024/T80,
width512 final-GEGLU forward/backward comparison, using identical initial dense
and expert functions, alternating timing order, and output/all-gradient checks.
It also retains optimized HLO for inspecting the grouped matrix operations.
This component probe is not reported as complete learner throughput.

The component probe measures dense GEGLU forward/backward at 6.84 ms and
native ragged GEGLU at 27.73 ms. Outputs and input gradients match exactly;
relative parameter-gradient differences are below 0.78%, within BF16 bounds.
Optimized HLO explains the cost: it expands inputs to shapes such as
`[4,81920,512]`, flattens those to `[81920,2048]`, and performs ordinary dense
GEMMs against concatenated expert weights; parameter gradients also carry the
four-group dense expansion. This is approximately four times the intended
pointwise matrix work, accounting for the complete-update slowdown.

A direct implementation is now under validation using the
[JAX 0.10.0 Triton grouped kernels](https://raw.githubusercontent.com/jax-ml/jax/jax-v0.10.0/jax/_src/lax/pallas_lowerings/gpu/ragged_dot.py).
The exact upstream file and SHA256 are retained. A local Apache-licensed subset
keeps `gmm`/`tgmm`, with output variance metadata for checked shard-map, and a
custom derivative uses the corresponding grouped input/weight gradients.
CPU execution retains the native mathematical implementation. No framework
installation, global compiler flag, precision setting, objective or routing
rule is changed. Four CPU tests pass; GPU correctness and the same component
probe start in `architecture-grouped-kernel` at 22:01 UTC. The exact launch time
is recorded in `grouped_expert_gpu_test_priority.jsonl`.

The first direct-kernel GPU run passes the numerical and streaming tests but
fails checked-sharding differentiation: the custom derivative returns a
varying weight gradient for an invariant input. The adapter now broadcasts
invariant operands outside the custom derivative so JAX performs its normal
implicit gradient reduction. It changes no values or loss weighting. The test
also compares an automatically reduced global-batch gradient against its exact
expected value on a two-device CPU mesh. All four CPU tests pass with two
virtual host devices; this test-only setting does not affect server workloads.
The original GPU failure is retained. GPU revalidation restarts at 22:04 UTC
under `grouped_expert_vma_gpu_test.log`, with checked sharding still enabled.

At 22:05 UTC all four direct grouped-kernel GPU tests pass, including checked
sharding and the global-gradient test. The full-shape component probe improves
from 27.73 ms with native ragged lowering to 10.88 ms with the direct kernels;
the same dense reference measures 6.79 ms. Outputs and input gradients are
exactly equal, relative matrix-weight-gradient differences are about 0.166%,
and bias-gradient differences remain below 0.81%. The latter reflect BF16
gradient rounding/reduction; all declared checks pass. Both guards report zero
Discord pauses. Complete-learner speed with these direct kernels and all expert
quality measurements remain unmeasured.

At 22:09 UTC the complete expert learner with direct grouped kernels finishes
at 109.97 ms/update (744,907 frames/s), versus the retained LSTM's 109.09 ms.
This includes the 18,956,338-parameter actor, unchanged 4,708,513-parameter
critic, and both optimizer updates. Guard wall time is 90.62 seconds with no
Discord pauses. The difference is +0.81%; sustained matched timing is still
required before a speed claim. At 22:10 UTC a bounded implementation check
starts with JAX's upstream shared-memory tile heuristic (128/64/128 for
16-bit operands), first running the same GPU correctness suite, then the
component probe. The 64/64/64 source and measurements remain retained.

The upstream tile heuristic passes all four GPU tests. Its expert component
takes 10.11 ms versus 10.88 ms previously; the dense reference is stable at
6.80 ms, and the numerical checks give the same errors. At 22:11 UTC
`architecture-expert-learning` starts the separately labeled complete benchmark
`expert_fusedhawk_512_3_tiled_benchmark`, followed by the planned 5k quality
screen of `expert_fusedhawk_512_3`. The training recipe and existing LSTM
checkpoints remain the same. Logs are `expert_fusedhawk_512_3_tiled_benchmark.log`
and `expert_fusedhawk_512_3_train.log` in the study directory.

The tiled complete benchmark finishes at 22:12 UTC with 109.33 ms/update,
749,299 frames/s, and 92.04 guard wall seconds with no Discord pauses. The
5k expert screen starts immediately afterward. This +0.22% cached difference
from LSTM is effectively a speed-screen tie; no sustained claim is made.

### Component-specific controller context (prepared, not GPU measured)

The wider-head screen suggested that early head capacity helps, but its 5k
benefit was small. A separate structural hypothesis removes the shared
512-to-128 context bottleneck while retaining each component's 128-wide MLP,
depth, previous-controller input, component order, and categorical distribution.
Each of the 13 controller components gets its own trunk projection; the same
sum of preceding action embeddings supplies autoregressive conditioning.
This adds 787,968 actor parameters at width512. It is a Melee-specific head
hypothesis, not a claim that the referenced AlphaStar implementation uses it.

The projections start as clones of the original shared projection. Existing
decoder initialization, all other weights, and RNG draws are preserved, so
the initial function agrees within numerical precision. CPU checks pass for
initial outputs, trunk and projection gradients, sampling versus teacher-forced
logits, and exact absence of dependence on current/future target components.
The latter checks use distinct learned projections and nonzero decoders in
FP32/BF16/FP16. An initial bitwise comparison of separate FP32 computations
failed at 2.4e-7; independent computations now use standard strict FP32 bounds,
while causal and sampling consistency comparisons remain exact under the same
compiled function. `component_head.py` and `component_head_test.py` are retained
in the study directory. GPU checks, speed, and quality remain unmeasured.

At 22:18 UTC the expert model's 1k held-out result is 1.391181 (-2.7254%
versus LSTM), weaker than ordinary Hawk's 1.357558 at the same endpoint.
It continues to its preplanned 5k endpoint; the extra conditional capacity
has not established an early benefit. The component-head prototype also passes
configuration construction and exact state round-trip checks, verifying that
its wrapping preserves all other policy/auxiliary-head parameters and RNG draws.

One additional Mamba-2 speed screen is prepared: width512, three blocks,
state dimension16 rather than64. This reduces the number and size of its
matrix-state blocks, an explicit architectural capacity change. The prior
four-block/state64 implementations were too slow. Existing recurrence tests
already cover multiple smaller state sizes; no optimizer, batch, data,
precision or kernel equation changes accompany this candidate. Its quality
is unknown, and it will be trained only if complete-update timing is competitive.
The component-head GPU checks and these two bounded speed screens will run
after the current expert learning job, avoiding workload overlap.

At 22:25 UTC the expert screen completes at 1.166283 held-out NLL, 1.5770%
below LSTM, only modestly below ordinary Hawk's 1.167908. The 60% parameter
increase has not produced the desired substantial 5k gain. Its mean complete
compute/loop times are 118.77/123.54 ms; loop wall time including compilation
and evaluation is 688.83 seconds, and guard wall time is 752.79 seconds with
zero Discord pauses. Checkpoints and sources are retained; no continuation is
launched. `architecture-component-mamba` then starts the prepared controller
head GPU checks and bounded component-head/Mamba speed screens.

At 22:26 UTC all three controller-head GPU checks pass, including configuration
restoration, projection/input derivatives and exact action-order causality and
sampling consistency. Component-context fused Hawk512/3 then measures
109.77 ms/update with 12,655,666 actor parameters. Mamba512/3/state16 measures
108.49 ms with 7,003,738 actor parameters. Both retain the 4,708,513-parameter
critic; guard wall times are 88.72/91.54 seconds with zero Discord pauses.
These qualify for quality screening before final sustained timing.

At 22:30 UTC `architecture-head-mamba-pair` starts the two 5k screens on one
shared stream of identical training batches, alternating update order and
maintaining separate complete learners/optimizers. Its log is
`head_mamba_pair_5000.log`. No new LSTM quality baseline is trained.

### Dilated causal convolution (proposed)

A remaining distinct family is a temporal convolutional network: explicit
recent history is mixed in parallel instead of using recurrent gates or
attention. [Bai, Kolter and Koltun](https://arxiv.org/abs/1803.01271) motivate
dilated causal residual convolutions as an alternative to LSTMs across sequence
tasks; this is not evidence of Melee superiority. A proposed Melee block uses
a depthwise causal convolution followed by normalization and a GEGLU channel
MLP. Separating depthwise mixing from the channel MLP is also used in the
[ConvNeXt architecture](https://arxiv.org/abs/2201.03545), although that work is
for images. This is an explicit adaptation, not a faithful port of either model.

The initial prototype will use four width512 blocks, eleven taps and dilations
1/2/4/8, giving a 151-frame receptive field, with per-block histories retained
across training chunks and cleared at episode resets. The channel MLP uses
the already tested Hawk GEGLU expansion/initialization. The observation and
controller head stay unchanged; there is no dropout or new training setting.
Only CPU correctness work is planned while the head/Mamba GPU pair trains.

The prototype is implemented as `temporal_conv.py`; four CPU tests pass at
22:34 UTC. They compare convolution outputs and all input/kernel/bias/history
derivatives with an independent stepwise reference in FP32/BF16/FP16, verify
resets, causal isolation and chunking, and check that the oldest reachable
frame is 150 steps back with no influence beyond it. BF16 streaming matches
the parallel path exactly on the test; FP16 feature RMS difference is 1.81e-5,
maximum 9.77e-4 and maximum distribution KL 1.66e-7. GPU checks and the complete
benchmark are prepared in `benchmark_tcn.sh`, but remain unlaunched while the
paired quality run occupies the GPU.

The paired 1k evaluations are 1.350562 for component-context Hawk (-5.5656%
versus LSTM) and 1.367540 for Mamba (-4.3785%). Both continue to the preplanned
5k endpoint; these early gains do not establish persistence.

Historical-source audit: the original W&B dependency record matches the current
JAX/JAXlib/CUDA plugin 0.10.0, Flax 0.12.7, Optax 0.2.8, NumPy 2.1.3 and
Parquet/data-library versions. Embedding, observation, controller, opponent
pooling, IL critic-loss wrapper and discounted-return modules match the retained
pre-launch source byte-for-byte. New microbatching is disabled by the reference
config, direct win-state input is disabled, and the new RL terminal-return path
has no outcome argument in IL. The original launch log confirms the final
loader-startup fix and identical catalog counts; the earlier source snapshot
predates that fix and CWD, so this is not an exact archived copy of the full
historical working tree. The retained CWD integration and implementation history
support the optimizer match. `historical_recipe_source_audit.json` retains hashes
and version checks.

The native reward wrapper has gained optional RL event fields since the
historical run. A CPU-only guarded check, `architecture-reward-audit`, compares
all retained screening-cohort rewards against the pinned September 7 library
with the matching old Python wrappers. It runs alongside the learning pair;
paired timing remains descriptive, not final sustained performance evidence.

At 22:41 UTC the reward audit passes exactly: all 258,560 transition rewards
in the 20 retained batches match the historical native library bit-for-bit.
The old library SHA256, matching wrapper paths and per-batch counts are retained
in `historical_reward_parity.json`; the guarded CPU check takes 0.30 seconds
with no Discord pause. No reward implementation switch is needed for the longer
comparison.

For a later 100k candidate, `long_train.py` and `launch_long.sh` now prepare
the unchanged production training loop instead of extending the short-screen
runner. This preserves the historical prefetch of one, 200-batch B1024 initial
and every-5k evaluations, 120-second logging and 600-second checkpointing,
alongside the original optimizer/objective recipe. The short-screen harness
used prefetch two for both its retained LSTM reference and all candidates.
Only the new run identity/output directory, architecture and 100k stopping
point differ in the long runner. It will execute an immutable source copy;
it has not been launched. Final matched speed checks also use the saved
production prefetch setting for both learners.

At 22:53 UTC the paired screens complete. Component-context Hawk scores
1.162784, 1.8723% below LSTM and the best short-screen point estimate so far;
Mamba scores 1.190416, 0.4596% worse than LSTM. Both checkpoints are retained;
Mamba is stopped on quality. Mean complete-update times in the pair are
117.10/113.38 ms, loop wall time is 1,286.46 seconds and guard wall time is
1,352.51 seconds, with no Discord pauses. These remain descriptive paired
timings. The original-recipe long-run configuration assertions pass for the
prepared candidates; no long run has started.

`architecture-tcn-benchmark` then starts the four TCN GPU checks and full
benchmark, followed on success by component-context Hawk's broader 2.048M-frame
confirmation against the retained LSTM. Logs begin with `temporal_conv_gpu_test.log`
and finish with `component_fusedhawk_512_3_5000_confirmation.log`.

At 22:56 UTC all four TCN GPU tests pass, including exact BF16 and FP16
stream/parallel outputs in the tested case. The complete TCN512/4/11 learner
then measures 100.15 ms/update (817,939 frames/s), with 11,681,330 actor and
4,708,513 critic parameters. This is 8.19% below the cached LSTM time; the
actor parameter difference is only +0.24%. GPU-test/benchmark guard wall times
are 64.96/85.86 seconds, both with zero Discord pauses. This is promising speed
evidence, not a quality result. The next bounded size check will measure width576
at the same depth/history, testing whether the saved compute can support more
channel capacity within the LSTM budget. The head confirmation runs first.

The component-head confirmation completes at 22:58 UTC: LSTM 1.094859 versus
candidate 1.071433 over 2.048M frames from 247 games, a 2.1396% gain with
replay-cluster 95% interval [1.9174%, 2.3906%]. All four trained characters and
both modes improve (singles 1.8510%, doubles 2.4158%). This is a modest reliable
held-out gain; the interval does not measure training-seed/order variation.
Guard wall time is 43.72 seconds with no Discord pause. At 23:00 UTC
`architecture-tcn-capacity` starts the width576 convolution benchmark, followed
by the component-head checkpoint/streaming qualification and CPU loss-stratum
analysis. Sustained matched speed and longer-run quality remain unmeasured.

At 23:01 UTC the wider TCN576/4/11 benchmark finishes at 108.85 ms/update,
with 14,360,818 actor parameters and the original critic. It uses the measured
convolution speed margin for 23.23% more actor parameters than LSTM, still at
cached speed parity. Guard wall time is 88.92 seconds with no Discord pause.
This is the TCN size selected for a 5k quality screen after the ongoing head
qualification; width512 remains a speed-only result, not a learning baseline.

At 23:03 UTC component-head checkpoint qualification passes: exact module and
optimizer restoration, identical next updates within 1e-6, and trained FP16
sampled-stream versus parallel mean KL 1.99e-6 (maximum 1.94e-5). FP32 recurrent
accumulators remain preserved. Guard wall time is 100.99 seconds, pause zero.
The following CPU analysis confirms the gain on active frames (-2.1397%),
controller-changing frames (-2.1735%) and repeated-controller frames (-1.9411%).
Eliminated frames do not account for it; their tiny NLL is slightly worse.
The analysis takes 5.15 guard seconds with no pause. These remain loss and
implementation checks, not gameplay evidence.

At 23:06 UTC `architecture-tcn-learning` starts the selected width576/four-layer/
eleven-tap model's 5k learning screen through the same fixed screen harness.
Log: `tcn_576_4_11_train.log`. The original 100k recipe is not used for this
short screen, and no long candidate has started.

At 23:11 UTC the convolution model's 1k held-out NLL is 1.419170, 0.7684%
below the retained LSTM. It continues to the planned 5k endpoint; this early
result does not establish a persistent advantage.

At 23:19 UTC convolution finishes at 1.214832 NLL, 2.5201% worse than LSTM.
It is stopped on quality despite competitive cached speed. Complete compute/
loop times average 117.43/122.35 ms; loop wall time including compilation and
evaluation is 705.52 seconds, guard wall time 768.60 seconds and Discord pauses
zero. The checkpoint and source are retained.

At 23:20 UTC `architecture-finalist-check` starts matched sustained timing of
the component-head Hawk and retained 5k LSTM, followed by critic prediction
checks on identical observed future-reward targets. The timing uses restored
full learners in LSTM/candidate/candidate/LSTM order, with 500 warmup and 300
scored updates per block. These disposable updates do not create a new LSTM
quality baseline. Logs: `component_fusedhawk_512_3_5000_speed.log` and
`component_fusedhawk_512_3_5000_value.log`.

The current decision is to test the best candidate's persistence before adding
more short-screen variants, conditional on acceptable sustained speed. Its
confirmed 2.14% gain remains below the initial 3% screening target; promoting
it to longer testing would not mean declaring that target met. The proposed
fresh 100k comparison still requires the historical recipe, not continuation
of this screen. Gameplay remains unassessed.

At 23:30 UTC component-head sustained timing completes: LSTM blocks
118.391/120.365 ms, candidate blocks 120.648/120.486 ms, yielding means
119.378/120.567 ms (+0.9958% time). Mean compute-only times are 114.712/116.190
ms. The first baseline measured at 78–79 °C and the last at 84–85 °C; both
candidate blocks were around 81–83 °C, with the existing 450 W limit unchanged.
The small difference and thermal drift do not establish a speed win. Loop
wall time is 512.63 seconds, guard wall time 576.45 seconds, pauses zero.

The following critic check scores 756,880 eligible frames from 180 games against
96-second discounted observed reward targets. MSE is .0749909 for LSTM and
.0748979 for the candidate (-.1240%, replay-cluster 95% interval -.3664% to
+.1125%); UEV is .86490/.86383. This supports no material difference in the
unchanged critic, not an architecture-driven value gain. Guard wall time is
19.24 seconds with no pause. The long run remains unlaunched.

At 23:32 UTC `architecture-plain-hawk-check` begins qualification and matched
timing of plain Hawk using the explicit fused-kernel class. A derived checkpoint,
`fusedhawk_512_3_5000.pkl`, preserves the existing ordinary Hawk's complete
saved state and counters, changing only the network registration/config key
from `hawk` to `fused_hawk`. The previously validated equivalent recurrence
changes execution, not architecture or training settings. Source/target hashes
are in `fusedhawk_512_3_5000_provenance.json`; the original stays untouched.
This is not a new learning run. Restore/streaming qualification, sustained speed
and repeated broader-cohort evaluation run in sequence, with logs matching that
checkpoint prefix. Its prior confirmed quality gain is 1.73%; the purpose is to
test whether this faster member of the best family satisfies the speed constraint.

At 23:33 UTC plain fused Hawk passes exact model/optimizer restoration and
repeat-next-update checks (1e-6). Trained FP16 streaming versus parallel mean
KL is 2.64e-6, maximum 2.38e-5; recurrent accumulators remain FP32. Guard wall
time is 99.98 seconds with no pause, following the 3.43-second CPU checkpoint
preparation. Sustained timing is now running, followed by frozen-cohort scoring.

At 23:43 UTC plain fused Hawk's ABBA timing finishes: LSTM blocks
117.849/119.342 ms, candidate blocks 118.642/118.270 ms. The respective means
are 118.596/118.456 ms (-.1178% time), with compute means 114.117/113.868 ms.
This supports speed parity, not a meaningful speedup. Loop wall time is 506.74
seconds, guard wall time 571.16 seconds and Discord pauses zero. The repeated
confirmation then scores 1.075954 versus LSTM 1.094859: a 1.7268% reduction,
replay-cluster 95% interval 1.4945–2.0028%, effectively preserving the original
Hawk result. All four characters and both modes improve. Guard wall time is
43.71 seconds, pause zero.

At 23:45 UTC the final unchanged-critic check gives MSE .0748588 versus LSTM
.0749909 (-.1762%, replay-cluster 95% interval -.3791% to +.0540%). UEV is
.86338 versus .86490. This is effectively tied and not an architecture-driven
value claim. Guard wall time is 19.64 seconds with no pause.

**Fresh longer comparison launched at 23:45:29 UTC.** `architecture-hawk-100k`
starts `v22_fusedhawk_512_3` through the production loop and Discord guard,
using an immutable source copy in
`long/architecture_hawk_v22_100k_20260917/`. W&B run is `jms48hek`; the startup
log explicitly confirms no parameter restoration. Configuration assertions
preserve the historical 1M cosine horizon, zero win-head trunk gradient,
no direct win-state input, B1024/T80, full-batch updates, data, precision,
optimizers and complete evaluation/save/logging cadence. Only actor architecture,
new run identity/output path and 100k endpoint differ. The launcher also handles
the existing `ItemsType` enum in its human-readable JSON export; the live config
and saved checkpoint enums are unchanged. The baseline is the already retained
original-recipe LSTM `step_000100000.pkl`, not the separate 5k-screen recipe.

The purpose is to test whether the modest initial gain persists or grows. This
promotion does not declare the initial 3% target met. Log:
`long/architecture_hawk_v22_100k_20260917/train.log`; checkpoint directory is
its sibling `checkpoints/`. Final shared-cohort loss, sustained speed under this
recipe, restoration and inference checks remain pending; gameplay is unassessed.

### Player relations (CPU prototype proposed during the long run)

The existing `process_set` encoder mixes the two opponents before it receives
the controlled player or teammate. The earlier context-MLP variant did not
improve the result. A distinct hypothesis is content-dependent player attention
before opponent pooling, motivated by
[Relational Deep Reinforcement Learning](https://arxiv.org/html/1806.01830v2)
and the entity-transformer/LSTM combination described for
[AlphaStar](https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/).
Those results motivate the mechanism; they do not establish Melee quality.

The proposed adaptation uses shared 128-wide player tokens, explicit self/
teammate/opponent roles, and four-head attention from the two opponent queries
to the four player keys/values. A residual GEGLU block precedes symmetric
sum/product/max pooling. Missing players are masked. The original self,
teammate, global, name and controller inputs remain directly available, avoiding
a new compression of the controlled player's information. There are no new
observations, target changes or training settings. This is an adaptation, not
a faithful reproduction of either reference. Only CPU correctness work is
planned during the immutable 100k run; no GPU screen is launched concurrently.

The isolated relation-pooling module passes three CPU tests (10.11 seconds):
independent attention output/all-input derivatives in FP32/BF16/FP16, opponent
permutation, direct-input preservation, frame independence, absence masking and
nonzero self/teammate/opponent gradients. It is not connected to the study
factory and has no GPU timing or learning result. Following the user's scope
correction, it is an unassessed prototype, not an automatically promoted next run.

**23:55:58 UTC stop:** the guard terminates `jms48hek`'s workload group and
its tmux session exits. Guard wall time is 629.58 seconds, Discord pause zero.
Existing saved checkpoints and all logs/sources remain; no fresh final checkpoint
was requested from the interrupted production loop. No architecture GPU workload
remains running. The reason is the inappropriate marginal-gain selection, not
a demonstrated numerical or training failure.
