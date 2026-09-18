# SGU fidelity and next-step review — September 18, 2026

Scope: read-only inspection of retained sources, diagnostics and primary
references after the user rejected marginal architecture gains. No new training,
GPU evaluation, benchmark or implementation test was launched. The architecture
search remains stopped. This is not a completed independent implementation audit.

## What is established

- The current `gmlp.py`, `gmlp_kernels.py` and `networks.py` match the corresponding
  retained revised-run source files on training-host byte-for-byte. SHA256 prefixes
  are `fe7d8ad30da7`, `d6dc47234450` and `2ae7163cfd4e` respectively.
- Original v23 added a player encoder that read only the self token after two
  player-SGU blocks with nearly zero cross-player mixing. Its retained real-frame
  derivative probe measured initial opponent/self sensitivities approximately
  820/712 times weaker than the LSTM frontend. This is a concrete design concern;
  it is not an action-loss ablation proving the cause of the regression.
- The revised candidate removes that player bottleneck and preserves the
  original frame representation. The original flaw cannot alone explain the
  revised candidate's result.
- Existing tests include an independent explicit causal-sum reference and
  derivatives, reset/causality and streaming/chunk checks, and optimizer/restore
  checks. They support the implemented equations. They do not establish that
  this adaptation reproduces the reported successful custom SGU or is a strong
  architectural choice for Melee. No new arithmetic bug was established here.

## Important restrictions and incomplete evidence

The [gMLP paper](https://arxiv.org/html/2105.08050) supports channel-shared
Toeplitz mixing and near-zero gate initialization. Its Toeplitz language-model
variant mixes across the sequence length in each layer. Our causal actor uses
six 32-tap filters. Its 186-frame maximum lookback therefore requires multiple
mixing stages for distant inputs. This is a substantive adaptation, not proof
of an indexing bug or a faithful reproduction of the external Melee model.
The [timm implementation](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/mlp_mixer.py)
also supplies a concrete full-block reference for further fidelity checks.

The original v23 lag-gradient probe found very weak distant paths, including
after training. It used a small sample and a random trunk readout, so it must
not be presented as a representative action-loss or effective-memory estimate.

The revised 5k held-out comparison scored 174,080 frames following a 240-frame
warmup from actual replay starts. It primarily measures openings. The later
2.048M-frame confirmation used for Hawk has not been applied to these SGU
checkpoints. This is an evaluation gap, not evidence that SGU will improve there.

History diagnostics were already completed in the revised screen: on eight
lanes, fresh-versus-carried mean policy KL is .0001247/.0004909 for shared/
channelwise SGU. Detaching versus differentiating through the same reconstructed
prefix changes gate-projection gradients by 26.1%/34.4%. The forward predictions
are identical in the latter comparison. These results do not prove truncation
caused the loss ranking. Do not silently lengthen unrolls or change the training
gradient contract in a proposed repair.

The external approximately 24M SGU's source/configuration remain unavailable.
The approximately 11.7M candidates are custom adaptations, not reproductions.

## Recommended next work, not launched

1. Verify a complete SGU block against a separately implemented reference with
   copied weights, then trace real delayed inputs/targets and actual update
   gradients through the production learner. Separate arithmetic defects from
   architecture choices and training-contract effects.
2. Use existing checkpoints for broader shared-cohort scoring and loss breakdowns
   by controller component, action changes, mode and history intervention.
   Reuse existing LSTM checkpoints; do not train another baseline or change targets.
3. **Superseded by the correction below.** If the evidence supports SGU, prepare one substantive design addressing the
   demonstrated limitation: preserve direct information from all players and
   consider a direct long-range temporal path instead of obtaining all distant
   access through stacked short filters. Its quality and complete-update speed
   must be measured; neither is guaranteed by the SGU label.

Any future experiment must retain the user's fixed recipe and target a step
change. The rejected 3% threshold and marginal candidate promotions must not
be reused. There is currently no demonstrated architecture yielding that result.

## September 18 correction: unestablished bottlenecks

The user challenges the assumption that longer history is useful, then asks what
other bottlenecks were assumed without adequate evidence. Calling the temporal
restriction above a "demonstrated limitation" conflated a structural property
with a demonstrated accuracy constraint. The longer-range/hybrid recommendation
is withdrawn. The user's expectation that 32–64 frames suffice is a hypothesis
to assess, not a measured result; retaining six blocks with shorter filters is
one concrete sizing choice, not an established optimum.

The same distinction applies elsewhere in the architecture search. A 512-to-128
head projection and symmetric opponent pooling do compress representations, but
there is no demonstration that either discards the information needed for a
large accuracy improvement. Context-conditioned pooling did not materially help;
the wider-head test also changed trunk allocation and cannot isolate head width.
Added character-specific capacity gave only a marginal increment over plain Hawk.
SGU gradient truncation changes measured derivatives without establishing a
learning penalty. Channelwise filters improved the small matched SGU screen,
but that supports a limited design comparison, not a dominant-bottleneck claim.
Initialization and bias differences from external implementations have not been
isolated. Six-layer width-512 sizing was budget-driven, not an empirical optimum.

The original player-SGU's weak initial opponent sensitivity, tested runtimes,
cache sizes, and screened losses are measurements. Attributing the accuracy
ranking to those measurements requires further evidence. Five-thousand-update
opening-heavy screens do not establish long-run architecture limits. No dominant
cause of the model's remaining action error has been identified. No code change,
training, evaluation or benchmark accompanies this correction.

## Subsequent clarification: residual FFNs and reference initialization

The SGU's residual MLP/gating path does not include the separate residual FFN
following each LSTM in the baseline. Omitting that separate block followed the
basic gMLP allocation, not a measured Melee benefit. E-Branchformer sections 4.2
and 6.2.1 explicitly study adding separate FFNs. The current proposed structure
is three residual cgMLP-plus-FFN stages, a 32–64-frame total context, the existing
action head and training contract, and capacity allocated inside the comparison
budget. No implementation or experiment is authorized by this discussion alone.

Reference initialization must be traced through the selected recipe. ESPnet's
cgMLP code at commit `71dae73585595d0ab7e9579975c1e11acf634470` defines a 1e-6/ones
custom initializer, but the inspected LibriSpeech Branchformer recipe sets
`init: none`, bypassing the task's custom reinitialization call. Do not attribute
that hook's values to the recipe's trained models merely because it exists.
See the September 18 journal for the exact paths. Shared truncated-backpropagation
boundaries also do not establish a uniquely SGU-related training defect.
