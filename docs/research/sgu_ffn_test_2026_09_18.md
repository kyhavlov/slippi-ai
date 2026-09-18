# SGU plus residual FFN comparison — September 18, 2026

Status: **stopped by the user at 01:37:46 UTC; implementation archived**.
The intended 100k comparison was not completed. The user chose to leave
architecture experiments and tidy the working tree before returning to RL.
The original authorization and protocol below are historical, not instructions
to resume. See [retired experiments](../archive/retired_experiments.md).

## Question and design

Compare three residual causal cgMLP-plus-FFN stages against the retained
three-stage residual LSTM-plus-FFN baseline. Preserve the game encoder, controller
head design, independent LSTM critic, observations, delay, objectives, data,
effective batch, optimizer, precision, and 80-frame training contract. Wider
trunk dimensions are allocated inside approximately the existing parameter
budget; added capacity alone is not the tested claim.

Initial sizing is width 576, SGU expansion 2,016, three stages, 22 causal taps
per stage, and the existing FFN with multiplier two. This yields 63 past frames
plus the current frame, 64 in total. Full actor/critic counts and complete-update
cost must be measured before committing to the training launch. No attention,
new player encoder, controller-head change, or shared critic is included.

## Source fidelity

The temporal module follows ESPnet commit
`71dae73585595d0ab7e9579975c1e11acf634470`, `espnet2/asr/layers/cgmlp.py`, with
independent channel filters and biases. Its selected LibriSpeech recipe
`egs2/librispeech/asr1/conf/tuning/train_asr_branchformer_hop_length160_e18_linear3072.yaml`
uses `init: none`, so PyTorch Linear/Conv1d defaults actually apply: uniform
plus/minus 1/sqrt(fan-in), including their biases. The JAX port uses those
distributions, exact GELU, and LayerNorm epsilon 1e-5 with centered variance.
The ESPnet custom initialization hook is not invoked by that recipe.

Changes required for this task are causal left padding, the fixed Melee
zero-dropout setting, three stages sized for the baseline budget, and the
existing Melee residual FFN between temporal blocks. The initial game projection
and FFN initialization retain baseline conventions, including the zero FFN
output projection. These are explicit adaptations, not a complete reproduction
of a speech encoder. The extra final norm of the previous pure-SGU candidate is
absent, matching the baseline stage scaffold.

Reference tests execute the pinned ESPnet class bodies in PyTorch, copying all
weights and comparing block outputs and input/parameter gradients. Convolution
padding is changed to causal for that comparison; episode resets are modeled
as separate reference sequences. Production tests additionally cover the
64-frame receptive field, future masking, streaming/chunk equivalence,
BF16 gradients, actor/critic updates, controller sampling, and checkpoint resume.

## Fixed training and evaluation protocol

The retained long-run control is training-host
`experiments/jax/doubles_delay_21_v22_cwd/step_000100000.pkl`. Its original
recipe uses B1024/T80, LR 2e-4, cautious weight decay .001, BF16 actor, FP32
critic, a 1M-update cosine horizon, zero win-head trunk gradient, and no direct
win-head state input. These differ from the earlier 5k screen recipe. Start
the candidate from this original recipe for an eventual matched 100k comparison;
do not splice together those two recipes or retrain the retained LSTM baseline.

Validate first and time both complete learners at the same 450 W GPU setting.
The intended learning test is one candidate through 100k updates with the
original production training/evaluation cadence. Primary comparison will use
frozen weights and shared held-out replay trajectories, starting from real replay
boundaries, including the retained independent 2.048M-frame confirmation cohort.
Report character/mode breakdowns, replay-cluster uncertainty and standalone
complete-update timing. Assess strength only if separately measured; replay
action loss does not establish gameplay improvement.

The existing multiworker loader can assign replay lanes nondeterministically.
Preserve it and report that limitation; equal seeds and sampling settings do not
prove identical training minibatches. Reuse immutable baseline checkpoints.
Any numerical failure, severe regression or practical execution problem must be
diagnosed and recorded before changing this protocol. Marginal gains do not
satisfy the user's step-change objective.

## Artifacts and initial validation

Local and server study suffix: `reports/triage/sgu_ffn_20260918/`.
training-host root: `/mnt/nvme-data/slippi-ai/`; environment: its `.venv`.
The source snapshot includes the existing working-tree changes. Main application
code is not modified by the candidate; its constructor is registered by the
isolated `candidate.py` module. An isolated CPU PyTorch 2.6.0 reference install
lives under `reference/deps`; production dependencies are unchanged.

The first CPU attempt passed the copied-weight reference and integration checks,
but two network checks failed because the test accessed `_net` instead of the
existing FFWWrapper's `_module`. The harness is corrected; original log retained
as `cpu_tests.log`. It took 35.78 guard seconds with zero Discord pause. This was
not a production-network failure. Remaining results will be appended here.

## Validation and launch

Six CPU tests passed in 38.99 seconds; nine GPU tests passed in 114.11 seconds,
including the actual pinned ESPnet block and gradients, reset/streaming behavior,
production precision, filter kernels, optimizer updates and checkpoint resume.
Actor parameters are 11,645,730 versus LSTM's 11,626,930 (+0.162%); the
independent critic has 4,708,513 parameters in both. The allocated combined
initial state is 128.03 MiB versus 10 MiB for LSTM. This allocation measurement
is not total GPU memory or a serving-memory estimate.

At 450 W, cached complete actor-plus-critic updates averaged 118.57 ms for
SGU+FFN versus 108.95 ms for LSTM (+8.82%). An equivalent split input projection
was slower at 121.13 ms, so the previously validated full projection is retained.
All validation/benchmark guards reported zero Discord pause time. These timings
exclude the loader; a sustained ABBA comparison with real input loading is queued.

Frozen source manifest: `frozen_sources.json`; candidate SHA-256:
`d2e3dcc1f769523ec7a168c478685294951d7d4cf62f26f4caf07548943ad074`.
The `pipeline.py` stages are fresh 100k training, frozen paired evaluation,
trained-checkpoint/streaming qualification, and sustained ABBA timing. Each
workload runs through its own Discord-priority guard and visible tee log in
tmux `sgu-ffn-test`, with remain-on-exit disabled.

The first launch, W&B `asxya7tm`, failed before its first update: the launcher
omitted the pinned simulator reward dependency used by the earlier study.
The installed wrapper rejected `offstage_teammate_hit_bonus`. The failed run,
config and logs are retained under `startup_failure_asxya7tm/` (104.35 seconds,
zero Discord pause). The corrected launcher selects the existing immutable
`combo_practice_20260915/native-source` Python package and native library.
No installed dependency or reward equation was changed. A CPU preflight checks
exact equality with 20 retained batches, including 4,271 nonzero rewards whose
parity with the original v22 reward library was previously verified. It also
checks the confirmation cohort's config, names, observation, delay and start
boundaries. The fresh retry retains the same candidate and training sources. W&B
`hxe59duu` starts at 01:18 UTC, completes its 200-batch initial evaluation,
and saves its first successful update (46.36 seconds including compilation).
A 30-minute task follow-up, `finish-sgu-plus-ffn-comparison`, was activated to
finish the assessment and report, quiet on healthy unchanged progress.

At the user's request, the run was stopped through its verified Discord-priority
supervisor at 01:37:46 UTC. The last logged update was 6,962; the 5k in-run
evaluation had action NLL 1.069971. This is not a completed paired comparison
against the original-recipe LSTM, and does not establish a long-run ranking.
The guard records 1,151.54 seconds wall/active time and zero Discord pause.
The pipeline exited before all post-training evaluation/qualification/timing
stages; `pipeline_status.json` records `stopped_by_user` and retains exit143.
Logs, checkpoints and frozen sources remain. The tmux session is gone, and
`finish-sgu-plus-ffn-comparison` is paused. No further work is queued.
The preserved `best.pkl` is at step 5,000 and `latest.pkl` at step 4,528;
the stop signal did not write another checkpoint.

The maintained SGU modules and experiment-only IL microbatch changes have been
removed after creating and verifying the recovery archive. Existing research
notes remain in place. Baseline LSTM/IL and RL unit validation passes 23 tests.

## New external evidence during startup

The user supplied the claimant's pinned Melee implementation and a correction
to his earlier conclusions. It includes tiny attention and a SwiGLU FFN and is
not the pure cgMLP tested here. His FP32 LSTM comparison is unfinished, and his
optimized LSTM beats SGU's reported large-batch serving latency. This run remains
a test of our agreed short-context cgMLP+FFN under the existing BF16 recipe;
it is not a reproduction of his model or an architecture ranking independent
of precision. See the [code and evidence review](keith_sgu_review_2026_09_18.md).
