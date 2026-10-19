# Pure win/loss critic preparation and launch

Status: implemented and launched September 30, 2026 UTC (September 29 local).
The uncapped, policy-frozen critic retrain is running on training-host. The user will
later decide when its critic is ready for joint RL. No joint RL launch is part
of this task. Preserve existing work and historical runtimes/checkpoints.

## Agreed configuration

- Original v21 imitation actor and teacher; migrate observations while preserving
  initial policy behavior. Critic learns the new objective with actor/teacher frozen.
- Terminal rewards +5/-5/0 for win/loss/draw; all stock, damage, approach, ledge,
  stalling, Zelda, handoff and teammate-help shaping off. Discount exactly one.
- Full matches use eight minutes. Ordinary timeouts deterministically adjudicate;
  true simultaneous team elimination is a terminal zero-payoff draw, no bootstrap.
- Preserve practice death-entry/escape/time-limit bootstraps and deferred resets.
- Global normalized elapsed match clock. Fresh combo/edgeguard drills start with
  uniformly randomized 4–7 minutes remaining; their 30-second cut is not a match
  deadline. Captured endgames retain the source clock.
- LGL: more than 60 ledge catches by any team member forfeits a timeout; if both
  teams exceed the limit use ordinary timeout rules. Per-player normalized
  remaining allowance and exceeded flag, ordered self/teammate/opponent1/opponent2.
  Counts survive stocks and saved/captured starts. Central Dolphin input tracking.
- Teacher KL multipliers: Fox 2; Yoshi/Marth/Puff/Peach .5;
  Sheik/Falcon/Falco 1. Preserve global control and PPO safeguards; verify no
  measurable performance loss from the compiled lookup/multiply.
- 2,560 environments, rollout 80, delay 21, existing input nerfs and approved
  eight-character/17-name pairings. Combo attackers explicitly use all eight.

| Scenario | Environments | Learning/frozen defender |
| --- | ---: | ---: |
| Combo | 640 | 512/128 |
| Edgeguard 1v1 | 320 | 256/64 |
| Edgeguard 2v1 | 320 | 256/64 |
| Full 2v2 | 640 | — |
| Full 1v1 | 512 | — |
| Regular 2v1 | 128 | — |

This is 7,232 learning perspectives. Four stocks for full matches; one each for
combo, regular fresh 2v1 and 2v1 edgeguard; independent 1–4 for 1v1 edgeguard.
Use the same curriculum for critic retraining and subsequent joint RL. Check
existing sampler coverage/pathologies; do not redesign it absent concrete evidence.

## Checklist

- [x] Record scope and preserve dirty-file baselines.
- [x] Implement terminal draws and timeout LGL adjudication.
- [x] Add native clock/ledge state, persistence and observation export.
- [x] Add shared model observations and Dolphin/libmelee tracking.
- [x] Migrate imitation actor/critic inputs with zero new connections.
- [x] Add compiled character KL factors and validate alignment/performance.
- [x] Configure 2,560-environment pure-outcome critic run.
- [x] Verify reward/return/reset, rules, observations, replay/save/restore and frozen actor.
- [x] Audit sampler coverage; check production-sized memory/update time.
- [x] Stage immutable runtime, preserve/retire active edgeguard pilot when ready,
  and launch uncapped critic in named tmux with Discord priority.
- [x] Verify live updates, finite state, frozen actor/teacher, W&B and checkpoints;
  record commands/logs/results and report all meaningful deviations.

## Constraints and evidence

Local roots: `${SLIPPI_ROOT}` and
`/mnt/nvme0/projects/melee-sim-light`. Server run root:
`/mnt/nvme-data/slippi-ai`, `.venv`. Active `edgeguard-v53` pilot uses a pinned
runtime and remains isolated during local development. No competing server
workloads while it trains. New run replaces it after validation, retaining its
final checkpoint/logs. Reserve Discord GPU memory and use the priority wrapper.

Initial dirty-file archives/statuses:
`reports/triage/win_only_prep_20260929/{slippi_ai,melee_sim}_before.tar.gz` and
`*_initial_status.txt`. Do not commit or discard unrelated work.

## Decisions, hitches and deviations

- Fresh drill LGL counters start at zero: their synthetic prehistory has no
  observed ledge grabs. Randomizing the clock does not invent ledge usage.
- Details and evidence will be appended here as implementation proceeds.
- Native observation rows grow from 1,208 to 1,244 bytes; player slots grow from
  56 to 60 bytes. Source and native library must be staged together. Old trace
  galleries retain their pinned runtime. New match-state fields are naturally
  retained by native save/copy/restore; historical savestates remain versioned
  against their original match size.
- Unlimited matches use match-time sentinel -1; finite clocks retain 0–1.
- v21 uses process-set opponent pooling. Migration expands four input kernels:
  actor and critic main input projections, and each shared opponent encoder.
  All other weights are preserved; new connections are zero. The original
  teacher remains untouched.
- The first KL lookup implementation used a NumPy array as module metadata;
  NNX's cached graph rejected it during an integration test. Replaced it with a
  static tuple, compiled to the device lookup. Default all-one multipliers omit
  the lookup entirely. Re-run: 27 rules/scenario/learner tests passed.
- The first save/restore test compared a stale observation buffer without
  calling the existing `observe()` API after restore. Corrected the test; no
  simulator restore semantics were changed.
- Full-match calibration now also groups forecasts by character and match-clock
  quarter, and samples later game ages up to 450 seconds. Practice cutoffs remain
  censored from observed-return calibration, as before.

- Full native release replay gate: 512/512 cases, 4,721,700 frames, no diagnostic,
  failure or error. Native binding/observation/scenario/reward tests: 84 tests and
  108 subtests passed. Python regression suite: 108 passed; two replay-parser
  tests cannot run because the pre-existing singles/doubles fixtures are absent
  on both machines. No tests were skipped or weakened.
- KL alignment test caught the extra terminal observation (T+1): lookup now uses
  the decision frames excluding that final observation. Raw KL reporting remains
  unchanged. The delayed-action test passes.
- Migration preserves 196 unchanged parameter arrays and zero-expands four
  input kernels. Real v21 FP32/highest-precision hidden difference is at most
  7.25e-5; FP16 actor action KL mean 1.415e-6, max 1.071e-5, and critic scalar
  difference at most 0.000244. Different GEMM shapes change rounding, so this is
  numerical behavior preservation, not bit-identical FP16 inference. An initial
  hidden-activation tolerance was too strict; action distributions and scalar
  values are the acceptance criteria. Evidence: migration_verification_gpu.json.
- Four fresh reset cohorts cover all 17 allowed character/name pairs in every
  group. All 64 attacker/defender pairs occur except the two 64-environment
  frozen edgeguard groups (62/64 and 63/64 across four cohorts), consistent with
  finite sampling. No sampler rewrite. This checks reset exposure, not future
  policy-dependent episode durations. Evidence: sampler_audit.json.
- The 80-environment integration check verified the first actual critic update:
  policy, teacher and policy optimizer hashes unchanged; value changed, all
  arrays finite, policy updates zero, gamma exactly one. Production-size check
  remains pending.

- Local integration completed three updates (80 environments): all frozen hashes
  and finite-state assertions passed. Peak JAX live allocation was 3.81 GB.
  Initialization/compilation included, it took 207.7 seconds; that is not a
  production throughput estimate.
- Final focused rules/return tests: 13 passed, including completed win/draw
  calibration grouped by forecast character and clock quarter, excluding cuts.
- Retired the previous edgeguard pilot at 00:37:27 UTC September 30. Its immutable
  `retired_20260930.pkl` retains saved step 59,177; last logged step 59,214 had
  58,687 total policy updates (+8,687 beyond V53 50k). The checkpoint is the last
  periodic save, not the unsaved last 38 updates. All prior logs/numbered saves
  remain. The Discord wrapper recorded 13,126.95 active seconds, zero paused.
- Initial server startup failed because the fresh source snapshot did not yet
  contain its compiled `_controller_nerfs` extension. Built it from the pinned
  C source with `setup.py build_ext --inplace`, retained the failed log, then
  restarted the bounded check. No gameplay/model configuration changed.
- Source/native snapshot manifest verified 2,094 files on training-host. A final
  runtime manifest also records the server-built controller extension. The new
  source is isolated from Discordbot and prior experiment snapshots.

- Production-size canary passed five updates with 7,232 learning rows, four
  1,808-row microbatches, plus 256 frozen-defender rows. Frozen actor, teacher
  and policy optimizer hashes match; all state is finite, gamma one and policy
  updates zero. After compilation: 71,406 environment frames/s, 201,721 learning
  player frames/s; measured latest update 3.02 seconds. JAX peak live allocation
  13.76 GB, peak pool 25.77 GB, about 28 GB total GPU use including Discordbot.
  Whole check including startup/compilation took 151.0 seconds with no pauses.
- Real migrated v21 FP16 compiled PPO-loss benchmark, 80 decision frames × 64
  rows: baseline median 44.31 ms, character-weighted 35.87 ms, six interleaved
  trials each. No measured slowdown; timings vary and do not establish a
  speedup. A preceding tiny-network check was 5.49 vs 5.59 ms. The lookup is
  compiled and adds no model evaluation or host synchronization. These are
  loss-only checks, not claims about full PPO-training throughput. Evidence:
  kl_benchmark_full.json and kl_benchmark.json.
- Final parser review fixed a zero-count eliminated-player edge case: its
  remaining allowance is still one when the physical player is omitted from a
  libmelee frame, matching native observations. Added and passed its regression
  assertion. This local Dolphin-only correction does not affect the live native
  training snapshot; retained as a patch beside that immutable runtime for the
  next deployment. Discordbot was not redeployed.

## Live run

- W&B: W&B `1c4ao1u0`
- Run: `rl_win_only_critic_2560x80_20260930`; tmux `win-only-critic`.
- Attach: `ssh -t training-host 'tmux attach -t win-only-critic'`.
- Server log: `/mnt/nvme-data/slippi-ai/reports/triage/win_only_prep_20260929/critic.log`.
- Checkpoints: `/mnt/nvme-data/slippi-ai/experiments/jax/rl/rl_win_only_critic_2560x80_20260930/`.
- Runtime: `reports/triage/win_only_prep_20260929/runtime/`, sealed by
  `runtime_manifest.json` (2,100 source/native/launcher/checkpoint entries).
- Uncapped: no step, successful-policy-update or wall-time limit. PPO epochs,
  value burnin and policy optimizer burnin are zero. Rolling save every 120
  seconds; numbered critic save every 1,000 value updates.
- `learner.reward_halflife=60` is the inherited static schema default; the saved
  and launch-time `runtime_controls.json` explicitly overrides it with null.
  Live discount assertions and metrics verify gamma is exactly one.
- First and third live updates passed frozen-state assertions; the first
  checkpoint was saved. Joint RL remains a later decision by the user.

- At 00:45 UTC, saved-checkpoint audit passed all finite/frozen checks; all 42
  records then available were finite, critic-only and discount one. A subsequent
  read at 00:48 UTC saw 100 value updates and zero policy updates. W&B reports `running` and
  contains all six practice-scenario series; regular game exposure is in mode
  metrics. Recent measured throughput: 79,308 environment frames/s, with no
  Discord pauses. No claim about critic convergence or playing strength yet.
- Two one-off audit scripts needed corrections: an old checkpoint was first
  opened outside its source import path, and a metric checker initially treated
  nested dictionaries as a flat numeric list. Both were corrected; saved model
  state and trainer behavior were unaffected. Final evidence is in
  retired_edgeguard.json and live_verification.json.

All nine scenario groups are verified in live mode and matchmaking metrics.
Only the live critic and the existing Discordbot tmux sessions remain.

Final 00:48:48 UTC audit: 111 finite critic-only metric records, zero policy
updates; rolling checkpoint step 93 is finite with actor/teacher/policy-optimizer
hashes unchanged. Recent throughput 77,878 environment frames/s; W&B running.


## Critic guard repair and resume — September 30

The original process stopped at 04:20 UTC after 4,890 logged critic updates:
strict metric JSON serialization encountered NaN/Inf without identifying the
field. Checkpoint step 4,870 is finite and has unchanged actor/teacher/policy
optimizer hashes. User authorized critic protection and resuming from it.

Implemented a critic update guard that checks forward outputs/recurrent state,
gradients, and the proposed critic plus optimizer state. Rejected updates retain
both weights and Adam moments/counter. FP16 loss scaling backs off on rejection
and grows after sustained finite updates; its counters persist in checkpoints,
with defaults when restoring the pre-guard checkpoint. Finite forward outputs
with gradient overflow can continue after skipping the update. Nonfinite
forward outputs stop with a value diagnostic; unknown nonfinite logging fields
stop with named field paths, original metric values, learner state and trajectory
in a separate diagnostic pickle. Invalid metrics are not silently accepted.

The prior actor guard remains unchanged. The original failure's exact nonfinite
field is unknown; this is verified protection coverage, not a claimed root-cause
reproduction. Local fault injection tests cover NaN/Inf gradients, finite-gradient
Adam overflow, rejection on bad forward results, loss-scale recovery, exact
healthy-update equivalence, state restore and metric-field diagnosis. All 33
focused learner/guard/runtime-control tests passed. A test caught aliasing when
donating the entire learner graph; the value update now donates only its incoming
recurrent buffer, avoiding unrelated policy/teacher aliases. The full-size
40-update canary is running from the preserved 4,870 checkpoint.

New isolated runtime and evidence:
`reports/triage/win_only_critic_guard_20260930/`. Original runtime/logs remain
unchanged. Pre-resume latest checkpoint, metrics and calibration files are
preserved under `before_*` there. The original native library, rewards,
curriculum, optimizer settings and actor remain selected.


Full-size guard canary completed all 40 updates (4870 → 4910), with exact
actor/teacher/policy-optimizer hashes, finite state, gamma one, zero policy
updates and zero value rejections. FP16 loss scale remained 1024. Steady
throughput about 81,182 environment frames/s; value pass about .342 seconds,
comparable to the previous run. Peak live JAX memory 16.46 GB, pool 25.77 GB;
188.996 seconds wall including startup and compilation, zero Discord pauses.
This does not reproduce the original unsaved failing batch: environments and
recurrent state restart from fresh episodes.


Live resume verified at 05:14:48 UTC: 4,909 critic updates, zero policy updates,
gamma one; live forward/gradient/candidate-update finite flags all one, loss
scale 1024 and zero rejected updates. New rolling checkpoint step 4,871 is
finite, retains exact actor/teacher/policy-optimizer hashes, and contains the
new critic scaler/rejection state. W&B reports running; original history is
preserved. Tmux `win-only-critic` is active with the Discord priority wrapper.
Attach: `ssh -t training-host 'tmux attach -t win-only-critic'`.
Log: `/mnt/nvme-data/slippi-ai/reports/triage/win_only_critic_guard_20260930/critic.log`.
Evidence: `reports/triage/win_only_critic_guard_20260930/live_verification.json`.
