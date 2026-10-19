# Shared-critic experiment K — October 8, 2026

Status: abandoned by user on October9 after3,000 completed joint updates and
observed severe gameplay regression. Automation paused; prepared evaluations
cancelled. Shared-critic implementation removed from the active repository;
immutable runtime,checkpoints,logs and this historical record retained.

## Fixed scientific settings

Start from E's original pre-RL imitation actor, with its exact teacher, simulator,
name/character selection and controller execution. Use E's 2,304 environments,
80-frame rollouts, 21-frame delay and 7,488 learner perspectives. Curriculum is
1,152 doubles, 576 self combo and 576 frozen-defender combo. Reward half-life120s,
ordinary terminal reward±5, immediate combo stock/KO incentive+1, no damage or
other shaping. E's Adam LR1e-5, PGweight3, teacher KL.01 and character multipliers,
PPO log-ratio clipping.01, actor-KL coefficient.3, one epoch, entropy0 and reverse
KL0 remain. First joint run capped at3,000 accepted optimizer updates, retaining
250/500/1k/2k/3k checkpoints. Global batch remains fixed when microbatch fit is tuned.

## Shared computation and correctness

Two scalar linear heads on the existing1536x3 policy trunk predict ordinary game
return and the extra practice return. They add3,074 parameters. The practice
output is gated off at cuts and outside practice; ordinary value bootstraps at
artificial cuts. Actual terminals stop both components and retain incoming reward.
Both head losses have separate targets. The new runtime owns one trainable trunk
and one joint Adam optimizer, with no separate critic network/recurrent state.

Values are predicted before action sampling, on observation/decision time, using
the actor's recurrent history of already-issued inputs. Return targets stay on
the physical reward clock. Policy advantages are the sum of component return
residuals at decision time, multiplied by gamma^(-21) to preserve E's delayed
reward scale. Leading rewards depend on previously queued inputs and can add
variance. Reading a shared baseline21frames later would leak the chosen input
through the recurrent state and can cancel its policy gradient; a focused test
must prevent that. This changes the baseline/advantage estimator, not the rewards.

Rollout emits two scalar forecasts per decision; a non-mutating endpoint step
provides the final bootstrap. One shared training unroll covers80 value steps;
PPO retains E's59 eligible decisions and its current loss masks/normalization.
One combined backward pass accumulates both objectives. The teacher forward and
existing post-update policy-KL check remain. Full80-step backprop through the large
trunk may outweigh removing E's small critic; throughput is unmeasured until the
matched benchmark. No reduced training work will be described as a sharing gain.

## Calibration and joint transition

Initial head-only calibration uses a frozen actor and E's curriculum. Existing
E critic component predictions may provide one-time initialization labels; they
are not treated as ground truth. Check independent all-outcome completed returns:
full games for ordinary values, all completed combos for practice values. Start
with256 head updates, assess128/256 and extend only if continued progress warrants.
Head-only plateau does not rule out learning new features during shared training.

Joint training starts with fresh Adam state and a proposed value-to-trunk gradient
scale ramp from0 to.1 over256 accepted joint updates. Value heads receive full
loss gradients. The preflight must assess this provisional scale using actual
post-update KL and value improvement before locking the experiment. Preserve E's
KL settings; PPO clipping does not itself constrain value-driven policy changes.

## Files and workflow

Local repository: `${SLIPPI_ROOT}`.
Server repository: `/mnt/nvme-data/slippi-ai` on `training-host`, using `.venv`.
Task artifacts: `reports/triage/shared_critic_k_20261008/` on both hosts.
`workflow_status.json` is the phase/duplicate-launch authority. Before edits,
targeted copies and SHA256 hashes of existing dirty files were saved in `before/`
and `before.json`. Do not revert unrelated work.

Native runtime is E's pinned `reports/triage/win_only_joint_prep_20260930/native`.
All server workloads must use Discord priority, disabled JAX preallocation,
named tmux and visible tee logs. Do not add workloads while a learner is active.
Retain logs and remove completed task sessions. The monitor checks every30minutes;
early startup/calibration checks are also performed interactively.

## Worklog

- Implementation: shared value heads, observation-time rollout forecasts and
  endpoint carry, joint learner, head-only calibration path and practice-return
  calibration logger added. Validation ongoing.
- First unit passes verify delayed-action credit, component cutoff returns,
  gradient scaling and recurrent replay. A synthetic outcome fixture was fixed.
- An existing native reward test failed under the workstation's default native
  runtime; rerunning with E's pinned Python/native pair before interpretation.

- E-paired regression suite: 43 tests passed. Shared tests expanded to cover
  autoregressive sampling (9 focused tests pass). Real checkpoint FP16 graft
  preserves every action logit, sampled component and recurrent carry exactly
  across resets; actor parameter hash matches E. Fixed legacy unpacking in
  both controller heads after adding scalar value metadata. Native canary
  launched in `shared-k-canary`, with Discord priority; joint K not yet launched.

## Stage commands and transition gates

Use `bash /mnt/nvme-data/slippi-ai/reports/triage/shared_critic_k_20261008/run_stage.sh STAGE`
inside a named `shared-k-STAGE` tmux session. The wrapper activates the pinned
source/native runtime, guards Discord priority, and tees to `STAGE.log`.
The launcher refuses to overwrite an experiment directory. Preserve failed
attempts under an explicit attempt suffix before retrying a corrected preflight.

1. `prepare`: exact E actor graft plus FP16 logits/samples/carry equality.
2. `canary_calibration`, then `canary_joint`: 96 environments, four updates;
   disposable nonzero heads expose native timing/gradient errors immediately.
   Verify replay and endpoint errors, head changes, frozen actor for calibration,
   unchanged teacher, finite state, and one joint optimizer. Original K seed
   remains zero-headed. Initial no-reward rollouts can legitimately have zero
   head gradients; the first zero-seed assertion was corrected for that reason.
3. `benchmark`, then `baseline`: separate sequential 16-update full E-sized
   runs, 2496 microbatch initially, same global batch and policy/KL cadence.
   Compare steady per-update timings and physical frames/s, memory and Discord
   pauses. If capacity requires a smaller microbatch, preserve 7488 global
   perspectives and record it; benchmark both configurations equivalently.
4. `calibration`: 256 head-only updates; inspect losses and completed-return
   calibration at128/256, confirm actor/teacher hashes, head-only optimizer count.
5. `prepare_joint`: preserve only calibrated policy parameters in a fresh seed;
   step and joint Adam state reset. `holdout` runs512 rollouts from a different
   environment seed with all model parameters fixed and no optimizer updates,
   recording ordinary/practice forecast accuracy including failed combos.
6. `pilot`: 16 full-batch joint updates from the calibrated seed. The first
   rollout runs a bounded312-perspective gradient norm/cosine probe (two extra
   backwards, outside production timing) at value scale1, reports its predicted
   .1-scaled ratio, then uses the planned256-update ramp. Inspect actual KL and
   rejection/finite checks before accepting the scale. Pilot weights are discarded.
7. `joint`: fresh Adam from the same calibrated seed, max3000 accepted policy
   updates, standard1000-update saves plus250/500. Inspect early health and
   retained checkpoints; then batch the fixed-hold assessment across checkpoints.

Do not promote to another stage merely because a process exited: require its
`completed.json`, inspect verification/metrics and pause logs, then update
`workflow_status.json` and the experiment journal. `holdout` and `pilot` are
prepared orchestration and still require runtime verification when reached.

- Native nonzero-head alignment at96 environments: step-by-step FP16 replay
  matches all stored predictions exactly (max error0). The full time-batched
  training unroll differs numerically (mean absolute error7.94e-5, max.01285
  on random canary heads with max output.194); this distinction also occurs
  before any parameter update. Use step replay for the clock invariant rather
  than mistaking time-batched FP16 arithmetic for a temporal shift. The
  independently compiled one-step endpoint differs by.000153 from step replay.
  Earlier zero-head checks could not detect this distinction.

- First nonzero native head update: finite, actor and teacher preserved, head
  parameters changed, policy optimizer0/head optimizer1. Fixed shared metric
  compatibility (`uev`, next loss scale). Corrected snapshot construction to
  remove the generated source before rebuilding: new-file patch hunks had
  appended duplicate definitions, allowing older definitions to shadow fixes.
  The builder now asserts that new modules/tests exactly match canonical files.
  Rerunning the complete E-paired suite and native canary from the clean snapshot.

- Clean source regression:46 tests pass, plus3 updated batched-policy tests.
  Head-only native canary completed4 updates with exact decision-value replay
  on rollouts0/1/3; endpoint errors<=.000184. Actor/teacher unchanged, heads
  changed, policy updates0/head updates4; finite state, no Discord pauses.
  Joint native canary launched in `shared-k-canary-joint`.

- Joint native canary completed4 policy updates with one joint optimizer;
  actor and heads changed, teacher unchanged, all finite, no rejected updates
  or Discord pauses. Step-replayed values remain exact after policy updates.
  Mean post-update actor KL was1.23e-4 on the first update and2.28e-5 in the
  final logging window. These disposable96-env results validate wiring only.
  Full2304x80 benchmark launched at microbatch2496, keeping7488 perspectives.

- Full shared benchmark completed16 accepted updates at2496 microbatch:
  median warm update4.646s (rollout plus learner; compilation/logging/saves
  excluded from that median), about39.7k physical frames/s. Total guarded
  process wall time349.7s including startup/compilation/saves, no pauses.
  JAX peak live allocation60.01GB, allocator pool76.48GB; Discord retained
  about6.85GiB and total observed GPU allocation was80.5GiB of97.9GiB.
  E control benchmark is running sequentially; no speedup claim yet.
- Gradient-probe orchestration passes a tiny-model CPU smoke test; its real
  calibrated-model measurement is deferred to the pilot. Main stage launchers
  now support explicit `--resume` for calibration/joint checkpoints, preserving
  the original teacher, Adam state, W&B run, controls, and update cap. Early
  checkpoints are named by accepted policy updates and written atomically.

## Matched benchmark and full calibration launch — October9 UTC

Both sequential2304x80 benchmarks completed16 accepted updates with global
batch7488 and microbatch2496, fixed E scientific settings, all training work
and the post-update KL pass retained. No Discord pauses or rejected updates.

| Measurement | Shared K | Separate-critic E |
| --- | ---: | ---: |
| Median warm rollout + learner update |4.646s|4.269s|
| Physical frames/s from that median |39,675|43,177|
| Peak live JAX allocation |60.01GB|44.90GB|
| Entire process, including compilation and saves |349.7s|141.8s|

K is8.8% slower per warm update than E's small9.26M critic. This is not a
comparison against a second1536x3 critic; no speedup over E is claimed. Entire
process timing includes a much larger first compilation for the new K path;
it should not be interpreted as steady training speed. Logged warm whole-loop
windows, including reporting overhead, were roughly39k versus42k physical
frames/s. Raw comparison: `benchmark_comparison.json` and `remote/*/metrics.jsonl`.
Prediction/playing-strength advantages remain unassessed at this stage.

Full256-update frozen-actor head calibration launched in `shared-k-calibration`
at03:00UTC. W&B: W&B `8l882jsb`.
Artifacts/checkpoints: `reports/triage/shared_critic_k_20261008/calibration/`.
The monitor is active every30minutes and explicitly posts a summary every wake.
Next:128/256 checks, prepare the fresh joint seed, fixed-policy holdout, gradient
probe/pilot review, then the capped3k policy run. `workflow_status.json` records
that the interactive implementation work is complete and monitoring may advance
validated stages once the current process exits successfully.

- Calibration startup verified at16 accepted head updates: policy optimizer0,
  actor/teacher hashes unchanged, heads changed, all state finite. Warm
  rollout/learner time3.30s/update; recent whole-loop throughput about54k
  physical frames/s. No Discord pauses. Calibration remains active toward256.

## Head calibration completed; quality remains weak

All256 head updates completed, policy updates0, actor/teacher hashes unchanged,
finite state and zero rejected updates/Discord pauses.47,185,920 physical frames;
17.18 minutes including compilation/saves, median warm update3.384s.

Completed practice outcomes include failures at artificial cuts. Forecasts made
after update200 at attempt age0 had MSE.08162 vs zero.08372 for self practice
(62,079 perspective forecasts,2.50% lower), and.08201 vs.08501 for frozen-defender
practice (41,576 forecasts,3.54% lower). Earlier windows show modest improvement,
not a strong critic. Ordinary full-game start forecasts made during updates100–199
have MSE4.48876 vs zero4.48905 (820 perspective forecasts): essentially no skill.
Forecasts at game age7200 made after update200 improve MSE by only.9% (540).
These are online forecasts from changing heads, overlapping/correlated player
perspectives, not independent final-checkpoint holdout accuracy. Bootstrap UEV
fell from about1 to.885 but does not override the completed-return evidence.

The final calibrated seed preparation and512-rollout fixed-policy holdout were
launched sequentially in `shared-k-holdout`. Neither actor nor heads train during
holdout. Review that evidence before extending calibration or proceeding to pilot;
do not claim calibration converged or judge shared-trunk capacity from frozen
feature readout alone. Aggregate evidence: `calibration_summary.json`.

## Approved revision: keep calibrated heads; joint learning uses59 steps

User explicitly authorized retaining the completed256-update head-only run and
switching to59 shared training steps before joint RL. Weak short frozen-head
accuracy is not evidence against shared representation learning; do not extend
head-only training simply to require good accuracy before allowing adaptation.

Implemented: head-only calibration still trains80 states. Joint loss now unrolls
the policy trunk once for59 states, trains both value heads on that prefix, and
normalizes value loss over those59 states. Full80 rewards and the physical-time
endpoint bootstrap still construct targets/advantages; no reward is dropped.
The last21 states receive no direct value loss that update (26.25% fewer value
examples), so this is an explicitly approved coverage change, not a pure
same-work performance optimization. PPO exposure/reward/delay settings unchanged.
Ten focused tests pass, including actual unroll length/count, unchanged loss
when only omitted target rows change, and preserved prefix learning from late
rewards. Earlier80-step benchmark numbers do not describe the revised version.

The revised immutable server runtime is `TASK/joint59/source` with its own
`source_manifest.json`; original `TASK/source` and the active holdout are retained.
After the holdout exits, invoke sequential named tmux workloads with:
`bash /mnt/nvme-data/slippi-ai/reports/triage/shared_critic_k_20261008/joint59/run_stage.sh STAGE`
Stages: `canary_joint` (96env,4updates), `benchmark` (full batch,16updates),
`pilot` (16updates plus gradient probe), then `joint` (3000accepted updates).
All stages start from unchanged `TASK/joint_initial.pkl`, already prepared from
`calibration/value_000256.pkl`. Canary uses the actual calibrated heads, not
random replacements. Fresh joint Adam; α ramp0→.1/256 retained.

Revised stage artifacts/logs live under `TASK/joint59/STAGE`; `joint` checkpoints
live in `/mnt/nvme-data/slippi-ai/experiments/jax/rl/rl_shared_critic_K_joint59_20261008`.
The revised W&B metadata is `TASK/joint59/joint_wandb.json`. Inspect actual phase
costs and new practice-calibration logging overhead before attributing every
speed difference to architecture; existing phase timers are asynchronous and
not a synchronized GPU profile. No additional server workload alongside holdout.

## October9,03:56UTC — holdout complete;59-state native validation started

Frozen holdout completed512 rollouts, zero policy/value optimizer updates,
unchanged actor/teacher/heads, finite state and no Discord pauses. Process wall
26.08min; median warm rollout/learner2.781s. Independent-seed practice-start MSE
improves over zero by2.59% (self,583,437 perspective forecasts) /3.46% (frozen,
389,358). Full-game opening MSE3.10084 vs zero3.08991 (14,140 forecasts), essentially
zero-level. These are correlated player forecasts, not independent game counts.
The frozen-head result is recorded without extending warmup or blocking trunk
adaptation. `holdout_summary.json` retains all age aggregates.

Started the revised native canary in `shared-k59-canary`, from the preserved
calibrated seed and isolated59-state source. Next: full-batch benchmark and
pilot/gradient probe, then fresh main joint training if correctness/health pass.

- Revised59-state native canary completed4 accepted joint updates with exact
  step-replayed forecasts on rollouts0/1/3, endpoint discrepancy<=.000367,
  finite state, actor/heads updated, teacher unchanged and no pauses/rejections.
  First post-update mean actor KL.000104, final interval.0000176.
  Started full-batch59-state benchmark in `shared-k59-benchmark`.

- Revised full-batch benchmark completed16 accepted updates: median4.194s
  versus80-state K4.646s and E4.269s; roughly1.75% faster than the E pipeline,
  with the explicitly reduced value coverage. Training phase approximately1.22s
  versus80-state1.70s. Peak live allocation46.49GB (80-state60.01GB, E44.90GB).
  Finite state, teacher unchanged, no pauses/rejections. Entire process214.06s.
- Pilot launched in `shared-k59-pilot`. One additional same-math candidate:
  JIT the existing FP32 return function as a single operation rather than
  dispatching its array operations separately. Ten focused tests still pass;
  pilot also compares real-trajectory targets against the original eager function.
  The pre-change59-state source and manifest are retained as
  `joint59/source_unfused_returns` / `source_manifest_unfused_returns.json`.
  Keep this optimization only after equivalence and runtime evidence pass.

## October9 — pilot passed; main59-step joint run launched

The pilot completed16 accepted updates, finite state, teacher unchanged and
no rejections/pauses. Its first attempt stopped before an update because the
312-perspective diagnostic accidentally called the2496-microbatch teacher wrapper;
the diagnostic now uses a direct teacher forward for its own312-row batch.
No scientific settings were changed for that fix.

Gradient probe: policy trunk norm.0968295, value trunk norm.0399775, cosine.00801.
Atα=.1 the value gradient is4.13% of the policy gradient norm on this one sampled
batch. Retain the conservative0→.1 ramp over256 accepted updates; monitor actual
KL and later value learning rather than generalizing this one-batch ratio.

Compiled return construction matched original FP32 targets exactly on the native
probe. More strongly, every serialized learner metric for all16 pilot updates
exactly matches the unfused59-state benchmark, from the same calibrated seed.
The optimization is retained: median warm update4.0813s versus4.1941s before it,
4.6457s for80-state K and4.2689s for E. About45,162 physical frames/s from the
rollout+learner median; logged whole-loop windows around44–45k. Final pipeline
is4.40% faster than E in this short measurement, combining approved lower value
coverage with same-math target compilation. Peak live allocation46.57GB;
Discord reserve retained. Pilot process168.03s includes diagnostic/compilation.

Main run launched in `shared-k59-joint`, restoring the original calibrated seed
with fresh Adam,59 policy/value training states,80-frame reward targets and the
unchanged E reward/curriculum/KL settings. Directory:
`/mnt/nvme-data/slippi-ai/experiments/jax/rl/rl_shared_critic_K_joint59_20261008`.
Cap3,000 accepted updates; retain250/500/1k/2k/3k plus rolling latest.
Comparison artifacts: `benchmark59_comparison.json`,
`remote/joint59/pilot/gradient_probe.json`, and per-update metrics.

- Main startup verified: finite accepted updates, actor/heads changing and
  teacher unchanged. W&B `2ihudk5k`.
  Monitor switched to30-minute checks with a summary every wake.

## October9,04:46UTC monitor — joint run continues

Observed463 updates in the fetched evidence,493 at the final live check.
No rejected updates or Discord pauses;250 checkpoint present,500 approaching.
Last full parameter-hash check at256 was finite with teacher unchanged.
Value-to-trunk scale reached.1 at256 and stays there. Recent whole-loop median
4.194s, about43.9k physical frames/s. Latest live mean actor KL5.43e-6;
teacher KL.0476, below its earlier peak.1325. No intervention warranted.

Online practice comparison (updates0–99 versus350–462): frozen-defender KO
8.77%→8.89%, added damage8.33→9.13; self-play KO9.07%→7.71%, added damage
8.67→9.78. Later counts46,538 frozen and43,673 self attempts. Character and
starting-percent slices retained in `monitor_20261009_0446.json`. These changing
on-policy matchups do not establish strength or isolate attacker/defender gains.

Bootstrap UEV is around.26–.29, down from.89 near startup, but completed-return
accuracy is uneven. Forecast cohort300 full-game opening MSE4.9229 vs zero4.7234
(n420), while practice cohort400 age0 improves over zero by.8% self/6.9% frozen.
Near-ending practice forecasts improve much more than opening forecasts. Keep
learning and compare retained checkpoints; do not infer strength from these losses.

-04:49:27UTC:500 accepted updates verified finite, teacher unchanged; both
  `policy_000250.pkl` and `policy_000500.pkl` retained. Continue unchanged.


## October 9 UTC — teacher-KL and entropy diagnostic through update 662

User requested investigation of the unusual KL curve. K's post-update teacher KL
peaks at .13248 at logged step260 (accepted update261), then falls to about.042
before settling around.052. E at comparable age is around.034 and lacks this
transient. Base teacher-KL coefficient stays.01; no runtime intervention or
optimizer reset explains the peak. The value-to-trunk ramp reaches.1 at256,
which is temporally nearby but does not establish causation.

The stronger concern is controller entropy: K averages.0642 over logged
steps150–199 (minimum.05868 at179), compared with E.7801, then rebounds to
roughly.8 and settles near.526 by662. Correcting K's masked mean by valid fraction
still gives.0719 in that trough, so ordinary masking dilution cannot explain it.
These are changing on-policy states; absent teacher-entropy or fixed-input
measurements, this does not establish global action-distribution collapse.
K ordinary-value mean simultaneously rises from.19 to about2.0 and falls back
to.21. Shared representation/value/visitation feedback is a hypothesis, not a
proven cause. K also changes advantage timing and initialization versus E.

Practice results use attempt-weighted interval records in practice_metrics.jsonl,
not repeated cumulative actor snapshots. Over550–649, K frozen/self KO rates
are15.00%/13.33% versus E19.01%/16.21%; added damage7.82/8.17 versus14.18/13.07.
K denominators36,564/33,389, E32,194/33,712. These are online, unpaired aggregate
comparisons and changing start/character visitation can contribute. During
K125–199, frozen-defender added damage fell to5.45, versus8.33 over0–99; recent
KO recovery is real in these interval aggregates but does not establish strength.

All662 logged updates accepted; zero rejections. Mean per-update actor KL
peaked at1.10e-4 and is now3.99e-6. Finite update health therefore coexists with
a substantial learning transient. Earlier 'healthy' status meant numerical and
operational health, and was too broad as an interpretation of learning quality.
Leave the authorized3k run unchanged; assess retained checkpoints and revisit
if the low-entropy phase recurs. No additional server workload launched.
Plot: reports/triage/shared_critic_k_20261008/teacher_kl_diagnostic_20261009.png.


## October9,05:41UTC monitor — 1,233 accepted joint updates

Through1,233 logged updates all learner metrics finite, policy/value optimizer
counts match iterations, zero rejected updates or Discord pauses. Parameter
verification at1,000 confirms actor/heads changing and frozen teacher preserved;
250/500/1,000 checkpoints retained. Only training and Discordbot tmux sessions
active. Recent whole-loop median about4.193s,43,960 physical frames/s.

The sharp early transient has not repeated. Entropy was approximately.52 over
650–999, then gradually declined to.414 by1,233; teacher KL now.0625, reverse
KL.1241, mean post-update actor KL3.45e-6. Ordinary-value mean.295. This remains
a learning-quality watch item despite numerical health; no configuration change.

Attempt-weighted practice intervals1,000–1,199: K frozen/self KO18.41%/14.02%
(n73,085/65,767), versus E21.06%/16.96% (n65,086/69,169). K added damage6.96/7.08
versus E15.48/14.02. K aggregate KO16.33% vs E18.95%; all eight character slices
trail E in this online window. Start-percent and character slices retained in
`monitor_20261009_0541.json`. These are unpaired changing-state comparisons,
not fixed-input or league strength evaluations; do not read lower damage alone
as worse performance without KO/starting-state context.

All-outcome practice-head forecasts from cohort1,000 at age0: self MSE.14066
vs zero.16190 (13.1% improvement,n99,885 perspective forecasts); frozen.13370
vs.18405 (27.4%,n73,684). Bias+.0108/-.0192. Full-game opening cohort1,000 has
only84 completed forecasts,MSE1.573 vs zero1.336; too immature and completion-
selected for a strength or stable calibration conclusion. Ordinary combo return
forecasts remain KO/terminal-selected and must not substitute for all-outcome
practice accuracy. Continue unchanged toward3k and the authorized batched
checkpoint assessment. Next retained checkpoint2k.


## October9,06:13UTC monitor — second entropy transient, 1,674 updates

All1,674 logged updates accepted and all learner metrics finite, no rejected
updates or Discord pauses. Whole-loop median4.186s (~44.0k physical frames/s).
250/500/1k retained; latest full parameter verification remains1k. Main and
Discordbot are the only tmux sessions. Continue toward2k checkpoint and3k cap.

A second entropy trough occurred at accepted update1,332: entropy.11897,
teacher KL.09007, reverse KL.39891, mean update KL1.53e-5. Entropy recovered
to roughly.40 over1,450–1,599 and latest.375; teacher KL.0694, reverse.1429,
update KL4.04e-6. E entropy stays near.65–.66 in this period. This supersedes
any interpretation of the earlier event as necessarily a one-time startup
adjustment. Shared optimization/state-visitation dynamics remain hypotheses;
there is no fixed-state measurement identifying the cause. Ordinary-value mean
swings.38→.11→.3 during this event, without the first event's2.0 overshoot.

Practice KO did not collapse with entropy: pooled KO16.33% in both1,200–1,299
and1,300–1,399, then17.26% at1,400–1,499. Pooled added damage6.77→6.43→6.76.
For1,400–1,599,K frozen/self KO19.45%/14.58% (n70,404/62,805), vs E22.52%/17.99%
(n64,292/68,207). Added damageK6.67/6.82 vs E15.98/14.57. Online unpaired
comparisons remain below E; outcome stability and recovery do not establish
retained skill diversity. Character/percent slices saved in monitor artifact.

All-outcome practice forecasts,cohort1,400 age0: self MSE.13885 vs zero.16806
(17.4% gain,n95,391),frozen.13724 vs.19831 (30.8%,n71,360),bias+.0227/-.0207.
Full-game age0 cohort1,400: only236 completed forecasts,MSE1.613 vs1.392 zero;
completion-selected and not mature. Ordinary combo forecasts remain success-
selected. No additional workload or training-setting change. Retain current
capped comparison because this dip recovered without simultaneous KO/numerical
failure; recurrent instability warrants examination after training, not an
assumption that a longer stabilization period resolves it. Raw summary:
`reports/triage/shared_critic_k_20261008/monitor_20261009_0613.json`.


## October9,06:46UTC monitor — 2k checkpoint retained, 2,124 updates

All2,124 logged updates accepted and all learner metrics finite; zero rejections
or Discord pauses. Full2k parameter verification confirms finite state, actor/
heads changing and frozen teacher preserved.250/500/1k/2k retained. Whole-loop
median4.1904s (~44.0k physical frames/s); only learner and Discordbot sessions.
FP16 loss scale increased automatically1024→2048 after sustained finite steps,
consistent with the configured scaler; no manual settings changed.

No new sharp entropy dip since the second recovery. Hundred-update means for
1,600/1,700/1,800/1,900/2,000 starts are.374/.391/.391/.407/.376 (recent minima
at least.355). Latest entropy.3734,teacher KL.0731,reverse KL.1558,mean update
KL4.59e-6,ordinary-value mean.232,bootstrap UEV.156. Continue to watch retention;
stability here does not erase the earlier transients or establish strength.

Practice1,800–1,999: K frozen/self KO20.84%/14.94% (n69,749/61,634),versus
E23.51%/18.81% (n61,790/65,427). Added damageK6.47/6.46 vs E16.56/15.15.
Pooled K KO18.07% vs E21.09%. Online unpaired aggregate comparisons remain
below E despite gradual KO improvement; start-percent/character slices saved.

All-outcome practice forecasts cohort1,800 age0: self MSE.13039 vs zero.16653
(21.7% gain,n91,014),frozen.12858 vs.20251 (36.5%,n68,924),bias+.0262/-.0264.
Full-game opening cohort1,800 has1,012 completed forecasts,MSE1.313 vs zero1.059,
bias-.339; still weak and completion-selected. Do not substitute KO-selected
ordinary combo returns for all-outcome prediction accuracy. Continue unchanged
to3k cap, then one batched fixed-hold assessment using compatible E/control
results. Evidence: `monitor_20261009_0646.json`.


## October9 — user flags damage collapse; imitation comparison added

User interprets the severe added-damage deficit as possible loss of broad team
combo ability hidden by easy KO setups (e.g. holds into Puff Rest), and questions
whether K beats imitation. Treat this as a serious behavior concern, not a
minor caveat to rising KO rate. No direct doubles win-rate evidence for K exists.

Read-only analysis of the completed frozen-policy holdout supplies a real
original-imitation baseline. Holdout updates50–499: pooled added damage8.742,
KO7.57%,n341,682; frozen-defender subgroup8.743 damage/7.60% KO,n170,920.
K1,800–1,999: pooled damage6.462,KO18.07%; frozen subgroup6.465/20.84%.
Both training scenario types use the same imitation actor in the holdout;
post-warmup windows and identical scenario design, but not paired trajectories.

By defender starting percent,pooled imitation vs K added damage:
0%:7.727→4.526 (41.4% lower),1–25%:8.509→5.527 (35.0% lower),
26–50%:9.349→6.321,51–75%:9.182→6.659. At0%,KO only.29%→.53%;at1–25%,
.73%→2.50%. Earlier successful endings cannot plausibly explain the whole
low-percent damage deficit. Each row pools over defender characters; role
mix/state-visitation confounds remain. All eight defender-character damage
aggregates also trail E markedly. Character labels in these summaries are
DEFENDER characters, not the attacker; do not mislabel them.

Additional frozen-defender matchup summaries (cumulative K through retrieval,
not the recent2k window): Puff-containing attacker teams represent23.4% of
attempts but45.9% of KOs. They average31.5% KO/8.83 damage, versus11.4% KO/6.70
without Puff. Imitation holdout equivalents11.5%/8.54 with Puff and6.36%/8.80
without. This supports concentration in Puff-containing teams, but does not
identify Rest or hold-to-Rest sequences; action traces are needed for that.

Post-training assessment now also needs a direct doubles answer. After trainer
exit, compare immutable K2k and K3k against the exact original imitation actor,
128 games per matchup with balanced team assignments, both matchups batched in
ONE inference process. Use persistent checkpoint league artifacts and identical
native/controller/character/name protocol; preserve games, hashes, and uncertainty.
The existing fixed Marth/Peach/Fox hold fixture remains useful but cannot answer
broad strength or Puff specialization. No additional workload launched alongside
training, no automatic training or KL changes. A weaker-than-imitation result is
currently unassessed, not established by damage alone.


## October9,07:26UTC monitor — likely unsuccessful K, assessments prepared

User emphasizes that the joint pattern of markedly lower damage, lower KO rates
and entropy disturbances already strongly favors K being weaker than E at the
same training age. Agreed: frame this as a likely unsuccessful configuration;
remaining evaluation should quantify the regression and test imitation, not
present success versus failure as equally likely. This does not reject shared
critics generally. No request to stop the3k capped run or cancel assessment.

Latest fetched2,679 accepted updates,zero rejected updates/Discord pauses,
whole-loop4.1913s (~44k physical frames/s). Latest entropy.3471,teacher KL.0736,
reverse.1578,mean actor KL2.79e-6,ordinary-value mean.258,UEV.140. Minimum entropy
since last monitor.3155,no recurrence as deep as the first two troughs.

Practice2,400–2,599:K frozen/self KO21.68%/15.26% (n65,902/58,133),E24.44%/19.52%
(n63,967/67,749). Added damageK6.99/6.92 versus E17.15/15.50. Thus the severe
behavioral deficit remains,despite small KO gains.2k checkpoint remains retained;
3k expected next,then trainer exit.

Prepared,not launched: `TASK/holds/guard.sh` runs the existing320-attempt fixture
protocol with all five K checkpoints batched,checks exact native/data/fixtures,
controller execution replay and retained actor hashes. Uses shared-aware K
source plus the same pinned native runtime; reuses historical controls.
`TASK/doubles/export_actors.py` produces actor-only inference copies of K2k/K3k
and the original imitation seed; requires trainer completion and verifies exact
actor weights plus FP16 logits/actions/carry before dropping unused value heads.
Local `TASK/doubles/run.sh` uses the proven frozen v55 evaluation source/native,
128 games per K/imitation matchup,balanced sides and15 heldout team combinations,
8-minute cap,no inactivity cutoff. Both matchups share ONE inference process,
with existing persistent league results. A160-frame full-batch canary precedes
production. Scripts syntax-checked; no runtime/evaluation work started while
training remains active. The two distinct protocols are explicit sequential
stages; requested checkpoints/matchups within each stage are batched together.


## October9 — late damage recovery through2,868 updates

User notes added damage turning upward while KO retains its lower trend. Fresh
interval analysis supports that observation: pooled damage6.46 at1,800–1,999,
6.56 at2,200–2,399,6.96 at2,400–2,599,7.72 at2,600–2,799,and8.47 in the partial
2,800–2,862 window (41,344 attempts). Frozen/self damage in that last partial
window8.38/8.58. Pooled KO over the last three windows18.67%→18.80%→18.87%.
At pooled0–25% starts,damage5.03 at1,800–1,999→5.89 at2,600–2,799→6.10 latest.
Thus improvement extends to low-percent continuations and is not explained by
more easy KOs alone. It is consistent with recovering some combo behavior;
a causal correction of shared representations is not established by these logs.
E damage around2.6k–2.8k remains16.14 overall/17.68 at0–25%,so K is still far
behind despite the favorable slope. Last window is partial and should not be
extrapolated. Latest policy entropy.364,teacher KL.0799,mean update KL4.97e-6.
Keep the authorized3k cap and prepared assessments; no longer run authorized.


## October9 — user gameplay observation and stabilization discussion

User watched K and reports an absolute trainwreck,clearly worse than the base
imitation model; considers the run probably unsalvageable. This is direct user
behavioral feedback,not a measured head-to-head win rate. It outweighs treating
the late damage uptick as reassuring. At status check the existing run was near
2,908 updates,still under its3k cap. Queued fixed-hold/doubles assessments are now
HELD pending the user's discussion of abandonment; no evaluations started.
Heartbeat updated to record cap completion and then pause,without launching
assessments,extending training,restarting,or starting another experiment.

Read-only stabilization review:256 head-only updates could only fit existing
features. Joint training then changed the representation and the critic supplying
advantages simultaneously. Alpha ramp controls gradient scale,not a hard bound
on behavioral change,especially through Adam. Teacher KL is a soft penalty.
Launch config retains E's max_mean_actor_kl=Infinity; thus the inherited post-
update threshold is disabled. Numerical-finiteness checks and reported KL do
not constitute policy-preservation guarantees. This is not evidence that that
threshold alone explains the failure; mean update KL was usually small.

Proposed,NOT implemented: a bounded value/representation preparation phase on
imitation rollouts with a frozen behavioral reference,return supervision and
policy-output distillation,plus measured output-KL acceptance/backoff. Shared
trunk may adapt while action behavior is constrained; pure head-only fitting
cannot do that. Enable policy-gradient RL only after checking both value learning
and behavioral retention; retain explicit protection during joint updates.
An existing critic can supply initialization supervision with correct temporal
alignment; do not blindly copy E execution-time value labels to decision-time
shared inputs. This is related to PPG's policy-preserving auxiliary phase,not
an assurance that a longer frozen-head warmup or larger KL coefficient fixes K.


## October9 — explicit abandonment and code cleanup completed

The user abandoned K and requested removal of experiment-support code. Training
had already completed3k accepted policy/value updates at07:49:39UTC,exit0,finite
state,frozen teacher preserved,no Discord pauses. Guard wall time13,063.50s.
No prepared fixed-hold or doubles evaluations were launched. Automation paused.

Reversed the archived K-only implementation patch,restored the independent
batched-policy adapter and test,and removed shared_value.py,shared_learner.py
and shared_value_test.py. All14 restored existing files match pre-K snapshots
exactly; no shared-value/decision-value hooks remain in source/tests/scripts.
Unrelated dirty work is preserved. Frozen task runtimes and artifacts remain
under ignored reports/triage for reproducibility; no compatibility layer added.

38 focused learner,component-target,nonfinite-guard and policy-batching tests
pass in27.3s. Initial local native reward test exposed a pre-existing stale
C-library/Python reward-config ABI: installed September29 library lacks the
October8 escape_reward field. Recompiled only the actual current reward C kernel
into an isolated test artifact and reran all38 successfully; no native source or
global library changed. Historical K/E used their pinned matching runtimes and
were unaffected. Future use of the live simulator checkout requires a matching
full native build; retain the frozen E runtime for scientific comparability.
Evidence under `TASK/cleanup_20261009/` includes before files and test logs.

User's next direction: assess the separate H120/+1-KO critic and report its run
and readiness before any new run. No critic training,RL or evaluation launch is
authorized yet. See [critic readiness review](critic_readiness_2026_10_09.md).
