# Separate H120/combo-KO critic readiness — October9,2026

Status, October 9: both critic runs have stopped and the paired held-out
comparison is complete. The768×1 control reproduces most earlier gains;
768×2 retains small late-combo advantages. Recommend the smaller critic for
the next joint-run proposal. No joint training has been launched. Dated
sections below preserve prior proposals,results and superseded interpretations.

## Exact lineage and run to inspect

Accepted adaptation run:
team_combo_E_critic_components_20261006 (W&B `vntxnsoi`).
This is256 critic-only updates at LR1e-5,120-second reward half-life,ordinary
terminal±5 and additional+1 combo-KO credit,with the original imitation actor
frozen. The separate1x768 critic has ordinary and practice-correction outputs;
the policy is the original3x1536 imitation model. Curriculum2304env×80frames,
50% doubles/25% self combo/25% frozen-defender combo. Corrected component losses
train the ordinary and practice targets separately.

The starting critic had11,000 total value updates of prior gamma-one pure-win
preparation,including2,736 corrected updates in
rl_win_only_critic_repair_2624x80_20260930 (W&B `rwshluav`).
Thus11k updates are not11k on the proposedH120/+1 objective. The earlier E
summed-loss trial `tetvd516` was rejected and is not the accepted lineage.
Accepted checkpoint on training-host:
`/mnt/nvme-data/slippi-ai/reports/triage/team_combo_e_20261006/calibration/value_000256.pkl`.
Its SHA256 is `d4793f11b2f4492a1339a04002209fc92fedd3df7ac8b6462fc6558c119a180a`.
E's fresh joint seed `reports/triage/team_combo_e_20261006/initial.pkl` preserves
that critic and the exact imitation actor,with fresh Adam state. E joint W&B
`x0su9kdq` is a different run,where both actor and critic change.

## What the existing curves establish

Means over the first32 versus final32 critic updates:

| Metric | First32 | Last32 |
|---|---:|---:|
| Component training loss |0.08016|0.10170|
| Total-prediction squared error |0.08674|0.11492|
| UEV,bootstrapped |0.02750|0.01820|
| Bootstrapped target variance |3.861|5.968|
| Practice-bonus loss |0.01088|0.00779|

UEV is normalized bootstrapped prediction error; its denominator changes
substantially. Lower UEV here is not evidence that absolute error decreased.
These quantities are aggregated over microbatches/weighted examples,so the ratio
of the displayed global means need not equal displayed UEV exactly. Even with
actor frozen,the sampled game-state distribution and bootstrap targets change.

There is useful learning: practice-bonus loss falls roughly28%,and observed
near-terminal attacker/defender MSE improves1.366/1.512→0.549/0.861. Residual
bias remains-.624/+.783. These terminal-selected measurements do not establish
accuracy for failed combo continuations or full-game openings.

The fixed384-perspective rollout contains no true terminal outcomes. Its
self/frozen total bootstrap MSE rises0.1852/0.2814→0.2402/0.3307; doubles falls
0.001649→0.001052. Targets still depend on the evaluated critic,so this is a
fixed-input consistency check,not fixed-ground-truth predictive accuracy.

Conclusion: the256-update pass is an initial adaptation,not demonstrated
convergence. Continued fitting may help,especially the practice component,but
the current evidence cannot establish how much or whether it improves RL.

## Proposed next experiment, awaiting user instruction

Before10k joint RL,I favor a bounded continuation of this accepted separate
critic,keeping the original imitation actor and teacher fixed. Retain the256
checkpoint as control,and assess at512 and1,024 total adaptation updates rather
than assuming a long warmup is automatically beneficial. Preserve critic Adam
when continuing calibration; use a clearly documented fresh optimizer seed for
subsequent RL,matching E's handoff convention.

Measure completed-return calibration on a fixed held-out imitation-policy set:
ordinary versus practice targets separately,all completed practice outcomes
including zero-KO failures,low-percent starts,roles and full-game ages. Account
for artificial-cut ordinary continuation explicitly; do not assign zero to an
unknown continuation or call terminal-only accuracy unconditional. Prefer a
frozen-checkpoint holdout when judging checkpoints,not just evolving online loss.
Choose extra preparation only if these checks improve materially without new
bias; low bootstrap UEV alone is insufficient.

Proposed joint run after that decision: fresh original imitation actor plus the
selected separate critic,50%2v2/50%combo (interpretation: retain E25%self/25%frozen
split),H120,+1 practice KO,ordinary±5,base teacher KL0.01 fixed through10k,
no KL anneal,remaining E settings unchanged. Existing character multipliers
would remain unless the user wants uniform0.01. Review behavior early as well
as near10k,including added damage and low-percent continuations,not KO alone.
Better initial values could make early policy drift more productive,but a higher
KO plateau or better strength is a hypothesis,not promised by lower critic loss.
E/F supplies history through6k at0.01; F later lowers KL,so its9k endpoint is not
an exact fixed-0.01 control for a10k proposal.

Raw evidence and plot:
`reports/triage/critic_readiness_20261009/assessment.json` and
`reports/triage/critic_readiness_20261009/e_critic_calibration_curves.png`.


## Updated direction — larger separate critic

User supersedes the same-size continuation proposal: wants to expand the current
critic significantly and retrain it to stable calibration,considering1024x1 or
768x2 and asking about compute/parameter efficiency. No architecture has yet
been selected and no training/benchmark/evaluation run has been launched.

Exact parameter counts derived from the saved E critic's tensor shapes (the
128-update checkpoint has the same architecture as the accepted256 checkpoint):

| Width × blocks | Total critic parameters | Relative |
|---|---:|---:|
|768×1|9,255,330|1.00×|
|1024×1|15,369,890|1.66×|
|1152×1|19,016,994|2.05×|
|768×2|16,340,130|1.77×|
|1024×2|27,962,018|3.02×|
|1536×1|32,317,602|3.49×|

Includes unchanged embedding/opponent-processing parameters and both value heads.
Input projection is2369→width; fixed front end348,832 parameters. Each tx_like
block adds a residual LSTM and feed-forward residual block with FF multiplier2.
Parameter count is348832+2370h+L(12h²+9h)+2(h+1).

Our implementation unrolls each recurrent layer sequentially. Wider matrix
multiplications can be more efficient per FLOP; an added block adds a second
recurrent scan. This is a performance expectation,not a measured ranking.
1024 and1152 are both well-aligned widths. End-to-end impact is smaller than
critic-only impact: prior matched E profile spends approximately.46s of4.27s
in the critic; a hypothetical doubling of that component adds roughly11% to
whole-update time,if everything else remains fixed. Timings are approximate
and actual memory/compilation/runtime must be measured.

Initialization favors768×2: append an identity residual block,retain every
existing parameter and both heads,and initialize the new LSTM candidate input/
recurrent matrices+bias to zero (other gates can remain random),with zero
feed-forward output projection. From zero new carry,the added branch initially
outputs zero and remains trainable. Arbitrary widening768→1024/1152 is not
plain zero padding because layer normalization changes its mean/variance;
would need a verified widening construction or bounded distillation from the
existing critic before reward fitting. Do not silently replace it with a random
critic or alter the production normalization architecture to make copying easy.

Provisional recommendation:768×2 for preserving a trained starting predictor;
compare actual throughput with1152×1 if compute efficiency is decisive. A larger
separate critic cannot directly alter the frozen actor during critic preparation.
No promise that more capacity solves bootstrap bias or improves eventual policy
strength. Readiness must include held-out completed returns and behavioral
preservation,not simply smooth training loss/low UEV. New sizing evidence is in
`reports/triage/critic_readiness_20261009/critic_size_comparison.json`.


## Authorized 768×2 critic continuation — October 9 08:35 UTC

User selected 768×2 and explicitly requested an indefinite or very high step
count. The main run has a 1,000,000,000-step ceiling. Review should follow
sustained improvement or stabilization. Later 10k joint RL at fixed base
teacher KL .01 remains a plan for review.

Source: E's accepted 256-update critic via its exact fresh joint seed.
The new critic has 16,340,130 parameters versus 9,255,330 previously. Every old
tensor is byte-identical. The appended residual LSTM candidate transforms and
feed-forward output transform start at zero. FP16 outputs, losses and targets
on 24 native saved trajectories × 80 frames match exactly (maximum absolute
difference 0). Fresh Adam is intentional for the new architecture, matching
the source E seed; critic moments were not transplanted. The original
imitation actor and teacher remain fixed with zero policy updates.

Settings: critic LR 1e-5, FP16 loss scale 1024, H120, ordinary terminal ±5 and
+1 combo KO, 50% doubles / 25% self-combo / 25% frozen-defender combo,
2304 environments × 80 frames, 7488 learning perspectives, microbatch 2496.
Pinned E source and September 30 native runtime avoid the current checkout's
different native ABI. No core architecture code changes were necessary;
preparation and harness are isolated in `reports/triage/critic_768x2_20261009`.

Both size measurements start from the accepted E predictor with fresh Adam,
identical batches, seeds, and simulator settings. The baseline's 32 updates
completed before main training. The main source is the original expanded seed,
not the benchmark-updated critic. Initial compilation is excluded from the
warm comparison; report total loop and critic timings separately.

- Main: critic_768x2_frozen_actor_20261009 (W&B `z808tqas`).
- Baseline: critic_768x1_speed_baseline_20261009 (W&B `exjjp8wx`).
- Attach: `ssh -t training-host 'tmux attach -t critic-768x2'`.
- Server task root: `/mnt/nvme-data/slippi-ai/reports/triage/critic_768x2_20261009`.
- Visible output: `launch.log`; Discord guard events: `priority.jsonl`.
- Training metrics/checkpoints: `training/`; numbered critic checkpoints every
  1000 value updates, rolling saves every 600 seconds.
- Actor/teacher hashes, zero policy optimizer, and finite arrays asserted at
  0, 1, 16 and every 128 updates. Provenance: `prepared_context.json`.

Monitoring every 30 minutes reports health and trends. Existing completed-return
logging covers full games and true terminal practice samples; failed practice
continuations remain an assessment limitation. The fixed rollout is a bootstrap
consistency check, not fixed-target independent ground truth. No additional
server workloads run alongside training.


## Warm speed comparison and startup health — October 9 08:40 UTC

Measured the same 12 loop steps (20–31) in both runs, after compilation and
the update-16 assessment. Wall time between metric timestamps includes rollout,
learner, and ordinary loop/logging overhead. It excludes startup compilation
and checkpoint saves; this is a short initial warm-throughput estimate.

| Metric | 768×1 baseline | 768×2 continuing run |
|---|---:|---:|
| Whole-loop seconds/update | 2.848 | 3.117 |
| Physical environment frames/s | 64,713 | 59,132 |
| Learning-perspective frames/s | 210,316 | 192,180 |
| Critic component seconds/update | 0.453 | 0.653 |
| Median rollout-plus-learner seconds/update | 2.788 | 3.011 |

Expansion adds 44.1% to critic compute and 9.4% to whole-loop wall time,
equivalent to 8.6% lower whole-loop throughput in this window. No Discord
pauses. Total GPU memory observed at 52,602 / 97,887 MiB, including existing
service allocation. Baseline ended after 32 value updates; larger run healthy
through 39 at the measurement snapshot, with zero policy updates, no rejected
critic updates, and finite learner metrics. Actor/teacher hashes unchanged at
the 16-update checkpoint assessment. This is startup health and speed evidence,
not evidence of convergence or better eventual policy strength.

Artifacts: `speed_comparison.json`, `run_status.json`, and both per-step timing
files in the task directory. The 30-minute heartbeat is
`monitor-expanded-separate-critic`; the obsolete prior monitor ID no longer
existed in the app, so a new current-task monitor was created.


## Requested historical γ=1 loss comparison — October 9 08:47 UTC

Read the actual per-update logs; average the final 128 available updates in
each snapshot. These are different training ages, scenario mixes, and targets.

| Run | Value updates averaged | learner.value.loss | UEV | Target variance |
|---|---|---:|---:|---:|
| Original γ=1, 1c4ao1u0 | 8689–8816 | .119318 | .033156 | 3.669975 |
| Corrected γ=1, rwshluav | 10990–11117 | .176543 | .022059 | 8.341312 |
| Current H120 768×2, z808tqas | 60–187 | .099031 | .021439 | 5.267371 |

Original run predates terminal handling repair, so the corrected run is the
more useful historical reference. The corrected branch resumed checkpoint8264;
it is not a simple continuation from the original run's final8816 checkpoint.
Current gamma is .9999037385 per frame (120-second reward half-life). Current
loss is 43.9% lower numerically than the corrected γ=1 tail, but UEV is nearly
the same and target variance is lower. This is not an isolated capacity gain.
Current loss separately sums base .090436 and bonus .008595; its combined
prediction MSE is .118500 (32.9% below the old .176543 ordinary-value MSE),
which remains confounded by discount, reward, scenario mix and game ages.
The old curriculum included singles,2v1 and edgeguards and had no combo bonus.
Raw tails and summaries: task/gamma_one_comparison/. No training changes.


## Monitor — October 9 09:20 UTC, 814 value updates

Healthy and unchanged: zero policy updates/rejected critic updates, finite
learner metrics, actor/teacher hashes verified through update768. No Discord
pauses. Recent whole-loop throughput including periodic overhead is58.1k
physical frames/s; median timed update3.064s. GPU52,602/97,887MiB. First
numbered checkpoint is due at1000; rolling saves remain enabled.

| Window | Training loss | UEV | Target variance | Bonus loss |
|---|---:|---:|---:|---:|
|129–256|.099782|.022287|5.0889|.008730|
|385–512|.100744|.021682|5.2854|.008922|
|641–768|.098940|.020212|5.5252|.009063|

Loss is essentially flat; decreasing UEV partly reflects increasing target
variance. Compared with E's final32 .10170 loss/.01820 UEV, this is not clear
broad improvement. E has only256 H120 updates and the fresh matched768×1
control only32: there is no long same-objective control separating capacity
from additional training,as clarified with the user.

Online true-terminal practice MSE, first128 versus641–768: attacker.3426→.3271
(with better intermediate windows),defender.6927→.3601. Bias improves
-.3674→-.2212 / +.5626→+.2585. Useful terminal-specific improvement,not all
practice outcomes. Frozen initial trajectories show mixed bootstrapped checks
at768: self total MSE.2402→.2760,frozen.3307→.4252,doubles.001052→.000757.
These targets change with the critic and have no observed terminal samples.

Completed doubles returns, forecast batches0–199 versus200–399: opening MSE
2.840→2.955 against zero-prediction MSE2.956→3.026; age7200 MSE7.155→6.186
against12.357→11.442 (560 versus6920 perspectives). Opening forecasts still
provide little improvement over zero; age7200 comparisons have unequal sample
counts/distributions. These are online pre-update forecasts,not a fixed
checkpoint holdout. No broad convergence or strength conclusion. Continue
authorized run unchanged; joint training remains for later review.

Evidence:`monitor_20261009_0920.json` and refreshed metrics/calibration logs.


## User-requested trend check — October 9 09:27 UTC, 959 updates

No convincing broad improvement yet. Windows257–512→769–959: loss
.100305→.097190 (3.1% lower),UEV.021810→.019783 (9.3% lower),target
variance5.2182→5.5313 (6.0% higher); practice bonus loss.008919→.008899.
Terminal MSE first256→latest191: attacker.33353→.32450,defender.55792→.47006;
both have rebounded from better intermediate windows. Defender learning is
realistically suggestive but narrow; attacker gains are small and inconsistent.

Mature completed-doubles forecast cohorts200–399→400–599: opening
MSE2.9554→2.9055,age1800 3.6763→3.6456,age7200 6.1863→6.3094. No
clear broad gain. Latest600–799 cohort age7200 MSE5.9016 looks better but
remaining games have less completion time; do not interpret it as an unbiased
trend yet. Full-game opening zero-predictor MSE remains near3,so skill is weak.

Fixed initial-trajectory total bootstrap MSE at896: combo self.26954 and
frozen.41304,above start.24022/.33070;doubles.000791 below start.001052.
Different bootstrap targets prevent calling this fixed-ground-truth validation.
Actor/teacher hashes unchanged through896. Continue unchanged; modest ongoing
learning is plausible,larger-capacity advantage is not established.


## V55 late loss and capacity interpretation — October 9

User asks whether V55's slowly declining value loss through76k implies it was
not capacity limited. Read sampled W&B history (1000 rows,run gjn78848).
Sample means by W&B step:40–45k loss.097493/UEV.008896;55–60k
.094961/.008704;60–65k .093245/.008377;65–70k .092689/.008381;
71–74k .092552/.008327;74k–end .093469/.008230. Thus a slow overall
decline exists,but the very late loss is essentially flat/slightly higher.
These are sampled logged-window means,not exhaustive per-update averages.

Continued improvement does not rule out capacity limitation: a smaller model
can still optimize while having a worse attainable prediction error. V55 also
updates its actor,changes its visited states,and uses bootstrapped value targets;
late KL changed at71001. Low/decreasing loss cannot isolate approximation
capacity from optimization,distribution changes or bootstrap self-consistency.
This supports skepticism that critic capacity was the established bottleneck;
the larger critic remains a hypothesis,requiring a matched smaller control and
held-out outcome comparisons. No training intervention requested or made.
Evidence:`v55_value_history_sample.json` in current critic task artifacts.


## Capacity expectation check — October 9, through 1156 updates

User asks whether a useful capacity increase should already lower loss. Latest
128-update windows645–772/773–900/901–1028/1029–1156 have losses
.099266/.097168/.098955/.099480,UEV.020320/.019820/.020267/.020588,
and target variance5.5194/5.5223/5.5228/5.4801. Current flatness persists
after initial state-distribution changes; it is not just a denominator effect.
The early rise from.0818 first128 is consistent with aging games/target
variance growth,but is not proven solely caused by it. Identity expansion
preserved starting predictions,so no immediate loss drop was expected.

For capacity as a substantial fitting bottleneck,an emerging improvement by
roughly1k updates would be encouraging and its absence weakens that hypothesis.
There is no universal deadline or basis to promise a delayed large drop.
Bootstrap-target propagation and feature learning could permit later gains,
but current evidence supports only a plateau near.099. Extra capacity versus
extra optimization remains unidentified without the long matched small critic.
No stop,LR change,or new control run requested or launched.


## Conditional 1500-update control — user authorized October 9

User requests a comparison with the old768×1 if expanded loss remains flat at
1500 updates. Prepared a fresh1500-update control under
`reports/triage/critic_768x2_20261009/control_768x1`,using the same harness,
accepted E256 critic, fresh Adam, original frozen actor and identical recipe/
seeds/batches. This is a fresh control,not the32-update speed pilot resumed.
Config comparison permits only restore/output/tag/cap differences; architecture
comes from the corresponding checkpoint. Python compile and shell syntax checks
pass. No control workload launched while the expanded trainer is active.

Heartbeat temporarily checks every5min for the1500 review,then returns to30min.
It must assess complete windows through1500 and record a flatness decision.
If flat,prepared preserve_and_stop.py waits for a fresh atomic larger save,
hardlinks it to paused_latest.pkl,stops the exact Discord guard,verifies old
tmux exit,and run.sh launches the guarded control in critic-768x1-control.
This can retain a checkpoint somewhat later than1500; curves remain compared
through1500. If a material sustained improvement appears,leave larger training
running and report it. Control ends at1500 for comparison; no joint auto-start.

Latest user asks about CALIBRATION_ASSESSMENT: it is the inline every128-update
fixed384-trajectory bootstrap consistency and frozen-state check. It contains
no completed terminal outcomes,so its name should not be mistaken for
independent ground-truth calibration. It detects safety/consistency changes;
actual-return logger and matched control provide additional evidence.


## User-ordered stop and immediate control — October 9 09:54–09:56 UTC

User objects to undisclosed training overhead from the inline assessment and
explicitly prohibits any such mid-PPO/training assessment without prior approval.
This is now a rule in AGENTS.md: no added evaluation/calibration/holdout passes
or periodic model-wide hash/scans in training without explicit approval and
advance disclosure of cost. The previous conditional1500 handoff is superseded.

Expanded run stopped immediately at 1452 logged accepted value updates by
SIGTERM to its exact Discord guard. Child process and tmux exited; no Discord
pauses. Existing atomic latest checkpoint hardlinked as stopped_latest.pkl,
with numbered1000 and all logs retained. It is the last saved state,not a claim
that the final in-memory update was checkpointed. No wait for another save.

Control started sequentially: critic_768x1_frozen_actor_control_20261009 (W&B `57vsedal`),
tmux critic-768x1-control. Standalone control launcher no longer imports the
periodic-assessment harness. It performs startup seed/optimizer verification
and matches the original untrained startup rollout/carry,then uses the ordinary
training loop. NO periodic evaluation,holdout pass,parameter hashing or full-
state scans. Optional learner.return_calibration is disabled too. Normal
training metrics,numerical guards and checkpoint saves remain.

Source E256, fresh Adam, frozen actor/teacher,H120,LR1e-5,same curriculum,
seeds and batches; cap1500. Startup preservation checks pass; first updates
are finite with zero policy updates/rejections. The removed diagnostics make
this a learning-curve comparison,not a perfectly matched throughput comparison.
Use common update windows through the larger run's stop. No added in-run
assessments or evaluation workloads; use already-written normal logs.

Server log: TASK/control_768x1/launch.log; priority.jsonl alongside.
Thirty-minute monitor rewritten for this control and the explicit prohibition;
it must report the matched comparison and pause after completion. No joint
auto-start. Old conditional handoff helper removed.


## Explicitly authorized local held-out comparison — October 9

User explicitly requests a local held-out comparison now while the768×1 control
continues on training-host. Local GPU1 runs both fixed critics on the same single
frozen-actor rollout stream; no server evaluation workload or training hooks.
Checkpoints: accepted E256/768×1 versus expanded/768×2 saved at1332 updates.
The larger run logged1452 updates before immediate stop,but its preserved
rolling checkpoint is1332. Both actor parameter hashes match exactly.

Pinned E Python source,matching archived native runtime,identical frozen actor
and teacher,training reward recipe H120/ordinary±5/+1comboKO. Fresh seed
2026100917,128 environments (32self-combo/32frozen-combo/64doubles),400×80
frames. Both critics share every scored observation and outcome; neither
optimizer runs. Forecast heads are evaluated directly with recurrent carry.
Targets are discounted actual rewards until observed endpoint,without any
critic bootstrap. Full-game primary sample uses first game in each doubles
lane; practice enrollment stops1802 frames before end to allow completion.
Ordinary practice returns are scored only at true terminal outcomes; bonus
returns include failures/cuts because that component actually ends at the cut.

Six return-accounting tests pass (discounting,incoming cut reward,unknown
ordinary continuation,cross-rollout completion,resets and component separation).
A320-frame canary produced522 paired forecasts,all checked against native
episode metadata/durations; optimizer counters remained zero. The full pass
is in local tmux critic-heldout-local,visible log heldout_local/evaluation.log.
Report age-specific paired MSE and lane-cluster bootstrap intervals; many
perspectives from one match must not count as independent games. These tests
compare existing checkpoints,not isolated capacity: larger critic has1332
additional reward-fitting updates. Future matched control remains separate.


## Local held-out results — completed October 9

Full paired pass completed in201.3s on local GPU1. No optimizer updates,
no unexpected resets and no unfinished enrolled forecasts. All136,340 forecast
records match native episode IDs/scenarios/durations and practice starting
percent. Scored64 initial full doubles matches and15,919 completed practice
attempts (7,957self/7,962frozen). Simulation also completed later doubles
games,which are excluded from the prespecified first-game sample.

| Prediction | E256 MSE | Expanded1332 MSE | MSE reduction | Paired95% interval |
|---|---:|---:|---:|---:|
|Doubles opening|3.00461|3.00103|0.1%|−1.5% to1.7%|
|Doubles at30s|4.12441|4.13124|−0.2%|−3.0% to2.2%|
|Doubles at120s|6.10639|6.03940|1.1%|−2.5% to4.5%|
|Attacker combo bonus at start|.078381|.076080|2.9%|2.4% to3.5%|
|Defender combo bonus at start|.082439|.077634|5.8%|4.8% to6.9%|
|Attacker combo bonus at1s|.070057|.057700|17.6%|16.0% to19.2%|
|Attacker combo bonus at2s|.072222|.049542|31.4%|28.8% to34.0%|

Intervals use5000 paired resamples of whole environment lanes,not independent
player-frames;64 lanes for full games and pooled attackers,32 for self-play
defenders. They are per-metric intervals,not multiple-comparison adjusted.
The4-minute doubles subset improves12.0%,but contains only8games and its
interval barely excludes zero; treat as exploratory,not established broad gain.

Combo-bonus scoring includes failures,with90.3% zero-return attacker starts.
Starting low-percent attacker bonus improves2.0%(CI.4–3.9%); high-percent2.5%
(CI1.8–3.2%). Both self/frozen attacker groups improve similarly (~3%).
Larger gains arise closer to outcomes: median remaining time at1s forecast is
53frames,and at2s is32frames. For attacker forecasts at2s,requiring at least
60frames remaining reduces the observed gain to11.6%;requiring120frames
remaining gives−2.2%. These future-duration subsets are exploratory/selected.
Thus the strong late-combo result is predominantly short-range forecasting,
not evidence of better long-horizon value estimation.

True-terminal practice subset: initial total-return attacker MSE worsens
4.9649→5.9842 (+20.5%),while defender improves6.6939→5.4379 (18.8%).
These are selected terminal-ending attempts; ordinary continuation after a
practice cut is unknown. Do not claim unconditional ordinary practice value
quality from this subset. Full-game zero-prediction MSE is3.1649 at opening
and12.6589 at120s; both models have similar skill against those baselines.

Conclusion: flat aggregate training loss hid a real,mostly short-range
combo-bonus improvement. No measurable broad full-game gain. This compares
E256 against expanded1332,so additional training and capacity remain
confounded. The768×1 control continues separately (504updates at this check).

Artifacts: heldout_local/evaluation/{audit.json,summary.json,forecasts.jsonl,
completed_games.jsonl,comparison.png}. Trajectory SHA256
`b5903b2afa01bb617fbfc8f279e6778e59e1c213a6c2a12a19a5d097fa02d3a6`.
The local evaluation tmux exited normally. Optional `--small-critic` lets the
same evaluator score the completed control checkpoint later; preserve actor
seed/environment config and require the trajectory hash and outcome pairing
to match before attributing differences to critic parameters.


## Next-step discussion — control through1127 updates

User asks what to do next after limited held-out gains. Read-only control
metrics show0 policy updates/rejections. Matched window769–1024: small/big
loss.096414/.098189,UEV.020528/.020058,variance5.286674/5.526398,
bonus loss.008754/.008912,total prediction MSE.117987/.120535. These are
close bootstrapped objectives,not evidence of small-critic superiority or
exact matched targets. They provide no clear larger-model advantage.

Recommendation: finish the already-running1500 control and apply the same
local actual-return test,then favor768×1 if predictions remain comparable.
Avoid more capacity changes or open-ended critic-only fitting without evidence
of a useful bottleneck. Next substantive experiment would be the previously
proposed original-imitation actor plus selected warmed separate critic,10k
joint updates,fixed base teacher KL.01,H120,+1comboKO,50%doubles/50%combo.
That joint run remains a proposal,not authorized to auto-start. Normal training
logs/checkpoints only; extra mid-training assessments require explicit user
approval. Evaluate usefulness through agreed playing-strength/behavior checks,
not an arbitrary raw value-loss target. No run/config change this turn.


## Control completed1500 — October 9 11:08 UTC

User noted the endpoint. Verified normal trainer exit(return0),final checkpoint
step1500,value optimizer1500,policy optimizer0 with zero moments,exact original
actor/teacher hashes and finite saved state. Numbered1000 and final retained.
No rejected updates or Discord pauses. Total guarded wall4413.0s gives62.65k
physical frames/s including startup/shutdown; diagnostic removal means this
is not a pure matched architecture speed comparison.

Last256 common updates1197–1452: small/large loss.097641/.099694,
UEV.020050/.019345,target variance5.492958/5.792847,bonus loss.008772/.008825.
Overall curves remain close. Local actual-return comparison launched in
critic-heldout-control using final small1500 versus saved large1332,with the
same fixed actor/seed/128env/400-batch protocol. Require previous trajectory
fingerprint and native episode pairing. The168 extra updates favor smaller
control and must be disclosed. Monitor paused while this final comparison is
handled here; no joint run started.


## Final paired control result — October 9

Local final-control evaluation completed in189.4s. Trajectory fingerprint
exactly matches the first test; all136,340 forecast records have identical
metadata/actual returns, and repeated expanded predictions are bit-exact
(maximum difference0). Same64 first doubles games and15,919 practice attempts,
no unfinished samples/optimizer updates. Local evaluation tmux exited.

| Prediction | Trained768×1 MSE | Expanded768×2 MSE | Expanded improvement | Paired95% interval |
|---|---:|---:|---:|---:|
|Doubles opening|2.99067|3.00103|−0.35%|−1.11% to0.38%|
|Doubles at30s|4.11375|4.13124|−0.43%|−1.9% to0.9%|
|Doubles at120s|6.17228|6.03940|2.15%|−1.32% to5.11%|
|Attacker bonus at start|.076002|.076080|−0.10%|−0.36% to0.15%|
|Defender bonus at start|.078033|.077625|0.52%|−0.06% to1.15%|
|Attacker bonus at1s|.058679|.057703|1.66%|1.24% to2.10%|
|Attacker bonus at2s|.051254|.049541|3.34%|2.19% to4.46%|

The larger model retains a small measurable late-combo advantage,but most
of the prior17.6–31.4% gains versus E256 are reproduced simply by continuing
the small critic. Core full-game and combo-start metrics remain comparable.
Exploratory details: low-percent opening bonus favors expanded by3.1% for
attackers and6.4% for defenders; high-percent attacker bonus favors small by
.6%. Four-minute doubles favors expanded8.6%(CI1.7–15.7%)but only8games
survive that long; per-metric intervals/multiple testing and small sample
limit that result. Terminal-selected practice total MSE still has opposing
role trends (attacker favors small,defender expanded); it cannot resolve
unknown ordinary continuations after cuts.

Recommendation: keep the trained768×1 as the next joint-run candidate. There
is no compelling broad prediction gain to justify larger compute on this
evidence. This is a judgment,not proof capacity can never help. The comparison
has168 extra updates for small (1500 vs saved1332),one training run per size,
and no actor-training/strength comparison. Do not label it perfectly matched
training duration or a demonstrated policy-strength result.

Final small checkpoint retained on training-host at
`reports/triage/critic_768x2_20261009/control_768x1/training/value_001500.pkl`
(hardlink of the verified final rolling save). Offline final-state verification
confirms original actor/teacher hashes,zero policy optimizer,1500 critic updates
and all finite arrays. Local control_final_verification.json and
control_evaluation/{audit.json,summary.json,repeat_verification.json,
three_checkpoint_comparison.json,final_comparison.png} preserve evidence.
Both training jobs are stopped; monitor paused. The proposed fixed-KL.01
10k joint run has not been launched.
