# Experiment journal

Started 2026-09-09. This is the maintained record of techniques, experiments,
results, and decisions. Initial entries were reconstructed from the linked
reports and discussion; they are not an exhaustive history of the project.
Dates below follow the reports, with UTC stated for precise run events.

Update an existing entry when a run progresses; add a dated follow-up when the
interpretation changes. For new work, record: **status and question; setup and
baseline; evidence and cost; user gameplay observations; decision and next
question**. Missing measurements or feedback should remain explicit. A proposed
experiment is not a launched experiment. Last-observed running status is dated,
not a promise of continuous monitoring between sessions.

Detailed `reports/triage/` artifacts are ignored, machine-local evidence and may
not exist in a fresh clone. The summaries here retain the important conclusions.
Server paths are identified where known; do not assume historical experimental
flags or archived launchers still work with current sources.

## Current position — 2026-09-09

- Main lineage: v21 imitation → revised native rewards → smaller learning rate
  and relaxed teacher KL → critic win head → actor win head. These interventions
  share a run, so they are not independent controlled comparisons.
- Last observed main run: `v21_rewards_20260907`, W&B
  `iixq9fzy`, on
  training-host; the verified install is now `/mnt/nvme-data/slippi-ai`. The
  September 9 hardware reboot stopped this run at saved step 13795; it has
  not restarted. Its former tmux session was `v21-rewards`.
  Actor-head phase log: `reports/triage/policy_win_probability_20260909/train.log`;
  Discord accounting: adjacent `priority.jsonl`. Checkpoints:
  `experiments/jax/rl/v21_rewards_20260907/`.
- Actor win head was still training at the endgame check, with win advantage
  weight zero. That check froze step 13303, after 354 actor-head updates; it is
  not a claim about the latest checkpoint now.
- Last-two-stocks reward change is implemented locally but **not active** in
  that run, which uses its pinned September 7 native library.
- Returning to the cheaper critic head and training from complete-game outcomes
  are ideas for later experiments; neither was launched by this discussion.
- User gameplay assessment at approximately 12.5k updates: v21 is strong and
  more humanlike, with more team combos, but weaker than v31 around 20k and less
  protective of its last two stocks. Detailed observations and future annealing
  ideas are recorded at the end of this journal.

## 2026-09-05 — Two-second replay curriculum

**Status:** completed; superseded, then experimental integration removed on
September 7. Question: does revisiting positions selected by critic surprise
improve learning?

Matched 200-update arms started from `imitation_v17_2000k.pkl`, with 1,280 Fox
singles environments on Battlefield, LR `3e-5`, FP16, and a fixed 20% replay-reset
cohort. Replay starts reconstructed 128 recorded frames of recurrent history.

On 1,024 games from 32 buffer states, replay training scored **50.44% win points**
(95% interval 47.71–53.17%). No detectable advantage at this budget. Optimized
overhead was 14.6% by median step and 13.5% amortized training time. Falling
revisit surprise did not establish better play: selection effects, stochastic
continuations, and changing critic estimates also explain it.

**Gameplay feedback:** not recorded in this backfill. **Decision:** replaced by
the fixed-horizon selector below. [Archived report](../reports/triage/experiment_cleanup_20260907/replay_curriculum.md).

## 2026-09-05–06 — Generated edgeguards and teacher-KL controls

**Status:** drill test completed; continuation stopped; experimental code later
removed. Question: does concentrated recovery/edgeguard practice help?

Fox/Battlefield synthetic edgeguards occupied 20% of 5,120 environments. At
200 updates, the drill model scored **52.25%** against the earlier control over
4,096 held-out drills (95% interval 50.63–53.83%); recovery success was 71.83%
versus 67.58%. This is a modest drill-family result, not a full-game strength
result. The initial comparison also changed batch size and doubled LR to
`6e-5`. Training took 534 seconds including compilation.

A continuation toward 2,000 updates stopped with 1,658 completed updates saved
after the next proposal exceeded the actor-KL guard. A frozen-policy probe
reproduced the apparent KL jump after restart without changing parameters:
fresh rollout/recurrent context affected the measurement.

**September 6 correction:** matched 200-update controls reached teacher KL
0.2915 without drills versus 0.2919 with drills; halving LR reduced the no-drill
value to 0.1816. The elevated endpoint KL did not require the drill curriculum.
These observations do not identify the cause of the later excessive update.

**Gameplay feedback:** not recorded in this backfill. **Decision:** do not
attribute the original KL difference or drill score solely to curriculum.
[Drill report](../reports/triage/experiment_cleanup_20260907/edgeguard_drill.md),
[matched controls](../reports/triage/experiment_cleanup_20260907/edgeguard_kl_ablation.md).

## 2026-09-06 — Eight-second prioritized replay buffer

**Status:** completed negative result; removed from working integration on
September 7. Question: do natural positions selected by squared return-prediction
error provide useful extra practice?

Matched 1,000-update arms used v17 imitation, 1,280 Fox singles environments,
LR `3e-5`, and an eight-second horizon; 20% of environments could reset from the
buffer. Each arm consumed 102,809,600 environment frames.

Replay versus control scored **49.6%** in 512 ordinary games (95% interval
45.3–54.1%), 52.0% from training-buffer positions (47.1–56.6%), and 48.6% from
independent holdout positions (44.1–52.9%). Cost was roughly **20% more time per
update**. Both models beat imitation in every tested game, making that opponent
too weak to distinguish them. One training seed limits the conclusion.

The selector concentrated on endgames: 59.4% of admissions terminated within
eight seconds versus 4.2% of eligible candidates. Lower revisit priorities were
not sufficient evidence of better play.

**Gameplay feedback:** not recorded in this backfill. **Decision:** no measured
benefit justified keeping this implementation in regular training. This does
not reject all replay curricula. [Report](../reports/triage/experiment_cleanup_20260907/replay_buffer.md),
[cleanup record](../reports/triage/experiment_cleanup_20260907/README.md).

## 2026-09-07 — Mixed modes and natural 2v1 starts

**Status:** implemented and operationally validated; playing-strength benefit
unestablished. Question: can one native learner train 1v1/2v1/2v2, including
natural doubles endgames, with correct history and loss accounting?

Validated a 1,280-environment mix of 512/256/512 lanes. Natural 2v2 eliminations
populate a 32-entry bank; restored 2v1 starts warm up on 128 recorded frames.
Fresh 2v1 starts use one stock and independently randomized 0–100% damage.
Warmup has no training loss; mode weighting follows environment allocation.

A paired recording benchmark measured 0.6857 versus 0.6871 seconds per update
(+0.20%, uncertainty interval −4.91% to +5.57%); final game/action/reset hashes
matched. This measured recording cost, not all costs of using replay starts.
A separate 100-update learning check used 410 restored starts and admitted
93 events; held warmup was 0.48% of scheduled frames on average.

**Gameplay feedback:** unassessed here. **Decision:** retain infrastructure;
do not claim a strength gain from integration tests. The main v21 rewards run
below uses singles/doubles only. [Configuration, validation, and evidence](mixed_sim_training.md).

## 2026-09-07 — Revised rewards and v21 main run

**Status:** launched; later interventions recorded below. Question: improve
reward semantics and test a long native RL run from v21 imitation.

The native reward kernel removed extra endgame stock penalties and added exact
2× damage credit for eligible teammate handoffs, while retaining configured
shaping coefficients and percent-weighted KO costs. Correctness/restore probes
passed; they did not establish a gameplay improvement. [Reward details](rewards.md)
describe current code, including a later change not present at this launch.

The run starts from `imitation_v21_900k.pkl`, with 2,560 environments (40% singles,
60% doubles), eight characters including Yoshi, six stages, FP16, three 80-frame
rollouts per loop, and one PPO epoch. Initial LR was `3e-5`, teacher-KL weight
0.01, and the cap 50,000 policy updates. One epoch changes learning as well as
cost; it is not an equivalent-workload speedup over the two-epoch baseline.

The first attempt (`o9k3p1wc`) stopped at its first nonzero-LR update. The user
approved changing the actor-KL guard from `1e-4` to `2e-4`, and a fresh run
(`iixq9fzy`) passed startup checks. Early regular throughput was **53,224 physical
environment frames/s**, with zero Discord pauses at that check.

An early comparison found higher normalized value error (UEV) despite much lower
absolute prediction MSE, because return-target variance also fell. Changed
reward targets and visited states prevent interpreting UEV alone as a worse
critic. **Gameplay feedback, September 9:** the user reports more humanlike play
and more team combos, but less protection of the last two stocks; see the
detailed gameplay entry below. [Run record](../reports/triage/v21_rewards_20260907/README.md),
[UEV comparison](../reports/triage/uev_comparison_20260907/README.md).

## 2026-09-08 — Behavioral variety probe and gentler updates

**Status:** diagnostic completed; LR/KL intervention applied. Question: is RL
losing useful behavioral variety, and can smaller updates with a weaker teacher
constraint help?

On 32 shared human replay histories, joint controller entropy was 1.269 bits for
v21 imitation, 1.210 at RL 3,000, and 1.244 at RL 6,500. The probe did not show a
monotonic decline. A separate v31 19,400 model scored 1.466 bits. Nametag
information differences were uncertain. These are immediate decisions on fixed
human histories, not a measure of strategic variety in the bots' own games.

**User objective:** allow improvement beyond imitation while retaining behavioral
variety. The September 9 gameplay feedback below supplies a qualitative
comparison with v31; this fixed-history diagnostic does not settle that concern.

At saved next-loop index 9187 (9,171 completed policy updates), resumed on
September 8 at 22:55:13 UTC with **LR `3e-5 → 1e-5`** for policy and value,
and **teacher-KL weight `0.01 → 0.005`**. Adam states and teacher were retained.
Regular startup-check throughput was 52,953 environment frames/s; including
startup, 16,054 frames/s. No Discord pauses at verification.

**September 9 user follow-up:** lowering LR appeared to help the transition to
the weaker teacher penalty, and strength improved rapidly despite one-third
the LR. The user has seen rapid improvement after reducing KL weight to 0.005
in earlier runs too. This is encouraging gameplay feedback; the simultaneous
LR/KL changes do not isolate either effect. **Decision:** retain the intervention
and consider lower LR in future runs, without treating preservation of rare
options as established. [Probe](../reports/triage/gameplay_diversity_20260908/REPORT.md),
[v31 extension](../reports/triage/gameplay_diversity_20260908/v31_19400/REPORT.md),
[intervention provenance](../reports/triage/v21_rewards_20260907/README.md).

## 2026-09-09 — Critic head, then actor auxiliary win prediction

**Status:** critic experiment superseded; actor experiment last observed running
today. Question: learn long-term team-win probabilities alongside shaped rewards.

The original 128-unit head used critic features with **zero trunk gradient and
zero win-advantage weight**. It learned undiscounted segment outcome/bootstrap
targets without changing the actor objective. Its replacement started from
step 12949 with a fresh actor-feature head, preserving existing model/Adam
state. The actor head uses loss weight 1, trunk gradient scale **0.01**, three
80-frame rollouts per target window (**240 frames / four seconds**), and still
zero win-advantage weight. LR remains `1e-5`. This changes feature source,
gradient routing, and target horizon together; it is not an isolated ablation.

The first ten warm full-size actor-head updates averaged **45,496 environment
frames/s** versus 52,667 before: **13.6% lower throughput**, with zero Discord
pauses. The implementation includes an extra actor forecasting pass; this
measurement does not attribute the cost solely to trunk backpropagation.

An opening sweep of the old critic at step 12472 produced 792,576 predictions,
mostly close to 50%, with some opposing-team and teammate inconsistency. It
sampled no match outcomes, so its rankings are forecasts, not empirical matchup
strength. Poor opening/aggregate scores initially led to an overly pessimistic
assessment of the method; the following endgame check revised that assessment.

**User perspective:** the old critic head may be worth returning to in a later
experiment because it avoids the current setup's throughput cost. No switch
back was requested or performed. No gameplay benefit from either head has been
established. [Method](win_probability.md),
[actor launch and cost](../reports/triage/policy_win_probability_20260909/README.md),
[opening sweep](../reports/triage/opening_win_probability_20260909/full/report.md).

## 2026-09-09 — Endgame win-head check: interpretation revised

**Status:** completed. **User hypothesis:** if direct-outcome states are learned
and earlier predictions improve, aggregate progress may simply hide very slow
backward propagation.

Scored **509 fresh complete games** (224 singles, 285 doubles) using identical
trajectories controlled by the frozen actor at step 13303. Each scorer retained
its own full recurrent history. Terminal observations were excluded. Compared
actor heads after 67 and 354 updates with the old critic head after 5,016 head
optimizer updates (1,672 learner loops); these training budgets are unequal.

| Time before actual end | Actor, 67 updates: Brier | Actor, 354: Brier | Old critic: Brier |
| --- | ---: | ---: | ---: |
| 0–1 second | 0.2292 | 0.1310 | 0.0377 |
| 1–2 seconds | 0.2367 | 0.1807 | 0.0818 |
| 2–4 seconds | 0.2412 | 0.2115 | 0.1052 |
| 4–8 seconds | 0.2431 | 0.2230 | 0.1236 |
| 8–16 seconds | 0.2442 | 0.2280 | 0.1445 |
| 16–32 seconds | 0.2462 | 0.2356 | 0.1810 |
| 32–64 seconds | 0.2479 | 0.2418 | 0.2182 |
| Over 64 seconds | 0.2497 | 0.2490 | 0.2473 |

On the exact training-eligible direct-outcome cohort, actor Brier improved from
0.2349 to 0.1690 and winner accuracy from 77.5% to 89.1%. Final-second accuracy
reached 93.6%. Improvements beyond the four-second label window were clear,
stronger in doubles, and survived paired bootstrap checks clustered by
environment. About 61% of scored frames were over 64 seconds before termination,
where improvements were tiny.

**Revised interpretation:** both heads learned useful endgame predictions; the
old head was not universally bad. Results support slow spread of useful outcome
information toward earlier states. They do not isolate bootstrapping from
feature generalization or prove eventual opening convergence. Time bands are
conditioned on realized future endings and do not establish global calibration.
Even perfectly calibrated predictions for true 50/50 states have expected Brier
0.25; early-game aggregate Brier cannot distinguish irreducible uncertainty from
failure to recognize advantages.

**Cost:** 5,760,000 physical environment frames in 259.17 seconds including
checkpoint preparation (~22,225 frames/s), zero Discord pauses. Main training
continued unchanged, last observed around 44,300 environment frames/s.
**Gameplay feedback:** this measures forecasts, not changes in play.
**Next questions, not launched:** split the broad >64-second bucket; compare
successive checkpoints on clear early advantages and even positions; revisit
the cheaper critic head in a controlled experiment.
[Report and artifacts](../reports/triage/win_head_endgame_20260909/README.md).

## 2026-09-09 — Full KO cost for the last two team stocks

**Status:** implemented locally; not deployed to the running v21 experiment.
Percent-weighted KOs now use full cost when the victim's team has at most two
stocks before the transition. In singles, 3→2 stays discounted; 2→1 and 1→0 do
not. Team normalization remains; extra final-stock bonuses are not added.

The main run still uses the pinned `rewards_20260907/python-release/libmelee_core.so`.
A build containing this change must be explicitly selected for it to take
effect. **Measured gameplay/throughput effect:** unassessed. **Decision:** retain
the code for a planned reward deployment; do not attribute current-run behavior
to this change. [Specification and validation commands](rewards.md).

## 2026-09-09 — Outcome pretraining and complete-game supervision

**Status:** discussion only; no implementation or run launched. **User question:**
would imitation-time outcome training have initialized a useful predictor, or
must the data be on-policy?

Working hypothesis: completed human replays could supervise earlier states
directly against the final team outcome, avoiding reliance on short-window
bootstrapping to move all labels backward. This may initialize useful stock,
damage, and position features, but estimates outcomes under dataset players'
behavior; the bot's recovery, matchups, and teamwork may differ. Continued
self-play training would adapt it to the bot. This is a proposed benefit,
not a measured result in this project.

Completed self-play games could provide the same direct early-state supervision
with less policy mismatch. That requires retaining/replaying earlier histories,
and outcome targets have substantial variance. No need to restart imitation
solely to test this idea. **Next decision:** whether to compare direct outcome
training with the existing segment-bootstrap method, using held-out complete
games and cost as well as prediction metrics. **Gameplay feedback:** unassessed.

## 2026-09-09 — User gameplay assessment: v21 around 12.5k versus v31 around 20k

**Status:** user-reported gameplay observations, not a controlled match test.
Checkpoint labels are approximate as supplied; the v31 comparison here should
not silently be equated with the separate 19,400 fixed-history probe.

**Run context:** the user identifies v21 as the first real simulator-trained
run, with a much larger batch and a longer period at teacher-KL weight `1e-2`
than the older training experience. Earlier simulator tests in this journal
were shorter experiments, rather than comparable long main runs.

**Observed play:**

- V21 plays more humanlike and noticeably pursues team combos more often.
  The user attributes the combo increase to the team-combo reward.
- V21 does not protect its last two stocks as much. The user attributes this
  to the initial removal of the extra last-two-stock penalties. The later local
  KO-weighting change has not been deployed and cannot explain these observations.
- At approximately 12.5k, v21 seems quite strong, but not as strong as v31's
  approximately 20k checkpoint. V31 had more technically refined execution and
  punishes, alongside a more robotic, higher-KL style toward the end.
- The lower LR appears to have helped the transition from teacher-KL weight
  `1e-2` to `5e-3`. Despite reducing LR to one-third, v21 rapidly became much
  stronger after relaxing the penalty, resembling the user's experience with
  that KL reduction in previous runs.

**Interpretation to test:** substantially lower LR may allow strength gains while
preserving rarer options. The user's reward and LR explanations are recorded as
causal hypotheses supported by their observations, not isolated ablation results.
Different training durations, batch sizes, rewards, backends, and KL schedules
limit direct attribution in the v21/v31 comparison. The user has not yet reported
a specific rare-option retention result or a recovery comparison here.

**Decision:** use both strength and the quality/variety of actual play to judge
future changes. Track team-combo attempts, late-stock preservation, technical
execution/punish refinement, and rare options through subsequent checkpoints.
No training settings changed in response to this feedback.

## 2026-09-09 — Future parameter annealing

**Status:** user-proposed future experiments; no schedules selected or launched.
Consider annealing **learning rate and teacher-KL penalty** as training deepens,
including starting future runs at a substantially lower LR.

The user is also interested in annealing **damage and stock reward weights**,
conditional on getting a useful game win/loss learning signal from the predictor.
This requires more than an accurate auxiliary forecast: the current run's
win-advantage weight is zero, so the win signal has not yet been established as
a successful policy-training objective. The schedule directions, endpoints,
timing, and criterion for relying on the win signal remain undecided.

**Questions for a future design:** which change to test first; whether to schedule
by experience or measured progress; whether lower LR retains rare options; and
whether a validated win objective can support reducing reliance on shaped
rewards while preserving strength. Keep these as separate experimental questions
until a concrete comparison is agreed.

## 2026-09-09 — Occasional respawn-platform waiting

**Status:** user gameplay report and completed reward-code check; cause unresolved.
The user observes occasional waiting on the respawn platform while a teammate
needs help. **User clarification, September 9: Sheik on v21 checkpoint 13,500,
waiting several seconds.** Exact frame duration, stage, and replay example are
not yet identified. Do not treat this as a measured frequency or confirmed
regression, or assume it waited for the platform's full timeout.

**Further user clarification, September 9:** noticed twice, not a consistent
behavior. The user considers leftover imitation behavior a plausible explanation
and does not view the reward-mask check as explaining it. Retain as an occasional
observation to watch; no reward change or dedicated investigation is requested.

The September 7 migration masks movement, stalling, ledge, and Zelda shaping on
transitions involving death states or eliminated players. The older NumPy reward
already excluded the teleport out of death from approach credit. However, native
`Rebirth` and `RebirthWait` are actions 12 and 13, outside the death mask (0–10):
platform waiting still counts as active. There is no special reward for waiting
or explicit respawn-platform idle penalty.

The existing doubles approach rule is disabled whenever the player is horizontally
between two active opponents, regardless of height. This can remove the immediate
approach incentive for descending from the platform. The offstage-stalling rule
uses geometry, not idleness: within the stage's horizontal edges, its configured
threshold of 50 starts penalizing positions above y=110 (or below y=-50).
Both the horizontal approach gate and this stalling geometry predate the migration.
Team rewards still include the teammate's damage/KO outcomes while a player waits.

Seven synthetic transition checks ran against the **same pinned September 7
native library selected by the actor-head launcher** on training-host, under Discord
priority. At x=0/y=60, stationary action 13 had zero own shaping; descending one
unit between opponents also earned zero approach. With both opponents to one
side, the same descent earned +0.0004472 team reward. At y=120, stalling cost
was −0.0008333 per frame. Ten damage to the teammate gave −0.05 team reward and
to an opponent +0.05. The death-to-respawn teleport earned zero approach.
All assertions passed; guard wall time 0.10 seconds, zero Discord pauses.
These are constructed reward inputs, not sampled gameplay or timing measurements
of actual platform behavior. No training or simulator gameplay changes were made.

**Interpretation:** the new masking does not exempt the controllable platform
state, so it is not an established explanation. A pre-existing gap in immediate
engagement shaping is plausible, but whether waiting is newly learned, inherited,
or situational requires observed trajectories. **If it warrants a later check:** examine a matching
Sheik/v21-13,500 episode, including when platform control becomes available,
chosen inputs, teammate/opponent positions, and departure timing. Compare an
earlier checkpoint before attributing this behavior to a particular intervention
or proposing a reward or simulator change.

## 2026-09-09 — Win-head progress follow-up

**Status:** completed. Compared the actor at **744 head updates, step 13693**
with the previous check's **354 updates, step 13303**, and old critic. Kept step
13303 controlling the games with the previous seeds/layout and each scorer's
own full recurrent history, so a change in behavior does not confound head
progress. Retain the original time bands and additionally split >64 seconds
into 64–96, 96–128, 128–192, and >192 seconds.

Artifacts: `reports/triage/win_head_followup_20260909_1629/` on training-host in
`~/git/slippi-ai`; `snapshots.json` records the actual frozen checkpoint steps.
Attach: `ssh -t training-host 'tmux attach -t win-head-followup'`.
Log: same artifact directory, `run.log`; Discord pauses: `priority.jsonl`.
The guarded evaluation uses the main run's pinned September 7 native library,
with GPU preallocation disabled. Main training settings remain unchanged;
pre-evaluation observed throughput was approximately 44,000 environment frames/s.

**Results:** all 509 games (224 singles, 285 doubles) reproduced, with previous
actor and old critic scores bit-for-bit identical to the original evaluation
in every original time band. No truncated games. Latest versus previous Brier:

| Time before end | 354-update actor | 744-update actor |
| --- | ---: | ---: |
| 0–1 second | 0.1310 | 0.1056 |
| 2–4 seconds | 0.2115 | 0.2027 |
| 4–8 seconds | 0.2230 | 0.2182 |
| 8–16 seconds | 0.2280 | 0.2244 |
| 16–32 seconds | 0.2356 | 0.2332 |
| 32–64 seconds | 0.2418 | 0.2401 |
| Over 64 seconds | 0.2490 | 0.2484 |
| 64–96 seconds | 0.2477 | 0.2468 |
| 96–128 seconds | 0.2491 | 0.2485 |
| 128–192 seconds | 0.2498 | 0.2494 |
| Over 192 seconds | 0.2502 | 0.2503 |

The exact direct-outcome cohort improved from 0.1690 to 0.1505 Brier and 89.1%
to 90.8% winner accuracy. Final-second accuracy reached 94.4%; at 4–8 seconds,
76.6%, up from 72.7%. Paired environment-cluster bootstrap intervals favor the
latest head through the 128–192-second band, although the long-horizon effect
is tiny. Beyond 192 seconds there is no clear change. The old critic still has
better Brier across the original bands, with much more training; at 32–64 seconds
it scores 0.2182 versus the latest actor's 0.2401.

Comparable online 100-update reporting windows improved whole-game Brier from
0.24395 to 0.24225 and accuracy from 56.2% to 58.0%. Opening Brier remains almost
unchanged, 0.24999 to 0.24993. These online aggregates contain earlier forecasts
scored on game completion and different visited states; the fixed-game comparison
is stronger evidence of progress.

**Cost and decision:** 5,760,000 environment frames in 228.22 seconds including
snapshot preparation (~25,239 frames/s), zero Discord pauses. Main RL continued
unchanged at approximately 44,029 frames/s at step 13724. Continued gradual
prediction improvement is established; an opening breakthrough or a causal
bootstrapping mechanism is not. No additional objective/configuration change.
**Gameplay feedback:** no new assessment tied to this head comparison.
[Detailed report](../reports/triage/win_head_followup_20260909_1629/README.md).

## 2026-09-09 — Expected predictability of doubles endgames

**User gameplay perspective:** the large majority of game endings are very skewed
2v1s, usually lasting at least another 15–30 seconds after the transition to 2v1.
The user expects the team of two to win at least approximately 90% of these
situations, and expects final-second prediction accuracy eventually to exceed
99%, with 2–4-second and earlier predictions continuing to improve. These are
expectations from watching play, not measured conversion rates from this probe.

The latest 744-update head's **doubles-only** winner accuracy is 92.9% in the
final second, 85.2% at 2–4 seconds, and 69.1% at 16–32 seconds. Corresponding
Brier scores are 0.1085, 0.1949, and 0.2276. The reported overall 94.4% final-second
accuracy includes singles (98.3%). Doubles scores include all four perspectives,
including eliminated teammates; current time-band aggregates do not identify
which states are 2v1.

**Interpretation:** the user's description gives a concrete reason to expect
substantial remaining head improvement in these endgames. Irreducible uncertainty
in even openings should not be used to dismiss missed, observable late-game
advantages. **Proposed next diagnostic, not launched:** condition on actual
2v1 states and elapsed time since that transition, record stocks/percents, and
compare forecasts for the team of two with its empirical conversion rate.
Separate live and eliminated player perspectives. This can test whether the
head recognizes the advantage promptly rather than only just before termination.

## 2026-09-09 — Shared policy/value trunk: cost assessment

**Status:** architecture discussion and code/configuration inspection only; no
implementation or benchmark launched. The user asks whether sharing policy and
value features would substantially shorten each training step, recalling that
the old critic win head avoided the actor head's extra overhead.

**User clarification:** sharing the actor/value trunk is a separate, overall
training optimization, independent of win-head placement. The user does not
consider the win head's location particularly important if implemented properly,
and is comfortable attaching it to the critic while actor and critic remain
separate. The earlier response conflated the architecture question with fixing
the current win-head overhead; keep these as independent decisions. This is
not a request to switch the running experiment's head or architecture now.

The preserved checkpoint confirms a **three-layer, width-1536 actor trunk** and
a **one-layer, width-768 critic trunk**, both `tx_like` with LSTM recurrence.
These are not two equally expensive networks. The old win head reused critic
features; it did not require the additional full actor forecasting pass used
by the current implementation. The measured actor-head switch reduced throughput
from 52,667 to 45,496 environment frames/s in the recorded warm startup comparison.

At step 13780, the existing log reports approximately 13.93 seconds total,
with teacher 1.83, value 0.99, actor win forecasts 2.34, PPO update 4.53, and
post-update evaluation 1.57 seconds. These internal phase clocks surround
asynchronous JAX submissions and are **not synchronized GPU cost attribution**;
the roughly one-second value clock must not be treated as a proven savings
bound. End-to-end throughput was 44,094 environment frames/s at this observation.

**Assessment:** efficient sharing could remove separate critic work, but there
is no evidence for a dramatic speedup for these unequal model sizes. Real savings
require a prototype and end-to-end comparison. Sharing also changes learning:
value-loss gradients would affect the actor, the current critic takes three
optimizer updates per policy update, and policy/value histories use different
action-delay alignment and training coverage. Merely tying weights does not
ensure that their recurrent passes can be merged. The frozen imitation teacher
and policy KL evaluation remain separate work.

Evaluate a future shared-trunk experiment on overall step time, memory, learning
per sampled frame and per wall-clock time, and gameplay quality/variety. The
current smaller critic limits the obvious duplicated compute, but win-head
placement should not define or constrain that architecture comparison.

**Requested quantitative estimate:** roughly **7% less wall time per training
step**, approximately 14 seconds → 13 seconds, with **5–10%** as a rough planning
range if value learning can be efficiently folded into the existing policy pass.
This is an engineering estimate based on the smaller critic and current phase
clocks, not a measured shared-trunk result, confidence interval, or guaranteed
bound. Additional recurrent coverage or different update scheduling could change
the result; the asynchronous phase clocks do not prove the saving.

**Separate implementation idea, not tested:** collect win forecasts during rollout inference
where actor features already exist, potentially avoiding the separate actor
forecasting pass without sharing policy/value trunks. This would require checking
observation timing, rollout endpoints, recurrent state, resets, forecast precision,
and runtime cost against the current pre-update predictions. No speedup is claimed.

## 2026-09-09 — Stage the training-host install on the new NVMe

**Status:** initial copy, full checksum verification, environment relocation,
and main-workflow validation completed. The old install remains in place;
production cutover/restart has not been performed.
The user installed an NVMe at `/mnt/nvme-data/slippi-ai` and requested copying
the entire `~/git/slippi-ai` install, including experiments/data and preferably
the existing environment, then validating it before considering removal of the
old install. No removal or production cutover is authorized by this task.

The server had rebooted for the installation: old training/Discord tmux sessions
were absent, GPU idle, and the Discord activity endpoint unavailable. The source
install occupies approximately 455 GiB. The full `rsync -aHAX` copy completed in
about ten minutes: 123,493 entries, 489.77 GB logical data, 488.23 GB transferred,
with hard links and all three virtual environments preserved. The old install
is retained. Full checksum comparison precedes any target path relocation.

The main environment includes custom TensorFlow `2.20.0.dev0+selfbuilt`, built
for CUDA 12.8.1 with `compute_120`, and JAX 0.10.0 with CUDA 12.9 packages.
The user recalled possible CUDA 13 specifics; preserve the actual working stack
rather than reinstalling from that recollection. Baseline CPU imports succeed.
An existing pip metadata conflict (`tf-keras` 2.19 requires TensorFlow <2.20)
predates the copy; do not silently replace the custom TensorFlow build to hide it.

Found 371 absolute internal symlinks to retarget, largely between copied venvs.
External dependencies include the pyenv interpreter, libmelee checkout, and
simulator checkouts outside this install. The actual actor-head run uses its
preserved source snapshot under `reports/triage/policy_win_probability_20260909/source`,
not the older code in the server install's top-level `slippi_ai` directory.

Audit scripts/logs: `~/slippi-ai-migration-20260909/` on training-host.
Copy session `slippi-ai-copy` completed; checksum/relocation session
`slippi-ai-verify` follows it. Prepared validation: framework GPU gradients,
10-second toy imitation, and three isolated native RL updates from a disposable
checkpoint whose path metadata points at the new copy. The user explicitly
authorized these bounded checks with Discordbot offline; no additional approval
was needed and no fake activity endpoint was used.

**Completed validation:** full raw-copy checksum comparison had no differences.
Retargeted 371 internal absolute symlinks and updated 68 venv text files. All
164 main-environment package versions match; all three venvs activate under the
new prefix. GPU TensorFlow forward/gradient and JAX FP16 compiled forward/gradient
checks passed without mapping files from the old install. Three JAX learner and
30 native reward tests passed. The TensorFlow LSTM imitation run logged through
step 333 in its ten-second training window; its periodic step-1 checkpoint loads
with finite parameters. Native RL resumed from step 13795 and saved step 13798,
with exactly +3 policy and +9 value optimizer steps and finite parameters.
The production checkpoint copies remain byte-identical after the tests.

**Runtime finding:** fresh shells selected CUDA 12.0's `/usr/bin/ptxas`, too old
for Blackwell. The successful compiled TensorFlow LSTM test explicitly selected
the existing CUDA 12.8 toolkit, matching the user's shell configuration. An
earlier tiny GRU/CUDA-12.9 test stalled; model shape and toolkit both changed
for the successful representative test, so the cause of that stall is not isolated.
JAX uses its normal bundled toolchain. No package versions were changed.

**Cost and scope:** copy 597 seconds, full checksum pass about 464 seconds.
The three-update RL canary processed 57,600 environment frames in about 172 seconds
including startup/compilation/saves (~335 frames/s); this small canary is not a
production performance comparison. Zero Discord pauses during the authorized
offline checks. Non-root copying made 30 previously root/tcpdump-owned historical
entries owned by the local user, with content/modes retained. The existing tf-keras metadata
warning is unchanged. Full details, external dependencies and the remaining
historical-path cutover handling are in [the migration notes](nvme_migration.md).

## 2026-09-09 — Archive old runs and stage the raw replay dataset

**Status:** experiment archive and replay ZIP complete; only the dataset copy
remains in progress, running independently in tmux. This
follows the verified NVMe installation copy. The user approved keeping the
current v21 JAX run, v21 imitation source, v31 comparison run, and Discordbot
model files on the NVMe. The other 111 experiment directories were moved to
`/mnt/bulk-public/media/melee-ai/experiments/slippi-ai-nvme-20260909/`, with a
successful rsync transfer plus file-size and unchanged-source checks before
removing each NVMe copy.
Symlinks preserve existing experiment references. The archive reclaimed
200,011,441,599 bytes (about 186 GiB). All 111 links resolve, the kept run
directories remain on the NVMe, and all 19 Discordbot model files remain in
place. Existing network backups and the original home-drive installation are
retained.

Updated the local training-host sync/pull defaults and current workflow examples
to `/mnt/nvme-data/slippi-ai`. Shell syntax checks and both dry runs passed.
Historical paths and unrelated workstation paths are preserved.

Collected 13,470 replay files (80.82 GB) from the requested server replay mount
and local `discordbot/replays`. Exact SHA-256 deduplication removed 46 copies,
leaving **13,424 unique replays** in the **19.37 GB**
`phillip_doubles_sep_2026.zip`. Every ZIP member was read back and hash-checked;
both published copies in the network Raw root and NVMe Raw root match the
archive hash. Source replay files remain in place.

The dataset sync covers 204 existing ZIPs (1.427 TB), preserving the Player
hierarchy and excluding `Slippi_Public_Dataset_v3.zip`. Its resumed four-stream
inventory also includes the newly published Phillip ZIP, for 205 ZIPs and
1,446,587,988,281 bytes total. Initially, separate full checksum passes added
redundant reads and competed with transfers. The user asked to remove that
overhead. Both jobs now use rsync's normal transfer checksums and lightweight
inventory checks, with no second full-data scan.
This stages the compressed inputs; extraction/preprocessing is a later task.

Audit: `~/slippi-ai-data-20260909/` on training-host and local
`reports/triage/nvme_data_20260909/`. Runtime, keep list, and transfer details:
[Migration notes](nvme_migration.md#experiment-archive-and-raw-dataset--september-9-follow-up).

The user approved leaving the remaining dataset copy unsupervised. Completion
is recorded in `~/slippi-ai-data-20260909/raw_sync.completed` and
`raw_sync_result.json`; the running stage is logged in `sync_raw_parallel.log`.
No agent session or open SSH connection is required for the tmux job to finish.


**Raw-copy completion update, 19:24 UTC:** all 205 archives and
1,446,587,988,281 bytes finished transferring. Normal rsync transfer checksums
and the file-size inventory passed. The completion marker and result JSON are
present; no additional full-data checksum pass was performed. About 2.1 TiB
remains free on the NVMe after staging.

## 2026-09-09 — Pretraining readiness and SQLite catalog

**Status:** existing changes committed; data/upstream audit and SQLite
implementation complete; real-replay pilot prepared but not launched. The user
authorized steps 1–5 of the readiness plan, with a maximum of 1,000 pilot
replays. No new imitation or RL training is authorized at this stage.

The catalog replaces whole-file parser bookkeeping with transactional replay,
source-member, archive-progress, and dataset-selection tables. JSON metadata
stays queryable through indexed fields and a player view. Existing Parquet
fields remain unchanged. Train/test splitting now keeps all perspectives and
opponent permutations from one replay together. Winner metadata treats missing
stocks/end events, quits, and unadjudicated outcomes as unknown rather than
inventing eliminations. Legacy imports preserve their original labels; the
fresh full parse will produce the stricter labels.

Validation: 11 focused metadata, selection, migration, rollback, resume,
deduplication, and split tests pass locally and on training-host. The existing
win-head/learner baseline passed 17 tests before its experimental commit.
The simulator reward companion is `c16cf7a1`; the Slippi-AI reward evidence,
win-head baseline, Discord default, and workflow/journal commits are listed in
[the readiness audit](pretraining_readiness.md).

Upstream frameskip has IL, RL, and inference source, but the inspected RL branch
rejects nonzero delay and leaves batched frameskip inference unimplemented.
Our native doubles path is therefore not ready to enable it. Tech/ledge masking
also needs proper data/inference integration before the small-model stage;
the existing flag alone does not provide it. Both are runtime transformations
and do not block preserving full-rate replay data now. The planned IL win head
remains a reasonable initialization prior for RL, not a substitute for RL
calibration.

The pilot manifest contains exactly 250 members from each of four original ZIPs:
ranked singles, Cody recordings, Milkman doubles, and Phillip bot recordings.
It will measure parsing, metadata updates, errors, output sizes, and outcome
coverage, then verify sample files through the production training reader and
check held-out replay separation. A fresh full output root avoids carrying old
processed flags into the requested complete reparse.

Server artifacts and prepared launchers:
`/mnt/nvme-data/slippi-ai/reports/triage/pretraining_readiness_20260909/`.
Pilot root: `data/pretraining_pilot_20260909`; full root:
`data/pretraining_20260909`. Both launchers use 32 CPU workers and disable GPU
visibility. The isolated source snapshot uses the existing decomp simulator
Python path because the venv's default editable simulator points at the older
alt checkout. No installed package was replaced.

**Launch constraint:** the Discord activity endpoint is still unavailable after
the reboot. The required wrapper waits in that state. The earlier exception
covered bounded NVMe migration checks; this new pilot/full preprocessing needs
either a working activity endpoint or a user-authorized offline exception.
Throughput, disk projection, and real-replay compatibility remain unmeasured
until the pilot runs; no metadata or training speedup is claimed yet.


**Pilot completion update:** the user approved running the CPU pilot with
Discord offline and requested an explanation of the SQLite design afterward.
The pilot retained exactly the same 1,000 source members through the retry.
It exposed and fixed an unset-optional-field Parquet serialization failure,
then produced 992 successful source parses and 908 eligible files. Existing
player filters leave 907 usable games, with an 817/90 whole-game split and
806 resolved outcomes. A follow-up metadata-only correction recognizes ports
that disappeared after an observed zero stocks, recovering 377 doubles wins
without rewriting frame files. Fourteen focused tests pass on both machines.

Compressed Parquet occupies 204.1 MB. The corrected parsing/selection/reader
checks took 9.06 seconds, and the outcome refresh took 1.88 seconds; startup,
manifest preparation, diagnosis, and the failed initial attempt are excluded
from those timings. No Discord pauses occurred during the authorized offline
CPU work. Twelve sample Parquet files passed the production reader.

A separate metadata-only test used synthetic 1,000/100,000-row catalogs derived
from the sampled metadata; it parsed no additional replays. At 100,000 rows,
updating 128 records took median 265.71 ms for a durable pickle rewrite versus
3.33 ms for SQLite (five updates, exact final-content equivalence checked).
This roughly 80× improvement applies to incremental metadata bookkeeping,
not the full parser or training. The pilot's initial tiny-store timing included
different work in each path and should not be used as a comparative benchmark.

The archive directory inventory reports 1,885,396 replay members. A rough disk
projection is 280–445 GB for compressed Parquet, with 2.20 TB currently free.
Source heterogeneity limits that estimate. Full preprocessing remains prepared
but unlaunched at the user's requested pilot/explanation milestone.
See [the completed readiness audit](pretraining_readiness.md) and
[SQLite storage and measured costs](sqlite_metadata.md) for details and artifacts.


## 2026-09-09 — Full preprocessing launch and bounded throughput work

**Status:** running, then left uninterrupted to finish at the user's request.
Launched the complete 205-archive / 1,885,396-member input set at 20:03 UTC in
`pretraining-full`, using the fresh NVMe output root and CPU offline exception.
The worker script automatically creates the filtered SQLite dataset selection
after parsing. No IL/RL training or Discord restart was launched.

The user requested at least roughly 500 SLP/s, ideally closer to 1,000, after the
initial 32-worker run reached only 140–180/s. CPU/I/O inspection showed unused
cores rather than disk saturation. At 128 workers the unchanged parser reached
about 290/s. Profiling identified item conversion over empty frames and, for
SLPZ collections, Python byte-by-byte reconstruction. Kept only changes with
complete output-equivalence evidence: sparse item processing, cached ZIP reads,
and vectorized SLPZ reconstruction. Component comparisons and test coverage
are recorded in [the readiness audit](pretraining_readiness.md).

Live 30-second windows measured 561 source members/s (555 new eligible outputs/s)
at 128 workers and 586 members/s (581 new eligible outputs/s) at 192 workers.
These windows cover different source portions; they are operational rates, not
matched full-pipeline speedup benchmarks. No compression quality or observation
fields were reduced. Twenty-four focused tests pass on both machines.
Controlled restarts preserved completed ZIPs and partial-member progress.

At 20:26 UTC the catalog contained committed progress for 583,178 input members
(31%), 575,292 eligible outputs, and five complete archives. The remaining
archives continue without an agent connection. The user then emphasized
finishing over further tuning, so an undeployed scheduling experiment was
removed and no additional runtime changes are planned. Current setting: 192
CPU workers, GPU visibility disabled, zero Discord pauses during measured
windows. Future source mix may change throughput.

Server log: `reports/triage/pretraining_readiness_20260909/full.log` under the
NVMe install. Runtime scripts and component/rate reports remain ignored; the
retained code and this record are committed. Use the new summary command with
`--db data/pretraining_20260909/metadata.sqlite` to inspect live progress.
