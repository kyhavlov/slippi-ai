# Terminal repair and critic-only recalibration — September 30, 2026

The broken joint run and corrected critic-only retraining are stopped. After
three confirming held-out checks, the user approved the critic handoff and
[v55 joint training](v55_win_only_2026_09_30.md) launched at 21:12 UTC. The
dated sections below preserve the repair, early uncertainty and final evidence.

## Active run

- Experiment: `rl_win_only_critic_repair_2624x80_20260930`.
- W&B: `rwshluav`.
- Attach: `ssh -t training-host 'tmux attach -t win-critic-repair'`.
- Server log: `/mnt/nvme-data/slippi-ai/reports/triage/win_only_terminal_repair_20260930/critic.log`.
- Experiment directory: `/mnt/nvme-data/slippi-ai/experiments/jax/rl/rl_win_only_critic_repair_2624x80_20260930`.
- Restore: the original pre-warmed critic checkpoint at 8,264 accepted value
  updates, retaining critic Adam. The 7k actor/critic are not used as seeds.
- Frozen: original imitation actor, teacher and policy optimizer; policy step
  remains zero. PPO epochs are zero, with no automatic transition to actor RL.
- Retained configuration: 2624 environments × 80 frames, 3 × 2496 learning
  perspectives, learning rate 1e-5, gamma one, terminal ±5/0 only, five stages,
  the existing names/characters/controller nerfs and scenario proportions.
  Save numbered critic checkpoints every 1000 total value updates, plus the
  rolling save. The source already has one safely rejected value update.
- Discord priority remains enabled; no pause in the canary or first production
  check. JAX preallocation is disabled and GPU memory is reserved for the bot.

The prior joint run `7hb3hs1v` stopped at 18:42 UTC. Its last logged policy/value
counters are 7850/7849; the retained rolling checkpoint is step 7837, with
policy/value counters 7837/7836. All original checkpoints/logs remain, and that
latest save is separately hard-linked as `stopped_joint_latest.pkl` in the
repair artifact directory. SIGINT did not finish shutdown; the existing
Discord-priority wrapper's SIGTERM handler shut down its process group.

## Fix and tests

The shared Python outcome adapter now gives an actual completed match result
priority over a coincident practice cutoff. Enabled real match-clock adjudication
also takes precedence. Natural wins, losses and simultaneous zero-reward draws
therefore produce incoming terminal rewards and stop the return. Pending KO
animations, non-final KOs, ordinary escapes and 30-second practice cutoffs still
bootstrap while the match is unresolved. Reset timing and native simulation
are unchanged.

All **34 focused tests pass**. Coverage includes result/cut collisions through
the native reward kernel and JAX return calculation, all player formats,
pending/final/non-final KOs, both winners, simultaneous elimination, clock
adjudication, no reward across reset, reset flag clearing, mixed live rollouts,
and exclusion of artificial cuts/reset/invalid rows from terminal calibration.
The existing edgeguard rollout test's assumption that every ending was a cut
was replaced with team-elimination, terminal/cut exclusivity and reset checks.

Runtime code changes are restricted to the outcome adapter and the existing
return-calibration integration. The new runtime snapshot is based on the old
pinned joint runtime; the native library is unchanged. `runtime_manifest.json`
retains hashes. Existing numerical guards remain active.

## Restrained monitoring

There are **four new W&B series total**: predicted value and mean absolute
error on the observation immediately before a real practice terminal, each
aggregated for attackers and defenders. No character, stage, percentage, KO
direction or scenario expansion was added to those plots. Counts and actual
target means reuse the existing return-calibration JSONL. Actual targets can
include occasional attacker losses/defender wins; comparisons use the observed
means rather than assuming every target has the same sign.

An existing task monitor was updated, not duplicated. It checks approximately
every 30 minutes, reports meaningful progress/problems, and stays quiet otherwise.
It verifies critic progress, frozen actor, finite state, new versus inherited
rejections, checkpoint saving, throughput and Discord pauses. It also checks
existing full-game calibration with sufficient cohort maturity. A small local
fixed-seed probe supplies independent checkpoint comparisons at useful milestones.
No additional server evaluation jobs run alongside training. Monitoring does not
automatically launch fresh policy RL or change settings.

## Validation and first learning evidence

A full-size **40-update canary** passed finite-state and exact frozen-weight/
policy-optimizer checks. The critic changed, its counter advanced 8264 → 8304,
and its rejection counter stayed at the inherited one. Steady end-to-end
throughput after startup averaged **80,230 env frames/s**; elapsed canary time
was 161.4 seconds, with no Discord pauses. Production starts separately from
the untouched 8264-update source, not from the canary's changed weights.

The before/after held-out comparison uses **the exact same 3,436 attempts**,
with identical boundaries and rewards. The imitation policy is frozen.

| Pre-terminal statistic | Warmed starting critic | After 40 canary updates |
| --- | ---: | ---: |
| Attacker mean prediction | −0.470 | +3.490 |
| Attacker MAE | 5.369 | 1.675 |
| Defender mean prediction | −0.360 | −2.684 |
| Defender MAE | 4.438 | 2.099 |

Attacker target mean is +4.840 across 812 perspectives; defender target mean
is −4.727 across 220. The slight differences from ±5 reflect the rare opposite
outcomes. For the 277 resolved 2v1 bottom-KO attempts specifically, attacker
pre-terminal mean moves **−0.735 → +3.360**, and MAE **5.735 → 1.882** against
actual +5 targets. This demonstrates learning from the repaired boundary on
positions outside the training seed.

It is not a readiness declaration. On 38 pending top combo KOs, mean attacker
endpoint value moves **+3.855 → +5.411**, with preceding-frame mean +6.302:
some values now overshoot and need further calibration. The monitor must retain
this check rather than watching only the newly repaired terminal states.
2v1 ground/air/ledge escape endpoint means rise from −.475/+.043/−.414 to
+.969/+1.639/+1.167. These are predictions only; this check does not establish
escape accuracy against actual continued outcomes.

At the first production status check, **62 additional value updates** are
accepted (total 8326), policy updates remain zero, and no new value rejection
or Discord pause occurs. End-to-end rate including startup averages 78,625 env
frames/s. Early online windows also show falling terminal errors; mature
full-game comparisons are not available this soon after launch.

## Next decision

Continue critic-only training and assess disjoint terminal-calibration windows,
fixed held-out endpoints, pending top-KO values and existing full-game forecasts.
Require sustained improvement and a confirming held-out check, not just low
bootstrapped training loss. Escape continuation calibration remains an explicit
uncertainty. Review readiness with the user before starting fresh policy RL from
the original imitation actor and corrected critic. No actor restart is scheduled.

Local artifacts: `reports/triage/win_only_terminal_repair_20260930/`, including
`stop.json`, `critic_config.json`, launch scripts, `check/`, `tests.log`,
`runtime_manifest.json`, `heldout_initial/`, `heldout_after40/`,
`heldout_comparison_40.json`, `status.py`, `status_latest.json`, and
`monitor_state.json`. `probe.sh CHECKPOINT OUTPUT_DIRECTORY` and
`analyze_probe.py OUTPUT_DIRECTORY` reproduce the fixed held-out check.

## 19:42 UTC monitoring — improvement sustained through 1,000 new updates

The production run is healthy at **1,014 additional critic updates** (total
9,278), policy step zero. At +1,000 the exact actor, teacher and policy-optimizer
hash checks pass; critic state is finite and has changed. Rejection count remains
at the inherited one, loss scale 1024, gamma one, zero Discord pauses. Rolling
and numbered checkpoints advance. Recent end-to-end throughput is 79,493 env
frames/s. No settings or training process changed.

Across five disjoint 200-update log windows ending at total value update 9,278,
attacker MAE is 1.226 → .523 → .440 → .398 → .370; defender MAE is
1.364 → .730 → .592 → .515 → .470. The latest window contains 27,134 attacker
and 11,606 defender perspectives: mean predictions +4.868/−4.769 against actual
target means +4.897/−4.833. These are count-weighted flushed log windows; each
flush can include the short interval preceding its logged step.

The fixed local probe of immutable `value_009000.pkl` (**+736 updates**) completed
in 50.3 seconds on GPU 1 and reproduced all **3,436 identical attempts**, boundary
flags, ending frames, roles and rewards. Optimizer counters stayed at 0/9000.
The diagnostic tmux session exited normally; output is retained in
`heldout_value9000.log` and `heldout_value9000/`.

| Held-out pre-terminal MAE | Starting critic | +40 canary | +736 production |
| --- | ---: | ---: | ---: |
| Attacker, 812 perspectives | 5.369 | 1.675 | .364 |
| Defender, 220 perspectives | 4.438 | 2.099 | .435 |

At +736, mean predictions are +4.806/−4.774 versus target means +4.840/−4.727.
For 277 resolved 2v1 bottom KOs, attacker prediction is +4.966 and MAE .315;
defender prediction −5.120 and MAE .371. The 38 pending top-combo KO attempts
also improve: attacker preceding-frame mean +6.302 → +5.139 and endpoint
+5.411 → +5.117. Their defender endpoint is still −4.268. Escape predictions
remain varied; 2v1 ground/air/ledge attacker endpoints are +1.880/+2.487/+2.060,
with defender means −1.650/−2.135/−1.686. Actual escape continuations remain
unmeasured, so these numbers do not establish escape calibration.

Existing full-game forecasts are mixed. Comparing disjoint forecast cohorts
8300–8599 and 8600–8899, allowing at least 360 updates for the latest cohort
to mature, 2v1 starting-state MSE improves 13.925 → 12.757 (5,688/5,592
perspectives). At two minutes into matches, 1v1 MSE improves 18.698 → 18.153
and 2v2 16.672 → 16.180. Four-minute 1v1 is 16.091 → 15.814 (400/460),
but 2v2 rises 13.653 → 15.191 (628/676). Starting-state 1v1/2v2 remains
near MSE 25. This is strong sustained practice-terminal progress, with more
modest and uneven full-game evidence. Continue the authorized critic-only run
and periodic checks; no actor-training handoff recommendation yet.

Artifacts: `status_20260930_1942.json`, `calibration_1942.jsonl`,
`trends_1942.json`, `heldout_comparison_9000.json`, updated `monitor_state.json`.

## 20:16 UTC monitoring — continued gains at +1,736 held-out updates

Production reaches **1,751 new critic updates** (10,015 total), with policy step
zero, finite latest forward/gradient/update checks, no new rejected updates and
no Discord pauses. The latest scheduled exact frozen-weight check remains the
passing +1,000 verification; the next is due at +2,000. Dynamic loss scale has
increased normally from 1024 to 2048. Checkpoints advance through
`value_010000.pkl`; latest 200-update throughput is 79,535 env frames/s.

Disjoint 200-update log windows 9416–9615, 9616–9815 and 9816–10015 give
attacker MAE .341 → .315 → .295 and defender .429 → .413 → .385. Latest
predictions +4.907/−4.807 match target means +4.905/−4.844 across 26,897/11,530
perspectives. Counts, biases and target means are retained in `trends_2016.json`.

The immutable 10,000-value-update checkpoint (**+1,736 retraining updates**)
completes the same local GPU 1 probe in 51.7 seconds. All 3,436 attempts,
metadata, boundaries, ending frames, roles, rewards and ending player states
match the initial probe exactly; optimizer counters remain 0/10000. The named
`critic-heldout-10000` session exits normally and its visible tee log remains
at `heldout_value10000.log`.

| Held-out pre-terminal MAE | +736 | +1,736 |
| --- | ---: | ---: |
| Attacker, 812 perspectives | .364 | .280 |
| Defender, 220 perspectives | .435 | .340 |

Mean predictions are +4.875/−4.770 against actual target means +4.840/−4.727.
For the 277 resolved bottom 2v1 KOs, attacker/defender prediction is
+5.031/−5.099 and MAE .241/.305. Across the 38 pending top-combo KOs, the
attacker preceding-frame mean settles to +5.000 and endpoint to +5.053
(previously +5.139/+5.117). Defender endpoint moves from −4.268 to −4.058,
so that side still lags. 2v1 ground/air/ledge escape attacker endpoints are
+2.192/+2.797/+2.314; defender endpoints −1.721/−2.188/−1.730. These remain
predictions without observed escape continuations.

Mature full-game forecast cohorts 8900–9199 versus 9200–9499 (both allowed
more than 360 updates after their final forecast step) show 2v1 starting-state
MSE 13.268 → 12.457, with 5,784/5,754 perspectives. Singles MSE improves at
two minutes, 18.346 → 17.032 (1,848/1,878), and four minutes,
16.136 → 13.934 (496/486). Doubles remains uneven: two-minute MSE is
15.896 → 15.933 (5,744/5,588), and four-minute 13.653 → 14.913 (764/772).
Starting-state singles/doubles MSE remains around 25. These cohorts contain
different games and support trend monitoring rather than a paired accuracy
comparison. Continue the authorized critic-only run; no settings change,
stop/restart or actor-training handoff.

Artifacts: `status_20260930_2016.json`, `calibration_2016.jsonl`,
`trends_2016.json`, `heldout_value10000/`, `heldout_comparison_10000.json` and
updated `monitor_state.json`.

## 20:49 UTC monitoring — steady improvement, no new checkpoint probe due

At 10,746 total value updates (**+2,482**), the run is active, policy step zero,
with advancing rolling saves, no new rejection (count still one inherited),
loss scale 2048, gamma one, finite latest checks and zero Discord pauses.
At +2,000, exact actor/teacher/policy-optimizer hashes pass and full state is
finite. Recent throughput is 78,914 env frames/s. Latest numbered checkpoint
is still 10,000, already evaluated; the next probe awaits a new numbered save.

Disjoint 200-update windows 10147–10346, 10347–10546, 10547–10746 show
attacker MAE .283 → .267 → .256 and defender .361 → .355 → .332. Last
window has 27,995/12,060 perspectives, mean predictions +4.883/−4.796 versus
target means +4.901/−4.839. This continues the prior .295/.385 improvement.

Mature forecast cohorts 9500–9799 versus 9800–10099, each given more than
360 updates for completion, remain mixed: 2v1 starting MSE 11.742 → 12.149
(5,805/5,838 perspectives); 1v1 two-minute MSE 16.501 → 16.898
(1,886/1,898), four-minute 15.639 → 15.127 (474/472). Doubles improves
modestly: two-minute 15.763 → 15.633 (5,724/5,656), four-minute
14.370 → 13.548 (692/768). No sustained broad full-game accuracy conclusion
or handoff recommendation. The prior identical-trajectory held-out check at
+1,736 remains the latest, with attacker/defender MAE .280/.340. Continue
critic-only training and monitoring, with no configuration or process changes.

Artifacts: `status_20260930_2050.json`, `calibration_2050.jsonl`,
`trends_2050.json`, updated `monitor_state.json`. No local evaluation launched.

## 20:58 UTC readiness discussion

In response to the user's question about when to resume policy training, recommend
one final fixed held-out check at total critic checkpoint 11,000 (+2,736 repaired
updates), then a fresh policy run if it confirms the present low terminal errors
and no material regression in the checked endings. This is a proposed handoff,
not authorization to stop the critic or launch the actor. At the read-only check,
total value updates are 10,939 (+2,675), policy step zero; online attacker/defender
MAE is .256/.329, no new rejections or Discord pauses, and recent throughput
79,679 env fps. The next numbered save is about 61 updates away.

The basis is sustained low online terminal error and two paired held-out checks,
with existing full-game calibration assessed. Full-game trends remain mixed,
but do not show broad sustained deterioration that would justify indefinitely
extending this repair warmup. Pending top-KO defender values and escape outcome
calibration remain limitations. Do not require perfect full-game predictions or
an arbitrary additional thousands of updates; the critic will continue learning
in joint training. The proposed fresh actor is the original imitation actor,
paired with the corrected critic, not the previously stopped joint actor.

## 21:03 UTC final held-out check — recommend critic handoff

Checkpoint `value_011000.pkl` (**+2,736 corrected critic updates**) is saved.
The user asked when this checkpoint would arrive; its availability was verified
at total 11,007, with zero policy updates, no new rejections or Discord pauses.
The existing authorized local probe then completed in 52.5 seconds and reproduced
all **3,436 identical attempts**, boundaries, metadata, ending frames, player
states, roles and rewards. Its optimizer counters remained 0/11000. The local
`critic-heldout-11000` tmux session exited normally, retaining its tee log.
A separate CPU check of the saved checkpoint confirmed exact original policy,
teacher and policy-optimizer hashes, and finite full state.

Held-out attacker/defender MAE improves again: **.280/.340 → .230/.276**.
Predicted means are +4.8395/−4.7582 against actual targets +4.8399/−4.7273
(812/220 perspectives). The 277 resolved bottom 2v1 KOs have attacker/defender
means +5.002/−5.060 and MAE .198/.254. Pending top-combo KO attacker endpoint
is +4.918 and preceding-frame value +4.867; defender endpoint remains −4.058,
essentially unchanged from checkpoint 10,000. Escape endpoint values remain
varied; 2v1 ground/air/ledge attacker means +2.055/+2.681/+2.189 and defender
−1.932/−2.400/−1.971. Escape continuation accuracy is still unmeasured.

**Recommend this critic is sufficiently repaired to start a fresh joint run**
from the original imitation actor, subject to the agreed user review. This is
supported by sustained low terminal errors, three agreeing held-out checkpoint
checks, exact frozen state and healthy numerics. Existing mature full-game
calibration remains mixed; this recommendation does not claim full-game value
convergence or measured playing strength. Continue assessing pending top-KO
defender estimates and full-game calibration during subsequent training.
No actor launch, critic stop or configuration change has been performed.

Artifacts: `heldout_value11000/`, `heldout_value11000.log`,
`heldout_comparison_11000.json`, `verification_value11000.json`,
`value_011000.pkl`, updated `monitor_state.json`.
