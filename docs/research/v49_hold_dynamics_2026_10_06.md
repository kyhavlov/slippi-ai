# V49 progression and early training dynamics versus V55

Completed October 6, 2026 UTC. The user asked to understand the existing dynamics and consider more conservative early training before adding replay/distillation or a specialist combo teacher. Those previous proposals are deferred. This investigation changes no training settings.

## Finding

V49 starts with the same original v21 actor, quickly keeps up-smash as a frequent first attack, and gradually develops charging while Marth generally retains the hold. V55 increasingly chooses other first attacks and eventually one pummel/throw. By 8k, before V49's first KL reduction, V49 starts a charge during the hold in 17/32 toward-facing attempts versus V55's 2/32. At 23k this is 30/32 versus 2/32. The early ingredients are reinforced in V49 well before its mature 72k behavior.

Two differences support a simple training-dynamics explanation: substantially more frozen-combo data and objective weight in V49, and smaller measured early policy updates. The total V49 batch is actually smaller. Reward/return targets and character-specific KL also differ, so the sweep does not isolate curriculum share or update speed as the sole cause.

## Fixed-fixture rollout protocol

Reused the exact FD Marth-held Peach 60% snapshots from the preceding V55 study, with Marth facing toward/away from Fox. Same frozen original v21 Peach, names, 21-frame action delay, neutral startup, execution nerfs, 900-frame cap and native combo-window ending. The original v21 actor is evaluated with training's controller nerfs explicitly enabled. No policy/input migration was needed for the V49 batch.

Initial sweep: original actor plus 13 checkpoints, 32 repetitions per facing, 896 attempts. Seven checkpoints per GPU in one process. All completed by frame 406; 85.84 seconds including load/write, 38.09 seconds for simulation/inference including first compilation.

An unexpected 66k dip motivated one adaptive follow-up: 58k, 60k, 64k, 66k, 68k, 70k and 72k concurrently, 448 attempts. All completed by frame 308; 49.45 seconds including load/write, 21.96 seconds for simulation/inference. No capped attempts. The 66k and 72k results below pool the two new 32-trial samples; other checkpoints have 32 trials. The two batches use different sampling streams and defender batch shapes. Earlier studies are retained separately, not silently pooled.

**All 1,344 attempts replay exactly**, including requested-to-executed controller transformations and every native observation. All actor parameters/logits are finite and checkpoint hashes remain unchanged. Early/late checkpoint files were copied read-only from training-host and all inference ran locally. No additional server compute workload. Both named tmux sessions exited; logs and raw rollouts remain.

## Toward-facing history

Entries are counts, not percentages; see n. Charge initiation is not equivalent to an actual hit on the held victim.

| V49 checkpoint | n | First attack up-smash | Charge during hold | Forward throw | Median hold frames | KO |
|---|---:|---:|---:|---:|---:|---:|
| Initial v21 actor | 32 | 22 | 4 | 3 | 61.5 | 0 |
| 0.25k | 32 | 29 | 9 | 1 | 71 | 2 |
| 1k | 32 | 28 | 12 | 0 | 61 | 3 |
| 1.5k | 32 | 29 | 6 | 0 | 60 | 2 |
| 3k | 32 | 28 | 12 | 1 | 78.5 | 6 |
| 4.5k | 32 | 22 | 10 | 1 | 82.5 | 5 |
| 8k | 32 | 22 | 17 | 0 | 82.5 | 6 |
| 17k | 32 | 25 | 20 | 1 | 81.5 | 11 |
| 23k | 32 | 30 | 30 | 0 | 84.5 | 15 |
| 31k | 32 | 32 | 30 | 2 | 68.5 | 19 |
| 44k | 32 | 31 | 30 | 0 | 91 | 17 |
| 56k | 32 | 32 | 30 | 1 | 88.5 | 23 |
| 58k | 32 | 31 | 27 | 0 | 88 | 22 |
| 60k | 32 | 31 | 27 | 1 | 90 | 18 |
| 64k | 32 | 29 | 23 | 1 | 85 | 18 |
| 66k | 64 | 27 | 12 | 42 | 34 | 15 |
| 68k | 32 | 31 | 26 | 0 | 84.5 | 19 |
| 70k | 32 | 32 | 29 | 0 | 87 | 15 |
| 72k | 64 | 63 | 48 | 0 | 83.5 | 29 |

Early V49 also begins connecting ordinary up-smash: at 250 updates, 18/32 attempts have an up-smash hit before/on initial hold exit, versus 7/32 for the base actor. Yet only 2/32 convert to a KO. Charging and conversion develop over subsequent checkpoints. Mature charging often leads to hits after grab break; this probe does not establish that every charge is optimally positioned or released during the hold.

V49 generally avoids voluntary forward throw through 64k. The 66k exception is real in both batches but varies considerably in magnitude: initial-hold charges 1/32 and 11/32; forward throws 26/32 and 16/32. Combined, this is 12/64 charges and 42/64 forward throws. At 68k, charges recover to 26/32 and forward throws to 0/32. The median initial hold falls to 34 frames at 66k and recovers to 84.5 at 68k. This is temporary strategy movement, not permanent disappearance of the skill.

V49 lowers KL .003→.001 from update 57,262. The sequence remains common at 58k and 60k, so the 66k dip is not an immediate post-cut collapse. Both 66k and 68k use .001. Damage annealing starts at 67,761 and the escape-bootstrap fix first applies at 69,288. Recovery is already present at 68k, before that bootstrap fix. The damage change overlaps recovery, but these snapshots cannot attribute recovery to it.

## Away-facing history

V49's held-victim charging remains rare: 1/32 base, 1/32 at 250, 4/32 at 1k, 1/32 at 1.5k, zero at 3k through 23k, 3/32 at 31k, 2/32 at 44k, then generally zero. It increasingly throws in this orientation; 56k uses back throw in 32/32. V55 also develops throws here, with down throw already 32/32 by 3k. The distinctive V49 charge strategy is orientation-dependent, not a generic tendency to hold every grab indefinitely. Complete away-facing counts are in combined.csv/json.

## Actual early update size

Collected V55's first 8,000 actual optimizer updates and reused the verified V49 first-8,000 extract (subtracting its eight zero-learning-rate optimizer burnin updates). Every update is present and unique. Values below are arithmetic means of the existing post-update metrics. These are each run's own visited states, with its own character/scenario distribution; they are not common-state divergence measurements.

| Window | V49 teacher KL | V55 teacher KL | V49 update KL ×10⁶ | V55 update KL ×10⁶ |
|---|---:|---:|---:|---:|
| 1-250 | 0.00525 | 0.01033 | 5.12 | 5.60 |
| 751-1000 | 0.02643 | 0.03665 | 4.33 | 7.34 |
| 1251-1500 | 0.03137 | 0.04279 | 4.93 | 7.86 |
| 2751-3000 | 0.03593 | 0.05192 | 4.85 | 7.85 |
| 4251-4500 | 0.03945 | 0.05746 | 5.07 | 8.88 |
| 7751-8000 | 0.04416 | 0.06424 | 6.10 | 10.65 |

At 2,751–3,000, V55's mean update KL is 1.62× V49's; at 7,751–8,000 it is 1.75×. Mean teacher KL is about 1.45× in both windows. Valid-normalized entropy at the latter window is .719 in V49 versus .644 in V55. These support investigating more conservative early updates, but neither entropy nor teacher KL alone measures retention or playing strength. Raw critic losses are not comparable calibration scores because reward scales and targets differ.

The same nominal Adam LR does not imply the same realized policy movement. Both use LR 1e-5, one PPO epoch, clip .01, actor-KL penalty .3, 80-frame rollouts and policy-gradient coefficient 3. Advantages are not standardized. V55 changes reward scale and continuation targets, and uses a differently warmed critic; this can change the balance between PPO and the separately weighted teacher penalty even when their scalar coefficients match. V49 initializes Adam moments with eight zero-LR actor updates; V55 starts fresh with zero optimizer burnin after a separate 11k critic warmup. The eight-step difference is documented, not established as the cause of thousands of updates of divergence.

## Curriculum and effective weighting

The main early V49 phase begins after its 387-update batch-size correction. The first 387 updates used 1,792 total environments and 448 frozen combo lanes, with the same shares. V55 figures here are its initial 2,624-environment phase, before the later doubled batch and 51,246 weighting change.

| Setting | V49 early main phase | V55 early phase |
|---|---:|---:|
| Total environments | 2,304 | 2,624 |
| Trained player perspectives/update | 6,336 | 7,488 |
| All combo environments | 1,152 | 640 |
| Frozen-defender combo environments | 576 | 128 |
| All combo objective share | 50% | 24.39% |
| Frozen-combo objective share | 25% | 4.88% |
| Frozen fraction within combos | 50% | 20% |
| Initial base teacher KL | .01 | .01 |
| Initial Fox teacher KL | .01 | .02 |
| Initial Marth teacher KL | .01 | .005 |

Both pinned early implementations normalize each scenario/group's mean loss to its environment fraction. Thus these initial objective shares are confirmed by code, not inferred from raw perspective counts. Actual gradient influence also depends on valid samples, characters, advantages and gradients. The self-play combo group includes the defender's learning objective as well as the attackers'.

V49 has **4.5× frozen combo lanes and 5.125× their nominal loss weight**, despite an approximately 15% smaller total trained-player batch. It also has 1.8× all combo lanes. This is a strong candidate difference, not proof that adding lanes alone reproduces the behavior.

Allocated-frame accounting over the first 8k actual actor updates gives 364.68 million frozen-combo environment frames in V49 versus 81.92 million in V55 (4.45×, allowing for V49's smaller first 387 updates). V55 reaches the former budget at approximately 35.6k under its original allocation. By its 40k probe charging is 0/32, whereas V49 already has 17/32 at 8k. Thus merely accumulating a comparable raw practice-frame budget did not reproduce the V49 trajectory. It does not imply equal useful state coverage: many more updates from other scenarios happen between those V55 practice samples.

## Reward/return difference that conservatism alone may not solve

Early V49 learns from dense damage/approach/stock rewards, a four-second half-life, and **zero continuation when a combo drops**. In practice that rewards finishing this attempt much more directly. Its early direct lone-defender KO reward is +1 per attacker and damage coefficient .01. V55 uses terminal ±5 match rewards, gamma one and critic continuation after a practice escape. Escaping Peach may still leave the attackers favored in the eventual 2v1, so dropping this combo need not lose most of their expected return. This is an objective difference, not automatically a critic bug.

Slower actor updates can give a promising sequence more time to be sampled and its returns learned. They cannot by themselves ensure that the final objective prefers that sequence. We have not measured common-trajectory advantages or separated reward effects from curriculum/update-size effects here. The historical zero-continuation behavior is explanatory evidence, not a recommendation to restore a return-handling bug.

## Implication

The simpler questions are now well motivated: does an early V55 branch with smaller actor updates preserve and improve the sequence; and does restoring more frozen-combo weight do so? These should be isolated changes against a control, not bundled with a new teacher, replay system or reward redesign. V49 already builds charging before its first KL reduction; V55 retains its base .01 longer while taking larger actual updates. Therefore extending the current high-KL phase alone is not equivalent to matching V49's early dynamics. Marth's half-strength KL deserves attention as part of any conservatism comparison.

No new training branch or intervention was launched. The evidence prioritizes existing update/curriculum controls and leaves the reward/continuation confound explicit.

## Source and artifact map

- Current report: `docs/research/v49_hold_dynamics_2026_10_06.md`.
- New probe artifacts: `reports/triage/v49_hold_dynamics_20261006/`, including plan/preflight, rollouts, replay checks, combined.csv/json, audit.json, early_metric_summary.json, early_exposure.json, early_comparison.png/svg, and the analogous `late/` batch.
- Original V49 parameters: retained v21 imitation checkpoint and numbered V49 files. Preflight verifies all V49 labels equal policy optimizer counter minus eight.
- V49 source/config/history: `reports/triage/v49_72000_selfplay_20260922/source/slippi_ai/sim_env/layout.py`, its learner, `reports/triage/v49_kl005_resume_20260919/prior_config.json`, and September 18/19/21 journal entries.
- V55 initial source/config: `reports/triage/v55_win_only_20260930/source/`, `joint_config.json`; runtime gamma-one override and character multipliers verified from saved checkpoints in the prior history sweep.
- Early metrics: verified `reports/triage/v46_v49_v51_kl_20260923/v49.json`, new `v55_metrics.json` and `collect_v55.py` reading a bounded server log prefix.
- Previous matched fixed-fixture V55 results: `reports/triage/v55_hold_dynamics_20261006/` and `docs/research/v55_hold_dynamics_2026_10_06.md`.
- Historical reward/return source comparison: `reports/triage/v53_33k_eval_20260928/v49_training_comparison.md` and `v49_v53_source_notes.txt`. V53 comparisons are not substituted for V55 results.
