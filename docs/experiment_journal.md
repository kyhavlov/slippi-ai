# Experiment journal

Last recorded state: **December 31, 2026**. This is a navigation page, not a live
monitor. Run status and settings below describe the last saved observation.

## Current experiment

[RL V73](../runs/rl/v73.toml) starts from the untagged V92b 600k EMA.
The [December 29 handoff](experiment_history/2026-12-29.md) covers the
imitation comparison, critic selection, practice banks and first 10k updates.
Run configs, checkpoints and raw results are local to the experiment workspace.

**Dec 31 · 01:49 Pacific · [V73 at 30k, saves and switching](../reports/triage/v73-drills-30k-20261231/report.md).** Repeated 2,048 team saves and 2,000 Puff wakes locally with the 20k starts, FP16 at 0.75, 19/4 and V92b support. Saves rose 44.43% → 48.54% (+4.10 points, paired 95% interval +2.00 to +6.20), with 84 net extra timely hits. Safe wakes held at 44.3% → 44.4%. Across the same 1,498 training openings, joining within 60 frames rose 35.6% → 37.6% from 15–20k to 25–30k. Coverage barely changed. Whether the model is choosing better in full games remains open. Teacher KL 0.04031, active learner throughput 213k frames/s, four rejected actor updates through 30k. No training changes or new full games.

**Dec 31 · 00:23 Pacific · [V73 25k and 30k vs V72b 45k](../reports/checkpoint_league/runs/v73-25k30k-v72b-45k-fox-sheik-20261231/report.md).** Changed only the opponent in the paired Fox/Sheik mirrors to check performance against the later branch. V73 untagged at 0.75 went 57–43 (+0.36 stocks) and 61–39 (+0.43) against V72b Mixed at 1.0. Both win rates were nine points lower than against V72 40k. The 30k minus 25k change was +4 points with a paired 95% interval of −9 to +17. The extra 5k remains inconclusive. One local 200-game batch took 92 seconds of evaluation, with one adjudicated V73 win in each panel. Training continued unchanged.

**Dec 31 · 00:19 Pacific · [V73 25k and 30k vs V72 40k](../reports/checkpoint_league/runs/v73-25k30k-v72-40k-fox-sheik-20261231/report.md).** Retested growth against the same V72 Mixed at 1.0 on 50 Fox/Sheik starts with both sides. V73 untagged at 0.75 went 66–34 (+0.94 stocks) and 70–30 (+1.31), up from 60–40 (+0.59) at 20k. One local 200-game batch took 92 seconds of evaluation with one 1–1 percent adjudication per panel, both V73 losses. The 30k vs 20k change was +10 points with paired 95% interval −4 to +23. Gains remain uncertain outside this mirror. Teacher KL reached 0.04031 at 30k. Through 30,778 the FP16 guard skipped four actor updates at the higher loss scale and zero critic updates. Training continued unchanged at about 3.6 s/update.

**Dec 30 · 14:09 Pacific · [V73 rescue drills at 20k](../reports/triage/v73-drills-20k-20261230/report.md).** Local FP16 at 0.75 with 19/4 timing and V92b 600k EMA in the remaining seats. Matched 10k → 13,189 → 20k. Safe Puff wakes rose from 23.8% to 37.75% to 44.3% over 2,000 helper-only starts. Team saves rose from 36.43% to 37.55% to 44.43% over 2,048 starts with both teammates changing. More frequent friendly hits accounted for most of both gains. The separate training switch drill stayed near 48% joined. These prompted situations leave open how often the model recognizes similar opportunities in matches.

**Dec 30 · 13:57 Pacific · [V73 at 20k vs V72](../reports/checkpoint_league/runs/v73-v72-20k-fox-sheik-20261230/report.md).** Reused the 10k Fox/Sheik mirror protocol for 100 games each. V73 20k at 0.75 beat V72 Mixed at 1.0 by 78–22 at equal steps (+1.91 stocks) and 60–40 against V72 40k (+0.59). Paired 95% intervals were 70–86% and 51–69%. Each panel adjudicated one loss at 1–2 stocks. V73’s equal-step change from 85–15 at 10k is inconclusive. Teacher KL averaged 0.03495 in the last thousand to 20k. No skipped actor or critic steps after the 10k resume through 20,421. Local evaluation only. Training continued unchanged.

**Dec 30 · 06:46 Pacific · [V73 at 13,189](../reports/triage/v73-check-20261230-0640/report.md).** Compared the [copied checkpoint](../models/rl_d19_v73_13189.pkl) against 10k after enabling full-game wake credit and the respawn penalty. Local paired FP16 tests at 0.75 with V92b support and 19/4 timing. Safe wakes improved from 23.8% to 37.75% on 2,000 starts. Ledge saves 36.43% → 37.55% overall and team combo KOs 31.10% → 30.81% on 2,048 starts each. Handoffs increased alongside friendly fire. Doubles idle frames charged per update fell 679 → 452 between first and latest 1k since the restart. Replay continuation remains sticky. No pre-change idle count or causal control. Recent training averaged 214k active learner frames/s with no logged Discord pauses. Continued uninterrupted. Check whether added handoffs translate into more KOs later.

**Dec 30 · 06:30 Pacific · [V73 vs V72 at 10k](../reports/checkpoint_league/runs/v73-v72-10k-fox-sheik-20261230/report.md).** Local Fox/Sheik mirrors tested strength at equal policy updates. V73 untagged 19/4 at 0.75 beat V72 Mixed 18/6 at 1.0 by 85–15, +2.23 stocks, 35 paired sweeps and 15 splits. One Dream Land tail win at 2–1 stocks. Both FP16, SDI 6. Teacher KL at 13k was 0.0304 vs 0.0335, closing from 0.0282 vs 0.0321 at 10k. Different teachers and temperatures limit interpretation. Broader roster strength and the eventual KL plateau remain open. Training continued uninterrupted.

**Dec 30 · 04:33 Pacific · [V73 at 11,010 vs 10,000](../reports/triage/rl73-check11k-20261230/report.md).** After enabling ordinary Rest credit and the respawn penalty, paired local helper-only tests on 2,000 held-out starts with V92b support, 19/4, FP16, temperature 0.75 gave 23.8% → 27.3% safe wakes (+3.5 points, paired 95% interval +1.8 to +5.2). Interruption rate rose 5.5 points. No clear difference in Puff deaths. Exact neutral probabilities fell on all three recorded traces but the primary Dream Land joint 20-second continuation still scored 95.8%. First and second 505 updates had 122 vs 133 new penalized waits. There is no pre-10k counter. Recheck actual inactivity over a longer window before inferring broader improvement. V73 continued uninterrupted.

**Dec 30 · 04:01 Pacific · [V73 local follow-up queued](../reports/triage/rl73-check11k-20261230/plan.md).** Compare the first rolling checkpoint near 11k against 10k on three archived inactivity traces and 2,000 paired Puff openings. At 10k the main Dream Land line was already less likely from the halo (0.072% versus 2.54% at 5k), yet still very likely given both had landed (97.3% joint neutral for 20 seconds). The original 5k scores reproduced exactly. These are conditional action probabilities. Actual idle penalties are logged only after 10k. No change to training.

**Dec 30 · 03:25 Pacific · V73 resumed from 10k (W&B `kdfhjkjb`).** Test whether paying each helper for a Rest interruption in ordinary doubles protects wakeups, and whether the targeted penalty stops long grounded stalls after respawn. [Resume config](../runs/rl/v73-resume-10000.toml) has no step or time cap. Wake bonus in both ordinary doubles groups peaks at 0.1 stocks, tapering to 0.05. Full singles and doubles charge 0.1 stocks/s for the qualifying idle sequence after 15 grace frames. Retained 19/4, scalar stepping, eight Puff drills, original group weights, KL 0.01 and character multipliers, LR 8e-6 and 1e-4, 2,500-step pool rotation and 5k saves. [Exact restore and reward preflight](../reports/triage/rl73-resume10k-20261230/preflight.log) checked the 10,000 actor and 11,000 critic states plus the teacher, optimizer tensors and pool ages. Fresh games use 128 rollout-only steps. [All six banks](../reports/triage/rl73-resume10k-20261230/banks.log) rebuilt and verified against V73 across 9,423 starts and 320 handoffs. On training-host use `tmux attach -t v73`. [Live log](../reports/triage/rl73-resume10k-20261230/resume.log). At 03:31 Pacific, all 21 resumed actor and critic updates were accepted through policy 10,021. Warm throughput was 215k active learner frames/s including save overhead, median step 3.44s and median teacher KL 0.0279. Respawn idle costs are nonzero. The first update saved latest.pkl. W&B skipped the overlapping log point at 11,000 and confirmed new history at 11,009. Local JSONL is complete. No new gameplay assessment yet.

**Dec 30 · [Normal doubles Rest wake credit verified locally](../reports/triage/rl73-wake-20261230/README.md).** The stock bonus originally applied only in the eight Puff drills. Added the same helper-only 0.1-stock peak to ordinary self-play and pool doubles in the V74 draft and a separate V73 reward-only test config. Allocation, KL and damage settings unchanged. Patched V73 and local V74 19/4 CPU worker tests each paid all six eligible helpers on eight actual wakes, with the other two helpers frozen. Checked the mixed practice bank and all 17 decision targets on the full 9,216-row layout. 103 tests passed. Added eligibility scan measured ~2–6 ms locally. No training throughput measurement or Discord pause. V73 is still stopped at 10k. Whether normal-game credit improves safe wakes without encouraging unnecessary Rests remains open.

**Dec 30 · [V73 10k practice results](../reports/triage/rl73-prep-20261229/drills10k/report.md).** Tested whether execution keeps improving despite fewer switches. Same simulator, FP16, 19/4, temperature 0.75, six-frame SDI guard. Matched V92b 600k EMA → V73 5k → 10k. Credited ledge saves rose 20.8 → 28.8 → 36.3%. With only the saver changing, 19.9 → 29.6 → 35.2%. The saver starts nearby. Solo edgeguard KOs rose 16.7 → 26.5 → 30.1%. Safe Puff wakes fell 32.0 → 28.45 → 23.3% on 2,000 fresh starts, driven by fewer interruptions. Test whether a different practice mix helps without losing the execution gains. One training seed. training-host finished 57,138 attempts in 1,359 s including setup (~8,046 scored game frames/s). Discord endpoint unavailable, zero pauses. Independent role and Armada tests on local GPU 1 took 185 s and 47 s for 12,288 more attempts. [Interactive results](../reports/triage/rl73-prep-20261229/drills10k/V73-10k-skills.html). Training remains stopped at 10k.

**Dec 30 · [V73 10k switch and mirror checks](../reports/triage/rl73-prep-20261229/switch-10k/report.md).** On the same local 4090 and pinned V73 simulator, the 10k checkpoint joined on 39.3% of 29 strong switches versus 40.4% at 5k (−1.1 pp [−4.0, +1.5]). Across 219 unrated starts it fell from 51.8% to 50.1%, concentrated in launches. All 3,032 V92b controls matched. The [mirror panel](../reports/triage/rl73-prep-20261229/eval/010000/summary.json) went 181–19 vs V92b, +2.62 stocks, two early adjudications. Local wall times for the measured loops were 186 s and 52 s, respectively. No Discord gate locally. [Re-scored the AFK sequences](../reports/triage/rl73-prep-20261229/switch-10k/idle/scores.txt). Entering the long neutral line was much less probable at 10k, but it could persist once established. No incidence estimate. Started matched 19/4 practice checks for V92b 600k EMA, V73 5k and 10k on training-host under Discord priority, in reports/triage/rl73-prep-20261229/drills10k.

## Imitation training

V92b paused at 600k. The [matched panel](../reports/triage/il-v92b-600k/results/review.md)
gave 600k a 1,117–1,083 record against 500k. The 95% interval for the win
rate includes 50%. See the [handoff](experiment_history/2026-12-29.md)
for the V42 comparison, precision checks and limits of the result.

| Question | Records |
| --- | --- |
| How did we select the short-run baseline and test the auxiliary losses? | [Baseline](experiment_history/2026-12-23.md), [imitation ablations](experiment_history/2026-12-24.md), [larger comparisons](experiment_history/2026-12-25.md) |
| Why live Keygap, looped policies and NorMuon? | [Keygap and architecture](experiment_history/2026-12-26.md), [optimizer and timing](experiment_history/2026-12-27.md) |
| What changed between V91 and V92b? | [Recovery, decay and cautious updates](experiment_history/2026-12-28.md) |
| Where are the earlier data and practice decisions? | [Dated index](experiment_history/README.md), [research reports](research/README.md) |

## Local PPO kernel measurements

December 29, 2026. [V91b 500k replay and throughput](../reports/triage/v91b-overlap-20261229/precision/README.md).
Batch-dependent BF16 rounding explained the frozen-policy KL. Keeping large
residuals in FP32 brought FP16 replay KL to about 6e-6. Local RTX 4090
self-play reached 130k player-frames/s with 512 doubles matches and 96.5%
GPU activity. All 12 updates passed the default KL guard and loss scaling.
Fresh critic, no checkpoint saved. Server timing and frozen opponents remain open.

December 20, 2026. [V70 component benchmarks](../reports/triage/rl-kernels-20261220/README.md)
on one RTX 4090 used V42 700k and synthetic inputs. Batched recurrent
weight gradients saved 4% on a production-size policy LSTM and 13% on
the critic LSTM. Indexed controller projections saved 5.5% on actor inference.
Test the batched gradients first in a separate full PPO benchmark.
No production changes or end-to-end throughput measurement.

## Decisions and evidence

| Topic | Canonical record |
| --- | --- |
| V58 continuation and its earlier annealed run | [V58](research/v58.md) |
| V57, fixed-KL controls and charge-retention diagnostics | [V57](research/v57.md) |
| V56 and its fixed-hold plateau | [V56](research/v56.md) |
| V55 win-only training and historical strength | [V55](research/v55_win_only_2026_09_30.md) |
| A–J team-practice experiments | [Research index](research/README.md) |
| Abandoned shared-critic K; implementation removed | [K](research/shared_critic_k_2026_10_08.md) |
| Separate-critic capacity and readiness checks | [Critic readiness](research/critic_readiness_2026_10_09.md) |
| Deferred combo replay proposal; no active replay learner | [Design and unresolved questions](research/combo_replay_design_2026_10_08.md) |
| All launches, corrections, negative results and operational history | [Dated history](experiment_history/README.md) |

Full-game strength and the user's coordination observations are separate
criteria. Online practice metrics, critic accuracy, entropy and KL do not by
themselves establish playing strength. Preserve failed experiments and dated
corrections; do not revive their settings from an old “running” entry.

## Implementation references

[Scenarios](sim_scenarios.md), [outcome semantics](scenario_outcomes.md),
[rewards](rewards.md), [combo practice](combo_practice.md),
[edgeguards](edgeguard_practice.md), [ledge saves](sim_scenarios.md#ledge-saves),
[dynamic names](dynamic_character_names.md), [controller nerfs](controller_nerfs.md),
[checkpoint league](checkpoint_league.md), and [win prediction](win_probability.md).

## Updating the record

Keep this page short. Update the current state only for material changes.
Put each experiment's detailed evidence in its canonical research report;
dated history should link to that evidence rather than duplicate it. Keep
unique operational decisions, artifact paths and corrections in dated history.
Raw logs, checkpoints and launch scripts remain in ignored artifact directories.
Recording a result does not authorize a new run or a change to training.
