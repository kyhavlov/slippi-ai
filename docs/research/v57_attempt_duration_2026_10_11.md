# V57 combo-attempt duration audit — October 11, 2026

Completed offline analysis of existing production logs. No simulator rollouts, learner hooks, hyperparameter changes, or training interruptions.

## Finding

Attempt duration increases, but there is no large or selective edgeguard-duration expansion during the 10k–20k charging reversal. Across all four combo groups, mean duration rises 2.761→2.910 seconds and completed attempts per rollout update fall 645.135→612.262 (5.10%). Normal and edgeguard-enabled groups lose roughly the same proportion of fresh setups. This is a possible modest contributor, not a demonstrated explanation for the large fixed-fixture behavior reversal.

An unchanged environment allocation does not guarantee an unchanged distribution of visited states or training gradients. Longer attempts reduce reset/setup frequency within a group, while its physical frame allocation stays fixed. This audit measures duration and completion frequency; it does not directly measure time spent onstage, offstage, in charge-compatible states, or actual gradient directions.

## Original run

All durations below are attempt-weighted means over the 2,000 accepted-policy-update window ending at the displayed checkpoint. Rollouts on rejected optimizer iterations are retained because they also generated experience.

| Group | 0–2k | 8–10k | 18–20k | 24–26k |
| --- | ---: | ---: | ---: | ---: |
| Normal · learning defender | 2.233s | 2.313s | 2.420s | 2.431s |
| Normal · frozen defender | 2.349s | 2.537s | 2.687s | 2.723s |
| Edgeguard enabled · learning defender | 2.806s | 3.037s | 3.204s | 3.221s |
| Edgeguard enabled · frozen defender | 3.029s | 3.413s | 3.607s | 3.656s |

| Group | Attempts/update, 8–10k | Attempts/update, 18–20k | Change | KO rate, 8–10k → 18–20k |
| --- | ---: | ---: | ---: | ---: |
| Normal · learning defender | 192.33 | 183.87 | -4.40% | 18.70% → 19.14% |
| Normal · frozen defender | 175.43 | 165.69 | -5.55% | 25.52% → 27.12% |
| Edgeguard enabled · learning defender | 146.74 | 139.09 | -5.22% | 25.57% → 26.90% |
| Edgeguard enabled · frozen defender | 130.63 | 123.61 | -5.37% | 40.91% → 43.82% |

The enabled groups produce about 25% fewer starts per allocated frame than the normal groups, but this relative gap is already present at 10k and barely changes by 20k. Pooling all attempts is completion-weighted, not the arithmetic mean of four group means. Equal physical allocation is 336 environments per combo group, each advancing 80 frames per rollout update. Defender ownership changes learning-perspective counts, so these physical-frame rates are not claimed to be exact loss weights.

## Long attempts and the relevant matchup

Existing raw logs were read for exactly the same two 2k-update windows. They independently reproduce all eight group counts, frame means and KO rates from the metric counters. This covers 2,514,793 completed attempts.

| Group | p95 duration, 10k → 20k | p99 duration, 10k → 20k | Share of attempt frames in attempts >10s |
| --- | ---: | ---: | ---: |
| Normal · learning defender | 4.30s → 4.63s | 7.23s → 8.45s | 2.03% → 3.33% |
| Normal · frozen defender | 4.73s → 5.22s | 7.43s → 9.08s | 1.93% → 3.63% |
| Edgeguard enabled · learning defender | 7.68s → 8.18s | 12.33s → 13.27s | 9.61% → 11.53% |
| Edgeguard enabled · frozen defender | 7.90s → 8.47s | 11.60s → 12.78s | 7.17% → 9.62% |

Enabled self-play timeout counts are only 5/293,488 and 8/278,180; enabled frozen has zero in both windows. The retained native ending classifier terminates on defender KO, ledge attachment, grounded escape or specified in-stage aerial freedom, with a 1,800-frame cap. Improved recovery cannot turn these into unrestricted full games.

Fox–Marth attacking Sheik at 76–100% yields 736 attempts at 8–10k and 729 at 18–20k across the four groups. These are all names, stages, positions, facings and grabber assignments, not the exact fixed fixture. Counts by group are 212→230 normal learning, 200→184 normal frozen, 165→176 enabled learning, and 159→139 enabled frozen. Means are respectively 2.384→2.386s, 2.560→2.556s, 3.512→3.755s and 3.818→3.692s. There is no broad collapse in opportunities for this matchup/band; individual group counts are too small for strong causal claims.

Across all attacker pairs, Sheik at 76–100% has 12.829→12.120 attempts per rollout update (−5.53%). All Sheik attempts average 3.013→3.321s, but that broader duration growth does not imply comparable growth in the particular high-percent Fox–Marth context.

Fox's observed character/name slot exposure stays near 12.3–12.8% within combo groups; this includes all roles, including the frozen defender where applicable. It is not a measurement of Fox attacker policy-loss weight. There is no large disappearance of Fox from the logged assignments.

## Continuations from 20k

Branches are separate trajectories; windows never pool their duplicated pre-branch training history. Latest partial windows are explicitly labeled.

| Branch | Observed policy window | Mean duration, all combo attempts | Attempts per rollout update |
| --- | --- | ---: | ---: |
| Half KL .005 | 20,001–21,000 | 2.912s | 610.90 |
| Half KL .005 | 21,001–22,000 | 2.926s | 608.86 |
| Half KL .005 | 22,001–22,588 | 2.962s | 601.54 |
| Fixed KL .01 | 20,001–21,000 | 2.914s | 610.49 |
| Fixed KL .01 | 21,001–22,000 | 2.934s | 607.43 |
| Fixed KL .01 | 22,001–23,000 | 2.925s | 609.11 |
| Fixed KL .01 | 23,001–23,604 | 2.948s | 604.46 |

The half-KL 21k→22k behavior collapse is not accompanied by a large duration jump: pooled mean 2.912→2.926s, starts/update 610.90→608.86. The fixed-KL branch is very similar in duration despite different fixture retention. This further weakens attempt-length growth as a sufficient explanation.

## Remaining theories, not conclusions

1. **Alternative routes gain value.** Allowing offstage continuation changes which attack sequences can earn the practice KO reward. An immediate attack followed by an edgeguard might become competitive as follow-through improves, even with fixed reward coefficients and group counts. Broad KO rates rise in all four groups while the fixed charging fixture regresses. Existing attempt logs contain outcomes, not the input sequences needed to test this mechanism.
2. **Shared-network interference and a changing visited-state distribution.** Ordinary matches, other matchups, offstage states, teammates and the learning defender all change with the policy. Their gradients can move the same input logits used by a previously reinforced behavior. A favorable local derivative on one probe does not establish the direction of the full minibatch Adam update.
3. **Changing value estimates and credit allocation.** Fixed reward/horizon settings do not freeze advantages. Earlier audits show the charged intervention remains favorable under frozen critics at 10k/20k, weakening a simple sign-error account, but do not measure every training-state advantage or historical update.

The most informative next diagnostic would attribute actual shared-network update effects on matched preparation histories to ordinary matches, normal combos and enabled combos, separating policy gradient from teacher KL. No such update test or training change was performed here. A controlled flag ablation would be needed to establish edgeguard-enabled training as causal.

## Method and validation

Read-only server file streams, all parsing/aggregation on the local workstation. Full metric snapshots cover original through policy26,071, half-KL through22,588 and fixed-KL through23,604. Window tables for original stop at the last full 2k window26,000. No additional server evaluation or training workload. Source byte counts, SHA256 and read timestamps are in *_source.json. No partial JSON tails occurred.

Each row's scenario counters are cumulative since process start. Difference successive counters before adding to disjoint policy-count windows; never average cumulative means. All counter deltas are nonnegative. Raw attempt line windows use these cumulative completion counts; matching all counts, duration means and KO rates validates alignment. Simulation frame accounting covers approximately99.2–99.6% of allocated frames in mature full windows; the small difference includes reset/boundary effects. These are completed-attempt means; boundary-censored attempts are not independently reconstructed.

Artifacts: summary.json/csv (all logged defender/band categories), attempt_summary.json (tail and matchup checks), validation.json, duration_trends.png/svg, scripts and source manifests. Large extracted metric streams remain temporary local analysis inputs; production logs are untouched.
