# V57 ending-rule credit and clock controls — October 11, 2026

Completed the requested test of whether edgeguard-enabled combo environments can account for the large normal-combo practice-value overestimate, plus comparison with V49's own-return calibration. No training, monitor, KL, learning-rate, reward or horizon changes.

## Main findings

The enabled ending rule adds substantial KO opportunity in the exact retained Sheik80 situation. The initial measurements below use only frozen defenders; the later four-way comparison includes self-play and still finds a substantial V57 20k gap in this fixture. A newly discovered unlimited-clock mismatch in the older fixture also fails to explain away the behavior or value gap in a matched finite-clock control. V49 23k has much closer mean predicted-versus-realized return under its own objective in this fixture. None of these measurements establishes critic error as the cause of the actor's reversal.

## Exact retained-history ending comparison — frozen defenders only

All32original toward-facing Sheik80 histories from each V57 10k/20k checkpoint. Four continuation replicates per history under each ending rule:512lanes in one inference process. Restore the original physical trajectory through its normal ending and preserve the21commands already queued at that point; afterward the same source policy controls both teammates with the original frozen defender. Normal and enabled arms share continuation random keys per history/replicate/port/frame. Normal outcomes are repeated four times, not128independent normal trials.

| Source | Practice prediction | Normal observed return | Enabled observed return | Simple50/50 return |
| --- | ---: | ---: | ---: | ---: |
| v57_10000 | 0.511147 | 0.562310 | 0.655932 | 0.609121 |
| v57_20000 | 0.541275 | 0.187440 | 0.405920 | 0.296680 |

For20k, normal KOs24/128(6/32unique original trajectories) rise to52/128with enabled continuation. Exact discounted practice return0.187440→0.405920. The corresponding prediction0.541275is from these32own histories; the earlier0.538910was from the separate16-history paired-initiation cohort. Both show essentially the same initial discrepancy.

A simple50/50 mixture gives0.296680. Relative to the normal-only optimism0.353835, the ending-rule uplift accounts for0.109240, about30.9%, leaving0.244595. Even an enabled-only comparison leaves optimism0.135355. The50/50 arithmetic is illustrative: fixed environment counts do not guarantee equal conditional mode weights at every encountered history. But no convex mixture of these two measured mean returns reaches the predicted mean.

10k normal/enabled KOs72/84out of128. All displayed returns are recomputed through the native V57 reward kernel and H3600 discount from the same first-up-smash decision point used in the earlier critic audit, not merely equated to KO proportions. No negative practice-reward events occur in these continuation traces. Enabled trajectories finish by978frames; no1800-frame caps.

## Fixture clock mismatch and its controlled check

Preflight exposed that the older standalone combo fixture had `match_time=-1`(unlimited), whereas production native practice emits a finite synthetic mid-match clock. V57 observes match time; V49 does not. Thus the earlier fixture was not a perfectly faithful training-context calibration benchmark.

Native save formats also differ. Regenerated the same physical initial state using the original combo seed and V57's native scenario initializer; every physical observation and original normal ending matches the retained traces when the clock field is excluded. The native clock starts at0.2765625, about132.75seconds into an8-minute match, within the training initialization range. Native scenario initialization preserves the real ending classifier and initial-stock bookkeeping. No simulator source changes were needed.

The retained-history continuation test above deliberately preserves the legacy−1policy clock throughout, isolating ending rules for the original discrepancy. Separately,384fresh natural trajectories compare3checkpoints×32trials×4conditions(normal/enabled × legacy/native clock), with common random keys and matched controller-execution streams across the four conditions. Raw simulator observations retain the real finite clock; only the legacy arm's actor/critic input substitutes−1. The actor's recorded controller and recurrent history are otherwise natural.

Each entry below is initial charges / KOs out of32:

| Model | Normal, legacy clock | Enabled, legacy clock | Normal, native clock | Enabled, native clock |
| --- | ---: | ---: | ---: | ---: |
| v49_23000 | 32 / 24 | 32 / 24 | 32 / 24 | 32 / 24 |
| v57_10000 | 19 / 17 | 19 / 24 | 22 / 16 | 22 / 22 |
| v57_20000 | 8 / 7 | 8 / 12 | 9 / 8 | 9 / 13 |

V57 20k remains far below V49 with the corrected clock. V49's clock-paired observations and controls are exactly identical, as expected for a model without that feature. Normal/enabled pairs match physically and in executed inputs until the first cut, confirming the rule change does not covertly change the opening. This tests one legitimate native clock value, not the entire training clock distribution.

## Corrected-clock calibration and V49 comparison — frozen defenders only

Frozen critics score all384fresh traces using exactly the clock inputs seen by their actors. At each trajectory's first up-smash decision, own-critic means are:

| Model / objective component | Predicted | Normal observed | Enabled observed | Simple50/50 observed |
| --- | ---: | ---: | ---: | ---: |
| V49 23k, dense H4 attempt return | 0.761612 | 0.764939 | 0.764939 | 0.764939 |
| v57_10000, practice bonus | 0.479012 | 0.499821 | 0.687078 | 0.593449 |
| v57_20000, practice bonus | 0.512512 | 0.249925 | 0.406013 | 0.327969 |

V49 and V57 have different objectives/return scales; comparisons should be made within each row, not as a universal cross-model error ranking. V49's historical objective zeroes the continuation at combo ends, making its attempt return fully observed. Its behavior ends identically under both rules in this fresh sample. V57's practice bonus also has an observed end, while its ordinary-game component remains bootstrapped and is not a fully observed eventual-match return.

For20k with native clock, practice prediction0.512512versus normal0.249925/enabled0.406013 still leaves0.184543optimism against a simple equal mixture. The clock control therefore reduces but does not remove the discrepancy. At10k, prediction0.479012is close to normal0.499821 and below enabled0.687078.

Earlier V49 own-policy comparisons under its historical reward definition:

| V49 checkpoint | Mean prediction | Mean realized return | Realized minus prediction |
| --- | ---: | ---: | ---: |
| v49_8000 | 0.650818 | 0.687297 | +0.036480 |
| v49_17000 | 0.733688 | 0.940977 | +0.207288 |
| v49_23000 | 0.756439 | 0.765780 | +0.009341 |
| v49_56000 | 0.756790 | 0.917131 | +0.160341 |

V49 is not perfectly calibrated at every checkpoint;17k/56k underpredict in these32-trial samples. The distinctive large optimistic mean error observed in V57 20k is absent. V49 23k's earlier repeat also gave0.759018predicted versus0.852703realized; the new common-random-number control gives0.761612versus0.764939.

## Interpretation and remaining causal question

The code-verified missing normal/enabled context is consequential, but the measured continuation benefit is too small to explain the whole observed optimism here. The unlimited-clock fixture mismatch was real and deserved correction; it also does not explain the reversal at the tested native clock.

Reward/return-target changes remain high-priority causes to isolate: V49 used dense H4 returns and zero continuation at attempt ends; V57 uses sparse practice reward plus ordinary-game bootstrap, a separate practice correction, and H3600. These are different training-target systems, not merely different scalar discounts. No one change is proven responsible by this audit.

Marth KL history was verified: V56 used1× and V57 uses0.5×; V49 used uniform KL without character multipliers. Those historical runs were not a single-variable replay of the exact same initialization and recipe, so they do not formally eliminate all other differences, but another Marth-KL change has weaker direct support than investigating the return-target mechanisms.

The critic discrepancy is a strong measured symptom and possible contributor, not yet a demonstrated direct cause of the policy reversal. A high current-state baseline alone shifts all action advantages downward; it does not reverse their relative ranking. The existing probes still give negative advantage to the bad C-stick route. To establish a training mechanism, test whether future bootstrap errors distort the relevant credit, or whether correcting the critic changes actual actor updates/retention. No additional training intervention or ablation was launched.

## Validation and artifacts

All512retained-history continuations and384fresh controls pass exact native-observation and controller-executor replay, including native scenario-status arrays. The continuation batch verifies81,448projected-prefix observation comparisons against the historical traces(clock deliberately held−1for policy). Fresh normal/enabled controls verify31,854same-prefix comparisons; all64V49 clock pairs are exact. Checkpoints unchanged, finite outputs, no frame caps. Frozen critics pass220,749production-return comparisons(max error2.34e-5). All computation on the local workstation; no extra server workload or training/monitor change.

Preparation failures were caught before launch: missing data path, incompatible older save format, then the clock-field mismatch. Fixtures were regenerated and physical replay equivalence established rather than suppressing the mismatch. A trace-validation script was restarted with arrays loaded once to avoid repeated decompression; its final checks all pass.

Artifacts: reports/triage/v57/edgeguard_credit_20261011/{plan,preflight,bonus_records,result}.json, fixtures/, rollouts/ and clock_control/(behavior, critic records/arrays, paired validation, source scripts and logs).


## Four-way comparison including self-play defenders

The user correctly identified a missing conditioning variable: V57 has four equal combo groups, not just two ending rules. Saved config confirms 336 environments each for normal/self-play, normal/frozen teacher, enabled/self-play and enabled/frozen teacher. Every group has defender nerfs enabled. Each is 25% of combo environments and 12.5% of the full curriculum. The previous frozen-only residual was not enough to establish miscalibration against the complete training mixture.

Completed 384 fresh trajectories: three checkpoints × four conditions × 32 trials. Same native finite-clock fixture and character/name pairings (Sheik/Darkatma, Marth/Dragunov, Fox/Cody), 21-frame delay, common controller-execution and sampling random keys across cells. Self-play uses the source checkpoint for all three players; frozen uses the original v21 imitation defender. Both V57 policies are batched on GPU1 and V49 plus the frozen defender on GPU0, in one inference process. All critics score all trajectories; the table below uses each source's own critic.

| Checkpoint | Ending / defender | Predicted | Observed return | Initial charges / 32 | KOs / 32 |
| --- | --- | ---: | ---: | ---: | ---: |
| v49_23000 | normal_frozen | 0.761612 | 0.794053 | 32 | 25 |
| v49_23000 | enabled_frozen | 0.761612 | 0.794053 | 32 | 25 |
| v49_23000 | normal_self | 0.761612 | 1.068745 | 32 | 31 |
| v49_23000 | enabled_self | 0.761612 | 1.068745 | 32 | 31 |
| v57_10000 | normal_frozen | 0.479012 | 0.531062 | 22 | 17 |
| v57_10000 | enabled_frozen | 0.479012 | 0.687101 | 22 | 22 |
| v57_10000 | normal_self | 0.467041 | 0.593571 | 19 | 19 |
| v57_10000 | enabled_self | 0.467041 | 0.624790 | 19 | 20 |
| v57_20000 | normal_frozen | 0.510559 | 0.249925 | 9 | 8 |
| v57_20000 | enabled_frozen | 0.510559 | 0.406012 | 9 | 13 |
| v57_20000 | normal_self | 0.508278 | 0.343656 | 9 | 11 |
| v57_20000 | enabled_self | 0.508278 | 0.343656 | 9 | 11 |

V49 columns use its historical dense H4 attempt-return objective. V57 columns use its fully observed discounted practice bonus, excluding the separately bootstrapped ordinary-game return. Their absolute error scales are not directly interchangeable. The V49 four-way distribution is a controlled comparison, not a claim that V49 trained on this four-way recipe.

| Checkpoint | Four-cell mean prediction | Four-cell observed mean | Predicted minus observed | Paired-trial bootstrap 95% interval |
| --- | ---: | ---: | ---: | --- |
| v49_23000 | 0.761612 | 0.931399 | -0.169787 | [-0.237765, -0.095263] |
| v57_10000 | 0.473026 | 0.609131 | -0.136104 | [-0.280843, +0.010438] |
| v57_20000 | 0.509418 | 0.335812 | +0.173606 | [+0.026138, +0.310340] |

For V57 20k, frozen normal/enabled returns average 0.327969; self-play normal/enabled average 0.343656. Including the self-play half raises the equal-weight observed mean by only 0.007843 to 0.335812. Average prediction is 0.509418, leaving 0.173606 optimism. The effect is material enough to measure, but does not account for the remaining discrepancy. This is a fresh finite-clock cohort, so do not subtract these results directly from the older 0.539/0.187 cohort to apportion its error.

Enabled continuation adds five KOs against the frozen defender (8→13), but no KOs against self-play (11→11). V49 23k charges in all four cells and has 25/32 frozen-defender KOs versus 31/32 against itself. Its frozen-defender mean prediction is close to observed return (0.762 versus 0.794), but it underpredicts the equal-weight four-way mean (0.931). Thus the broader comparison does not support calling V49 uniformly more accurate: its error is in the opposite direction, with an absolute mean error similar to V57 20k under different objectives.

The bootstrap resamples 32 paired trial IDs, preserving all four outcomes per trial (20,000 resamples, seed 20261011). This captures rollout sampling uncertainty within this fixture only. Equal environment counts do not guarantee equal conditional mode weights at an arbitrary history in actual training, and the critic can infer some opponent behavior from history without an explicit opponent-policy identifier. The scored point remains immediately before each trajectory's first physical up-smash, matching the preceding audits; this is a local diagnostic, not a global critic calibration benchmark.

All 384 native-observation and controller-executor replays pass exactly. All 192 normal/enabled pairs have identical observations and executed inputs through their first ending (30,574 prefix observations). The larger inference batch reproduces 152/192 earlier frozen-defender trajectories bit-for-bit, not all 192; it is a fresh batched replication with retained random keys, not guaranteed bitwise-identical inference after regrouping. Aggregate outcomes differ by at most one KO per frozen cell. Frozen checkpoint hashes remain unchanged; all logits/values finite; maximum length 670 frames with no caps. All 205,371 production-return checks pass (maximum error 2.34e-5). Rollout including model load and writes took 113.05 seconds; critic scoring took 13.27 seconds.

The remaining causal conclusion is unchanged: local value optimism is measurable, but a high current-state baseline alone does not show why the actor stopped charging. Across this four-way V57 20k sample, the phase-averaged short advantage is +0.100 on the A-button route and −0.237 on the C-stick route. These are observational action groups, not randomized action comparisons. Reward/return-target changes remain a priority for a controlled intervention; the missing ending-rule/opponent context is insufficient as a complete explanation in this fixture. No training settings, reward/horizon definitions, or monitor schedules were changed.

Four-way artifacts: `reports/triage/v57/edgeguard_credit_20261011/fourway/`, including plan, raw traces, behavior, critic records, paired validations, result.json, scripts and logs.


## Reward inventory: V49 23k versus V57 20k

Checked saved checkpoint RL configs, the archived V49 C reward kernel, and
V57's pinned C kernel and value-function implementation. This is a recipe
comparison, not evidence of an implementation defect. No new run was launched.

- Discount half-life: 4 seconds → 3,600 seconds (one hour). An outcome eight
  minutes away retains about 91.17% weight under V57.
- V49 dense coefficients: damage .01, ledge penalty .02, approach .001,
  stalling .1, Zelda penalty .01. All are zero in V57. The archived V49 kernel also applied approach shaping in team combos;
  the singles-only restriction in the newer reward documentation must not be
  projected backward onto V49. Handoff reward was already disabled in V49.
- V49 rewards stocks throughout matches and has no separate terminal ±5 bonus.
  V57 ordinary matches have stock_scale=0 and terminal win_reward=5; resolved
  wins/losses receive ±5, draws zero. Timeout adjudication supplies resolved
  results under the newer match rules.
- V57's four combo groups override stock_scale to 2. Native team-format stock
  price is .5, giving ±1 per KO event from a team's perspective. It is +1 to
  each attacker when the defender dies, with −1 to the defender; an attacker
  death gives −1 to the attacking team and +1 to the defender. It is not .5,
  not divided again between the two attackers, and not a separate escape bonus.
- This did not exactly restore V49 stock pricing: the old kernel divides by
  the victim team's living-player count. In the initial 2v1 practice state,
  defender KO already gave attackers +1 in V49; losing either of two living
  attackers cost their team .5. V57 retains +1 for defender KO but changes that
  attacker-loss cost to 1. Old percent-dependent KO discounting applied only
  when the victim team had more than two stocks, so it was inactive in these
  one-stock combo starts.
- Return endpoints also changed. Original V49 ends continuation at combo cuts.
  V57 bootstraps ordinary-game value at unresolved practice cuts, including
  ordinary death-entry KO cuts, while ending the extra practice reward there.
  Actual resolved match terminals instead receive terminal reward and zero
  continuation. Thus a normal practice KO generally means the +1 immediate
  bonus plus ordinary-value continuation, not an immediate +6 payoff.
- V57 fits ordinary value and the practice correction with separate output
  heads/losses, then sums their targets and predictions for advantages. This
  is an associated critic/target change, not an additional reward event.

No other active handoff, teammate-hit, or escape bonus appears in V57's saved
reward settings. The relevant extra distinctions beyond the user's summary
are practice-cut continuation and the changed stock-price formula. Detailed
coefficients: `reports/triage/v57/edgeguard_credit_20261011/reward_inventory.json`.

User rejects spending an 8+ hour training turnaround on the critic flag alone.
Future experiment design should account for that cost; no flag-only run,
critic-input patch, or other training intervention is authorized by this audit.


## Damage shaping contribution — read-only follow-up

V49's .01 damage coefficient applies in team combos. With one defender,
10 percentage points of damage to that defender give +.10 to each attacker,
before temporal discounting and other simultaneous reward components.

Recomputed the saved 20k natural versus forced A+up-then-natural branches
(64 trajectories per arm, 16 starting histories) using archived V49 rewards:

| Discounted component | Natural | A+up then natural | Difference |
| --- | ---: | ---: | ---: |
| Stock | .141909 | .520888 | +.378979 |
| Damage | .098404 | .128691 | +.030287 |
| Approach | .122228 | .131846 | +.009618 |

The complete V49-objective gain is +.402514 after the remaining terms. Damage
accounts for about 7.5% of that gain, stock about 94.2%; other contributions
partially offset one another. This measures the payoff difference in retained
fixed-fixture branches, not the contribution of shaping to learning across
the curriculum. The median first-smash-hit to KO delay is 1.0 seconds among
42 successful A+up branches with a first-smash hit (44 KOs total); range
.767–1.333 seconds. Under H4, one further second retains 84.1% reward; under
H3600 it retains 99.981%. The KO remains the dominant payoff.

Correction to the previous inventory: its assertion that V49 approach shaping
was singles-only was wrong. That restriction belongs to the newer kernel.
The archived V49 code applies approach in team situations, and these saved
reward components demonstrate it. The inventory above is corrected.

There is no demonstrated objective inversion or evidence here of a broken
trainer. Denser feedback may affect ease of learning even when completed
returns prefer the same behavior, but the small measured damage increment
does not establish removal of damage shaping as the cause. No new rollout,
PPO-update audit, flag-only run, or training intervention was launched.
