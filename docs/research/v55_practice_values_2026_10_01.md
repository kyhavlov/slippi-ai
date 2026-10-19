# V55 practice values at policy update 2,000 — October 1, 2026 UTC

The user requested current combo/edgeguard value ratings for KOs and non-KO
escapes. A read-only local probe of immutable v55 checkpoint `policy_002000.pkl`
completed **3,012 practice attempts** in 55.7 seconds. The actor, critic, teacher,
optimizers and all saved-state hashes stayed unchanged; optimizer counters
remained 2000/2000. Production training continued separately on training-host.

## Direct value ratings

All players use the same v55 checkpoint in this probe. Each attacker/defender
pair below therefore describes the same set of attempts. Attacker values in
2v1 average both attacking perspectives. Match-ending KO values are measured
on the immediately preceding frame, whose incoming reward is +5/−5; escape
values are measured at the actual nonterminal escape cutoff.

| Scenario and ending | Attempts | Attacker value | Defender value |
| --- | ---: | ---: | ---: |
| Combo: match-ending KO | 71 | +4.89 | −4.88 |
| Combo: non-KO escape | 988 | +3.69 | −3.39 |
| 1v1 edgeguard: match-ending KO | 34 | +5.02 | −5.01 |
| 1v1 edgeguard: non-KO escape | 852 | +0.16 | +0.39 |
| 1v1 edgeguard: non-final-stock KO | 80 | +0.04 | +0.82 |
| 2v1 edgeguard: match-ending KO | 97 | +4.98 | −5.12 |
| 2v1 edgeguard: non-KO escape | 799 | +3.44 | −3.15 |

Actual reward targets for all 202 match-ending KOs are exactly +5/−5. Their
attacker/defender MAE is .216/.253 for combo, .158/.335 for 1v1 edgeguards,
and .150/.227 for 2v1 edgeguards. One additional 1v1 attacker-team elimination
has pre-ending values −5.477/+4.789 against actual −5/+5.

Non-KO escapes remain strongly attacker-favored in the 2v1 drills. The values
do distinguish those outcomes from a completed KO. Mean attacker value changes
from +3.752 at the start to +3.686 at combo escape, and +3.689 to +3.440 at
2v1 edgeguard escape; defender values move from −3.441 to −3.386 and
−3.347 to −3.152 respectively. These observed estimates are not calibration
against actual post-escape continuations, which this probe does not simulate.

## Escape types and 1v1 stock balance

| Escape type | Combo attacker / defender | 1v1 edgeguard attacker / defender | 2v1 edgeguard attacker / defender |
| --- | ---: | ---: | ---: |
| Ground | +3.34 / −3.03 (340) | −0.43 / +0.98 (317) | +3.24 / −2.91 (288) |
| Air | +3.87 / −3.57 (642) | +0.28 / +0.25 (252) | +3.70 / −3.39 (241) |
| Ledge | +3.70 / −3.49 (6) | +0.72 / −0.17 (283) | +3.43 / −3.20 (270) |

Counts in parentheses are attempts. The six combo ledge escapes are too few
for a broad conclusion. Distribution summaries are retained in the artifact:
for 1v1 escapes, the attacker 10th–90th percentile spans −4.91 to +5.23;
the near-zero mean conceals large stock-dependent differences.

At 1v1 escapes, grouping by actual remaining stocks gives:

| Stock situation | Attempts | Attacker value | Defender value |
| --- | ---: | ---: | ---: |
| Attacker ahead | 332 | +4.02 | −3.54 |
| Stocks tied | 215 | +0.04 | +0.67 |
| Attacker behind | 305 | −3.95 | +4.45 |

Non-final 1v1 KOs show the same dependence on the stock balance after the KO:
attacker ahead gives +3.71/−2.93 (39 attempts), tied gives −1.67/+2.46 (16),
and attacker behind gives −4.61/+5.63 (25). This grouping subtracts the single
observed defender KO from its starting stocks, including any pending death
animation. Thus the overall non-final-KO mean should not be read as an absence
of KO recognition: on those same attempts, mean attacker value rises from
−0.836 at the start to +0.035 at the boundary, while defender value falls
from +1.439 to +0.824.

## Remaining calibration issues

Pending last-stock top-KO animations are still a separate case: 80 combo
attempts have attacker/defender endpoint means **+4.909/−4.471**, and 10
2v1 edgeguard attempts **+4.878/−4.329**. The preceding-frame means are
+4.859/−4.646 and +4.989/−4.680 respectively. Defender estimates remain
less negative than the eventual loss would warrant if the match resolves as
expected; those actual continuations were not replayed in this probe.

The clearest numerical rough spot is in **1v1 continuing states**. The true
pure terminal return is bounded by ±5, but some predictions overshoot:

- At 1v1 escapes, 55/852 attacker and 54/852 defender predictions exceed ±5.5
  in magnitude (about 6% each). Extremes are −5.80/+6.09 and −5.94/+6.04.
- After non-final 1v1 KOs, 8/80 attacker and 16/80 defender values exceed ±5.5;
  the largest defender prediction is +7.195. The stock-advantaged defender
  subgroup averages +5.631, beyond the attainable terminal payoff.
- The two player perspectives are not exactly opposite, including +.04/+.67
  on stock-tied 1v1 escapes. This is residual value bias, not an enforced
  zero-sum output constraint in the current model.

These are concrete residual calibration issues despite accurate completed-KO
predictions. The current inspection does not determine their policy impact or
justify changing training automatically. A follow-up accuracy check would need
actual continuations of these escape/non-final-KO states under a fixed checkpoint,
rather than interpreting value magnitude alone as correct.

## Method and artifacts

This new diagnostic is separate from the earlier fixed-imitation critic probe.
It uses the pinned v55 runtime and native library, gamma one and unchanged
training reward/stock/stage/name/controller settings, reduced to 96 environments
across three equally weighted self-play practice scenarios. Seed 2026093017,
64 rollouts × 80 frames, 256 learner perspectives. PPO updates are disabled
and none are called. Saved-state hashes and both optimizer steps are asserted
unchanged after the rollout-only measurement. Values are collected with correct
recurrent state and joined to native attempt endings by environment and frame.
The scenario mix is diagnostic, not the production mix; no policy-strength claim.

Named local tmux session `v55-values-2000` exited normally. Its visible tee log
is retained at `reports/triage/v55_practice_values_20261001/selfplay_2000.log`.
Other artifacts in that directory: `probe.py`, `probe.sh`, `probe_config.json`,
`provenance.json`, `analyze.py`, and `selfplay_2000/{result,summary,stock_groups,
range_checks}.json`. Training was neither stopped nor modified; no server
evaluation workload was launched.
