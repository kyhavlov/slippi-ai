# Win-only 7k curriculum credit audit — September 30, 2026

The local audit finds a severe 2v1 self-play recovery collapse and a concrete
mismatch between native match completion and practice bootstrap boundaries.
This is stronger evidence than the initial hypothesis of merely weak drill
rewards. No training changes have been applied.

## Measured behavior

Checkpoint: `rl_win_only_2624x80_20260930/policy_007000.pkl`, policy optimizer
7,000 and value optimizer 6,999. Frozen local probes use the exact production
Python/native snapshot, the production controller nerfs, delay 21, gamma one,
terminal ±5 and zero shaping. Six equally allocated practice groups use 96
local environments, all eight characters and the five training stages. The
allocation is diagnostic, not the production mixture.

Against frozen v21 IL defenders, restrict the two actor runs to matching native
starts: identical defender/attacker characters, percentages, stocks, positions,
jumps, stage, scenario start type, side, startup stick and scenario seed.

| Drill | Matched starts | 7k KOs | V49 72k KOs |
| --- | ---: | ---: | ---: |
| Combo | 325 | 55 / 325 (16.9%) | 128 / 325 (39.4%) |
| Edgeguard 1v1 | 315 | 73 / 315 (23.2%) | 107 / 315 (34.0%) |
| Edgeguard 2v1 | 293 | 48 / 293 (16.4%) | 117 / 293 (39.9%) |

These are short curriculum probes, not a full-game strength rating. Matching
starts does not assert identical subsequent policy samples or name-balancer
histories. Both actors use the approved character/name allowlist. V49 is
migrated with zero weights for the new clock/ledge input features, preserving
its function. Its shaped-reward critic is not compared with the win-only
critic; all diagnostic value predictions come from the frozen 7k critic.

In 7k self-play 2v1 edgeguards, the defender dies in **667 / 673 (99.11%)**
attempts. A second seed reproduces this: **671 / 676 (99.26%)**. Every one of
those deaths is a bottom KO. First-probe mean added damage is only 0.76;
this is not evidence of excellent attacking play. V49 self-play has 82 / 295
(27.8%) defender deaths in the same protocol, though both sides change there.

The production metrics independently confirm the collapse. In updates
5863–6062, self-play 2v1 has **44,994 / 45,458 (98.979%)** defender KOs, while
its frozen-IL counterpart has 19.404%. Cumulative self-play 2v1 KO rate grows
from 56.39% near 1k to 83.58% near 3k and 91.37% near 6k; these cumulative
figures understate the latest failure rate. Earlier hourly reviews focused on
frozen-defender progress and missed this self-play recovery failure.

## The boundary mismatch

The repeat probe records native terminal flags alongside actual learner
outcomes. **886 defender KO endpoints already have `match_ended=1` and zero
defender stocks**. All 886 nevertheless become `truncated=True`,
`terminal=False` learner outcomes, and their entire attempts earn zero direct
reward under the win-only configuration. They comprise 868 bottom and 18 side
KOs, including all 671 self-play 2v1 KOs and 87 frozen-defender 2v1 KOs.

The native terminal writer marks both `match_ended` and `truncated` on those
states. `sim_env/observations.py:write_outcomes` excludes every native cut from
resolved outcomes. `jax/value_function.py:combat_returns` then replaces the
cut's outgoing transition with its own value prediction. At gamma one and
zero incoming reward, previous states learn toward that endpoint value.
The cut endpoint itself has a self-consistent zero TD residual, whatever its
value happens to be. Low bootstrapped UEV therefore does not validate it.

In ordinary full-game training, the terminal ±5 is paid on the incoming
transition; the completed observation's *remaining* return is zero. Treating
that same completed state as a practice bootstrap does not recover the missing
incoming win/loss. This differs from the approved genuinely early death-entry
bootstrap, where the native match is still running and ±5 remains in the
future. The audit does not reject that early-cut design.

The resulting incentives are visible in the first 7k self-play 2v1 probe:

| Perspective on defender-KO attempts | Mean endpoint value | Mean valid-frame PPO advantage |
| --- | ---: | ---: |
| Attacker | −0.340 | −0.0590 |
| Defender | +0.093 | +0.0216 |

The repeat gives attacker endpoint −0.400 / advantage −0.0517 and defender
endpoint +0.133 / advantage +0.0119. Advantages use the learner's actual
80-frame return calculation and delay/reset/acting masks, averaged over valid
frames before the update. These are outcome-conditioned diagnostics, not a
causal estimate of each individual action. Nevertheless, their signs and the
recovery collapse are consistent with learning from the wrong boundary target.

Frozen-defender 2v1 shows the same attacker problem: first-probe KO endpoint
−0.214 and average advantage −0.0571, versus endpoint +0.658 / advantage +0.180
on ledge escapes. This is not a blanket claim that escapes should have zero
value; escaping defenders can still lose the subsequent game. The issue is
that already-resolved wins have lost their actual game result.

## Genuine early KO continuations

A separate frozen-policy probe retains recurrent states and controller
execution, disables the practice cutoff only for pending final-stock KOs,
and continues native matches to their real outcomes. **106 top-KO tails** all
resolve to attacker wins, with no censored events. The mean tail is 125.1
frames. Mean attacker prediction is **+4.318 versus actual +5** (212 player
perspectives); defender prediction is **−4.238 versus actual −5** (55 learning
perspectives). That is a residual calibration gap, much smaller than the
already-completed bottom/side boundary problem. These sampled pending tails
are combo KOs; they are not a general escape or non-final-stock calibration
study.

An initial continuation diagnostic incorrectly selected some 1v1 deaths with
one *remaining* stock after a non-final KO; it failed its drain assertion and
was not used. The corrected probe requires the defender to have started the
attempt on its final stock and checks every realized terminal return. No
production code or checkpoint was changed by this diagnostic correction.

## Recommended next action

Make **genuinely resolved native match results take precedence over artificial
practice cuts**, retaining bootstrap for pending death animations, ordinary
escapes and nonterminal timeouts. This uses the same ±5 full-game objective;
it does not introduce a practice KO bonus. Verify simultaneous elimination and
non-final-stock KOs explicitly, then run a short controlled recovery check
before deciding how to restart or salvage training. A critic calibration or
warmup alone cannot reliably repair a state whose future return is zero in
full games but is being used to replace an omitted incoming terminal reward.

The boundary mechanism is directly demonstrated. How much of broader gameplay
weakness it explains, and how quickly a corrected run would recover, remain
unmeasured. No live-run stop, deployment, reward/configuration edit or optimizer
update was authorized or performed as part of this investigation.

## Evidence and reproducibility

Local artifact directory:
`reports/triage/win_only_7k_credit_audit_20260930/`.

- `measure.py`, `run.sh`: frozen actor comparisons, raw endpoint values and
  production-equivalent advantages; `7k/`, `v49/`, `7k_repeat/` retain configs
  and attempt-level results.
- `continuations.py`, `continue.sh`, `continuations/result.json`: actual pending
  KO continuations with unchanged optimizer counts and exact terminal-return
  assertions.
- `analyze.py`, `summary.json`: matched-start results, boundary counts and value
  summaries. Initial run has 2,726 completed endpoints, V49 2,023, repeat 2,727.
  Endpoint records are matched to native attempt rows in per-environment order
  with duration assertions; the final unprocessed overlap is excluded.
- `7k.log`, `v49.log`, `7k_repeat.log`, `continuations.log`: retained logs. Each
  48-batch actor probe took about 46–48 seconds including startup after initial
  compilation. Optimizer counters are unchanged and all sampled predictions,
  rewards and advantages are finite. No Discord pause gating applies to these
  workstation diagnostics. No server workload was added.
- Production corroboration comes from
  `reports/triage/win_only_joint_batch_20260930/monitor_cache/metrics.jsonl`
  through step 6062, already copied by the authorized monitor.

7k checkpoint SHA256:
`5f30049fac09855c29cb50c5cc75905b8d545f5dc5bc4ca5712bd4bde8b8c427`.
V49's immutable file digest is retained in `v49/result.json`.

## Follow-up: recovery behavior and values immediately before death

Of the first probe's 667 self-play 2v1 defender deaths, 624 (93.6%) have no
additional damage after the initial launch; 429 (64.3%) never reach the
recorded ledge region. This establishes failure to recover largely without
further attacker intervention. Controller inputs or clips have not been
inspected, so it does not establish that the defender never attempts a
recovery.

Mean values at the immediately preceding observation are attacker −0.3167 and
defender +0.0377, versus endpoint −0.3396 and +0.0935. Thus the problem is not
limited to values changing after stock removal: the pre-death forecasts also
lack the imminent ±5 outcome. A completed state's remaining return should be
zero after its incoming terminal reward; a pre-completion state should include
that imminent reward. The practice-cut path omits the reward and trains the
preceding trajectory toward its own endpoint estimate, providing no observed
win/loss anchor for these attempts.
