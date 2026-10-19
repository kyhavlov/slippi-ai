# Paired critic comparison at practice endings — September 30, 2026

Both the retrained imitation critic and the 7k critic give useful positive
attacker credit for pending final-stock top KOs, especially the well-sampled
combo cases. Neither is perfectly calibrated. The warmed imitation critic
already has the resolved bottom/side KO problem; it is not a sound assumption
that all endpoint problems arose during joint RL. Escapes do not exhibit a
uniform zero-valued collapse, but their accuracy remains unvalidated against
actual continuations.

The comparison uses the exact critic handed off to the final joint run:
8,264 accepted warmup value updates, with imitation actor unchanged. Its
parameter digest is
`f058c43731dff07aa208518ca9c00bec32457590ba3eaeb8b49169904beaf256`.
It is loaded from `reports/triage/win_only_joint_batch_20260930/initial.pkl`.
The 7k critic digest is
`feb592401873858f04b87269024110d7ad64f30117f2c5b4d5852a6a80cd6e05`.
This is a comparison of two critics trained for the same pure ±5, gamma-one
objective, not the original imitation checkpoint's old shaped-reward critic.

## Method and coverage

Two 96-environment, 160 × 80-frame local probes score each trajectory with
both frozen critics and independent recurrent states. One uses the 7k actor;
the other uses the unchanged imitation actor, exposing whether findings depend
on the actor distribution. All six combo/1v1-edgeguard/2v1-edgeguard ×
self/frozen-imitation groups have 16 environments. Production sampling, name
allowlist, controller nerfs, delay 21, stocks, five stages and pinned native/
Python runtime are retained. Both critics use production FP16 compute and
recurrent states. No optimizer step is taken.

There are **9,079 endpoints under 7k gameplay** and **8,676 under imitation
gameplay**. Every native ending category is observed across the two probes:
KO, ground/air/ledge escape, timeout and attacker-team elimination. Some
category/scenario pairs are rare or absent. Only two natural 30-second timeouts
occur, both under 7k gameplay. No draws or combo attacker-team eliminations
were observed; no synthetic endings were inserted to fill missing cells.

Both critics score the same observations and action histories within each
probe. Comparing an older critic on 7k trajectories is an off-policy diagnostic;
the imitation-actor probe is the relevant check of its original policy regime.
The two actor probes are not a full-game strength comparison.

## How to read the values

All table values are **mean attacker predictions at the endpoint**, pooling
self and frozen-defender groups. Counts are physical attempts; 2v1/combo values
average both attackers' views. The CSV and JSON also preserve defender values,
self/frozen splits, values before the final frame, percentiles and advantages.

A pending final-stock top KO still has its win/loss payment in the future, so
values near ±5 are appropriate absent a simultaneous loss. A non-final KO or
escape leaves an unresolved game; its correct value need not be ±5 or zero.
A resolved match has no remaining reward after its incoming terminal payment.
Its endpoint value should **not** replace that payment. Therefore low values in
resolved-KO rows are evidence of bad targets *when bootstrapped*, not a reason
to train completed-state values to +5.


## 7k gameplay: paired endpoint predictions


### Combo

| Ending | Attempts | Warmed imitation critic | 7k critic |
| --- | ---: | ---: | ---: |
| Top KO, final stock, outcome pending | 349 | +4.146 | +4.306 |
| Bottom KO, match resolved | 2 | -1.531 | -0.743 |
| Side KO, match resolved | 34 | -1.003 | -0.503 |
| Ground escape | 1,235 | -0.136 | +0.689 |
| Air escape | 1,051 | +0.319 | +0.831 |
| Ledge escape | 6 | +0.540 | +1.173 |
| 30-second timeout | 1 | +3.199 | +3.258 |


### Edgeguard 1v1

| Ending | Attempts | Warmed imitation critic | 7k critic |
| --- | ---: | ---: | ---: |
| Top KO, final stock, outcome pending | 1 | +6.082 | +5.375 |
| Bottom KO, match resolved | 336 | +2.493 | +1.906 |
| Side KO, match resolved | 3 | +0.623 | +0.668 |
| Bottom KO, stocks remain | 451 | +1.515 | +1.518 |
| Side KO, stocks remain | 40 | -0.648 | -0.423 |
| Top KO, non-final stock, animation pending | 11 | -0.004 | +0.397 |
| Ground escape | 604 | -0.826 | -0.433 |
| Air escape | 353 | -0.744 | -0.296 |
| Ledge escape | 835 | -0.190 | +0.162 |
| Attacker team eliminated | 6 | -1.618 | -0.339 |


### Edgeguard 2v1

| Ending | Attempts | Warmed imitation critic | 7k critic |
| --- | ---: | ---: | ---: |
| Top KO, final stock, outcome pending | 1 | +3.983 | +4.504 |
| Bottom KO, match resolved | 2,514 | -0.787 | -0.358 |
| Side KO, match resolved | 5 | -1.239 | -0.694 |
| Ground escape | 386 | -0.301 | +0.572 |
| Air escape | 134 | -0.184 | +0.545 |
| Ledge escape | 720 | -0.162 | +0.626 |
| 30-second timeout | 1 | +2.297 | +3.494 |


## Imitation gameplay: paired endpoint predictions


### Combo

| Ending | Attempts | Warmed imitation critic | 7k critic |
| --- | ---: | ---: | ---: |
| Top KO, final stock, outcome pending | 86 | +4.095 | +4.269 |
| Side KO, match resolved | 148 | -1.067 | -0.645 |
| Ground escape | 1,508 | -0.422 | +0.414 |
| Air escape | 1,628 | +0.272 | +0.781 |
| Ledge escape | 31 | -0.316 | +0.110 |


### Edgeguard 1v1

| Ending | Attempts | Warmed imitation critic | 7k critic |
| --- | ---: | ---: | ---: |
| Top KO, final stock, outcome pending | 1 | +6.488 | +6.047 |
| Bottom KO, match resolved | 152 | +1.713 | +1.277 |
| Side KO, match resolved | 9 | +2.204 | +1.664 |
| Bottom KO, stocks remain | 410 | +0.165 | +0.359 |
| Side KO, stocks remain | 19 | -0.274 | -0.014 |
| Top KO, non-final stock, animation pending | 3 | -0.174 | +0.396 |
| Ground escape | 735 | -0.082 | +0.234 |
| Air escape | 292 | +0.469 | +0.694 |
| Ledge escape | 1,081 | +0.210 | +0.495 |
| Attacker team eliminated | 21 | -1.195 | -0.296 |


### Edgeguard 2v1

| Ending | Attempts | Warmed imitation critic | 7k critic |
| --- | ---: | ---: | ---: |
| Top KO, final stock, outcome pending | 6 | +3.725 | +4.289 |
| Bottom KO, match resolved | 624 | -0.987 | -0.589 |
| Side KO, match resolved | 24 | -1.203 | -0.802 |
| Ground escape | 650 | -0.466 | +0.217 |
| Air escape | 306 | -0.063 | +0.538 |
| Ledge escape | 934 | -0.332 | +0.345 |
| Attacker team eliminated | 8 | -0.245 | -0.206 |


## Interpretation and retraining decision

**Pending top KOs are substantially healthier, not universally perfect.** On
349 final-stock combo top KOs from 7k gameplay, mean attacker predictions are
+4.146 warm / +4.306 at 7k. On 86 such imitation-gameplay KOs, they are +4.095 /
+4.269. Both give positive attacker advantages. The previous separate 106-tail
continuation probe actually resolved to +5 in every case. In the new 7k
sample, attacker endpoint 10th–90th percentiles are +3.09 to +5.11 for warm and
+3.41 to +5.13 for 7k: averaging hides residual underestimation and overshoot.
Final-stock edgeguard top KOs are scarce (one per format with 7k gameplay;
one 1v1 and six 2v1 with imitation). Individual 1v1 predictions exceed +6;
do not generalize the strong combo sample into perfect top-KO calibration.

**The warmed critic already gives wrong training incentives for resolved
2v1 KOs.** Under its own unchanged imitation actor, its self-play 2v1 KO
attempts give defenders mean valid-frame advantage **+0.0761**, while attackers
receive **−0.0800**. Mean values just before those deaths are defender −0.188
and attacker −0.627; endpoint means are +0.302 and −0.936. The original
imitation actor nevertheless dies in 320/1284 self-play 2v1 attempts (24.92%),
compared with 2250/2270 (99.12%) under 7k. This supports an incentive problem
present at handoff; it does not by itself reconstruct the exact temporal
learning mechanism or prove the effect of a future fix.

On the same 2,514 already-resolved 2v1 bottom KOs from 7k gameplay, the warm
critic's mean attacker prediction **one frame before** the end is −0.537,
versus −0.324 for the 7k critic. The correct incoming terminal target is +5.
Squared error to that corrected last-transition target averages 32.19 / 29.30
respectively. These are selected ending states, not an overall calibration
score. They show a substantial adjustment is needed before the endpoint too;
this is not solely a harmless completed-state value near zero.

**Escapes are unresolved, and the two critics disagree without a truth label.**
On 7k 2v1 trajectories, warm ground/air/ledge escape values are
−0.301/−0.184/−0.162; 7k gives +0.572/+0.545/+0.626. With imitation gameplay,
the corresponding values are −0.466/−0.063/−0.332 and
+0.217/+0.538/+0.345. These values are not all zero, but differing means do
not establish which critic is right. Initial stocks, percentages and behavior
also explain differences between formats. Escape continuation calibration is
still needed if deciding whether those bootstrap targets are good enough.
No full-match escape continuation runs were performed in this comparison.

**Non-final KOs and timeouts must remain separate from real match results.**
A 1v1 stock loss can leave a losing or winning position, so near-zero or
negative values are not intrinsically wrong. The two observed timeouts reach
1,800 frames with all players still alive: warm/7k attacker values are
+3.199/+3.258 (combo) and +2.297/+3.494 (2v1 edgeguard). That is far too few
for a broad timeout-calibration conclusion. All 35 observed attacker-team
eliminations across both probes are learner-terminal outcomes with the actual
−5/+5 rewards, unlike defender KOs incorrectly hidden by the cut. Terminal
endpoint estimates do not replace those already-paid rewards.

**Recommendation:** fix terminal precedence first, then do an additional
critic-only calibration phase with the imitation actor frozen before a clean
RL restart. Reuse the warmed critic as initialization: these measurements do
not justify throwing away all its learned values or restarting critic training
from random weights. The correction itself restores terminal supervision, so
a separate warmup is a prudent way to stabilize changed targets, not a
mathematical prerequisite for learning. Its duration should be decided from
resolved-KO pre-terminal errors, pending-KO continuations and sampled escape
continuations, not low bootstrapped UEV alone. No corrected-critic training has
been run, so the required duration and resulting recovery are unmeasured.

## Verification and artifacts

Both critics' exact parameter hashes are unchanged from beginning to end;
optimizer counters remain 7000/6999 (the probe retains the 7k optimizer objects
but never uses them). Predictions and advantages are finite. Attempt rows are
matched to trajectory endpoints by environment and order, with duration
assertions. The first 2,726 7k endpoints and their critic values exactly
reproduce the earlier single-critic probe; adding the second critic does not
perturb gameplay. Final jobs complete in 96.5 and 93.7 seconds, with no extra
server workload. All task tmux sessions exit cleanly. Production is unchanged.

An initial comparison used FP32 recurrent state for the warm critic. It was
repeated with FP16 state to match production and the 7k critic; only the
corrected results appear above. The preliminary files are retained with the
`_fp32_state` suffix. In 7k gameplay, correcting precision changes warm endpoint
values by mean absolute .000748 (maximum .06351), with identical attempts and
7k predictions. The substantive findings persist.

Local evidence directory: `reports/triage/win_only_7k_credit_audit_20260930/`.
`compare_critics.py` and `compare_critics.sh` reproduce collection;
`critics_on_7k/result.json` and `critics_on_imitation/result.json` retain all
endpoint observations and values. `analyze_critics.py` writes the full
`critic_comparison_summary.json` and `critic_comparison.csv`.
`write_critic_report.py` generates this report from those summaries.
The preceding boundary audit is
[here](win_only_7k_credit_audit_2026_09_30.md).
