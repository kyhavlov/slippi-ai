# Mature V49 critic control — October 8, 2026

The requested control was missing from the previous G/J credit audit. This
read-only comparison scores V49-56k, G3k and J3k on retained attempts from their
own policies. **October 8 follow-up correction:** calibration must use every
outcome from the same starting state. The initial presentation led with KO-only
realizations and described predictions as closer to the successful payoff;
that is not evidence of better expected-value calibration. Successful-trace
advantages remain useful for studying where learning credit occurs, but do not
answer whether the critic predicts the policy's expected return correctly.

At the common toward starting state, V49 underpredicts the sampled mean;
G/J overpredict their practice returns. The large completed-versus-short gap
also exists in the reliable V49 charging policy and cannot by itself diagnose
the newer charging failure.

## Protocol

- 64 stored, previously native/controller-replay-verified attempts per model:
  32 toward and 32 away, from the same FD Marth/Peach/Fox fixtures and frozen
  defender. Reset recurrent state and 21 delayed neutral startup frames.
- V49 at 56k: 30/32 initial-hold charges and 23/32 KOs in the toward case.
  This predates the late damage anneal and practice escape-bootstrap change.
- Original V49 C reward implementation from the archived
  `combo_ground_grace_20260918/native-source` is compiled unchanged into a small
  reward-only library. Coefficients are read from the checkpoint: damage .01,
  approach .001, ledge .02, stalling .1/s, threshold 50, Zelda .01, team-size
  normalization, percent-weighted stocks, handoff 0 and no teammate-hit bonus.
  No missing accepted-hit events affect these coefficients. Half-life is four
  seconds; every combo ending has zero continuation, as at 56k.
- G/J comparisons use their **practice correction heads**, which have closed
  targets: +1 KO, plus .005 net damage for J; H120 and zero practice continuation
  at each ending. Their ordinary game heads are not treated as completed match
  predictions at artificial cuts. These are different objectives and scales.
- Each critic sees its own actor's trajectories. V49 clock/ledge input columns
  are zero-extended using the existing migration; a zero correction head aligns
  parameter trees. All three critics run together in one batched forward pass,
  in float32, with no optimizer constructed or actor/critic updates.
- Early summaries average frames 21–60, separately for each attacker, then give
  each attempt/perspective equal weight. Charging summaries use Fox's native
  up-smash animation plateaus with A held and no hitlag. These include charging
  later in an attempt as well as during the initial hold.
- The 80-frame target uses boundaries at 80, 160, etc. The completed target
  reaches the actual end with the specified zero continuation. These are raw,
  unnormalized return-minus-value advantages, not final normalized PPO weights.

## Measurements

### Calibration across every attempt from the same starting state

These are frame-zero predictions with the same physical state and freshly reset
recurrent history within each orientation. Predictions were verified identical
across all 32 lanes for each player/model/orientation. Return targets are the
mean of all 32 actual discounted attempt returns, including every failure.
Both attackers receive the same objective return; their predicted values can
differ because their perspectives and conditioning names differ.

| Model/objective | Orientation | Marth prediction | Fox prediction | Mean actual return, all 32 attempts |
|---|---|---:|---:|---:|
| V49 dense | Toward | .466 | .572 | .723 |
| V49 dense | Away | .448 | .538 | .400 |
| G practice | Toward | .251 | .258 | .031 |
| G practice | Away | .259 | .251 | .061 |
| J practice | Toward | .334 | .348 | .198 |
| J practice | Away | .342 | .340 | .114 |

This is the relevant empirical expected-return comparison. V49 is low in the
toward case and high in the away case; G/J are high in both fixed fixtures.
These are finite-sample estimates from 32 attempts per state, not exact
expectations or a broad training-distribution calibration assessment. Objectives
still differ across generations. Later states diverge across attempts: a common
mean across those different states measures aggregate calibration, whereas
state-specific calibration would require repeated continuations from each
state with the correct recurrent history.

Artifact: `starting_state_calibration.json` includes sample standard deviations
and exploratory attempt-bootstrap intervals. All attempts remain paired across
attacker perspectives; the two perspectives are not independent samples.

### Learning credit on successful trajectories, not calibration

Means on **toward-facing attempts that ended in a KO**:

| Critic/objective | KO attempts | Early prediction | Completed return | Completed advantage | 80-frame advantage |
|---|---:|---:|---:|---:|---:|
| V49 original dense reward | 23 | .530 | 1.050 | +.520 | +.117 |
| G practice head | 1 | .179 | .989 | +.810 | −.032 |
| J practice head | 4 | .268 | 1.111 | +.843 | −.010 |

For V49, the early 80-frame advantage is positive for 42 of 46 successful
attacker perspectives. During Fox's charge in those 23 successful attempts,
mean prediction is .756 versus completed return 1.129; completed and short
advantages are +.373 and +.131. The critic anticipates more of the payoff as
charging develops, though it still underpredicts the eventual successful return.

Success-conditioned error is not overall calibration. Across **all** toward
attempts, V49 predicts .529 versus mean return .798 (mean residual +.270).
Across both orientations, it predicts .493 versus .615 (residual +.122,
frame-averaged absolute error .379). For G/J across both orientations, corresponding
predictions/returns are .144/.046 and .233/.148, with absolute errors .177/.218.
Their much larger failure shares and different targets preclude ranking critic
quality from these raw errors. Even an exact expected-value critic has positive
residuals on successful outcomes and negative residuals on failures.

### One representative successful V49 trace

Selected reproducibly as the Fox KO attempt nearest the median early completed
advantage, not the largest discrepancy. Toward trial 4; KO at frame 146.

![V49 prediction and targets](../../reports/triage/v49_critic_audit_20261008/v49_value_trace.png)

The gap before the first rollout boundary exists in a policy that already
reliably charges. Both short and completed targets converge once that rollout
contains the ending. The charge is observed in physical execution time; the
policy's decision that produced an input precedes its execution by 21 frames.

## Interpretation and limits

The mature V49 control supports the narrower observation that its successful
sequences receive stronger early positive credit and have higher predictions.
The all-outcome starting-state check gives a different conclusion about
calibration: G/J overpredict their practice payoff on these fixed starts.
It does **not** establish that V49 has an intrinsically better calibrated critic,
that 256 E calibration updates were insufficient, or that extending critic
warmup alone would repair G/J. Policy success probabilities, objective, horizon,
training exposure, and simulator/training-distribution differences remain
confounded. G/J have only one and four toward KOs here; the previous larger
random-curriculum survey remains the stronger evidence about their aggregate
short-versus-completed gaps.

The fourfold early completed/short gap in a reliably charging V49 policy means
we must not use that gap alone to diagnose the newer charging failure. This
comparison motivates a controlled critic/target intervention only if the user
chooses one; it neither launches nor authorizes further training.

## Verification and artifacts

The completed batched audit took 23.95 seconds inside the script, 28.74 seconds
under the Discord-priority guard, with zero pauses. An initial pre-inference
module-graph identity assertion was fixed by cloning one compatible template;
its log is retained. All predictions are finite, source checkpoint hashes remain
unchanged, and the task tmux session exited. Only Discordbot remained on the GPU.
An independent check against production `combat_returns` compared 61,518 valid
frame/perspective targets, with maximum error 2.03e-6.

Ignored artifacts: `reports/triage/v49_critic_audit_20261008/` contains `audit.py`,
`result.json`, `records.jsonl`, `arrays.npz`, `validate.py`, `validation.json`,
the archived reward C/Python sources and compiled library, the trace plot and
selection, logs and priority events. Server copies are under the same relative
path beneath `/mnt/nvme-data/slippi-ai`. The immutable V49 checkpoint SHA-256 is
`9e809b07667fca410011fbda76e147cc53f443b298b08aa54782b476d2bcfde4`.
