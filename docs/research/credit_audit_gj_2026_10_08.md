# G/J3k: frozen investigation of advantage credit across rollout boundaries

October 8, 2026. The user authorized this investigation without additional
training. Both actors and critics stayed frozen at their immutable 3,000-update
checkpoints. No learner updates were added and no continuation was launched.

## Question and protocol

Does the discrepancy between short-rollout and completed-attempt advantages,
previously measured with the starting policy/critic, persist after training?
Compare the same eligible frames, include unsuccessful attempts, and separate
observed practice rewards from ordinary-game continuation estimates.

G3k and J3k were collected together in one inference process on training-host.
Each had its original 288 self-defender and 288 frozen-defender combo environments
(1,152 total), with the existing eight-character pool, dynamic names, five stages,
controller execution, 21-frame delay, 80-frame rollouts and 120-second half-life.
J retained its .005 practice damage reward; G retained KO-only practice reward.
This was combo-only evaluation at fixed snapshots, not a reconstruction of the
changing policies/critics during production and not a new strength comparison.
The original frozen defender was reused for both. Production files were read-only.

The collector ran 64 batches, producing 41,095 completed attempts. Of these,
41,051 have the endpoint prediction required for scoring; 44 ended on the last
retained observation and are excluded, not counted as failures. G contributed
20,399 scored attempts (4,016 KOs); J contributed 20,652 (3,827 KOs).

The primary early score averages execution-frame advantages over eligible frames
21–40 relative to the attempt start, using the original actor validity masks.
Each attacker perspective is one measurement. The full target follows the
attempt to its actual end, zeroes practice continuation there, and retains the
ordinary critic bootstrap at an artificial cut. Thus this full target is not a
fully observed eventual-game return or a causal action-value estimate.

A separate Fox charge score uses eligible, non-hitlag animation-plateau frames
from up-smashes with at least eight plateau frames. These identify charge-phase
execution frames, not proof that the charge caused an eventual KO. Actor-delay
alignment is retained; multiple charge segments in a perspective are averaged.

## Early-frame results

Among all KO attacker perspectives with eligible early frames:

| Metric | G3k | J3k |
|---|---:|---:|
| Perspectives | 7,852 | 7,472 |
| Median completed-attempt advantage | +0.640 | +0.695 |
| Median 80-frame advantage | +0.059 | +0.068 |
| Mean completed-attempt advantage | +0.784 | +0.841 |
| Mean 80-frame advantage | +0.195 | +0.228 |

For the historical survey's narrower selection—KO perspectives whose completed
advantage exceeds one—the discrepancy also remains:

| Metric | Starting policy/critic survey | G3k | J3k |
|---|---:|---:|---:|
| Selected perspectives | 7,082 | 2,295 | 2,387 |
| Median completed advantage | +1.822 | +1.465 | +1.496 |
| Median 80-frame advantage | +0.043 | +0.091 | +0.104 |
| Nonpositive 80-frame advantage | 35.1% | 29.2% | 27.4% |
| 80-frame advantage below 1/4 of completed advantage | 70.1% | 70.6% | 69.2% |

The starting survey used different trajectories and a different frozen policy;
this is contextual evidence, not a matched before/after critic comparison.
The tiny four-batch pilot suggested a larger increase in early credit. It was
too small to support that interpretation and includes the initial synchronized
resets. The completed 64-batch results, covering more ongoing attempts and chunk
positions, supersede the pilot-based impression; the cause of that sample
difference was not isolated.

About 95% of scored early frames have the attempt ending beyond their current
chunk. Where the attempt ends within the same chunk, the two target calculations
agree numerically. This locates the difference in continuation through rollout
boundaries, rather than a reward-unit or alignment mismatch.

## Failures and unconditional averages

Longer returns increase the magnitude of negative feedback too:

| Early-frame mean advantage | G: completed / 80-frame | J: completed / 80-frame |
|---|---:|---:|
| KO attempts | +0.784 / +0.195 | +0.841 / +0.228 |
| Non-KO attempts | −0.215 / −0.027 | −0.221 / −0.030 |
| All attempts | −0.018 / +0.017 | −0.024 / +0.018 |

There are 39,836 eligible early G perspectives and 40,318 J perspectives. The
completed-target residual averages near zero overall, with small frozen/self
calibration differences. Successful trajectories having larger completed returns
is expected even with a good critic: hindsight selects favorable outcomes.
These figures do not establish a globally pessimistic critic, a broken PPO
implementation, or that reinforcing only successful trajectories would help.

## Fox charge frames

| Metric, charge-phase perspectives in KO attempts | G3k | J3k |
|---|---:|---:|
| Perspectives | 55 | 71 |
| Median completed advantage | +0.402 | +0.248 |
| Median 80-frame advantage | +0.041 | +0.039 |
| Nonpositive 80-frame advantage | 23/55 (41.8%) | 29/71 (40.8%) |

Across both outcomes, there are 117 G and 147 J charge-phase perspectives.
Their mean completed / short advantages are +0.025 / −0.056 for G and
−0.139 / −0.046 for J. Including failures therefore does not yield a large,
uniformly positive learning signal for charging. This sample is small relative
to the overall collection and includes different situations and charge timings.

## Separating actual practice reward from ordinary continuation

Both critics were then rescored on the retained trajectories, without new
simulation or optimizer construction. The ordinary value head and practice
correction head were evaluated separately, with the exact production FP16
operation shapes and return boundaries. Their predictions sum exactly to the
original collection predictions; reconstructed component advantages sum to the
original advantages within 9.54e-7 across 14,745,600 player-frames.

Crucially, the practice-only completed target has **zero endpoint bootstrap**.
It uses actual recorded net stock reward, plus J's damage component. Net stock
reward can include attacker losses/trades, so a defender KO does not guarantee
exactly +1 remaining reward for every selected perspective/frame.

| Practice-only early advantage, KO attempts | G3k | J3k |
|---|---:|---:|
| Median completed target minus practice prediction | +0.400 | +0.424 |
| Median 80-frame practice advantage | +0.038 | +0.044 |
| Mean completed practice advantage | +0.393 | +0.420 |
| Mean 80-frame practice advantage | +0.095 | +0.107 |
| Nonpositive 80-frame practice advantage | 30.4% | 28.7% |

Thus the discrepancy is not solely ordinary-continuation drift. For KO early
frames, about half the mean difference is in actual practice credit and half
in ordinary continuation: G +0.298 practice / +0.290 ordinary; J +0.313 /
+0.299. In unsuccessful attempts, mean completed practice advantages are
−0.126/−0.133 for G/J, versus short-target −0.010/−0.010.
Across all early frames, mean completed practice residuals are only −0.023 and
−0.031: the practice critic slightly overpredicts in this sample on average,
rather than being globally pessimistic.

For Fox charge-phase frames in KO attempts, median practice-only completed /
short advantages are +0.341 / +0.074 for G and +0.293 / +0.038 for J. Short
practice credit is nonpositive in 18/55 G cases and 27/71 J cases. Yet across
successful and failed charge attempts, mean completed practice residuals are
+0.036 for G and −0.047 for J, versus short residuals −0.002 and −0.024.
This does not establish that charging as a broad action class deserves more
reinforcement; timing and state matter, and the charge sample is modest.

## Interpretation

The trained checkpoints still show substantial outcome-dependent compression
of both positive and negative early credit across 80-frame rollout boundaries.
The pure practice component confirms this without depending on the ordinary
cutoff bootstrap. Critic training and J's damage reward did not remove it.

This is **a concrete motivation to test longer-horizon, all-outcome targets**,
not proof they will improve learning. Bootstrapping intentionally removes some
realized outcome variance; only a controlled learner comparison can establish
whether the retained distinction is useful action information or mostly noise.
Selecting and replaying only large positive completed gaps would introduce
success-selection bias, which this investigation does not resolve. No such
learner change or training experiment was made.

The earlier suggestion to continue G was a separate diagnostic: G has half E's
combo exposure per update and stops at 3k, while E/F improves markedly by 5k–6k.
G continuation could distinguish slower acquisition from a persistent curriculum
problem; it was not evidence that G is the strongest lineage. E/F remains the
better observed charging lineage. I's larger batch does not test additional
sequential optimizer updates. No continuation is authorized by this audit.

## Validation and artifacts

The main collection took 125.995 seconds end to end, with zero Discord pauses.
The collector itself took 109.723 seconds (~53,756 physical env frames/s;
end-to-end ~46,813). CPU reconstruction and primary analysis took 68.053 seconds,
also without pauses. Full learner state, both batched actor parameter sets,
both critic parameter sets and original checkpoint hashes stayed unchanged.
Optimizer counts were not advanced. All predictions/advantages were finite.

Every scored attempt's retained duration exactly matched native timing.
Across 3,244,988 comparisons where the completed target and original chunk
target have the same endpoint, the maximum disagreement was 2.13e-6.
A four-batch pilot passed the same checks before the main collection. The first
pilot's policy-graph construction assertion failed before collection; the
corrected version clones the common architecture and loads each checkpoint's
parameters, following the existing batched-evaluation approach. Failure evidence
is retained and no trained state was changed.

Scripts and small results are retained locally under the ignored
`reports/triage/credit_audit_gj_20261008/`. Large batches and native traces remain
in `/mnt/nvme-data/slippi-ai/reports/triage/credit_audit_gj_20261008/survey/`.
Primary artifacts: `manifest.json`, `complete.json`, `credit_audit.json`,
`paired_frames.jsonl`, `summary.json`, and the priority logs. The original
starting-policy survey is documented in [the prior report](combo_replay_survey_2026_10_07.md).

Component rescoring took 59.60 guarded seconds with no Discord pauses. Its first
attempt intentionally failed the equivalence assertion (maximum advantage
difference .0039065) because evaluating the ordinary head on concatenated
features changed FP16 rounding at the last observation. Matching the original
separate final-observation head call reduced the maximum difference to 9.54e-7;
value sums were exact. Both attempts and their logs are retained. This was an
analysis-script discrepancy, not a change or discovered fault in training.

Additional artifacts: `credit_components.json`, `paired_components.jsonl` and
server-only `component_arrays.npz`. All collection/analysis sessions have exited;
Discord and the production checkpoints remain untouched. Investigation complete.

## Follow-up: critic training history and gamma one

The user asked whether the observed difference could come from the short
critic recalibration or the move from gamma one to a 120-second half-life.
The source manifests establish this lineage: 11,000 gamma-one critic updates
(8,264 original warmup plus 2,736 after terminal-boundary repair), then the
accepted 256-update E calibration with a new zero-initialized practice head
and 120-second half-life, then 3,000 further critic updates in each G/J run.
The ordinary critic weights were inherited, not trained from scratch for 256
updates. J also adapted to its new damage reward during those joint updates.

The short calibration was accepted as initial adjustment, not demonstrated
convergence. It could affect early learning, and a moving policy can leave
critic predictions lagging, but this audit does not attribute the remaining
advantage differences to inadequate critic training.

At 60 frames/s, H120 gives gamma=2^(-1/7200), approximately .999903734.
A payoff 80 frames away retains 99.23% of its value; at 180 frames it retains 98.28%.
This direct discounting cannot explain the roughly tenfold median difference
on short combo sequences. Both compared targets in the audit already use the
same discount. Gamma one would still bootstrap at the 80-frame rollout boundary;
it does not provide a completed-trajectory return automatically. Discounting
can materially change ordinary full-game values over much longer time spans.

The older 11k critic learned terminal win/loss, without the later practice
KO/damage head. Its held-out evidence supported repaired near-terminal values
(attacker/defender MAE .230/.276), not proven early setup credit or escape
continuation accuracy. It was not included in the current paired early-frame
audit. Comparing its ordinary predictions on retained G/J trajectories would
be an off-policy diagnostic with a different discount objective, not a clean
isolation of calibration duration or an equivalent practice-advantage comparison.
Outcome-conditioned completed-versus-bootstrapped differences can remain even
with an accurate conditional-expectation critic; their existence alone does
not diagnose insufficient fitting.
