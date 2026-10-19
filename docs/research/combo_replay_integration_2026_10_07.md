# Combo replay: applied buffer audit and proposed 3k integration

**October 8 design update:** the measured audit below remains valid. Its proposed
runtime settings are superseded by the [current discussion record](combo_replay_design_2026_10_08.md):
fixed replay slots near 20% of combo perspectives, count-driven eviction,
50/25/25 without a new baseline, and an unresolved lucky-success learning rule.
Implementation is deferred while exploring human replay starts.

October 7, 2026. The user requested an integration design and an applied
deduplication/character-variety audit. This work analyzes the frozen-base
[survey](combo_replay_survey_2026_10_07.md); no replay learner or training run
has been launched.

## Applied selection

Start with the 3,856 completed attempts that have an observed KO and an early
return gap greater than one. Preserve the user's context axes: initial holder
character, helper character, defender character, percent bands 0 / 1–25 / 26–50 /
51–75 / 76–100 / 101–150, and the temporally ordered moves of both attackers.

The first exact-string grouping produced 3,027 groups. Actually selecting two
representatives and checking neighbors revealed avoidable fragmentation. The
refined key excludes Puff's character-specific aerial-jump states from attacks,
merges tilt/smash angle labels, treats adjacent ground/air Rest phases as one
move, and moves charge-duration variation out of the hard key. Throws, pummels,
both actors' actions and their ordering remain part of the key.

Within each group, retain the highest-gap example. Retain a second only when it
has a substantial difference in initial percent, mirrored relative geometry,
distance to the stage edge, starting height, or smash hold duration. Choose
the more distinct candidate, with quality as a tie-break. The numerical distance
scales used in this audit are 12 percent, 20 relative-position units, 12 edge
distance units, 10 height units and 12 hold frames. These are interpretable
initial tolerances, not learned or tuned equivalence rules. Stage identity or
attacker damage alone does not automatically earn a second slot.

Result: **3,488 complete attempts, 2,962 groups, at most two per group**. Every
admitted context and canonical move group retains a representative. Attempt
IDs are unique, all pass the payoff/score filter, and the sample fits the
proposed 4,096-attempt capacity.

## Independent near-neighbor checks

Grouping identity is not sufficient evidence of useful diversity. The audit
also compares retained examples within the same character/percent context,
using a more permissive move description that ignores pummels, charge-bin
boundaries, tilt/smash angles and incidental motion.

- Tight comparison: same stage; starting percent within five, mirrored geometry
  within six units, attacker percent within ten, move onsets within eight frames,
  charge duration within four. **Zero pairs**.
- Twice those tolerances, allowing different stages: **three pairs**.
- Functional-neighbor screen: same main move order and brief/held status;
  initial percent within 12, relative geometry within 20, edge distance within
  12, starting height within ten, charge duration within 12. It ignores absolute
  timing, attacker damage and stage identity. **37 pairs involving 73 attempts
  (2.1%), largest connected group three**.
- Merely sharing the same main plan, without geometry or fine timing constraints,
  produces larger counts, but the largest connected group is still five. These
  include useful variations, not established duplicates.

The inspected functional-neighbor pairs differ in pummels: for example 19018
versus 27692 is Peach holding Yoshi while Marth forward-smashes, with versus
without a preceding pummel; 81 versus 18033 is Falco holding Yoshi for Rest,
again with versus without a pummel. Preserve those as different combined
sequences under the user's requested axes rather than declaring them identical.

This sample does not contain large piles of near-identical retained trajectories
under these checks. It does not prove semantic equivalence detection is solved.
Special-state phases and the thresholds warrant checking again on live data.

## Character and percent coverage

| Character | Holder records | Helper records | Defender records |
|---|---:|---:|---:|
| Fox | 415 | 450 | 437 |
| Falco | 317 | 391 | 450 |
| Sheik | 493 | 194 | 421 |
| Marth | 491 | 273 | 440 |
| Captain Falcon | 423 | 684 | 357 |
| Peach | 522 | 235 | 482 |
| Jigglypuff | 423 | 926 | 579 |
| Yoshi | 404 | 335 | 322 |

All eight characters appear in every role. All **64 holder/helper pairs, 64
holder/defender pairs and 64 helper/defender pairs** are present. There are
**496 of 512 ordered character triples**. The sixteen absent triples were
already missing after the KO/gap admission criterion; deduplication did not
remove them. This is broad coverage, but storage frequency is not balanced:
Puff helpers have 926 records versus Sheik's 194.

Percent counts are 36 / 71 / 133 / 323 / 844 / 2,081 across the six bands.
Nearly 60% of stored successes start above 100%. Coverage exists in every band,
but a positive-payoff survey cannot manufacture successes in missing low-percent
contexts. Uniform sampling of stored records would preserve this skew.

Proposed sampling: uniformly choose an observed ordered character triple, then
one of its available percent bands, then a combined-move group, then a retained
representative. Exact expected marginal character shares on this buffer are
**11.29–12.90% per character in each role**, versus the much wider stored-record
frequencies. Expected percent shares are about 1.37 / 2.19 / 3.63 / 11.77 / 29.04 /
51.99%; the missing low-percent contexts remain a limitation. This is conditional
percent balancing within character triples, not a claim of globally uniform
percentages. Do not let score-proportional sampling erase this diversity; use
the recomputed positive gap primarily as the actor-loss weight.

## How the 80-frame rollout integrates with completed attempts

Leave the fresh rollout and critic update at 80 environment frames. Add a
pending-attempt collector keyed by environment/scenario/episode. It appends
records across learner updates, removes the duplicated T+1 overlap observation,
and closes a record at the actual native practice ending. An attempt lasting
206 frames spans three or sometimes four rollout chunks depending on when it
starts; the policy still updates every 80 frames while that attempt is pending.

Store both attacker perspectives, observations, sampled requested controllers,
action-delay/reset seeds and masks, names, rewards split into ordinary/practice
components, and endpoint outcome. Keep a compact native move/hold summary from
the simulator for grouping. This belongs in the existing practice reporting
path; do not serialize full native traces for every live training attempt.

At completion, reconstruct the return through the attempt. Ordinary game value
bootstraps at an artificial cut; practice bonus continuation is zero there;
actual match terminals have zero continuation. Recorded short-rollout advantages
are not the replay target. Entry uses the pre-learning critic forecasts attached
to the fresh collection; sampled replays are rescored with the current critic.

Replay samples are **80-frame windows from completed attempts**, backed by their
full history and completed returns. Most retained attempts are short: median
133 frames, 90th percentile 201, 99th percentile about 292, maximum 664. Longer
attempts need multiple possible windows, not an arbitrary 80-frame truncation.

Recompute actor and critic recurrent state from the episode reset under current
weights. A window beginning later in an attempt runs its prefix as burn-in,
without actor gradients. Do not reuse old hidden states as if they were current.
The online actor/critic recurrent state is separate and is not advanced by replay.

Preserve the existing 21-frame action-delay alignment: observation history,
sampled requested action and advantage at execution time must refer to the same
decision. The current 80-frame PPO path has at most **59 actor-loss positions**
before other masks. Reuse that convention for replay windows, with padding and
reset/terminal masking. Overlapping replay windows can cover boundaries; full
returns remain available even when their payoff lies outside the selected window.
Burn-in and padding do not count toward the effective replay training budget.

## One actor optimizer update

For each ordinary learner iteration:

1. Collect fresh rollouts and advance pending attempts; admit completed candidates.
2. Update the critic on fresh data only, as today.
3. Sample replay windows, evaluate their full histories with the current critic
   without critic gradients, reconstruct their targets, and compute stopped
   positive weights from `max(G - V_current, 0)` with a magnitude cap.
4. Accumulate fresh PPO/teacher gradients and replay weighted-imitation gradients
   under the same actor parameters. Apply their combined gradient once through
   the existing optimizer and finite-update machinery.

The replay actor loss is weighted negative log probability of the recorded
requested action. It does not masquerade as fresh clipped PPO data, does not
reuse obsolete PPO ratios, and does not create a second actor optimizer step.
3,000 iterations therefore mean 3,000 actor updates, not 6,000 alternating ones.

In the current code, `LearnerManager.step` is the collection/admission boundary;
`Learner._ppo` owns the fresh critic work; `ppo_epoch` accumulates actor gradients
and calls `_apply_policy_gradients`. The new contribution must be added before
that call, not through another optimizer or by alternating training steps.

Normalize replay by an explicit frame/loss budget relative to the fresh objective.
Do not give a few remaining positive samples the full loss weight by renormalizing
only over their positive weights. The effect should fade when gaps shrink.
Account for current `policy_gradient_weight=3` when setting the replay coefficient;
naively adding an independently averaged loss could make a tiny replay batch
dominate. Measure combined-update KL and gradient contribution in a canary before
fixing the experimental coefficient.

## Proposed 3k protocol

- Fresh E/G/H starting actor and calibrated critic, fresh optimizers, and an empty
  replay buffer populated by this run's own combo attempts.
- If adopting the discussed 50/30/20 mix: 1,152 doubles, 352 self + 352 frozen
  combos, 224 self + 224 frozen 2v1 edgeguards. Total 2,304 environments and
  **7,488 trained perspectives**, retaining three microbatches of 2,496.
- Actor/critic LR 1e-5, teacher KL .01, current reward settings and 120-second
  half-life; replay is the optimization change. No simultaneous reverse-KL or
  LR experiment.
- Buffer ceiling 4,096 completed attempts, at most two diverse representatives
  per context/move group, plus a frame/memory ceiling. A candidate 2,000-update
  age limit sits inside the discussed 1–3k range. Reduced current positive gaps
  lower usefulness; zero useful weight permits retirement before that limit.
- Start with at most **128 replay windows × 80 frames per update**, about 9% of
  the combo attackers' raw frame budget, before padding and masks. Their burn-in
  and critic evaluation are additional compute. Keep fresh collection unchanged
  in the first experiment so its effect is interpretable. Runtime overhead is
  unmeasured; the frozen collector's speed is not a learner benchmark.
- Retain 250/500 diagnostic snapshots and the standard 1k/2k/3k checkpoints.
  Compare held-out combo conversion/variety and fixed holds, while retaining
  doubles/edgeguard outcomes to identify interference. Avoid interpreting a
  rise in replay likelihood alone as improved play.
- A no-replay run with the **same 50/30/20 mix** is the clean control. Historical
  G used 25% combos; a comparison only against G also changes curriculum exposure.
  This design does not authorize launching either run.

Before a long run, verify stitched versus uninterrupted histories, exact
21-frame target alignment, return boundaries, current-state burn-in, zero
replay critic updates, one combined actor update, empty-buffer equivalence,
finite mixed-precision gradients, and actual learner throughput/memory. Persist
completed buffer contents and sampling state with checkpoints; after simulator
restart, discard unfinished attempts rather than attaching them to new games.

## Evidence

`reports/triage/combo_replay_survey_20261007/audit_buffer.py` reproduces selection,
distance checks, marginals and expected sampling shares. `buffer_audit.json`
contains all counts, tolerances, representative pairs and invariant checks;
`buffer_selected.json` identifies the 3,488 retained events in `events.jsonl`.
Native traces remain in the server's `survey/native/`. The guarded CPU audit
completed in seconds with zero Discord pauses. No additional simulation or
policy/critic training was needed.
