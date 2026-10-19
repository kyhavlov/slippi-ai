# Combo replay design for later implementation

October 8, 2026. Deferred design, not implemented or launched. The user now
wants to explore human replay starts (no standalone report was saved) first.
This record supersedes the proposed runtime settings in the October 7
[integration report](combo_replay_integration_2026_10_07.md), while preserving
its measured buffer audit and the [underlying survey](combo_replay_survey_2026_10_07.md).

## Intended training interface

Collect successful attempts from the normal team-combo environments. No extra
simulation is needed to generate candidates. Maintain a fixed number of replay
input slots that feed 80-frame sequences into each learner batch, much like a
special environment group, but reading stored trajectories instead of stepping
the simulator. Fresh environments and their normal batch remain unchanged.

The user's latest sizing preference is approximately 20% of the team-combo
learner perspective count. In G's 50/25/25 layout, 288 self-play combo lanes
provide 864 learner perspectives and 288 frozen-defender lanes provide 576:
1,440 total. That gives **288 replay perspective slots**, or 144 paired attacker
windows. If the intended denominator is attackers only, there are 1,152 such
perspectives and 20% is approximately 230 slots; the 288-slot interpretation
uses all trained combo perspectives. Stored learning examples contain both
attackers, not the defender's actions as imitation targets.

Fixed slots replace the earlier suggestions of 64 or 128 windows and a variable
number of windows controlled by a per-update history budget. When the bank is
empty, slots are masked. A partially populated bank can sample with replacement.
The final choice between advancing a slot's cursor through an attempt and
resampling windows every batch remains open. Either way, sequence boundaries,
recurrent history and action-delay alignment must be correct.

## Collection and admission

Keep a temporary record for each ongoing combo attempt. An attempt can span
several ordinary 80-frame rollouts: retain earlier frames in memory, append new
frames, and inspect the record when the environment reports its ending. This
does not delay PPO updates. Qualification is only known after the attempt ends,
so temporary storage is needed even for attempts that will be rejected.

Store both attacker observations, names, requested controller actions,
reward components, reset and delay seeds/masks, outcome, starting context, and
a compact chronological move sequence from both attackers. Remove duplicated
T+1 observations at rollout joins. Copy before the rollout's backing storage
is reused. Do not serialize full native trace files during training.

The existing `LearnerManager.step` receives completed-attempt metadata and
currently discards `completed_games`. Consume those records before discarding
them, matching scenario, environment and episode identity. Finish temporary
records at actual practice endings, including multiple endings within one batch.

The audited candidate filter was an observed KO and mean early return gap
greater than one over the first 20 eligible frames. The gap compares completed
discounted return with the critic forecast attached to collection. It selects
promising examples; it does not prove their action sequence has high expected
value. It also should not become a permanent whole-episode learning gate.

Group by initial holder character, helper character, defender character,
starting-percent band (0, 1–25, 26–50, 51–75, 76–100, 101–150), and the combined
ordered moves of both attackers. Preserve pummels and throws. Normalize purely
representational move variants. Keep at most two representatives per group:
the strongest candidate and a materially different geometry/charge variant.

The applied audit retained **3,488 attempts in 2,962 groups**. It preserved all
eight characters in all three roles and 496 of 512 ordered character triples.
A loose functional-neighbor screen found 37 pairs involving 73 attempts (2.1%);
the inspected examples differed in pummels. This was not proof of zero semantic
duplicates. The measured lengths were median 133 frames, 90th percentile 201,
99th percentile about 292, and maximum 664.

## Capacity and replacement

Use a hard cap of **4,096 completed attempts**, with at most two per group.
Provision storage generously enough that the count cap normally determines
admission and eviction. A tight memory ceiling must not routinely discard
good candidates or change the sampling policy. The previous 1 GiB suggestion
was an unvalidated estimate, not an accepted admission rule.

The survey representation was approximately 493 bytes per player-frame;
4,096 average paired attempts were estimated at roughly 540 MiB before extra
fields, targets, metadata and temporary records. Measure the final schema and
size against supported maximum attempt length, not just this sample's mean or
maximum. Keep the retained bank on host memory and transfer only sampled data.

Reject a candidate that adds neither quality nor useful variation. Replace a
near-duplicate representative when the new candidate is better. At capacity,
compare the candidate against the least useful retained entry; admit only if
the replacement improves the bank. Group diversity and current learning value
both matter. The exact ranking and thresholds remain unresolved.

Cache rescoring results from sampled entries. Do not rescore the whole bank
each step or let eviction cause unbounded extra model work. One zero-weight
window is not evidence that an entire attempt is learned. No fixed per-behavior
reuse budget was accepted: a rare good action may need many repetitions before
the actor can reliably execute its continuation. No unconditional age limit is
settled. The earlier 2,000-update TTL remains superseded as a firm run setting.

## Sampling and optimizer integration

Uniform sampling of observed move/context groups, followed by a representative,
is a simple candidate. The user wants reasonable variety, not exact character
or percent balancing. High-score-only sampling risks letting Rest and high
starting percents dominate. Hierarchical character balancing in the October 7
report is an optional analysis, not a required final design.

Each replay slot supplies an 80-frame window, with both attackers paired when
selecting the underlying attempt. Use overlapping windows/padding where needed.
The current 21-frame action delay gives at most 59 actor-loss positions per
80-frame window before other masks. Return targets can use rewards beyond the
selected window. Preserve ordinary-value bootstrap at artificial practice cuts,
zero practice-bonus continuation there, and zero continuation at real terminals.

Use current recurrent state reconstructed from recorded history; old actor or
critic hidden states are not current after parameter updates. Prefix processing
has no actor gradient and never advances live environment recurrent state.
This history work is the main extra cost beyond the fixed training windows.

The small implementation would keep critic optimization on fresh data, evaluate
sampled replays with the current critic, and weight recorded-action negative
log probability by a capped, stopped positive `G - V_current`. Add those actor
gradients to fresh PPO/teacher gradients before the existing
`_apply_policy_gradients` call in `ppo_epoch`. Do not treat old successes as
ordinary on-policy clipped-PPO samples. One training iteration still has one
actor optimizer update.

Normalize replay strength against a fixed frame budget including zero-weight
positions; do not normalize a few remaining positive examples back to full
strength. Account for the existing policy-gradient coefficient. Magnitude cap
and coefficient need measurement rather than an assumed value.

## Unresolved learning rule

The desired behavior has three parts: stop emphasizing a useful charged up-smash
once learned; do not stop before its difficult continuation is mastered; and
eventually stop emphasizing a forward-throw/forward-smash sequence whose success
depends on favorable defender DI, especially as the self-play defender improves.

Positive `G - V` on selected successes does not establish all three properties.
For a normalized success payoff of one and failure payoff of zero, an accurately
valued 20%-success strategy has V=0.2 but a stored win still has gap 0.8. A
mastered 90%-success strategy has a smaller success gap of 0.1. A fresh critic,
deduplication and age limits do not remove this selection bias. Fresh PPO may
counteract it, but cannot be assumed to dominate the auxiliary loss.

An alternative is a per-decision expected advantage,
`Q(history, recorded_action) - E_current_policy[Q(history, action)]`, using
successful and failed ordinary experience to learn Q. It could distinguish a
bad opening from a useful conditional punish after favorable DI has occurred.
Keeping late recorded states available could also let the actor learn a useful
continuation before reliably reaching it in fresh play. Approximation and
changing defenders still prevent a guarantee.

That alternative requires an action-value estimator and representative training
evidence. It is substantially more work than the existing state-value PPO plus
an actor replay loss. It was not accepted as a minimal implementation, and is
not an implemented component. Storage retention and current learning weight
should remain separate regardless of the eventual rule.

## Performance and eventual experiment

With 288 slots, replay actor windows add 23,040 raw frames against G's 599,040
fresh perspective frames per update, or 3.85%. This is not a wall-time overhead
estimate: recurrent prefix work, current-critic scoring, transfers, padding and
small-batch efficiency also matter. Use a few compiled shapes, modest replay
microbatches and a host-resident bank. Keep fixed slot count during a run.

Measure warmed-up end-to-end steps with and without replay in a short matched
canary; target roughly 5% overhead, but do not claim that target is achieved.
Do not silently lower slot count or substitute stale hidden states to meet it.
An expensive action-value variant requires a separate cost assessment.

The user selected one 3k replay experiment at **50/25/25**, using the G mixture;
no additional no-replay training baseline is required. The earlier 50/30/20 and
paired-control proposals are superseded. This experiment is now deferred in
favor of investigating human-state starts. Before eventual launch, validate
stitching, returns and resets, delay alignment, recurrent reconstruction,
fresh-only critic updates, one actor optimizer call, empty-bank equivalence,
finite mixed-precision gradients, and actual step time/memory. Checkpoint the
retained bank and sampling RNG; discard unfinished records after env restart.
