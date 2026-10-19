# Frozen-base combo replay survey

Completed October 7, 2026. This is a data collection and inspection study;
neither actor nor critic was trained, and no replay objective was implemented.

The survey supports retaining completed attempts, but selecting only the largest
return gaps would overrepresent Rest. Full-attempt returns also recover early
credit that is nearly absent in some of the original 80-frame PPO rollouts.
Deduplication should consider the behavior that produced the hit, with timing
and situation diversity retained, rather than exact whole-attempt action strings.

## Collection and correctness

- Actor and critic: the immutable accepted E initial checkpoint, also used to
  initialize G/H: `reports/triage/team_combo_e_20261006/initial.pkl`. This is the
  original imitation actor and calibrated starting critic, not V49 or a trained
  E/F/G/H actor. Both remained exactly unchanged, with zero optimizer updates.
- 704 combo environments: 352 self-play and 352 frozen-defender environments.
  This matches the rounded combo allocation of a 2,304-env run with 30% combos.
  At initialization the self-play opponent is also the frozen starting policy.
- Existing eight-character pools, sampled names, five stages excluding Fountain,
  controller execution, 21-frame delay, 120-second reward half-life, terminal
  game reward and immediate practice KO reward were retained.
- The collector used completed G/H's pinned Python and native runtime, independent
  of concurrent changes in the main checkout. A task-local capture class saved
  compact native animation timing for every attempt; no skill-specific filter.
- Eight-batch pilot: 3,449 completed attempts, 61.91s inside the collector,
  dominated by first compilation. Steady batches took about 0.94s.
- Main collection: **128 × 80 frames, 59,102 completed attempts**, 135.85s inside
  the collector, 148.50s guarded wall time including process startup. Physical
  throughput inside the collector was 53,065 env frames/s. Zero Discord pauses.
- 59,066 attempts have a critic-scored endpoint in the retained observations;
  36 ended on the final observation, for which no next critic unroll was made.
  They are excluded from scored analyses, not treated as failures. There are
  118,090 usable attacker perspectives; very short attempts can lack valid actions.
- All 59,066 scored durations match native timing exactly. On 4,639,800 values
  where the rollout and reconstructed return have the same endpoint, maximum
  disagreement is **2.24e-6**. Artificial cuts bootstrap ordinary game value;
  practice bonuses stop there. Actual terminal outcomes have zero continuation.

An initial launcher path-variable collision failed before model execution, was
fixed, and its log remains. The successful pilot and main collection completed
normally. All task sessions have exited; only Discordbot remains on training-host.

## Definition of the admission score

For this inspection, each attacker is scored by the mean of `G - V` over the
first 20 eligible execution frames after the 21-frame forced startup. `G` is
reconstructed through the completed attempt, retaining the existing continuation
value at artificial cuts. The attempt score is the larger of its two attacker
scores. Two perspectives of the same event count as **one stored attempt**.

This early score is a diagnostic choice, not an adopted production threshold.
The raw rollouts, per-frame predictions, original PPO advantages and native
traces are retained so alternative scores can be compared without rerunning.
The numerical thresholds below are in the current reward units.

| Gap threshold | Selected attempts | Of these, native KOs | KO captures per equivalent combo batch |
|---|---:|---:|---:|
| >1.0 | 4,750 | 3,856 | 30.13 |
| >1.5 | 3,152 | 2,835 | 22.15 |
| >2.0 | 1,850 | 1,727 | 13.49 |
| >3.0 | 664 | 635 | 4.96 |
| >4.0 | 237 | 232 | 1.81 |

The full sample contains 4,435 native KOs. Non-KO high-gap attempts can result
from a much higher critic prediction at the cutoff. For example, attempt 41791
is a Marth down-throw against Sheik at 2%, only five added damage, followed by an
air escape; it scores 4.57 because of its continuation estimate. That is not an
observed massive payoff. For an initial combo replay experiment, requiring
observed positive practice reward alongside a return gap would avoid this class
of admission. This is reward-based selection, independent of which move caused it.

## What the selected trajectories actually do

The top **100 distinct attempts contain 81 Rest examples**; all 100 are KOs.
These span different holders, defenders, initial percentages, approaches and
ground/air Rest states. Raising the global gap threshold therefore concentrates
on one behavior family rather than uniformly finding the most useful rare skills.

Native timing identifies 493 attacker perspectives with a Fox up-smash containing
at least eight animation-plateau frames outside hitlag. This conservative
operational definition distinguishes sustained holds from brief plateaus; it is
not a complete census of every possible charge. These include **96 KOs**.
Thresholds on the Fox perspective retain 62 of those KOs at >1, 33 at >1.5,
23 at >2, nine at >3, and three at >4. A higher threshold can lose rare useful
examples even when they actually killed.

Examples inspected in native action/position/damage traces:

- **9622:** Marth throws Sheik at 50%; Fox holds up-smash for 60 plateau frames.
  The throw adds four damage at frame 65; Fox's up-smash adds 24.61 at frame 134,
  followed by a top KO. Marth's intervening forward smash does not add damage.
- **23886:** Puff holds Peach at 72%; Fox charges for 60 plateau frames, hits
  for 24.61 damage at frame 109, then Peach dies. The holder does not throw.
- **14315 / 31116 / 24961:** Sheik, Peach and Marth respectively hold Peach at
  70/74/80%; Fox holds up-smash for 21/30/60 plateau frames and gets a KO.
  These share a solution family but differ in meaningful hold duration and context.
- **58901 / 23599:** Puff helper Rests a Puff held by another Puff, at 33/17%.
  Movement and timing vary while the decisive move is the same.
- **46227 / 36777:** Another repeated family: Puff holds Peach at 55/61%, and
  the Puff helper lands Rest. Ground/air state aliases must be interpreted by
  character; libmelee's generic names otherwise misleadingly resemble Marth moves.
- **5962:** Marth forward-throw followed by its own forward smash kills Peach
  starting at 64%; Falcon's attempted down-smash is not the finishing hit.
- **23156:** Falcon down-throw, up-air and forward-air kill Peach from 52%.
  This is a multi-hit follow-up, not interchangeable with the simple held-hit cases.

These are observed sequences and outcomes. They do not establish that charging
was necessary, or that an opponent could not have escaped with different choices.
A review set of 151 attempts includes the highest-ranked 100, sustained Fox
up-smash examples, high-gap non-KOs and repeated-pattern comparisons. The report's
qualitative conclusions come from inspected timelines and the representative
12-panel atlas, supported by the full sample's automated counts.

## Deduplication findings

The user specified the important variety axes after the initial inspection:
**both attacker characters, defender character, starting-percent range, and the
combined move sequence of both attackers**. The revised analysis preserves
holder/helper role order and uses `0`, `1–25`, `26–50`, `51–75`, `76–100`,
`101–150`. The final band starts at 101 to avoid overlapping 100.

The move description interleaves both attackers' moves in temporal order. It
includes attacks, throws, pummels and special states through the final damaging
hit, suppressing idle/landing noise and redundant Rest state transitions. It
retains coarse smash hold-duration categories. This is a candidate grouping
for measurement, not a validated equivalence detector or a production schema.
It still distinguishes some whiffs and special-state phases unnecessarily.

| Admission gap, with KO | Attempts | Character/percent contexts | Context + combined-move groups |
|---|---:|---:|---:|
| >0 | 4,406 | 1,188 | 3,347 |
| >1 | 3,856 | 1,170 | 3,027 |
| >1.5 | 2,835 | 1,100 | 2,322 |
| >2 | 1,727 | 906 | 1,464 |

At >1, keeping one representative per group uses 3,027 slots; allowing at most
two uses 3,555. There are 2,499 singleton groups, and the largest group has nine
examples. Variety is still increasing: the >1 collection has 880 groups by
32 batches, 1,674 by 64, 2,404 by 96, and 3,027 by 128. This sample does not
establish saturation or all the groups a 1–3k-update window would encounter.

The repeated Rest examples span important character and percent contexts; do
not discard those distinctions merely because the finishing move is Rest.
The practical goal is to give new context/move groups a slot before accumulating
more near-duplicates in existing groups. Charge duration and approach geometry
can select diverse representatives within those groups. Sampling should spread
across character/percent contexts and their move variants, rather than weight
an event simply by how many similar examples were captured.

There are a median **53 frames after the last damaging hit** among KOs selected
at gap >2 (10th–90th percentile: 34–75). Different movement, whiffs, landing
animations and friendly-fire interactions during that interval make full action
strings differ without changing the already-delivered payoff. For deduplication,
compare the setup and damaging sequence; retain the complete outcome for return
calculation. Do not blindly trim all training credit at the last hit—later
behavior can matter.

## Credit across rollout boundaries

For 7,082 KO attacker perspectives whose reconstructed early gap exceeds one,
compare the **same eligible early frames** under both return estimates:

- Median full-attempt gap: **1.822**.
- Median original 80-frame PPO advantage: **0.0434**.
- Original early PPO advantage is nonpositive in **35.1%** of these cases.
- It is below one quarter of the completed-attempt gap in **70.1%**.

For Fox in attempt 9622, the paired early gap is **+5.776 versus −0.0029**;
23886 is **+4.791 versus −0.0023**; 24961 is **+3.765 versus −0.0242**.
Some other examples already have substantial PPO credit—for 14315 the comparison
is +4.112 versus +3.049. Replay must reconstruct completed returns rather than
freeze and reuse the original short-rollout advantages.

This is a frozen starting-policy/critic measurement conditioned on successful
outcomes. It does not establish how much the issue persists after fresh critic
training, or prove a replay method will improve learning. It does show that the
proposed buffer could improve credit assignment as well as sample reuse.

## Initial capacity recommendation

With the user's variety axes, **4,096 complete attempts** is a better initial
experimental budget than the preliminary 2,048 proposal. At gap >1, the collected
sample already contains 3,027 context/move groups; 2,048 slots would require
losing groups before retaining even one example of each. A 4,096 budget fits one
per observed group plus some timing/geometry variation. This remains a starting
budget, not a claim of complete skill coverage.

Retain both attacker views in one record and enforce a frame/memory ceiling as
well as an attempt count. Qualifying KO attempts average about 139 frames. The
survey's retained rollout representation uses about 493 bytes per player-frame,
so two views of 4,096 average attempts are roughly **540 MiB before additional
buffer/recurrent/target overhead**. This estimates storage from observed data;
a production buffer's actual footprint must be measured.

Do not achieve this capacity by keeping only the largest gaps. A softer positive
admission threshold, observed payoff, and new-group preference would preserve
more charged-smash examples than aggressive thresholding. The >1 to >1.5 range
is a candidate for a training test, not a tuned optimum. When full, preserve
coverage across the stated axes and replace redundant representatives before
removing a group's last useful example where possible. If distinct groups
outnumber slots, coverage itself requires a bounded allocation policy.

At the observed >1.5 KO arrival rate, 4,096 slots fill in about 185 equivalent
combo batches before deduplication; >2 fills them in about 304. A 1–3k-update TTL
would therefore be a stale-data ceiling, not the primary capacity control.
Capacity determines retained diversity and age; the replay-frame budget determines
how many times an accepted trajectory can actually be reused. Future admission
rates will change as the actor and critic learn.

## Artifacts

Task directory: `reports/triage/combo_replay_survey_20261007/` on local and server.
The server's `survey/` retains full collected data; local summaries and selected
native traces are at the task directory root and `review/`.

- `collect.py`, `analyze.py`, `review.py`, `validate.py`: reproducible collection,
  complete-return reconstruction, pattern analysis and numerical validation.
- `summary.json`, `events.jsonl`, `review_summary.json`, `fingerprints.json`,
  `validation.json`, `variety.json`: measured counts and indexed evidence.
- `review.html`: self-contained scrub/play viewer for 151 native trajectories.
- `review_atlas.png`: 12 representative timelines.
- Server `survey/manifest.json`, `config.json`, `complete.json`, batch pickles,
  `native/`, and `value_arrays.npz`: source checkpoint/hash, exact configuration,
  frozen-state proof and retained inputs.
- Guard logs record zero Discord pause time. No production training or replay
  machinery was changed by this task.
