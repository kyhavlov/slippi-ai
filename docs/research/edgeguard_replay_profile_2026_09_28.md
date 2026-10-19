# Edgeguard starts — human replay profile, September 28

Implementation follow-up: [native environment and final local validation](edgeguard_validation_2026_09_28.md). The proposals below record the profile-time design; visual review later widened falling starts.

Status: completed. Profiled 1,024 human games, 10,291,806 finalized game frames
(47.65 game-hours), and 75,398 offstage excursions. No edgeguard environment or
training change has been implemented. This study informs a compact initializer
distribution.

## User-specified scenario design

- Share setup and ending logic between 1v1 and 2v1. In 2v1, place the additional
  attacker onstage, with separation reaching roughly 75% of the main-floor width
  toward the opposite side.
- Regular starts: a defender launched offstage in hitstun, or already falling
  offstage while actionable. Randomize percent and whether an air jump remains.
- Reserve a small portion for low-percent/zero-percent gimps: the attacker
  starts beside the ledge downthrowing the defender for Marth, or backthrowing
  for the other seven characters. Use the actual throw and its normal
  jump-resource behavior.
- Reset on defender death, immediate defender ledge grab, free airborne escape
  about 25% of the full stage width inward, sustained free grounded escape, or
  the 30-second cap. Airborne freedom just above the edge is not an escape.
- An individual attacker's death does not itself end practice. Defender-death
  cuts retain the incoming reward and bootstrap the final value, matching combos.
- Use the ordinary full-game reward function. No task-specific reward is needed.

The existing combo implementation does not end on one attacker death. Its native
punish window watches the defender; normal match completion additionally ends a
one-stock drill when the entire attacker team is eliminated. The current native
free-state predicate checks actual hitstun/hitlag and forced-state ownership, and
intentionally treats voluntary attacks, specials, dodges and their lag as regained
control. An edgeguard implementation must distinguish that concept from strict
animation interruptibility and preserve the requested positional escape rules.
The 1v1 version needs ordinary multi-stock setup so losing one attacker stock
does not trigger native match-over; the defender's first death remains a
practice cut with a value bootstrap.

## Profiling method

### Implementation ownership clarified after profiling

The user wants environment mechanics in C for speed, consistency, and reuse by
other training tools. Current C code owns simulator stepping, legal combo grab
initialization/placement, punish detection and reward arithmetic. Python still
owns some sampling and scenario lifecycle coordination; the earlier scenario
refactor did not migrate that entire layer to C.

The intended next implementation puts seeded scenario sampling, initialization,
resources, progression, ending detection, native episode metadata and deferred
reset behavior behind a shared batched C interface. Scenario counters and RNG
state must save/restore with the environment. Captured-start environment mechanics
also belong at this native boundary. Python handles configuration/I/O, model and
name assignment, batch/worker orchestration, learning and report formatting.
The learner remains responsible for value estimation and advantage calculation,
using the termination/truncation information supplied by C. This is an
architectural requirement; no ownership migration was implemented by this study.

### Corpus and event extraction

Use the SQLite catalog at `data/pretraining_20260909/metadata.sqlite` and the human
Raw ZIPs on training-host (`/mnt/nvme-data/slippi-ai`; the user-facing mounted corpus
is `${SLIPPI_TRAINING_DIR}`). Eight singles sources and four doubles sources
provide 512 games per mode. Selection uses metadata only: equal source quotas,
then greedy balancing of character appearances and stages within each mode.
No edgeguard outcome is used to choose a game. Select eight current training
characters, human players, legal stages, Slippi >=3.8, and 60–400-second replays;
exclude known Phillip/BOT identities and doubles Fountain of Dreams.

Read original Slippi data for full-precision positions, velocity components,
jump counts, hitlag and hitstun. Keep the final occurrence of rollback frames,
verify consecutive finalized frame IDs, and verify replay MD5s against the catalog.
The Slippi `misc_as` field is a union and only contains hitstun while state-flags
byte 3 bit 0x02 is set. Attack identity comes from the last hitter's
`last_attack_landed`, verified against `ftColl_800763C0`; the victim's copy refers
to the victim's own attack history.

An entry begins when a living airborne player moves outside the main-floor edge.
Normalize left/right and distances to main-floor width. Keep one entry per
excursion, ending at death, ledge, four free grounded frames, deep free airborne
return, or 30 seconds. Record launches, ledge departures and other departures
separately. Launch snapshots include the crossing, +12/+21 frames if still in
the original hitstun, and one uniformly sampled hitstun frame per event (not one
record per frame). Stop that launch segment before a subsequent damage event.
Also record the first actionable descending fall state, excluding helpless
FallSpecial and active recovery moves, when one occurs in the excursion.

Record grounded onstage opponents and attacker-teammate geometry. Analyze
defendable situations separately from departures with no grounded onstage
opponent. Recent hit attribution is limited to 120 frames; low-percent launches
are gimp opportunities, not evidence that a gimp succeeded. Independently count
all hostile backthrows and Marth downthrows from <=30% within 25 units of the
ledge, including throws that fail to launch the victim offstage within 90 frames.
Count each throw animation once, rather than counting each damage tick of a
multi-hit throw. Separate outward-facing throw intent using the attacker's
facing before the throw animation begins. Both recommended throw types send the
defender behind the attacker; the attacker faces inward for these ledge setups.
Profile low-percent hits delivered to already-offstage defenders separately,
since first-crossing statistics alone omit many shine opportunities.
Require a matching victim ThrownB/ThrownLw animation as well as the attacker's
throw: incidental damage to another fighter in doubles is not a throw setup.

Evidence and scripts: `reports/triage/edgeguard_replay_profile_20260928/` in the
local and training-host project checkouts. The CPU sweep runs with four workers
through `scripts/with_discord_priority.py`; replay sources remain unchanged.

## Coverage and qualification

Singles: 512 games, 85–86 per stage, and 127–129 appearances of each of the eight
characters. Doubles: 512 games, 102–103 per stage, with the following character
appearances: Fox 376, Falcon 212, Sheik 296, Peach 294, Yoshi 18, Puff 212,
Marth 293, Falco 347. The four doubles archives have limited Yoshi coverage;
his qualified doubles samples contain only 49 launch and 50 falling examples.
The source and character selection is a descriptive study sample, not an
estimate of population-wide matchup or move frequencies.

There are 6,490 hostile launch entries in singles and 14,782 in doubles. The
tables below condition on a grounded opposing player within 25% of the full
main-floor width inward from the relevant edge **at the sampled frame**. This
matches the proposed attacker-onstage setup. It does not describe every launch;
many real edgeguarders are already airborne. Low percent means <=30% before the
latest damage event, a screening threshold rather than a definition of a
successful gimp. Some low-percent hits are powerful moves such as Rest.

## What the starts look like

Values are median [10th–90th percentile], in game units relative to the solid
main-floor edge and height. Regular launch rows use >30% before the hit; their
percent column measures percent at the sampled start. These are joint observed
states, not independent parameter ranges to combine arbitrarily.

| Family | Mode | Samples | Outside edge | Height | Percent at snapshot |
|---|---|---:|---:|---:|---:|
| Regular launch | Singles | 2,084 | 19.8 [2.3–76.7] | 22.4 [-8.1–83.6] | 88.9 [51.3–134.1] |
| Regular launch | Doubles | 5,206 | 21.6 [2.5–80.5] | 23.4 [-8.7–89.9] | 92.6 [52.9–141.0] |
| Low-percent launch | Singles | 432 | 8.0 [1.1–26.2] | 3.3 [-14.1–25.8] | 26.0 [10.0–39.5] |
| Low-percent launch | Doubles | 910 | 6.6 [0.8–25.7] | 4.6 [-14.4–32.3] | 25.1 [9.0–39.0] |
| First actionable descending fall | Singles | 2,329 | 26.5 [1.2–93.3] | 2.6 [-25.7–76.0] | 82.5 [27.0–130.8] |
| First actionable descending fall | Doubles | 6,175 | 21.9 [1.0–82.4] | 0.0 [-30.6–66.6] | 79.7 [20.0–129.8] |

This supports shared 1v1/2v1 launch and falling machinery. The geometric and
percent distributions are similar across modes. Regular launches and weak
low-percent launches occupy different central regions, supporting a distinct
gimp start rather than deriving every start from one launch distribution.

Some launches are already fatal before the defender reaches a free offstage
state. Restricting regular examples to ones that do reach such a state leaves
1,859 singles and 4,408 doubles examples, including subsequent deaths. Their
median outside distance is 18.7/20.0, height 19.8/20.1, and percent 86.1/87.9;
90th-percentile outside distance is 67.4/66.4. This is a useful starting subset
for designing recoverable drills without selecting only successful recoveries.
It is still only a replay-based opportunity proxy, not a simulator reachability
test or proof that every sampled state is recoverable under delayed inputs.

## Gimp throws and shines

The raw-frame audit confirmed **264 actual low-percent near-edge throws** with
matching victim animations: 163 backthrows and 101 Marth downthrows. This count
includes inward-directed throws and Marth backthrows for comparison.

For the proposed character-specific choice—Marth downthrow, the other seven
backthrow—there are **215 outward-directed examples**, of which **203** sent the
defender offstage in hitstun within 90 frames. **51/215 (23.7%)** started at exactly
zero percent. Every resulting offstage entry retained at least one air jump;
Puff retained five. This supports a separate exact-zero branch and normal
engine-owned jump resources for throw starts.

Marth's placement is the useful exception:

| Marth downthrow start | Singles sent / attempts | Doubles sent / attempts | Combined |
|---|---:|---:|---:|
| Within 15 units of the edge, outward | 21/21 | 34/34 | 55/55 |
| 15–25 units inward, outward | 12/16 | 11/19 | 23/35 |

Thus **0–15 units inward** is a sensible compact initial throw range. Use the
actual throw with the attacker facing inward. The sampled 125 outward backthrows
by the other seven characters all sent the target offstage from within 25 units;
some per-character counts are small, so these are observations, not guarantees.

Separately, the study found 611 singles and 1,317 doubles low-percent hits on
already-offstage defenders. Fox shines account for 10 and 69 of these; the Fox
was also offstage in 6 and 47 cases respectively. All identified Fox shine
sources were in the expected ground/air shine startup states (360/365).
This supports including low-percent actionable falling starts: some gimp
opportunities begin with the defender already outside, and first-crossing move
counts omit them. A replay-classifier "low percent" label alone is not enough
to identify a gimp or to choose training mixture weights.

## Resources, teammate position, and duration

- Regular sampled launches have no jumps left in **5.85% / 5.78%** of singles /
  doubles examples; first descending falls have none in **15.71% / 16.19%**.
  Use different resource mixtures for launch and falling starts.
- Resource use is character-dependent. Puff is almost never completely out of
  jumps in the falling sample (**0.4% / 0.6%**), whereas Falcon is at **26.7% /
  26.0%**, and Peach at **25.9% / 28.4%**. Preserve multi-jump counts and account
  for character-specific recovery when choosing the resource mixture.
- When the second attacker is also grounded onstage, its separation behind the
  nearer attacker is typically **36%** of full stage width, with the central
  80% about **14–67%** in regular launch starts. Only **4.2%** exceed 75%.
  The user's proposed 75% extent is well supported for this setup.
- Only **46.7%** of the remaining live teammates in that regular-launch sample
  are grounded onstage; others are airborne or outside. The two-onstage start is
  a deliberate focused drill, with later play supplying further variation.
- For the 15,750 hostile launch entries with a grounded opponent at entry,
  median resolution is **2.02 / 1.88 seconds**, with 99th percentiles **8.73 /
  7.73 seconds** under the analysis escape proxy. None reached 30 seconds.
  A 30-second cap has ample headroom in this human sample.

## Proposed compact first sampler

These are design recommendations, not measured optimal training weights:

1. Within the edgeguard environments, start around **60% launched, 30% falling,
   10% low-percent throw**. Share these mechanics across 1v1 and 2v1.
2. Concentrate regular launches around the common region: roughly **5–60 units
   outside**, from slightly below the floor up to moderate height. A percent
   range around **40–140%** covers the main observed launch band. Generate
   position, velocity and remaining hitstun coherently from launch parameters
   and flight age. Native character physics should determine the trajectory.
3. Use a compact falling band around **5–60 units outside and -30 to +30 high**,
   with character-appropriate downward speed and modest horizontal drift. Include
   low/zero percent in this family as well. Many observed free falls retain
   residual knockback, so freedom from hitstun does not imply zero velocity.
4. For throws, place the attacker **0–15 units inward**; use **25% exact-zero**
   defender starts and otherwise integer **1–30%**. Select Marth downthrow or
   backthrow by character and let the engine handle the resources and release.
5. Keep the second attacker within **0–75% of stage width** inward from the
   primary attacker, clipped to solid ground. The central observed spacing is
   roughly a third of the stage. Mirror sides and vary existing characters,
   stages, names and attacker percentages using the existing controls.

The geometry bands are initial targets, not a Cartesian product of guaranteed
legal/recoverable states. Check the initializer at the **first policy-controlled
frame**: a randomly sampled regular launch has only 16–18 median hitstun frames
left, shorter than the model's 21-frame action delay. Choose the flight phase and
falling-start headroom with that startup delay in mind. Keep the user's endings,
30-second cap, full-game rewards and defender-death value bootstrap.

## Checks and limits

- Finalized frame continuity and MD5 checks passed for all 1,024 games. Re-reading
  original Slippi files verified all **264 throw targets**, and **18 launch
  snapshots** covering every observed mode/character pair matched the original
  hitstun flag/timer, hitlag, positions, jumps and knockback fields (float32
  tolerance for calculated edge offsets). Audit has zero failures.
- The audit removed seven incidental doubles-hit records from the throw cohort.
  Earlier pilot corrections handled absent eliminated-player fields and the
  attacker's versus victim's attack-history field. The final scripts and outputs
  include those corrections; intermediate logs are retained separately.
- 188 Stadium games have an unfrozen-stage flag. Excluding Stadium leaves the
  regular-launch medians effectively unchanged: outside distance **19.9 / 21.5**,
  height **22.4 / 23.3**. The analysis uses the main-floor reference geometry;
  future initializers use the simulator's actual solid geometry.
- The analysis free-state proxy screens forced common states; the falling cohort
  is restricted to ordinary Fall/FallAerial/DamageFall with no hitstun/hitlag and
  downward motion. It is not the final native edgeguard escape detector. Review
  character-specific forced states and helpless/landing cases when implementing
  that detector.
- Four source-balanced doubles archives do not provide balanced Yoshi coverage.
  Doubles geometry comes from ordinary four-player games; this is a local
  defender/opposing-team profile, not a claim that the fourth player has no effect.
  Late-match, >400-second games, unsupported characters, and complete population
  frequencies are outside this sample. Events within a game are correlated;
  these are descriptive quantiles, not independent-trial confidence bounds.
- The final four-worker collection took **11.93 seconds**, with **zero Discord
  pause time**; summary generation and raw-frame auditing ran separately under
  the same guard. The tmux session exited and was removed. No training/evaluation
  model run, live-control edit, simulator implementation, deployment or commit
  occurred.

Local evidence: `summary.json`, `selection.json`, `manifest.json`, `audit.json`,
`overview.png`/`overview.pdf`, per-source `events.jsonl`, `throws.jsonl`, and
`offstage_hits.jsonl`, plus the collection/analysis/audit scripts and logs under
`reports/triage/edgeguard_replay_profile_20260928/`.
