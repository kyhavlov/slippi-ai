# Edgeguard sampler breadth: evidence and proposed settings

Historical proposal, superseded by the user-authorized uniform sampler and
[128-case review](edgeguard_uniform_review_2026_09_29.md). The normal parameters
below were not applied; they remain as the original investigation record.
The proposed settings below are an initial implementation target, not tested
new gameplay behavior. Existing mechanical validation is recorded separately in
[the validation report](edgeguard_validation_2026_09_28.md).

## Coordinates, timing and sampling

Use a truncated normal for continuous curriculum choices: `N(mean, SD; min, max)`.
Redraw outside the bounds rather than clamping, which would pile probability at
the endpoints. The mean and SD describe the underlying normal, not the moments
after truncation. Round integer parameters after sampling. Keep categorical
choices simple: left/right and drift direction remain uniform choices.

Distances below are game units relative to the selected ledge. `x` is positive
outward for the defender (negative means onstage), inward for an attacker;
`y` is positive above ledge.
`W` is the full width between ledges. Falling positions are targets at **first
policy control**, after the 21-frame input delay. Launch positions are seeds
**before** hidden flight and that delay. They are different reference times.

Bounds are global envelopes, subject to each stage's actual geometry, blast zones
and native start validity. Onstage seeds must be in legal airborne space above
the floor, never inside the stage or a platform. Redraw a setup that hits a blast
zone, lands, grabs ledge, or ends during startup. Require at least four remaining
hitstun frames at first control for the launch family. An onstage launch must
naturally carry the defender beyond the selected ledge while still in hitstun;
validate that trajectory without advancing the actual live scenario clock. This conditions the low-percent launch tail;
it is a setup-validity rule, not a filter based on eventual recovery success.
Do not promise every sampled geometry/resource combination is recoverable.

## Proposed changes

| Parameter | Current default | Proposed default | Reason |
|---|---|---|---|
| Launched defender percent | Integer uniform 40–140 | `N(90, 40; 0, 180)` | Broader low/high-percent coverage with one simple distribution. |
| Falling defender percent | 80% uniform 40–140; 20% uniform 0–30 | `N(80, 45; 0, 180)` | Fill the 31–39 gap and cover high percent without a separate mixture. |
| Attacker percent | Integer uniform 0–100 | `N(60, 35; 0, 150)` | Wider high-percent coverage, within the existing scenario configuration ceiling. Apply to edgeguards only. |
| Launch seed x | Uniform 5–15 outside | Signed `N(-20, 20; -60, 45)` relative to ledge | Center 20 units onstage, with a range from 60 onstage to 45 outside. Let the approach to the ledge give attackers setup time during live play; retain offstage starts in the same simple distribution. |
| Launch seed y | Uniform 8–24 above ledge | `N(20, 25; -20, 90)` | Add below-ledge and substantially higher launches. |
| Base launch angle | Uniform integer 25–70° above outward horizontal | `N(45°, 20°; 0°, 90°)` | Include shallow and nearly vertical launches while concentrating around common diagonals. |
| Launch DI | No explicit sampled DI | Desired rotation `N(0°, 9°; -18°, +18°)`, realized through native DI | Add both directions of legal DI. Base-angle breadth and DI are separate controls. |
| Launch knockback K | `62 + 0.3 × P + U(0,15)`; actual range 74–119 | `70 + 0.6 × P + e`, where `e = N(0,12; -25,25)`; redraw K outside 55–180 | Double the percent slope, add modest spread at a given percent, and increase high-percent flight and hitstun together. |
| Hidden launch age | Uniform integer 4–12 simulated frames | Rounded `N(3,1.5; 1,6)` frames | Preserve more of the launch for policy control, particularly after the existing delay. |
| Falling x at first control | Approximately 40–70 outside, with drift padding | `N(80,25; 40,140)` outside | Keep the requested 40-unit minimum, add a substantial far-offstage tail. Stage blast zones limit the attainable tail. |
| Falling y at first control | Uniform -25 to +20 | `N(25,40; -60,140)` | Add low recoveries and high/far recoveries visible in the human sample. |
| Falling horizontal drift | Initial velocity uniform ±0.4 × character max aerial speed, then neutral input through startup | In / out / none, each 1/3. In/out strength `N(0.75,0.20; 0.25,1)`; seed matching aerial velocity and hold that horizontal stick throughout startup | Neutral currently removes nearly all drift before control. A held input produces meaningful inward/outward momentum. |
| Falling initial downward speed | Uniform 0.2–1.0 | `N(0.8,0.4; 0.2,min(2, character terminal speed))` | Modestly broader descent initialization; gravity still brings many characters to terminal speed before control. This is less consequential than height/drift. |
| Primary attacker x | Uniform 1–25 inward | `N(12,12; 1,45)` inward | Add farther setups while keeping substantial mass near the edge. Moving all attackers inland would reduce their preparation time. |
| Helper separation behind primary | Uniform 0–0.75W, clipped to ground | `N(0.375W,0.20W; 0,0.75W)`, restricted to actual ground | Preserve broad team spacing with a normal distribution. No evidence calls for a larger maximum. |
| Throw-family attacker x | Uniform 1–15 inward | `N(6,4; 1,15)` | Keep the purposeful near-edge throw geometry; use the same sampling convention. |
| Throw-family defender percent | 25% exactly 0; otherwise integer uniform 1–30 | 25% exactly 0; otherwise rounded `N(15,8; 1,30)` | Preserve the explicit zero-percent and low-percent throw cases. |

Keep the current 60/30/10 launch/fall/throw family mix and jump-resource sampler
for this pass. They are separate curriculum choices and need not be changed to
address these requests. The actual throw still uses native throw behavior and
policy DI; synthetic randomized launch DI must not be applied to it.

## Source mechanics

The native implementation is in
`/mnt/nvme0/projects/melee-sim-light/src/runtime/edgeguard.c` and `scenario.c`.
`src/melee/ft/chara/ftCommon/ftCo_Damage.c` owns damage entry and DI.
The extracted common fighter data (`data/raw/PlCo.dat`) gives initial knockback
speed approximately **0.03K**, hitstun **floor(0.4K)**, and a maximum DI rotation
of **18°**. Continue using native damage entry so animation, callbacks, velocity
and hitstun stay coherent. Do not independently lengthen the timer.

For the synthetic launch, call native DI once after damage entry and before
flight aging. A perpendicular stick with magnitude `sqrt(abs(rotation)/18)`
and the appropriate sign produces the desired rotation under the source DI
formula, up to controller quantization. Respect side mirroring and legal stick
limits. This does not require manufacturing hitlag or adding ASDI. Clear the
setup input afterward. Combined base angle plus DI has an envelope of -18° to
108°; downward and slightly inward launches are rare possible tails, subject to
start validity. Observed replay angles are **post-DI** and cannot establish a
human DI-input distribution.

At representative percents, using mean noise and typical hidden age:

| Percent | Current K → proposed K | Initial speed, current → proposed | Initial hitstun, current → proposed | Approximate hitstun at first control, current → proposed |
|---|---|---|---|---|
| 40 | 81.5 → 94 | 2.45 → 2.82 | 32 → 37 | 3 → 13 |
| 80 | 93.5 → 118 | 2.81 → 3.54 | 37 → 47 | 8 → 23 |
| 120 | 105.5 → 142 | 3.17 → 4.26 | 42 → 56 | 13 → 32 |
| 160 | Outside current percent range → 166 | — → 4.98 | — → 66 | — → 42 |

The last column is timer arithmetic using 8 versus 3 hidden frames plus 21
startup frames, not a native simulation measurement. Frame-boundary details,
noise and validation rejection change individual results. More knockback means
more initial speed **and** longer stun; source decay/gravity determine distance.
The 21-frame model delay stays in place for both sides. Reducing hidden age
preserves visible flight but does not give attackers free actions during delay.

The user suggested starting farther onstage to allow more setup time, which
supersedes the initial outside-only proposal. Use the signed normal above. The
current native launch validator requires an offstage position at publication;
relax that requirement for an airborne, outward-bound onstage launch, while
checking that its natural trajectory reaches offstage during hitstun. Do not
pre-roll the whole onstage portion invisibly: that would consume the setup time
we want to give the attackers. After the ordinary input delay, attackers can
reposition or intercept while the defender is still approaching the ledge.

The stronger K curve already adds hitstun relative to the current sampler. An
onstage origin gives more travel before the blast zone at a given K; it does
not itself increase hitstun, so no extra timer should be added. Some low-K,
near-vertical, far-inland combinations will not reach offstage and must be
redrawn. Source motion, rather than a fixed distance/speed estimate, determines
which starts qualify. This creates some geometry/angle correlation without
requiring separate weighting buckets.

For falling starts, sample the first-control position, choose drift, and solve
for the earlier seed position using the same source physics across startup.
Account for both horizontal displacement and vertical drop. Holding an inward
stick while merely reusing the old offset would violate the 40-unit floor.
The native startup input override must survive the current neutral-input gate;
actual forced controls must be reflected in recorded history/conditioning and
excluded from policy-action likelihood, then stop exactly at the handoff.
Vertical stick and buttons stay neutral, avoiding accidental fastfall/jump.

In the existing 16 saved falling traces, 11 have exactly zero horizontal self
velocity at first control; the other five have magnitude at most 0.0772. That is
why changing only the initial velocity is insufficient. Existing launch traces
(16, diagnostic rather than population bounds) have 4–16 remaining hitstun
frames after the delay, median 8.5.

## New human-replay evidence

Profiled **2,048 unique games**, 1,024 singles and 1,024 doubles, containing
**20,753,873 finalized frames** (96.08 game-hours) and **152,340 offstage
excursions**. Collection took 33.21 seconds locally on four CPU workers. No
workload was launched on the training server. The mounted corpus was read only.

The sample spans 12 archive sources: eight singles sources with 128 games each,
four doubles sources with 256 each. Selection used metadata only, balanced stage
and character exposure where possible, and did not select on edgeguard outcomes.
It required all-human games, the eight-character practice pool, legal stages,
Slippi 3.8+, training-split metadata and 3,600–24,000 recorded frames. Sources are
not population-random; Yoshi doubles coverage is sparse. This scan extends the
prior profile and can overlap its games: it is not 2,048 additional disjoint games.

All payload MD5s matched and rollback-finalized frame continuity was checked.
An independent raw-frame audit checked 32 release snapshots, the lowest/highest
angles for each of eight characters in each format, matching final-frame
position, knockback, percent, zero hitlag, hitstun flag and timer.

The regular launch cohort requires a hostile hit with pre-hit percent >30 and
a grounded opponent within 25% of full stage width inward from the relevant
ledge at the sampled offstage hitstun frame. It contributes 4,158 singles and
10,482 doubles snapshots. One snapshot per launch avoids long-flight frame
weighting. Falling uses the first actionable descending fall-state snapshot,
excludes ledge departures, and applies the same grounded-opponent proximity.
Actionability here is an analysis proxy, not the native task-end classifier.

| Observation | Singles | Doubles |
|---|---|---|
| Offstage launch snapshot: median / 95th-percentile outward distance | 19.8 / 98.8 | 21.5 / 103.5 |
| Offstage launch snapshot: median / 95th-percentile height | 22.5 / 110.4 | 23.1 / 119.9 |
| Outward launch release: post-DI angle 5th / median / 95th percentile | 28.0° / 52.3° / 72.9° | 27.7° / 47.4° / 75.0° |
| Outward launch release: remaining stun 5th / median / 95th percentile | 29 / 46 / 81 | 29 / 49 / 88 |
| Outward launch release: median position relative to ledge | x -18.9, y +4.7 | x -19.1, y +5.3 |
| Falling ≥40 outside: sample count | 1,686 | 3,835 |
| Falling ≥40 outside: outward distance 5th / median / 95th percentile | 42.3 / 69.7 / 130.0 | 41.7 / 67.4 / 135.9 |
| Falling ≥40 outside: height 5th / median / 95th percentile | -37.7 / 25.8 / 140.3 | -42.1 / 19.8 / 128.1 |

Combined launch-release remaining hitstun medians rise from **38** at post-hit
40–80% to **52** at 80–120%, **68** at 120–160%, and **82** at 160–200%.
The first zero-hitlag snapshot may already include a frame of decay; its speed
is not an exact measurement of impact knockback. These cohorts also exclude
low-pre-hit-percent cases, so the 0–40% band is not a general low-percent sample.

Real source hits usually begin roughly 20 units **inside** the ledge, whereas
the current synthetic seeds are already **outside**. This directly supports
the revised onstage-centered position distribution. The proposed K range is
still below the human upper tail as an initial setting, particularly because
the distribution retains some offstage origins. Onstage starts provide room
for stronger trajectories, but the appropriate upper tail needs a native
trajectory/visual check before any further increase. Likewise, measured
far falling states often retain outward knockback (median about 1.3 units/frame)
that the pure falling family lacks. Their coordinates justify coverage but do
not make these initial states exact replay reconstructions. Some observed
excursions end in death. No recovery-outcome filter was used.

These observations support broader coverage, not matching replay frequencies
or proving the proposed normal parameters optimal. The new bounds should next
be checked in a bounded local native start matrix and short visual sample,
particularly onstage-to-offstage crossing, low/shallow launches, high-percent
launches, inward drift, and
stage-dependent blast-zone truncation, before describing the new sampler as
validated.

## Reproducibility

Local evidence directory:
`reports/triage/edgeguard_bounds_20260928/` (ignored scratch artifacts).
It contains `profile_replays.py`, `run.sh`, `run.log`, `exit` (0), `selection.json`,
`collection.json`, 12 source manifests/event files, `summarize_bounds.py`,
`summary.json`, `audit_release.py`, and `raw_audit.json`.
The collection tmux session exited; the existing local viewer remains running.
