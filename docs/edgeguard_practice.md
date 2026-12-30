# Edgeguard practice

`edgeguard_1v1` and `edgeguard_2v1` share a native environment. Player 1 is the
defender; the other one or two players are attackers. Add them to the explicit
[scenario list](sim_scenarios.md), optionally alongside games, endgames and combos.
The [example](examples/edgeguard_scenarios.json) trains both roles with the main
policy. Default roles instead train the attackers against the configured opponent.

## Starts

The adapter samples starts in `slippi_ai/msl/native/runtime/scenario.c` and
sets up the match and checks boundaries in the adjacent `edgeguard.c`. It invokes the source damage, fall, capture and throw
entry callbacks. The default family mix is 60% launched hitstun, 30% actionable
falling, and 10% low-percent throws. This is a first curriculum choice informed
by the [human replay profile](research/edgeguard_replay_profile_2026_09_28.md),
not an optimized difficulty distribution.

- Both sides are sampled equally. The primary attacker starts 1–25 units inward
  from the ledge; throw starts use 1–15. In 2v1 the helper starts on the main floor
  up to 75% of the full stage width toward the opposite ledge, clipped to ground.
- Geometry is sampled jointly with jump resources and character. Percent is
  uniform 20–100%, except no-jump launches use 0–40% for close gimp practice.
- Launches sample the desired endpoint at native hitstun release, then measure
  source flight, translate its origin and re-simulate. Ordinary endpoints are
  18–65 outside and -25..min(30, 8 + 0.4 × outside) vertically. Puff/Peach use
  25–60 outside and -25..0 vertically. No-jump launches use 15–25 outside and
  -22..-10 vertically. Coordinates are relative to the selected ledge.
- Base launch angles are uniform 0–45°, followed by native DI with a uniform
  ±18° target rotation. Knockback is `70 + 0.4 × percent + uniform(-10,10)`, or
  uniform 75–95 for the no-jump branch. Source entry derives speed and hitstun;
  hidden flight is 1–3 frames. At least four stun frames remain at first control.
  When at most eight remain, an additional high/close first-control check applies.
  Six neutral frames after stun must stay airborne, alive and clear of ledge.
  The accepted start is reconstructed so its approach remains live.
- Falling targets at first control are 40–75 outside, with height from -20 to
  `10 + 0.5 × (outside - 40)`. Puff/Peach use 40–65 outside and -25..0 height.
  No-jump falls use 40–48 outside, with minimum height zero. Drift is inward or
  neutral beyond 50 outside and for all no-jump falls; otherwise inward,
  outward and neutral are equally likely. Nonneutral raw stick magnitude is
  uniform 24–80, above the source axis deadzone, and held throughout startup.
  Initial downward speed is uniform 0.2–2.0, limited by terminal speed.
  Initial coordinates account for startup travel.
- Native preflight rejects stage collisions and premature endings. These are
  curriculum constraints; eventual model recovery success is not a condition.
- Throws use exactly 0% one quarter of the time, otherwise uniform 1–30%.
  The primary attacker holds a real accepted grab through the cold input delay,
  then performs Marth downthrow or the other characters' backthrow toward the
  nearby edge. The defender can supply DI when the throw begins.
- Outside throws, ordinary characters exhaust jumps with 25% probability.
  Yoshi always retains its air jump; Puff retains 2–5 aerial jumps. Throws
  preserve the resources produced by the actual grab/throw sequence.

All eight practice characters are supported: Fox, Falco, Sheik, Marth, Captain
Falcon, Peach, Jigglypuff and Yoshi. All six stages are available in 1v1; Fountain
of Dreams is excluded in 2v1. The following fields belong under `edgeguard`:

| Field | Default / meaning |
| --- | --- |
| `defenders`, `attackers` | All eight, sampled independently; empty preserves the supplied roster. |
| `attacker_max_percent` | 150; each attacker samples an integer from zero to this value. |
| `start` | `mixed`; `launch`, `fall`, or `throw` isolate a family for diagnosis. |
| `defender_nerfs` | Omitted inherits the controlling policy; override applies only to the defender. |

Character pools must be supported by the model's configured character/name
allowlist. Name assignment, policy roles and mixed-batch allocation follow the
shared scenario machinery. Scenario RNG is independent of gameplay RNG and
survives native copy/save/restore.

## Endings and learning

Every 2v1 edgeguard starts on the last stock for all three players. Losing one
attacker leaves the other playing; losing both ends the attempt. In 1v1s, each
player's stock count is independently sampled from one through `stocks`
(default maximum four) on every reset. An attacker with stocks remaining can
respawn; losing its last stock ends the attempt. The defender's first death
ends either drill regardless of its sampled stock count.
Native completion occurs at defender death entry, immediate ledge attachment,
a grounded attack/shield/dodge/grab/special, an aerial attack over the stage,
four consecutive free grounded movement frames, six consecutive free airborne
frames in the central half of stage width at or above the lower ledge height, or
1,800 elapsed frames (30 seconds). A configured shorter frame limit also cuts
the attempt. Combo and edgeguard practice share the forced-state classifier and grounded
escape rule. Hitstun, hitlag, being grabbed and forced recovery preserve the
attempt. An aerial attack escapes immediately anywhere between the ledges at
or above ledge height. Offstage attacks and recovery moves continue; airborne
movement requires deep stage coverage and excludes helpless falling. Recovery landing lag
remains protected until it finishes. Sheik's entire up-B sequence, including
its air-to-ground transition (double poof) and reappearance lag, also remains
inside the attempt. Fox/Falco side-B and up-B startup, travel, ending, landing
and bounce states likewise remain protected until the recovery state ends.
Other grounded voluntary actions escape immediately rather
than waiting for their animations to finish.

Unresolved cuts retain the final incoming reward and bootstrap the critic's
remaining-value estimate. A pending final-stock death animation can therefore
still bootstrap. If the native match has already ended, its actual win/loss
(or simultaneous draw) takes precedence over the practice cut and stops the
return. The same applies to enabled actual match-clock adjudication. Combo
practice shares these rules. The September 30 terminal repair removed the
old behavior that incorrectly bootstrapped already-completed defender KOs;
see [the audit and repair](research/win_only_terminal_repair_2026_09_30.md).
The next call publishes a fresh start and consumes no previous-episode action.
The existing combat reward coefficients apply; no edgeguard-specific reward or
model input has been added. The shared practice adapter resets recurrent state,
neutralizes delayed commands and clears controller execution state at entry.

## Evaluation and traces

`scripts/eval_edgeguards.py` loads an existing model in every role and keeps
its saved action delay/controller nerfs and trained names. `--cases=128` uses
128 lanes grouped into randomized 1v1/2v1 blocks. Each lane fixes a sampled
roster/stage while resets sample family, percent, resources and geometry.
The first completed attempt from every lane is retained for visual review.
`--attempts=3072 --frames=6400` continues until at least 3,072 attempts and all
initial lanes finish, subject to the frame budget. No training occurs.

The output contains the checkpoint/library hashes, scenario/name/roster manifest,
all completed attempts, summaries, the initial review traces and later untouched
KOs outside the ledge region. The region is ±20 horizontally and -35..25
vertically relative to ledge after first control. Damage-after-launch excludes
the forced setup throw. These diagnostics flag cases for review; proximity alone
does not prove that recovery was possible. `slippi_ai.sim_env.practice.verify_trace` checks the native
and controller-execution replay before exporting through `melee_sim.trace.write`.
The simulator's existing web viewer renders the resulting MSLTRACE1 files.
Completed-attempt rates exclude unfinished episodes and can favor shorter cases.
They describe this model playing both sides, not independent attacker strength.

See the [September 29 polishing audit](research/edgeguard_polish_2026_09_29.md)
for final ranges, physics/model results and the gallery. The implementation is
local and does not change the active V53 training runtime.
