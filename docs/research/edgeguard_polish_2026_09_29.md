# Generated edgeguard sampler: September 29 polishing audit

The user chose another generated-sampler iteration, with approximately 5,000
passive physics checks followed by thousands of model attempts. The retained
candidate uses joint geometry/resource constraints, a low-percent no-jump gimp
branch, lower Puff/Peach endpoints, limited outward drift and six eligible
frames before deep-onstage airborne escape. See [current ranges](../edgeguard_practice.md).

Subsequent user review through case 64 approved the range of starts but found
premature Sheik double-poof escapes. The boundary fix and cleanup are recorded
in the [September 29 history](../experiment_history/2026-09-29.md). The results
below retain the original pre-fix evaluation; the gallery now uses
the same initial starts under the corrected rule.

## Independent checks after tuning

Candidate D was frozen before these checks. Earlier pilots informed the changes;
the counts below do not combine pilots with the final runs.

| Check | Result |
| --- | --- |
| Passive native audit, seed 9304000 | 5,000 starts; zero outright KOs, premature episode endings or unfinished cases |
| Families in passive audit | 3,043 launches, 1,476 falls, 481 throws |
| No-jump launches | 558; all at 0–40% |
| Protected resources | Zero Puff/Yoshi starts without an air jump |
| Far outward falling drift | Zero beyond 50 outside |
| Model audit, seed 9305000 | 3,084 completed attempts, 573,440 simulated frames |
| Model endings | 1,042 ledge, 1,113 grounded, 247 airborne recoveries; 682 KOs |
| Overall model recovery / KO | 77.89% / 22.11% |
| Untouched KOs outside ledge region | 1 / 3,084 (0.032%) |
| Untouched KOs after approaching ledge | 97 |
| Startup endings / timeouts | 0 / 0 |
| Saved exact-replay clips | 129: all 128 initial attempts plus the remote-death flag |

The passive audit holds source startup controls until first control for falls,
first observed hitstun release for throws, and six additional neutral frames
for launches. It does not classify falling to death under indefinite neutral
input as an impossible start. Native launch preflight independently verifies
six frames clear of ledge/landing/death after the source stun flag clears.

The model is `rl_doubles_d21_v6_72k` in every role, using its 21-frame delay,
saved controller nerfs, trained names and FP16 inference. This run took 50.21
seconds of rollout and 98.11 seconds end to end on the local workstation.
These are evaluation costs, not comparative simulator performance claims.

The ledge-region diagnostic requires horizontal distance ≤20 and relative
height -35..25 after first control. Positive damage increments exclude the
forced setup throw. These are coarse screening metrics, not a feasibility
proof: a defender can pass near ledge while still stunned or fail after a
recoverable approach. Completed-attempt rates also favor shorter episodes;
rosters/stages stay fixed within 128 lanes while starts vary on reset.

## Flagged case and interpretation

The sole untouched remote death is Marth on Pokémon Stadium, seed 3509402594,
at 69% with one jump. Its observed hitstun-release position was 50.38 outside,
1.62 below ledge; the model died after 266 frames, having approached within
26.72 Euclidean units. Restoring the same native start with neutral attackers,
inward movement, an immediate jump and up-B 12 frames later reached ledge
in 121 frames. This establishes a legal recovery from that start.

All four retained untouched KO starts (that Marth plus two Fox and one Falco)
recovered under the small scripted-control check. The other 94 untouched deaths
were not retained for individual counterfactual tests, so no equivalent claim
is made about them. Twenty-four model attempts (0.78%) recovered without further
damage within 30 frames after first control; some easy cases intentionally remain.

Assessment: empirically suitable for the next visual review and curriculum
trial. The forced startup deaths and excessive distant/high spawns observed in
the prior broad sampler were not reproduced. This does not establish optimal
difficulty, universal recoverability or attacker contestability. No training
run was started or changed.

## Verification and artifacts

- Native source and smoke checks pass.
- Full native replay gate: 512 recordings, 4,721,700 frames, zero failures/errors.
- Native/WASM parity smoke passes. The first invocation lacked `emcc` on PATH;
  rerunning with the installed Emscripten environment resolved it.
- Three scenario tests pass, including the 2,112-case stage/roster/start matrix.
- All five application edgeguard and combo PPO rollout tests pass (88.20 seconds).
- Browser review confirms the refreshed totals and flagged clip render correctly.

[Review gallery](http://127.0.0.1:8017/tools/viewer/): 128 initial clips and one
flagged later clip. The original aggregate table covered all 3,084 attempts. After the Sheik fix,
the refreshed table covers the 128 initial attempts; case numbering is preserved.
Machine-local artifacts live in `reports/triage/edgeguard_polish_20260929/`:
`probe_d_5000`, `model_d`, `candidate_d`, `analysis_d.json`, and
`recovery_probe_d.json`. Native validation logs use the same relative directory
in the simulator checkout. Earlier failed admissions and pilots remain as
separate evidence; the dated history explains their corrections.
