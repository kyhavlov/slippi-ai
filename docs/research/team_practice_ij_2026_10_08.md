# I/J: more mixed-practice experience and practice-only damage

Authorized October 8, 2026. Status: I completed all 3,000 updates October 8 at 17:27 UTC. Its fixed-hold assessment is complete. J completed all 3,000 updates at 21:48 UTC and its fixed-hold assessment at 22:02 UTC. Both experiments and assessments are complete.

| Setting | I: larger G | J: G plus practice damage |
|---|---:|---:|
| Total environments | 4,608 | 2,304 |
| Full doubles | 2,304 | 1,152 |
| Combo self / frozen | 576 / 576 | 288 / 288 |
| Edgeguard self / frozen | 576 / 576 | 288 / 288 |
| Learner perspectives | 14,976 | 7,488 |
| Microbatches | 6 × 2,496 | 3 × 2,496 |
| Practice damage ratio | 0 | .005 |
| Immediate practice KO | +1 | +1 |
| Base teacher KL | .01 | .01 |
| Actor / critic LR | 1e-5 | 1e-5 |
| Reward half-life | 120 seconds | 120 seconds |
| Successful actor updates | 3,000 | 3,000 |

Each run starts independently from E's accepted initial checkpoint, with the
original imitation actor, the 256-update calibrated practice critic and fresh
Adam. The same five stages, names, eight characters, controller execution,
character KL multipliers, 80-frame rollout, teacher, and PPO settings remain.
I uses 64-env workers (72 processes) rather than G's 32-env workers (72 processes).
J retains G's 32-env workers (72 processes). J includes both combo and
edgeguard practice, with no extra critic warmup.

I tests whether more experience per update recovers the fixed-hold behavior
seen in E while preserving G's edgeguard practice. Its combo allocation per
update equals E, although combo still contributes G's smaller relative share.
Doubling data also changes gradient variance; this is not an isolated measure
of curriculum interference. Compare to G at equal updates and to E with the
restored absolute combo exposure explicitly accounted for.

J tests dense practice feedback alongside immediate KO credit. With the current
team normalization, .005 gives each attacker +0.5 for 100 damage to the lone
defender. The same coefficient applies to both combo and edgeguard practice. Ordinary
doubles reward stays terminal-only. Existing reward
separation makes the extra damage part of the practice critic target and retains
ordinary continuation at artificial cuts. Damage is uncapped; this coefficient
values a KO above 100 extra damage but does not mathematically guarantee that
an immediate KO always dominates every longer damaging continuation.

## Execution and assessment

The user authorized: start I, monitor lightly, wake on completion, evaluate I,
then start J. Both stop at 3,000 successful updates. Retain checkpoints at
250/500/1k/2k/3k. Fixed-hold evaluation uses the existing immutable FD
Marth/Peach/Fox starts, toward/away facings, frozen original defender and 32
trials per facing per checkpoint, all batched in one inference process. Verify
native observation/controller replay exactly. Reuse prior E/F/G/H/A-D/V49
controls; do not rerun them. Report initial-hold charges, charges anywhere,
KO rates, timing and relevant action traces; distinguish this diagnostic from
broad doubles strength. Training metrics use count-pooled complete attempts.

Before production I, run a 16-update full-size PPO canary, verify exact starting
weights, finite states, unchanged teacher, fresh optimizers, no rejections,
memory and measured throughput. Before J, verify damage/KO reward units and components in both practice types
and run a bounded full-size startup check. Canary directories are separate and
production starts afresh from the immutable common seed.

Server task root:
`/mnt/nvme-data/slippi-ai/reports/triage/team_practice_ij_20261008`.
Source runtime is the unchanged `team_practice_gh_20261007/source`; native
runtime is the same pinned `win_only_joint_prep_20260930/native` used by G/H.
The archived human-start code is not used. `plan.json`, per-condition config,
seed provenance, guarded launchers, probe scripts and logs are retained under
the ignored task directory locally and on training-host. All server compute uses
the Discord priority guard. No concurrent training or heavy assessment jobs.

I experiment directory:
`experiments/jax/rl/rl_team_practice_I_4608x80_20261008`.
J experiment directory:
`experiments/jax/rl/rl_team_practice_J_2304x80_20261008`.

Initial time estimates are approximately eight hours for I and four for J,
plus validation/assessment and Discord pauses. These will be replaced by
measured full-PPO timings; no speed or learning result is claimed yet.

## Startup validation and launch

The full-size I canary completed all 16 actor/critic updates with finite state,
unchanged teacher, zero rejections and zero Discord pause time. The exact
starting actor/critic and zero Adam state were verified. All 306 pinned G/H
source files and its native library match their recorded hashes; no core
training or simulator implementation changes were needed.

Mean measured update time after the first three updates was 8.866 seconds
(range 8.549–10.227), approximately 41,580 physical env frames/s. All-in canary
wall time was 391.74 seconds including initial compilation/startup/saves,
approximately 15,056 env frames/s. The steady-time projection for 3,000 updates
is 7.39 hours, plus startup/save overhead and any Discord pauses. JAX reported
47.83 GB peak live allocations and a 76.48 GB allocator pool; observed total
GPU usage was about 80.5 GB including Discord. The canary exited cleanly and
released GPU memory before production.

Nine exact reward/context/cutoff tests passed on the pinned source. They verify
the originally proposed E-style J's +0.5 per 100 defender damage, +/-1 immediate KO, additive terminal +/-5,
zero added reward in full doubles, practice/ordinary reward separation,
ordinary continuation at cuts, and config equality with E after removing the
practice-damage/output differences. A shell-only test invocation initially
omitted the unexported task path; it ran no tests and was corrected. The passing
check uses Python's module path directly. Both logs remain in the task artifacts.

I production starts independently from E's seed, not the canary checkpoint.
W&B: I larger mixed-practice batch (W&B `p8s347fd`).
Tmux: `ssh -t training-host 'tmux attach -t team-practice-i'`.
Log: `/mnt/nvme-data/slippi-ai/reports/triage/team_practice_ij_20261008/I/production.log`.
The existing thread heartbeat was updated to oversee I, assess it, then launch
J; it checks every 30 minutes and stays quiet on unchanged healthy progress.

Initial production verification passed at updates 1 and 3: exact initial weights,
fresh optimizer state, finite learner state, unchanged teacher, correct KL and
discount, with both actor and critic updating. At the last read-only check,
production had reached seven accepted updates with zero rejections and no
Discord pauses; the latest update took 8.77 seconds. This is startup health,
not a learning outcome. The follow-up owns the later assessment and J launch.

## I training completion

I completed at 17:27:04 UTC with exactly 3,000 actor and critic updates, finite
states and all logged metrics, unchanged teacher, and zero rejected updates.
The guarded process exited successfully at 17:27:06 UTC after 27,469.83 seconds
(7h 37m 50s), including startup, saves and shutdown. Discord paused it for zero
seconds. End-to-end throughput was 40,259 physical environment frames/s; the
final 500-update window averaged 8.91 seconds/update. All five requested
numbered checkpoints are retained.

Count-pooled training outcomes, final 2,500–3,000 logged-update window:

| Metric | E | G | I |
|---|---:|---:|---:|
| Combo KO | 21.84% | 19.21% | 20.00% |
| Combo added damage | 16.25 | 14.83 | 15.15 |
| Combo frozen-defender KO | 24.38% | 21.44% | 22.40% |
| Combo learning-defender KO | 19.46% | 17.07% | 17.71% |
| Combo hold charge | 11.26% | 6.44% | 6.10% |
| Edgeguard KO | — | 28.66% | 30.82% |
| Edgeguard added damage | — | 10.01 | 10.59 |
| Edgeguard frozen-defender KO | — | 40.03% | 42.39% |
| Edgeguard learning-defender KO | — | 16.75% | 18.68% |

I's window contains 65,891 combo KOs / 329,527 attempts and 73,875 edgeguard
KOs / 239,696 attempts. These are each policy's own training distribution,
not common-state strength estimates. Doubling G's batch improved these pooled
KO outcomes modestly but did not recover E's online combo-hold charging rate.
The fixed-hold benchmark will assess the specific behavior separately.

The authorized five-checkpoint, 320-attempt benchmark started at 17:34:58 UTC
in `team-practice-i-holds`, with visible log at
`reports/triage/team_practice_ij_20261008/I/holds/production.log` on training-host.
Its preflight verified exact historical fixture/source/data/library/defender
hashes and all five checkpoint files before loading policies. No training is
running concurrently; J will start after the verified assessment.

## I fixed-hold results and interpretation

All 320 attempts completed, with no cap endings. Every native observation and
controller-executor transition replayed exactly; logits were finite and all
checkpoint hashes stayed unchanged. The complete guarded assessment took
72.69 seconds with no Discord pauses and exited cleanly before J validation.
Each cell below is initial-hold charges / whole-attempt KOs out of 32
toward-facing trials; historical E/G results are reused.

| Checkpoint | E | G | I: doubled batch |
|---|---:|---:|---:|
| 250 | 4 / 3 | 5 / 1 | 8 / 2 |
| 500 | 4 / 2 | 6 / 3 | 6 / 2 |
| 1k | 13 / 6 | 6 / 2 | 9 / 3 |
| 2k | 9 / 2 | 1 / 2 | 2 / 1 |
| 3k | 10 / 5 | 4 / 1 | 5 / 2 |

At I3k, the five charged attempts all began during the initial hold; there were
no later-only charges. Both KOs were in that five-attempt group; the 27 trials
without a charge produced no KOs. Fox first attacked with up-smash in 15/32,
up-air in 10/32, up-tilt in 5/32 and back-air in 2/32. Marth's median initial
hold was 76.5 frames, with only two forward throws. Median charge duration
among charged initial-hold smashes was 26 frames. Only four trials had an
up-smash hit before/on initial hold exit. These are timing descriptions, not
proof that the charged attack caused each KO.

Away-facing initial-hold charges / KOs were 1/0, 0/2, 0/3, 0/3 and 0/1 at
250/500/1k/2k/3k respectively. The behavior remains strongly orientation-dependent.

The doubled batch did not recover E's fixed-hold acquisition in this run:
I's endpoint and 2k dip resemble G more closely than E. Matching E's absolute
combo allocation was therefore insufficient here, even though pooled combo
and edgeguard KO conversion improved modestly over G. This does not isolate
relative gradient weighting, interference, or stochastic variation; there is
one training run per condition and only 32 trials per checkpoint/facing.
It also does not establish broad doubles playing strength.

Artifacts: `I/holds/behavior.json`, `I/holds/rollouts/replay_verified.json`,
`I/holds/rollouts/manifest.json`, and `comparison.json` in the ignored task
directory. Native raw rollouts/checkpoints remain on training-host; small reports
and audit metadata were retrieved locally.

The initially proposed E-style J's three-update startup check launched at
17:37:32 UTC. The user revised J while this check was compiling; that check
was stopped before any optimizer updates, as recorded below.

## User revision: J uses G's 50/25/25 mix with practice damage

After seeing I's results, the user changed J to the original-size G curriculum:
1,152 full doubles, 288 self combo, 288 frozen combo, 288 self 2v1 edgeguard and
288 frozen 2v1 edgeguard environments. Total batch remains 2,304 environments
and 7,488 learner perspectives in three 2,496-row microbatches. Worker size 32
matches G exactly. Damage ratio .005 is applied to all four practice groups;
full doubles remains terminal-only. The initial E-style 50/50 proposal is
superseded. E's accepted initial actor/critic and all other shared training
settings remain unchanged, with no extra critic-only warmup.

The superseded canary stopped cleanly through the Discord guard at 17:41:21 UTC,
with zero optimizer updates and no production launch. Its config, logs and
partial benchmark artifacts are preserved under `J/superseded_E_mix/`. No
trained state was reset or discarded.

Nine reward/context/cutoff tests were rerun successfully for revised J. They
exercise attacker/defender views of both combo groups, both edgeguard groups
and full doubles: practice damage +/-0.5 per 100%, immediate KO +/-1, additive
terminal +/-5, no extra full-doubles reward, separated practice/ordinary
components and correct artificial-cut continuation. The candidate config equals
G exactly after removing only practice damage and output-name/directory changes.

The revised three-update full-size canary was launched. The scheduled follow-up
was updated to this curriculum before launch, including explicit instructions
never to restore the superseded 50/50 config. J's primary comparison is now G
at equal curriculum, batch size and updates; E and I remain contextual controls.

### Revised J validation passed and production launched

The revised G-mix canary completed exactly three actor/critic updates with
finite state, unchanged teacher, zero rejections and zero Discord pauses. Its
resolved launch config confirms 288 environments in each of four practice
groups and 1,152 full doubles, damage ratio .005 in every practice group,
32-env workers and unchanged 2,496-perspective microbatches. It retained exact
initial weights and fresh zero Adam state. Wall time was 143.32 seconds including
compilation/startup, with approximately 4.6–4.8 seconds per measured update.

Revised J production launched 17:48:11 UTC in `team-practice-j`, starting fresh
from E's initial seed rather than either canary. W&B:
J mixed-practice damage (W&B `iwgqrj8c`).
Log: `/mnt/nvme-data/slippi-ai/reports/triage/team_practice_ij_20261008/J/production.log`.
The cap remains 3,000 successful updates, with the same five retained checkpoints.
The 30-minute heartbeat now monitors J, will run its 320-trial fixed-hold
assessment after completion, and compare primarily against G's matching batch
and curriculum. E and I remain contextual controls.

Production startup verification at 17:49 UTC confirms exact starting parameters,
fresh zero Adam state and preserved teacher; the three-update full-state check
is finite with zero rejections. Seven actor/critic updates had completed, with
the latest update taking 4.412 seconds. J continues under the priority guard
and 30-minute completion monitor.

## J completed: modest damage/edgeguard gains, no clear charging recovery

J completed at 21:48:49 UTC on October 8 with exactly 3,000 actor and critic
updates. Final state and every logged metric are finite, the teacher is unchanged,
and no updates were rejected. The guard exited successfully at 21:48:51 UTC.
End-to-end wall time was 14,439.39 seconds (4h 00m 39s), including startup,
saves and shutdown, with zero Discord pause time: 38,295 physical env frames/s.
Final-window updates averaged 4.658 seconds. All five numbered checkpoints
remain on training-host; their recorded counters and hashes were verified during
assessment. No training or assessment processes remain, and task-created tmux
sessions have exited; the unrelated Discord session remains.

Final 2,500–3,000 logged-update window, count-pooled complete attempts:

| Metric | G | I: double batch | J: damage reward |
|---|---:|---:|---:|
| Combo KO | 19.21% | 20.00% | 18.63% |
| Combo added damage | 14.83 | 15.15 | 15.40 |
| Combo frozen-defender KO | 21.44% | 22.40% | 20.74% |
| Combo learning-defender KO | 17.07% | 17.71% | 16.62% |
| Combo hold charge | 6.44% | 6.10% | 6.47% |
| Marth combo hold charge | 7.15% | 7.38% | 7.62% |
| Edgeguard KO | 28.66% | 30.82% | 29.25% |
| Edgeguard added damage | 10.01 | 10.59 | 10.29 |
| Edgeguard frozen-defender KO | 40.03% | 42.39% | 40.54% |
| Edgeguard learning-defender KO | 16.75% | 18.68% | 17.49% |

J recorded 30,683 combo KOs / 164,690 attempts, versus G's 31,139 / 162,074.
Its edgeguards produced 35,415 KOs / 121,064 attempts, versus G's
34,991 / 122,087. Compared with matching-batch G, damage increased by about
3.9% in combos and 2.8% in edgeguards. Combo KO decreased 0.58 percentage
points, while edgeguard KO increased 0.59 points. The latter improvement is
present in both defender splits. Online combo charging finished essentially
equal to G. These are each run's visited training distributions; the small
changes do not establish broad playing-strength gains. Shaped returns and
critic losses are not comparable targets after adding damage reward.

### J fixed-hold assessment

The single batched assessment ran at 22:01:38–22:02:25 UTC, after trainer exit,
with 320 attempts: five checkpoints × two facings × 32 trials. It took 47.26
seconds including preflight, loading, rollout, replay verification and analysis;
Discord pauses were zero. Every native observation and controller transition
replayed exactly, logits were finite, checkpoint hashes were unchanged and no
attempt reached a cap (last completed frame 329).

Each cell is initial-hold charges / whole-attempt KOs out of 32 toward-facing
trials. E/G are historical controls, not rerun.

| Checkpoint | E | G | I | J |
|---|---:|---:|---:|---:|
| 250 | 4 / 3 | 5 / 1 | 8 / 2 | 4 / 2 |
| 500 | 4 / 2 | 6 / 3 | 6 / 2 | 4 / 3 |
| 1k | 13 / 6 | 6 / 2 | 9 / 3 | 8 / 3 |
| 2k | 9 / 2 | 1 / 2 | 2 / 1 | 7 / 4 |
| 3k | 10 / 5 | 4 / 1 | 5 / 2 | 6 / 4 |

J's toward-facing any-charge counts were 5, 4, 10, 8 and 9. Away-facing
initial charges / KOs were 1/0, 0/5, 0/1, 0/2 and 0/1; any-charge counts
were 2, 0, 1, 0 and 0. Thus the orientation limitation remains.
At 3k, toward-facing outcomes were 4 KOs, 23 air escapes and 5 ground escapes;
away-facing outcomes were 1 KO, 24 air escapes and 7 ground escapes.

At J3k, three of the six initial-charge trials ended in KO; none of the three
late-only charge trials did, and one of 23 no-charge trials did. The three
charged KO trials hit with up-smash at frames 99, 111 and 161, after the initial
hold ended at 91, 82 and 160 respectively. The no-charge KO used up-tilt then
up-air. This is evidence of useful follow-up attacks, not reliable on-hold
synchronization: only 2/32 trials had an up-smash hit before/on initial hold exit.
Median hold exit was 81.5 frames; initial charge duration median was 22.5
frames (range 5–44). Fox's first attacks were 19 up-smashes, 7 up-airs,
5 up-tilts and 1 back-air. Marth threw forward only once.

J avoided the pronounced 2k probe dip seen in G/I and had a better 3k KO count,
but its initial-hold charging remained below E. With one training run per
condition and 32 trials per fixture/checkpoint, this supports a modest,
mixed benefit from damage reward, not a robust recovery of the target behavior.
I's larger batch likewise did not recover E's behavior, despite better pooled
KO outcomes. Neither experiment demonstrates broad doubles strength.

Small reports, metrics and provenance are retained locally under the ignored
task directory, including `J/audit.json`, `J/run_snapshot/`, `J/holds/behavior.json`,
`J/holds/rollouts/manifest.json`, `J/holds/rollouts/replay_verified.json` and
`comparison.json`. Large checkpoints and raw rollouts remain on training-host.
Both experiments stop here; human replay starts remain paused.
