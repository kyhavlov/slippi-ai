# A–D fixed Marth-hold probe — October 6, 2026

The user correctly distinguishes the conditional behavior we want from a global
charge rate with an unknown optimum. A–D had not previously been tested on the
historical fixed fixture. This probe supplies those measurements. Existing
initial-actor and V49 controls are reused, not rerun, as requested.

## Protocol

Eight checkpoints, 32 repetitions each of the original toward/away FD fixtures:
Peach held by Marth at 60%, Fox at the identical moderate distance. Same immutable
snapshots, frozen v21 Peach, character/name assignments, 21-frame delay, neutral
startup, controller nerfs, 900-frame cap and native combo-window ending. Both
Marth and Fox use the checkpoint being tested. All inference ran locally, with
four compatible checkpoint policies per GPU in one process. D training was not
changed. D's rolling checkpoint was snapshotted immutably at **862 updates**.

The existing behavior analysis is reused unchanged. A charged up-smash is an
up-smash containing at least two animation-plateau frames with A held and no
hitlag; the historical initial-hold count requires that the up-smash starts
before Marth first leaves catch/pummel states. This does not require a hit or
KO while the victim remains held. First attack can occur after initial hold
exit. KO is the outcome of the whole drill, not necessarily the charged attack.

All **512 new attempts replay exactly**, including controller transformations
and native observations. All logits are finite and checkpoint hashes unchanged.
No attempt hit the cap; all ended by frame 420. The rollout process took 68.69
seconds including loading and writing artifacts. Its named tmux session exited.
Different policy batching produces new sampling streams; reused historical
results are comparable protocol samples, not paired random trials.

## Toward-facing results

All entries have n=32. Historical rows are explicitly marked and were not rerun.

| Checkpoint | First attack up-smash | Charged up-smash initiated during hold | Any Marth throw | KO |
|---|---:|---:|---:|---:|
| A 1k | 23 | 2 | 1 | 2 |
| A 3k | 17 | 0 | 2 | 1 |
| B 1k | 21 | 8 | 3 | 1 |
| B 3k | 17 | 2 | 3 | 2 |
| C 1k | 24 | 6 | 0 | 4 |
| C 2k | 22 | 3 | 0 | 2 |
| C 3k | 19 | 2 | 1 | 1 |
| D 862 | 27 | 6 | 0 | 5 |
| Initial actor, historical | 22 | 4 | 5 | 0 |
| V55 3k, historical | 14 | 4 | 0 | 2 |
| V55 74k, historical | 3 | 0 | 32 | 8 |
| V49 72k, historical | 32 | 30 | 0 | 23 |

The earlier V49 progression probe also recorded **12/32 initial-hold charges
at both 1k and 3k**, with 3/32 and 6/32 KOs respectively. Thus comparison with
mature V49 is not the only available reference. That progression probe is a
separate retained sample; it is not pooled into these rows.

## Interpretation

None of the new endpoints demonstrates dependable charging in the target
position. A/B/C at 3k produce 0/32, 2/32 and 2/32 charges, despite improving
global combo KO metrics. B's online charging advantage therefore does not
establish acquisition of this specific punish. Its 1k fixture charge count
is higher (8/32), but falls to 2/32 at 3k. C likewise goes 6/32 → 3/32 → 2/32.
Those small samples do not establish precise differences between runs or the
cause of the decline. D is an early checkpoint and cannot be treated as a 3k
endpoint or a demonstrated winner.

Marth throws in only 0–3/32 toward-facing attempts in each new checkpoint.
Median initial holds are 67.5–81 frames. These policies still commonly choose
up-smash as Fox's first attack, but rarely execute the charged version in this
fixture. The failure is not simply late V55's nearly universal early throw.

C's exact 250–500-update online peak was not saved as a retained checkpoint;
1k is the earliest available new C test. This probe does not prove or refute
the critic-adaptation hypothesis. It does show why online aggregate charging
must remain a secondary diagnostic alongside the conditional fixed test.

## Away-facing control

Every new checkpoint has 0/32 initial-hold charges. KO counts for A1k/A3k,
B1k/B3k, C1k/C2k/C3k and D862 are 1/4, 1/1, 3/4/1 and 1. Down throw remains
the dominant Marth choice, consistent with the orientation-dependent behavior
in the earlier fixture studies. No away-facing ranking is inferred from these
small samples.

## Artifacts

`reports/triage/team_combo_fixed_hold_20261006/` contains the checkpoint plan and
hashes, rollout/verification scripts and logs, `behavior.json`, comparison
CSV/JSON, `audit.json`, and raw observations/actions/logits with exact replay
verification. Checkpoints copied from training-host and B's verified local archive
are retained. The original controls are in
`reports/triage/v55_hold_dynamics_20261006/behavior.json`; V49's age-matched
history is in [the V49 progression report](v49_hold_dynamics_2026_10_06.md).
