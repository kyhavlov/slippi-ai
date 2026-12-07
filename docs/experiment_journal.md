# Experiment journal

Last recorded state: **December 7, 2026**. This is a navigation page, not a live
monitor. Run status and settings below describe the last saved observation.

## Current experiment

**V58 continuation from 16k is stopped**, per the user on October 25. The user
stopped training manually; the subsequent Discordbot restoration did not restart
it. Its last recorded configuration uses normal combo practice, 25% singles and 25%
doubles. The original annealed V58 is stopped and preserved. The continuation
retains separate ordinary/practice value targets and H3600; actor LR is 5e-6,
critic LR 1e-5, and teacher KL was .00015625 after the requested immediate
halving at update 202,684. Adjacent ordinary metric rows verify .0003125 at
202,683 and .00015625 at 202,684. The prior 120k reduction was effective;
its exact boundary was not inspected in this check. See the
[V58 report](research/v58.md) for configuration, provenance and dated changes.

The completed 117k assessment retained 2,048 games: 68.8% wins against V49 72k,
47.5% against V55 74k, 56.6% against continuation 90k, and 52.3% against 98k.
There is an advantage over 90k, but no clear further gain over 98k; historical
opponent results moved in opposite directions, with essentially unchanged
average performance. These comparisons precede the scheduled 120k KL change.
[Results, uncertainty and protocol](research/v58.md#october-19-1905-pdt--117k-progression-assessment-completed).
No evaluation is queued.

## Imitation training

December 5–7, 2026. V23 established the Arrow training path. The indexed repack
preserved recording addresses and sampled batch contents. Shard verification
covered 142,673 files. Arrow loading and learner optimizations raised warm
throughput from 0.71–0.72 to about 4.7 updates/s. See
`reports/triage/v23-loader-20261205/` and
`reports/triage/v23-launch-review-20261205/` for the loader comparison and
resume checks. V24, V25 and V26 are stopped. Their run directories retain
launch configs, logs and checkpoints.

V27 launched fresh on December 7. Full synthetic games use Master Player, and
generated demo windows draw from the focal character's eligible tags, including
Master Player and the empty tag. The first 10 minutes of warm training ranged
from 4.72 to 4.79 updates/s with 8–10 ms data wait. The second rolling save
completed with finite policy and critic losses. W&B run `bh07k8n5` and
`experiments/jax/doubles_imitation_v27/` record the launch. The next gameplay
comparison is by character and tag against V24 and V26.

## Decisions and evidence

| Topic | Canonical record |
| --- | --- |
| Current V58 and its earlier annealed run | [V58](research/v58.md) |
| V57, fixed-KL controls and charge-retention diagnostics | [V57](research/v57.md) |
| V56 and its fixed-hold plateau | [V56](research/v56.md) |
| V55 win-only training and historical strength | [V55](research/v55_win_only_2026_09_30.md) |
| A–J team-practice experiments | [Research index](research/README.md) |
| Abandoned shared-critic K; implementation removed | [K](research/shared_critic_k_2026_10_08.md) |
| Separate-critic capacity and readiness checks | [Critic readiness](research/critic_readiness_2026_10_09.md) |
| Deferred combo replay proposal; no active replay learner | [Design and unresolved questions](research/combo_replay_design_2026_10_08.md) |
| All launches, corrections, negative results and operational history | [Dated history](experiment_history/README.md) |

Full-game strength and the user's coordination observations are separate
criteria. Online practice metrics, critic accuracy, entropy and KL do not by
themselves establish playing strength. Preserve failed experiments and dated
corrections; do not revive their settings from an old “running” entry.

## Implementation references

[Scenarios](sim_scenarios.md), [outcome semantics](scenario_outcomes.md),
[rewards](rewards.md), [combo practice](combo_practice.md),
[edgeguards](edgeguard_practice.md), [team saves](team_save_practice.md),
[dynamic names](dynamic_character_names.md), [controller nerfs](controller_nerfs.md),
[checkpoint league](checkpoint_league.md), and [win prediction](win_probability.md).

## Updating the record

Keep this page short. Update the current state only for material changes.
Put each experiment's detailed evidence in its canonical research report;
dated history should link to that evidence rather than duplicate it. Keep
unique operational decisions, artifact paths and corrections in dated history.
Raw logs, checkpoints and launch scripts remain in ignored artifact directories.
Recording a result does not authorize a new run or a change to training.
