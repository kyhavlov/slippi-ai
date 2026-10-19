# Experiment journal

Last recorded state: **October 18, 2026**. This is a navigation page, not a live
monitor. Run status and settings below describe the last saved observation.

## Current experiment

**V58 continuation from 16k** uses normal combo practice, 25% singles and 25%
doubles. The original annealed V58 is stopped and preserved. The continuation
retains separate ordinary/practice value targets and H3600; actor LR is 5e-6,
critic LR 1e-5, and teacher KL is .000625 after the verified 80k reduction.
The last control-only observation was 99,005 updates. See the
[V58 report](research/v58.md) for configuration, provenance and dated changes.

The completed 98k assessment retained 2,048 games: 74.4% wins against V49 72k,
42.8% against V55 74k, 59.2% against continuation 77k, and 52.1% against 90k.
The paired interval against 90k includes 50%; further improvement over 90k is
not established. These comparisons do not isolate the effects of KL or LR.
[Results, uncertainty and protocol](experiment_history/2026-10-18.md).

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
