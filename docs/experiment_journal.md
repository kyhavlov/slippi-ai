# Experiment journal

Started 2026-09-09. This is the maintained record of techniques, experiments,
results, and decisions. Initial entries were reconstructed from the linked
reports and discussion; they are not an exhaustive history of the project.
Dates below follow the reports, with UTC stated for precise run events.

Update an existing entry when a run progresses; add a dated follow-up when the
interpretation changes. For new work, record: **status and question; setup and
baseline; evidence and cost; user gameplay observations; decision and next
question**. Missing measurements or feedback should remain explicit. A proposed
experiment is not a launched experiment. Last-observed running status is dated,
not a promise of continuous monitoring between sessions.

Detailed `reports/triage/` artifacts are ignored, machine-local evidence and may
not exist in a fresh clone. The summaries here retain the important conclusions.
Server paths are identified where known; do not assume historical experimental
flags or archived launchers still work with current sources.

## Current position — last reviewed 2026-09-17 UTC

- The retained FP16 critic repair scales its loss by 1024 before backward computation
  and unscales gradients before Adam. Matched-update combo results support keeping it;
  full-game transfer and behavioral retention remain unassessed.
- The latest observed combo run is `iy53qkf0`: fresh v21 imitation, Fox/Sheik attackers,
  a frozen Sheik/Darkatma defender, 1,024 environments and 80-frame rollouts. Attacker
  nerfs are off, defender nerfs are on, LR is 1e-5 and teacher KL weight is .003.
  It resumed without step/time caps or a finite actor-KL stop. See
  [September 16](experiment_history/2026-09-16.md) for the repair and resume history and
  [September 17](experiment_history/2026-09-17.md) for the latest measured comparisons.
- The September 17 cleanup was approved to retain working infrastructure, archive the
  captured-punish training path and unused RL frame-based LR decay, and organize this
  history. These retirements are maintenance decisions, not proof that the hypotheses
  cannot work. Older curriculum results predate the critic scaling repair.
- Training, checkpoints, native simulator sources, the persistent league and its games
  are outside the cleanup's mutation scope. Historical frozen sources remain available.

## Dated history

Entries retain their original measurements, interpretations and corrections. Dates follow
the original headings; some entries explicitly use UTC. A historical “running” or
“proposed” status describes that observation, not the present state.

| Date | Topics |
| --- | --- |
| [2026-09-05](experiment_history/2026-09-05.md) | Replay curriculum and generated edgeguards |
| [2026-09-06](experiment_history/2026-09-06.md) | Prioritized replay buffer |
| [2026-09-07](experiment_history/2026-09-07.md) | Mixed modes, natural endgames, and rewards |
| [2026-09-08](experiment_history/2026-09-08.md) | Behavioral variety and gentler updates |
| [2026-09-09](experiment_history/2026-09-09.md) | Win heads, NVMe migration, preprocessing, and imitation v22 |
| [2026-09-10](experiment_history/2026-09-10.md) | Name sampling, optimizer comparisons, and experiment retirement |
| [2026-09-11](experiment_history/2026-09-11.md) | Captured punish curricula, throughput, and teammate-hit rewards |
| [2026-09-12](experiment_history/2026-09-12.md) | V46 checkpoint evaluations and teacher-KL annealing |
| [2026-09-13](experiment_history/2026-09-13.md) | V46/V47 comparisons and simulator versus Dolphin observations |
| [2026-09-14](experiment_history/2026-09-14.md) | V48 continuations and native controller nerfs |
| [2026-09-15](experiment_history/2026-09-15.md) | Fresh combo practice and SGU research |
| [2026-09-16](experiment_history/2026-09-16.md) | Combo variants, critic scaling repair, and uncapped continuation |
| [2026-09-17](experiment_history/2026-09-17.md) | Zero-percent grab comparisons, videos, UEV analysis, and repository cleanup |

## Maintaining this record

Add launches, configuration changes, results, stops and decisions to the relevant dated
page, with evidence paths, measured throughput/Discord pauses, limitations and the next
unresolved question. Update this index when the active direction changes. Preserve
superseded interpretations and negative results; link detailed machine-local artifacts.
Reading the index and relevant dated entries replaces reading one growing monolithic file.

Current references: [imitation training](imitation_training.md),
[combo practice](combo_practice.md), [controller nerfs](controller_nerfs.md),
[dynamic names](dynamic_character_names.md), [checkpoint league](checkpoint_league.md),
[win prediction](win_probability.md), and [retired experiments](archive/retired_experiments.md).

Research: [architecture comparisons](research/model_architecture_research.md),
[Spatial Gating Units](research/sgu_architecture_research.md), and
[Cody execution calibration](research/cody_execution_calibration.md).
