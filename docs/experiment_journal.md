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

## Current position — last reviewed 2026-09-18 UTC

- At the user's request, architecture work is stopped and its discarded code
  is [archived](archive/retired_experiments.md). The
  [SGU plus residual FFN run](research/sgu_ffn_test_2026_09_18.md) stopped at
  01:37:46 UTC, after the last logged update 6,962; the intended 100k comparison
  and its final evaluations were not completed. Its scheduled follow-up is
  paused. Source/checkpoints/logs and research notes are preserved. Maintained
  code returns to the existing LSTM/IL/RL baseline; 23 unit tests pass. The
  user chooses returning to RL over more architecture or LSTM precision trials;
  no new RL run is launched by this cleanup.

- The claimant's [new code and qualification](research/keith_sgu_review_2026_09_18.md)
  materially narrow the external evidence: his SGU includes tiny attention and
  a SwiGLU FFN, his optimized LSTM wins reported large-batch serving latency,
  and his FP32 LSTM comparison is unfinished. Our current pure cgMLP experiment
  is distinct. Our BF16 recurrent carry makes precision worth testing, but its
  accuracy impact is unmeasured. No new precision/hybrid run is launched.

- The September 18 [SGU fidelity review](research/sgu_fidelity_review_2026_09_18.md)
  distinguishes the original frontend design flaw, the revised implementation's
  covered correctness, and remaining architecture/evaluation gaps. It is read-only;
  no training or GPU evaluation was restarted.

- At 23:55 UTC the user rejects the architecture search's 2–3% gains as far
  below the requested step change. The agent's self-imposed 3% threshold was
  inappropriate. The marginal Hawk 100k run `jms48hek` is stopped at 23:55:58
  UTC; no architecture GPU workload remains. Prior small gains are negative
  results against the intended goal. Further work must target a large structural
  improvement under the fixed recipe, rather than extend marginal candidates.
- The archived broader architecture search held batch size and all training
  hyperparameters fixed, using existing LSTM baselines. The first MinGRU variant
  reached cached speed parity but finished its 5k screen 1.514% worse in action
  NLL and slower in the live loop; it was stopped. A smaller Transformer also
  missed the 5k loss target (+4.508%) and stopped. Hawk improves 5k NLL by
  1.44%, with a 1.73% gain on an independent larger cohort, still below target.
  Wider LSTM and SwiGLU variants finish only 0.44% and 0.28% better at 5k.
  Combined Hawk actor/critic variants miss the speed target; a Griffin hybrid
  and wider two-layer Hawk finish only 1.09% and 0.99% lower at 5k.
  A fused recurrence cuts Hawk's cached complete update to 106.76 ms.
  The Mamba-2 port misses speed; context-conditioned opponent pooling does not
  improve the 5k result beyond ordinary Hawk. Joint character/action embeddings
  finish 1.49% lower at 5k; a wider action head on a two-layer LSTM
  gains only 0.69%. Character-routed final-block experts pass GPU correctness;
  direct grouped kernels reach 109.33 ms cached with 18.96M actor parameters,
  but their 5k gain is only 1.58%. Component-specific action projections improve
  the 5k gain to 1.87%, with 2.14% on the independent larger cohort and passing
  checkpoint/live-inference checks; smaller Mamba-2 finishes 0.46% worse than
  LSTM. Causal convolution reaches cached speed parity with 23% more actor
  parameters but finishes 2.52% worse at 5k and stops. Component-head Hawk's
  sustained update averages 1.0% slower than LSTM, with effectively unchanged
  critic error. Plain Hawk with the equivalent fused recurrence passes restore/
  streaming checks, confirms its 1.73% loss gain and reaches sustained speed
  parity (118.46 versus 118.60 ms). Fresh original-recipe 100k run `jms48hek`
  starts at 23:45 UTC and stops at 23:55 UTC following the correction above.
  Persistence remains unproven. See the
  [comparison contract and current results](research/architecture_search_2026_09_17.md).
- The retained FP16 critic repair scales its loss by 1024 before backward computation
  and unscales gradients before Adam. Matched-update combo results support keeping it;
  full-game transfer and behavioral retention remain unassessed.
- The completed combo run `iy53qkf0` was stopped at 10:55:05 UTC on September 17
  after an atomic checkpoint, retained for future comparison. Its setup was fresh
  v21 imitation, Fox/Sheik attackers,
  a frozen Sheik/Darkatma defender, 1,024 environments and 80-frame rollouts. Attacker
  nerfs are off, defender nerfs are on, LR is 1e-5 and teacher KL weight is .003.
  Its final continuation had no step/time caps or finite actor-KL stop. See
  [September 16](experiment_history/2026-09-16.md) for the repair and resume history and
  [September 17](experiment_history/2026-09-17.md) for the latest measured comparisons.
- SGU v23 uses the user-selected 128-wide player summary and the reviewed
  [architecture](research/sgu_v23_architecture.md). Fresh imitation run
  `9mpfai14` started on training-host at 12:13:50 UTC through the Discord guard.
  CPU/GPU correctness checks passed. The final learner benchmark is 151.4 ms
  per update versus v22's 107.9 ms; the speed hypothesis was not supported.
  Microbatching reduces activation memory while preserving the 1,024-example
  batch. At 30k updates (13:45 UTC), held-out action NLL is 0.9765 versus
  v22's 0.9490 at the same update; the roughly 3% gap has persisted since 5k.
  v23 was stopped at the user's request at 15:11 UTC; its last checkpoint and
  logs are retained. Strength and behavioral retention remain unassessed. Follow-up audit found weak initial
  opponent information paths in the added self-only player encoder and a temporal
  kernel worth benchmarking. Later measurements retained dense mixing because it
  beat the convolution alternatives. A clean SGU comparison retains v22's frontend;
  see the September 17 audit before choosing the next variant. The
  [revised SGU design](research/sgu_revised_design.md) is now implemented with
  28 CPU and 22 GPU checks passing. Its best complete update is 116.2 ms versus
  the fresh LSTM's 109.1 ms at B1024, with lower live memory under its selected
  microbatch schedule. The completed 5,000-update comparison gives held-out NLL
  1.18497 for LSTM, 1.20248 for shared SGU and 1.18532 for per-channel SGU.
  The early SGU advantage did not persist: shared filters are worse and
  per-channel filters effectively tie while costing more compute. This screen
  does not support replacing LSTM. Final end-to-end updates take 117.4 / 124.6 /
  155.7 ms, and packed B1024 inference takes 2.48 / 3.91 / 3.98 ms, respectively.
  Correctness, trained streaming consistency, finite-prefix precision checks and
  checkpoint resume pass. No replacement long run has been launched.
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
| [2026-09-17](experiment_history/2026-09-17.md) | Zero-percent grab comparisons, videos, UEV analysis, repository cleanup, and SGU v23 launch |
| [2026-09-18](experiment_history/2026-09-18.md) | SGU fidelity review following the architecture-search stop |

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
Related implementation review: [HAL status and training speed, September 17](research/hal_status_2026_09_17.md).
