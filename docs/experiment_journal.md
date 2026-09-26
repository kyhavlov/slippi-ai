# Experiment journal

Started 2026-09-09. This index records the current direction and links the dated
measurements, decisions and corrections. Initial entries were reconstructed from
reports and discussion; they are not an exhaustive project history. Dates follow
the original records, with UTC stated for precise run events. A dated “running”
status is a last observation, not a promise of continuous monitoring.

## Current position — reviewed 2026-09-26 UTC

**V53 is the active policy experiment**, `rl_v53_horizon60_3584x80`, W&B
`lp09j8kg` (W&B `lp09j8kg`), in
`rl-v53` on training-host. It starts from the v21 imitation actor and accepted
4k-update critic, with fresh optimizers: LR 1e-5, teacher KL .005, 60-second
reward half-life, raw advantages, terminal ±5, fixed stock rewards (1 singles,
.5 teams), singles-only approach and the 10-damage teammate-help credit.
Extra handoff reward is off. It uses 3,584 × 80 environments, four 2,560-row
microbatches, all input nerfs and the 17 approved character/name pairs.
The mix is 896 singles, 1,408 combo drills (704 frozen defenders), 192 regular
2v1 and 1,088 doubles. See the [warmup and launch](experiment_history/2026-09-26.md).

The first process failed during update 5,025 after nonfinite policy gradients
contaminated Adam. The approved dynamic FP16 guard now preserves policy/Adam
on rejected gradients and records the first failure. Resume from finite update
5,003 used 128 rollout warmup steps; the September 26 recovery check reached
5,563 with finite metrics and zero rejections. All 777 saved arrays restore
exactly, while environments, random streams, recurrent state and reporting
counters restart. Later training continued during the completed 6,743-checkpoint
league evaluation. The five-minute crash monitor reports actionable changes;
these dated observations are not a fresh process-health check. See the
[guard and resume](experiment_history/2026-09-26.md#v53-guard-validated-and-resume-launched)
and [recovery audit](experiment_history/2026-09-26.md#v53-resume-recovery-audit).

**Latest completed V53 strength check:** its 6,743-update checkpoint wins
803–221 (78.42%) against V51 pre-horizon 10,395, loses 243–780–1 (23.73%)
to V52 65k, and loses 248–775–1 (24.22%) to V49 72k. Each comparison has
1,024 full doubles games on the corrected simulator. V53 is ahead of early
V51 and below the mature references; this does not isolate reward effects
or compare equal training experience. See the
[completed evaluation](experiment_history/2026-09-26.md#v53-first-historical-league-evaluation--completed).
V52 stopped at 67,483 logged updates on September 25; its history and checkpoints
remain preserved. Earlier runs and architecture retirements are in the dated pages.

**Discordbot:** the approved default remains `rl_doubles_d21_v6_72k`; v7 26k
is available. The September 24 UTC corrections restore that default and give
v7 26k and both v6 models Dragunov-first Puff choices, with Darkatma second.
Full observations and FP16 JAX inference were deployed September 21. See the
[model/default corrections](experiment_history/2026-09-23.md#discordbot-default-restored-to-v6-72k),
[playstyle preferences](experiment_history/2026-09-23.md#discordbot-jigglypuff-playstyle-preferences)
and [inference deployment](experiment_history/2026-09-21.md#discordbot-full-observations-and-fp16-inference).

## Evaluation protocol and open questions

Use the persistent [checkpoint league](checkpoint_league.md), immutable
checkpoints and fresh games under a shared profile. Current historical comparisons
use 17 trained character/name pairs, saved 21-frame delay and controller nerfs,
four stocks, eight-minute cap, five team stages and paired side/layout assignments.
Run the authorized local league on the workstation's 4090s; server workloads
retain Discord priority. Keep completed games and compare ratings only within
compatible profiles. The corrected September 25 profile is `8765fc4fcfeedad9`;
older results predate simulator parity/stock-stealing fixes and remain historical.
The latest bank audit records 62 checkpoints and 94,464 games, including 5,120
in that corrected profile. See the [protocol and audit](experiment_history/2026-09-26.md#v53-first-historical-league-evaluation--completed).

- Does subsequent V53 training close the gap to V52 65k and V49 72k under the
  same protocol? No recurring V53 league schedule was added by the first check.
- V53 deals more combo damage but converts fewer high-percent KOs than V51.
  Damage relative to the direct defender-KO reward increased eightfold; this
  is a candidate explanation, not isolated causality. See the
  [matched-update analysis](experiment_history/2026-09-26.md#v53-combo-damage-and-ko-divergence).
- Does post-resume entropy and longer-term learning remain consistent? Most
  recent numerical measures recovered, but no uninterrupted control exists.
  The rare gradient trigger remains unresolved.
- Human gameplay variety, useful-option retention and longer-horizon teamwork
  remain unassessed. Drill KO rate, teacher KL and bootstrapped critic UEV do
  not establish full-game strength or completed-return calibration.

## Dated history

Entries preserve original measurements, interpretations, negative results and
superseding corrections. Historical “proposed” or “running” statuses describe
those observations. Detailed `reports/triage/` artifacts are ignored, machine-local
evidence and may be absent in a fresh clone; dated summaries retain the conclusions.
Historical flags and archived launchers may not work with current sources.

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
| [2026-09-18](experiment_history/2026-09-18.md) | SGU retirement, all-character combo launch, and early matchup standings |
| [2026-09-19](experiment_history/2026-09-19.md) | V49 recovery, teacher KL, team-stage restriction, and combo progress |
| [2026-09-20](experiment_history/2026-09-20.md) | V49 31k/44k comparisons and Discordbot v6 50k deployment |
| [2026-09-21](experiment_history/2026-09-21.md) | V49 60k, damage annealing, escape bootstrap, nonfinite diagnostics, and Dolphin observations |
| [2026-09-22](experiment_history/2026-09-22.md) | V49 72k/85k, bot default, V50/V51 terminal rewards, live controls, and KO cuts |
| [2026-09-23](experiment_history/2026-09-23.md) | V51/V52 horizon transitions, critic calibration, evaluations, reward changes, and bot preferences |
| [2026-09-24](experiment_history/2026-09-24.md) | Directed exploration proposal, MSL cleanup, and V52 40k/47k evaluations |
| [2026-09-25](experiment_history/2026-09-25.md) | Dolphin parity, stock stealing, and corrected V52 59k/65k evaluations |
| [2026-09-26](experiment_history/2026-09-26.md) | V53 critic warmup, policy launch, numerical guard/resume, combo tradeoff, historical league, and source cleanup |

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
