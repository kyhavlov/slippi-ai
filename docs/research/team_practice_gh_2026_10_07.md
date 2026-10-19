# G/H: mixed team practice and stronger teacher KL

**Completed October 7, 2026.** Both runs accepted 3,000 actor and critic updates,
and all 640 deferred fixed-hold trials passed exact native/controller replay.
The queue finished at 18:45:56 UTC (11:45 PDT) and exited. All ten checkpoints
are retained. No training extension was launched.

## Findings

**G learned better edgeguard conversion on its training distribution, but its
fixed Marth-hold performance was weak at 3k.** It did not reproduce E's hold
acquisition within the same number of updates. G also receives half as much
combo practice per update, so this does not isolate destructive interference
from slower acquisition. Its aggregate combo results are close to E when
comparing similar allocated combo exposure.

**H produced the intended more conservative training dynamics.** Its final
measured update KL is about 25% lower than E's, and teacher divergence about
39% lower. Aggregate combo progress is somewhat slower. Its final fixed-hold
KO count matches E's small sample; the experiment does not show a reliable
hold-skill advantage from doubling teacher KL. Qualitative gameplay and macro
decision quality have not been assessed by this task.

### Final online outcomes

These are attempt-weighted outcomes in each run's 2,500–3,000 logged-update
window, on each run's own visited states. They are not fixed-probe success rates.

| Metric | E control, KL .01 | G mixed practice, KL .01 | H original mix, KL .02 |
|---|---:|---:|---:|
| Combo attempts | 323,821 | 162,074 | 328,338 |
| Combo KOs | 70,738 | 31,139 | 68,798 |
| **Combo KO rate** | **21.84%** | **19.21%** | **20.95%** |
| **Combo added damage** | **16.25** | **14.83** | **15.26** |
| Frozen-defender combo KO | 24.38% | 21.44% | 23.23% |
| Learning-defender combo KO | 19.46% | 17.07% | 18.80% |
| Online combo-hold charge rate | 11.26% | 6.44% | 10.96% |
| Online Marth-hold charge rate | 12.06% | 7.15% | 12.96% |
| Measured update KL | 7.53e-6 | 7.57e-6 | 5.63e-6 |
| Teacher divergence | .05016 | .04795 | .03082 |

G's **edgeguard KO rate rose from 21.28% to 28.66%**, and added damage from
6.01 to 10.01, comparing the first 250 updates with the final 500. Frozen-defender
edgeguard KO increased from 28.65% to **40.03%**; learning-defender KO went from
13.65% to 16.75%. The final edgeguard window contains 34,991 KOs in 122,087
attempts. E and H did not train on edgeguards, so no equivalent online result
exists for them. These data do not substitute for a common-state edgeguard
comparison against E/H.

At equal allocated combo exposure, compare G's 2,500–3,000 window with E's
1,250–1,500 window: **19.21% KO / 14.83 damage** versus **19.67% / 15.05**.
Both endpoints have allocated 138.24 million combo environment frames. This
largely narrows the aggregate gap, but does not match total optimizer updates,
doubles exposure, edgeguard experience or visited states. Interval logs also
straddle window boundaries. See `exposure_comparison.json` for exact counts.

### Fixed Marth-hold results

Same immutable FD Peach-at-60% fixtures, frozen original defender, controller
execution, 21-frame delay and native attempt ending as the earlier E/F studies.
Each entry below is **initial-hold charges / KOs out of 32 toward-facing trials**.
E controls are reused; G/H are newly assessed.

| Checkpoint | E | G mixed practice | H stronger KL |
|---|---:|---:|---:|
| 250 | 4 / 3 | 5 / 1 | 9 / 2 |
| 500 | 4 / 2 | 6 / 3 | 8 / 4 |
| 1k | 13 / 6 | 6 / 2 | 6 / 4 |
| 2k | 9 / 2 | 1 / 2 | 3 / 0 |
| **3k** | **10 / 5** | **4 / 1** | **8 / 5** |

The endpoint distinction between charging during the initial hold and charging
anywhere in the attempt is:

| 3k checkpoint | Initial-hold charge | Any charge | KO | Added damage |
|---|---:|---:|---:|---:|
| E | 10/32 | 11/32 | 5/32 | 13.90 |
| G | 4/32 | 5/32 | 1/32 | 11.57 |
| H | 8/32 | 10/32 | 5/32 | 13.54 |

G's weaker initial-hold metric is not mostly charging shifted later: charging
anywhere is also uncommon in this sample. All of G3k's one KO and H3k's five
KOs occurred in the initial-hold-charge group. G3k's one late-only-charge attempt
and 27 entirely charge-free attempts produced no KOs; H3k's two late-only and
22 charge-free attempts also produced no KOs.

Marth is not universally throwing early: at G3k the median hold is 80 frames,
with only one forward throw; H3k's median is 74 frames, with one down throw.
G3k Fox first attacks are up-smash in 18/32 and up-air in 12/32; its charged
initial-hold smashes have a median 22.5 charging frames. H3k first attacks are
up-smash in 18/32, up-tilt in 6/32 and up-air in 5/32; median charge is 26 frames.
These traces describe the sampled behavior, not a demonstrated optimal choice.

Away-facing initial-hold charging remains rare. At 3k it is 0/32 for both G/H,
with 2/32 and 1/32 KOs respectively. Full early/away results and action traces
remain in `holds/behavior.json`.

Each checkpoint/facing has only 32 stochastic trials. Historical controls were
sampled in separate batches. The 2k dips and later recovery argue against treating
one snapshot as a precise skill estimate. E/F's clearer acquisition appeared
around 5k–7k, beyond these experiments' authorized 3k endpoints. No new run or
continuation is implied by these findings.

## Metric cleanup

The primary chart names are:

- `combo_practice.all.ko_rate` and `combo_practice.all.added_damage`.
- `edgeguard_practice.all.ko_rate` and `edgeguard_practice.all.added_damage`.

Both pool actual completed attempts across scenario groups and retain compact
learning/frozen-defender splits, counts, duration and KO timing. Removed logged
copies include per-scenario practice curves, character/percent fragments,
cumulative practice summaries, and duplicate cumulative/rollout hold counters.
Detailed raw attempts and interval summaries remain on disk for targeted analysis.

| Final observed metric-name union | Previous logger on same data | New logger | Removed | Added |
|---|---:|---:|---:|---:|
| G | 8,223 | 665 | 7,583 | 25 |
| H | 5,243 | 506 | 4,737 | 0 |
| **Union across both runs** | **8,223** | **665** | **7,583** | **25** |

This is a **net reduction of 7,558 unique logged training metric names**, about
92%. Counts compare actual observed schemas under the new logger with the old
logger applied to the same curriculum/data; historical W&B runs were not edited.
`metric_key_audit.json` retains the exact names, and the live audit required
removals to exceed additions throughout training. Run metadata and local raw
attempt fields are distinct from W&B training metrics.

## Configuration and validation

| Setting | E control | G | H |
|---|---|---|---|
| Initial actor/critic | Accepted E seed | Exact same seed | Exact same seed |
| Doubles environments | 1,152 | 1,152 | 1,152 |
| Combo self/frozen | 576 / 576 | 288 / 288 | 576 / 576 |
| 2v1 edgeguard self/frozen | 0 / 0 | 288 / 288 | 0 / 0 |
| Base teacher KL | .01 | .01 | .02 |
| Simulator worker size | 64 | 32 | 64 |
| Trained perspectives | 7,488 | 7,488 | 7,488 |
| Learner microbatches | 3 × 2,496 | Same | Same |

Both use fresh Adam, actor/critic LR 1e-5, 120-second reward half-life, existing
character KL multipliers, 80-frame rollouts, controller nerfs, names, stock
conventions and the same five stages excluding Fountain. G uses the existing
mixed launch/fall/throw 2v1 team-edgeguard sampler and eight-character pools.
Its smaller simulator worker size makes the exact 288-lane groups possible
without changing the learner batch.

G extends the existing +1 immediate practice KO credit and critic-only context
to edgeguards. Separate ordinary/bonus value targets, ordinary continuation at
artificial cutoffs and additive terminal ±5 rewards are retained. The actor
gets no new observation. Legacy saved `combo_context` names are preserved;
the existing correction is enabled for both practice types. Both runs use E's
accepted 256-update calibrated critic; no new warmup or F-trained actor was used.
G's initial edgeguard critic adaptation is therefore part of the curriculum test.

Nineteen focused tests passed, including real edgeguard rollout aggregation,
exact native/controller replay, reward separation, cutoff continuation and
critic-only gradients. Separate full-size startup checks passed G16/H3 updates;
production then restarted fresh from the immutable seed. Production initial,
numbered and final verification confirmed finite states, unchanged teachers,
correct KL/discount, and exactly 3,000 actor/critic updates with zero rejections.

Only two core runtime files and their two tests differ from E's pinned source:
`slippi_ai/jax/rl/run_lib.py`, `slippi_ai/sim_env/jax_rollout.py`,
`tests/combo_value_context_test.py`, and `tests/edgeguard_test.py`.
A 306-file SHA-256 source manifest is retained. The first queue attempt had a
stdlib-module naming collision before production imports/updates; renaming the
orchestrator to `manage_runs.py` fixed it. Failure evidence is retained, and no
trained state was discarded or silently reset.

## Completion and artifacts

G completed at 14:55:03 UTC; H completed at 18:44:09 UTC. Guarded production
wall times were **4h 00m 16s** and **3h 49m 06s**, including startup and saves,
with **zero Discord pause time**. End-to-end throughput was approximately
38.36k and 40.23k physical environment frames/s. Recent final-window update
times were 4.64s and 4.43s.

The queue ran the ten-model hold assessment only after both trainers exited,
in one inference process on GPU 0. All 640 attempts replayed exactly, with
finite logits, unchanged checkpoint hashes, no frame caps, and all attempts
ending by frame 296. Rollout/loading/output took 78.64s; the whole guarded
assessment including preflight/replay/analysis took 92.07s, with zero pauses.
The queue and its tmux session exited; only Discordbot remained. The monitor
is now paused; all authorized training and assessment work is complete.

- G: W&B n3n5fz3r (W&B `n3n5fz3r`).
- H: W&B g8nyrcoi (W&B `g8nyrcoi`).
- Task artifacts: `reports/triage/team_practice_gh_20261007/` on local/server.
- Final comparisons: `comparison.json`, `exposure_comparison.json`, `audit.json`.
- Checkpoints: `checkpoint_inventory.json`, all ten 250/500/1k/2k/3k models retained.
- Fixed assessment: `holds/behavior.json`, `holds/preflight.json`,
  `holds/rollouts/manifest.json`, `holds/rollouts/replay_verified.json`.
- Training evidence: `G/` and `H/` completion/priority records; local `run_snapshot/`
  copies contain small logs and verification metadata. Large model weights and
  raw rollout arrays remain on training-host.
- Dated preparation/progress narrative: `progress_report.md` in the task directory.

Server experiments are `/mnt/nvme-data/slippi-ai/experiments/jax/rl/rl_team_practice_G_2304x80_20261007`
and the corresponding `..._H_...` directory. The separately owned macro evaluator
and qualitative gameplay review remain pending; these checkpoints are ready for them.
