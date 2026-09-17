# Small pretraining audit — September 9, 2026

Historical record: settings and status below are dated observations. For current operation, see the [experiment index](../experiment_journal.md) and [imitation training](../imitation_training.md).

Source audit against freshly fetched upstream refs: main `577965a7`,
imitation-dev `6835c891`, nash-merge `acb340ba`, ratings-embed `76116593`,
frameskip `89b2a17f`. Recommendations approved September 9; implementation and validation are recorded
in [the implementation report](small_pretraining_implementation.md). No baseline
pretraining run has been configured or launched.
Preprocessing remains independent and requires no further observation fields.

## Readiness findings

1. **JAX imitation is only partially integrated.** `jax/train_policy.py` calls
   `data.build_sources`, which does not exist locally, and expects
   `BatchWithMeta.batch.game`. Our loader returns `Batch.frames`. Its launch
   example also assigns settings absent from our dataclasses, such as
   `unroll_chunks`, `wds`, and `with_randall`. Repair the actual path and provide
   one working local launcher rather than copying upstream launch defaults.
2. **Multiprocess batches do not preserve recurrent lanes.**
   `DataSourceMP.__next__` concatenates arrival-order results and does not enforce
   its `seen_processes` set. A CPU probe with two one-lane workers and arrival
   order `(0,0), (0,1), (1,0), (1,1)` produced batches containing worker 0 twice,
   then worker 1 twice. Hidden state is retained by batch position. Require one
   next chunk per worker in stable worker order, including pending results;
   test chunk continuity, resets, uneven shard sizes, and worker failure.
3. **Do not select the current enhanced embedding.** Its `__call__` includes
   only `p0` and `p1`, omitting both opponents in our canonical doubles layout
   and the real opponent in canonical singles. Keep the existing simple
   embedding with four player slots, team/absence information, and supported
   item embedding. Adapting enhanced embeddings can be a later comparison.
4. **Animation configuration is not sufficient.** The earlier
   [readiness audit](../pretraining_readiness.md) found missing IL/native wiring.
   Newer upstream work improves that wiring, but still does not implement our
   four-player tech-and-ledge requirement.
5. **The actor win head exists but IL does not supervise it.** ReplayMeta
   currently drops winner information, and policy imitation loss trains only
   actions. Carry team-relative outcome and validity through the loader, then
   train the existing head from recurrent features in the same forward pass.
   Labels must follow perspective transformations and observation time, without
   entering policy inputs. Unknown outcomes retain action loss and mask BCE.

## Upstream port decisions

| Candidate | Decision |
| --- | --- |
| [Filtered actor observations recorded for the learner](https://github.com/vladfi1/slippi-ai/commit/4a3a28cd) | Adapt before IL/RL; actor, teacher, and learner must use their checkpoint-defined observation semantics. |
| [Wrong-player/precedence masking fix](https://github.com/vladfi1/slippi-ai/commit/b0fb3c54), [time-boundary fix](https://github.com/vladfi1/slippi-ai/commit/ebeee132) | Incorporate while implementing the common filter; do not transplant singles slot assumptions. |
| [BF16 imitation](https://github.com/vladfi1/slippi-ai/commit/05674249) | Adapt policy learner compute-dtype handling using our existing dtype utilities. Keep master weights, optimizer state, and sensitive reductions FP32. Benchmark locally on the server; upstream's commit-title speed claim is not our measurement. |
| [Flattened batches](https://github.com/vladfi1/slippi-ai/commit/379db9e6), [preallocated batches](https://github.com/vladfi1/slippi-ai/commit/ce36e72a), [MP map](https://github.com/vladfi1/slippi-ai/commit/f627c20d) | Useful selective follow-up if bounded end-to-end profiling shows data stalls. Preserve lane order and ownership across asynchronous prefetch/device copies. Avoid replacing the entire loader first. |
| LR decay, AdamW, prefetch, separate policy/value entrypoints | Already present in JAX source; integrate/test rather than claim a new port. |
| [Ratings and optional names](https://github.com/vladfi1/slippi-ai/commit/0f912b09) | Defer ratings: incomplete doubles/source coverage and an additional conditioning experiment. Retain existing name conditioning initially. |
| [Frameskip](https://github.com/vladfi1/slippi-ai/commit/89b2a17f) | Disabled. Nonzero-delay and batched native integration remain unresolved; see earlier audit. |
| WebDataset, custom controller representation, Nash/Q/epinet branches | Defer. They add storage, action-space, or objective changes unnecessary for this experiment. |

The newer masking implementation still does not update `prev_action` at the
end of its time-sequence filter. Test chunked versus uninterrupted filtering,
per-environment resets, and unmasked source-buffer ownership explicitly.
The user selected one simple rule: four physical frames of startup masking for
all tech/missed-tech and all ledge getup options, for every character. A
subsequent clarification adds post-miss ground getup choices as their own
four-frame group (stand, attack, and both rolls; both face orientations). Apply it
to teammate/opponent slots and their Nana, preserving self-state and controller
targets. A ledge jump's second animation state continues the same startup
window. Old checkpoints keep their unfiltered observation behavior.

## Baseline setup

**September 9 follow-up:** the subsequent user discussion approved the
[v22 configuration](imitation_v22.md), including cosine LR decay. It is now
configured and validated, but not launched. The deferral below records the
earlier code-integration boundary; it no longer blocks launcher setup.

### Earlier decision

The user explicitly requested finishing the code first, then discussing the
baseline composition/settings. When that work begins, copy
`scripts/imitation_doubles_v21.sh` and modify the copy. Use its defaults except
for explicitly agreed changes, including the smaller three-layer, 512-unit
network. Fox/Falco/Sheik/Marth is the tentative controlled-character pool;
teammates and opponents remain observable regardless of character.

The earlier batch-size, LR, character-balance-ratio, and Peach-roster proposals
are superseded by that instruction. They are not a configured experiment.
The code exposes masking, BF16 policy compute, and actor win supervision, but
this implementation task does not create the baseline launcher or pin its
remaining choices. Freeze its replay manifest/split when setting up that run.

## Experiments after IL

Avoid a full factorial sweep. Use a single initial checkpoint and fixed
matchup seeds, native build, rewards, mode mix, batch size, and update budget.
Express schedule milestones in collected environment frames and report wall
time/Discord pauses separately. Reuse equal evaluation budgets.

1. **LR/KL screen:** compare LR `1e-5` versus `3e-6`, crossed with teacher KL
   fixed at `1e-2` versus a common predetermined transition `1e-2` to `5e-3`.
   This four-arm screen separates the low-LR hypothesis from KL relaxation.
   Treat LR annealing as a follow-up to the fixed-LR screen. Fix win advantages
   at zero and other settings across these arms.
2. **Win-head screen:** at the selected LR/KL settings, compare auxiliary
   disabled, continued auxiliary learning with zero win-advantage weight, and
   continued auxiliary plus nonzero win advantages. The last arm changes only
   advantage contribution relative to the second. Choose its initial scale
   from measured shaped/win advantages and resulting KL, rather than guessing
   from raw reward magnitudes.
3. **Reward annealing:** only after the win objective contributes to policy
   improvement, compare fixed shaped rewards against one explicit annealing
   schedule. Do not simultaneously change damage, stocks, team-combo shaping,
   and terminal incentives. Pin the native last-two-stock implementation for
   every compared arm.

Judge completed-match strength alongside recovery success, team combos,
late-stock preservation, rare-option retention, and representative gameplay.
Log per-mode/per-character results so changes in matchup composition cannot
hide regressions. Repeat promising contrasts with another training seed before
choosing defaults for the larger model.

Before a long IL launch, require a real-dataset train/save/resume smoke and
native/Dolphin checkpoint loading checks, plus focused lane continuity,
masking, outcome alignment, and dtype tests. Benchmark only after correctness;
keep optimization bounded and begin training once those gates pass.
