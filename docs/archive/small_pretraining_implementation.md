# Small pretraining code integration — September 9, 2026

Historical record: settings and status below are dated observations. For current operation, see the [experiment index](../experiment_journal.md) and [imitation training](../imitation_training.md).

The approved changes from [the upstream audit](small_pretraining_audit.md) are
implemented. The subsequent baseline discussion produced the
[v22 launcher and settings](imitation_v22.md), copied from v21. No baseline
training run has been launched.

## Loader and imitation entrypoints

- Multiprocess workers now own fixed recurrent batch lanes. The parent takes
  exactly one next chunk from each worker, in worker order, including uneven
  shard sizes. Each worker has a bounded result queue; faster workers cannot
  replace slower workers' lanes or accumulate an unbounded pending stash.
- Workers use `spawn` so they do not fork an initialized JAX runtime. Worker
  exits are reported instead of hanging. Prefetch propagates source errors and
  closes blocked/full queues without leaving worker processes running.
- JAX consumes the actual `Batch.frames` representation. `data.build_sources`
  constructs both splits with the existing whole-replay partitioning and
  character/mode sampling. It preserves name maps on restore and supports the
  same normalized name whitelist/aliases as TensorFlow.
- Policy-only and policy-plus-critic training now share one loop. The separate
  critic uses its own `seed + 1` RNG, so optional actor-head initialization does
  not change its initial weights. Standalone
  critic training also uses the corrected loader contract. Evaluation selects
  the imitated player's name/character from `ReplayInfo`, including canonical
  singles slots, rather than assuming metadata `p0` is the controlled player.
- Removed startup/post-restore training updates that were missing from the
  counters. Restore occurs before data prefetch starts. Step caps apply before
  an update; final and periodic saves use atomic replacement. `latest.pkl`
  contains the latest state, while policy training saves improvements separately
  to `best.pkl`, selected by action NLL.
- Resume restores weights, optimizer state, counters, name map, and observation
  semantics. Replay streams and recurrent states restart at replay boundaries;
  this is not an exact replay-cursor continuation. The saved epoch is retained
  as a reporting offset.
- Removed imitation's unconditional claim on all GPU memory. Launchers still
  need the Discord-priority wrapper and disabled JAX preallocation.
- Fixed CLI generation to preserve nested dataclass factory defaults and parse
  typed sequences; JAX item type is exposed as an enum flag. This restores the
  generic imitation command-line entrypoint, including item MLP options.
- Repaired stale fields in the existing JAX imitation example. Four-player
  enhanced embeddings now raise a clear error because that implementation only
  consumes two slots. The supported four-player simple embedding remains intact.

## Observation semantics

`ObservationConfig.version=1` identifies the newly implemented behavior. An old
checkpoint without this observation version stays unfiltered, even if it saved
an upstream `animation.mask=True` flag that this fork never applied.

For every character, the first four observed physical frames of each of these
options share a category-specific action ID:

- Tech/missed-tech: neutral, forward, backward, wall, wall jump, ceiling, missed
  tech face up, and missed tech face down → neutral-tech ID.
- Ground getup after a missed tech: stand, attack, forward roll, and backward
  roll, for both face-up and face-down states → neutral-getup ID (`194`). This
  is a separate group and starts its own four-frame window when the option
  begins; lying-down states are unchanged.
- Ledge: regular getup, attack, roll, and jump, including both percent variants
  and both jump phases → quick-getup ID.

The filter transforms `p1`, `p2`, `p3`, and their present Nana. Self-state and
controller targets are unchanged. Missing/eliminated players remain absent.
Only action-ID leaves change; source observations are not mutated. Ledge jump
phase two continues phase one's startup count instead of starting another four
frames. The counter advances in physical observation frames, including hitlag;
there is no character timing table or action-frame dependency.

Replay filtering runs once over the complete perspective-transformed replay
before overlapping chunks are taken. Live TF/JAX delayed agents, batched and
threaded inference, asynchronous TF inference, and Discord's model host use the
same filter. Discord stores animation history per policy session, independently
of shared model weights and warmup.

Native and Dolphin rollout recorders retain the actor's filtered observations.
Their final overlap observation previews the filter without advancing its
history, so the next rollout does not count it twice. JAX RL rejects actor/teacher
observation-config mismatches instead of computing teacher KL on incompatible
inputs. Frameskip remains unsupported beyond ordinary per-frame operation.

## Actor win head and BF16

The existing optional actor head now receives IL supervision in the same
recurrent forward pass as the action head. Enable it with
`config.policy.win_probability=True`. Defaults are auxiliary weight 1 and trunk
gradient scale 0, configurable through `config.learner.win_loss_weight` and
`config.learner.win_trunk_gradient_scale`.

Replay outcomes follow the controlled player's team and survive opponent
permutations. Singles winners use original metadata player indices; doubles
winners use team colors. Unknown results are `-1` and contribute no auxiliary
loss; their action targets remain usable. Labels live outside `StateAction` and
align to observation time, not the delayed action index. The auxiliary loss is
averaged over all supervised frames with unknown terms zeroed; coverage is
reported separately.

`train_win`/`eval_win` report known/total frames, coverage, BCE, and Brier scores
over resolved labels, globally and by mode, character, and replay-time phase
(first minute, minutes 1–3, and after minute 3). Empty resolved groups have no
BCE/Brier estimate. These are frame-weighted forecast diagnostics, not measured
playing strength or independent-match counts.

`config.learner.bf16=True` enables BF16 policy compute through both ordinary JIT
and shard-map training. Master parameters, optimizer state, probability/loss
reductions, and the separate shaped critic remain FP32. FP32 is still the
configuration default. A small existing bug discovered during live loading was
also fixed: the independent controller head now draws PRNG keys from its NNX
stream before sampling controller components.

## Validation

**The initial integration passed 67 focused unit tests**, with no test skips
added. The subsequent missed-tech getup correction passed seven focused
masking/rollout tests, including explicit coverage of all eight getup IDs.
Coverage includes real spawned loader workers, uneven lanes,
overlap/reset continuity, worker failure, prefetch cleanup, all 26 masked action
states, scalar/batched/chunked filtering, source ownership, Nana/absence,
checkpoint versions, outcome alignment, detached trunk gradients, conditional
win metrics, BF16 JIT/shard-map, critic delay alignment, checkpoint/optimizer
round trips, live agent batching, and Discord session isolation.

Native rollout tests compare the actor's actual filtered action IDs with the
recorded learner trajectory across consecutive rollouts in singles and doubles.
The sharded critic now trims the policy-delay tail exactly like the ordinary
path; otherwise its recurrent state would advance beyond the next chunk start.

On training-host, using `.venv`, the pinned native reward build, an isolated source
snapshot, and the Discord-priority wrapper:

- A GPU integration check used 16 real replays from the completed fresh dataset,
  BF16 policy / FP32 critic, two loader processes plus prefetch, and name
  whitelisting. It saved at two counted updates, resumed to three, and proved a
  subsequent resume at the same cap made no parameter/optimizer change. Both
  optimizer counters matched 3. Auto-backend FP16 batched live loading passed.
  A separate GPU check also passed implicit resume from fresh CLI defaults with
  a whitelist-derived name width, preserving the saved state exactly.
  Total run time including startup/compilation: 50.06 seconds; Discord pauses: 0.
- Standalone critic training saved after two counted updates and passed exact
  zero-update resume. Native and TF checkpoint-loading regressions also pass.

The command-line parser was checked with BF16, actor win supervision, item MLP,
MLP sizes, loader count, and name-whitelist overrides. The final local suite ran
in `.linuxvenv` with GPU visibility disabled, `JAX_PLATFORMS=cpu`, and the matching
native `python-release` library. The result log is
`reports/triage/small_pretraining_20260909/unit_tests.log`.

The first server attempt exposed launch-environment selection issues: the
editable simulator package pointed at the alternate checkout, and inherited
`LD_LIBRARY_PATH` interfered with bundled CUDA libraries. Validation used the
intended decomp checkout/library, cleared that override, and required
`JAX_PLATFORMS=cuda`. No dependencies, production models, or Discord process were
replaced. Local native tests use the matching `python-release` library and
`MSL_DATA_DIR`; the default local debug library was stale.

## Bounded performance decision

The GPU probe used a 512×3 LSTM/FF2 policy, autoregressive controller head,
item MLP, win auxiliary, delay 21, batch 128, and 80 supervised frames per
chunk. It ran two warmup updates and 256 measured updates per configuration,
using a small fixed metadata subset. Measurements include loader wait,
training, and per-batch statistics; they exclude startup/compilation,
validation, and checkpoint writes. No shaped critic was included in this probe.

| Policy compute | Loader processes | Supervised frames/s | Measured time | Data wait |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 2 | 274,237 | 9.56 s | 18.1% |
| BF16 | 2 | 291,044 | 9.01 s | 23.0% |
| BF16 | 8 | 334,415 | 7.84 s | 2.6% |

Each row covers 2,621,440 supervised frames. All parameters remained finite.
Discord pause time was zero. These are short throughput measurements on one
GPU and a small replay subset, not a full-dataset training forecast or a
precision-equivalence claim. Increasing to v21's existing eight loader
processes resolved most of the observed wait; retain the simpler corrected
loader. Defer upstream flattened/preallocated/MP-map rewrites until the actual
baseline configuration shows a remaining bottleneck. Ratings, frameskip,
WebDataset, custom actions, and Nash/Q/epinet objectives remain deferred.

Server artifacts: `/mnt/nvme-data/slippi-ai/reports/triage/small_pretraining_20260909/`
contains integration results/checkpoints, standalone and benchmark logs, JSON
measurements, and Discord pause logs. These disposable validation scripts and
checkpoints are ignored artifacts, not a baseline launcher.
