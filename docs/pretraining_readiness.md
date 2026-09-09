# Pretraining readiness audit — 2026-09-09

Scope: review and commit existing work, audit upstream timing/masking, replace
local metadata bookkeeping with SQLite, and run a bounded preprocessing pilot
before the full parse. New imitation training and frameskip/masking integration
belong to the following small-model experiment stage.

## Existing changes

- Slippi-AI `d85b1773` documents and tests full KO cost on a team's last two
  stocks. Simulator companion `c16cf7a1` changes the canonical native reward
  kernel. The earlier validation passed 56 targeted native/Python reward tests.
  Existing pinned native libraries do not acquire this change automatically.
- `f9773c4d` records the optional team-win head as an experimental RL baseline.
  The current review reran 17 win-target and JAX learner tests successfully.
  This does not establish a playing-strength gain. IL outcome supervision is
  still pending; it is intended as an initialization prior for RL.
- `dd7036ec` records the Discord default-model update to v5 step 11000. No service
  restart was performed.
- `7a8f83bf` records the experiment journal, validated NVMe runtime, and workflow
  paths. Raw reports, machine-specific launchers, checkpoints, and copied data
  remain outside commits.
- Dataset whitelist changes retain the user's added names/codes, including
  `CPU#0`, and removal of `VETO#536`. Only the duplicate `CHUG#596` entry and
  missing final newline were cleaned up. `CPU#0` is a name-selection entry;
  replay eligibility still uses the replay's recorded human/CPU player type.

## Upstream frameskip

Fetched upstream refs on September 9. Inspected `upstream/frameskip` at
[`89b2a17f`](https://github.com/vladfi1/slippi-ai/commit/89b2a17f), together with
`upstream/main` at `577965a7`. This is a focused source audit, not an upstream
merge or a claim that the branch is validated for our doubles simulator.

Upstream does contain RL frameskip work: the initial
[`7acc468a`](https://github.com/vladfi1/slippi-ai/commit/7acc468a) implementation,
[`48dbf429`](https://github.com/vladfi1/slippi-ai/commit/48dbf429) advantage-scaling
change, and the final value-training fix. Thus the user's “no upstream RL
implementation means drop frameskip” gate is not literally triggered. There
are nevertheless concrete blockers for enabling it in our next run unchanged:

| Area | Source finding | Consequence for this fork |
| --- | --- | --- |
| IL/policy | `PolicyConfig.frame_skip` and sequential controller outputs group multiple physical-frame actions per recurrent observation. Delay must be divisible by the skip factor. | This changes action history and policy execution, not just the observation filter or a dataset stride. |
| Live inference | JAX agent queues the emitted actions and transfers all of them back to the host; [`84a28a68`](https://github.com/vladfi1/slippi-ai/commit/84a28a68) fixes that transfer. | Native inference must preserve action order, reset handling, and the skipped-step recurrent state. |
| RL delay | `get_delayed_frames` raises `NotImplementedError` for nonzero delay; PPO asserts `delay == 0`. | It cannot be transplanted unchanged into the delayed models used here. |
| Batched inference | The branch's JAX `multi_step` explicitly raises `NotImplementedError` for frameskip. | Our pipelined/batched native rollout path needs separate integration and tests. |
| Returns | RL derives its decision-step discount using `reward_halflife / policy.frame_skip`; the PPO implementation discusses summing physical-frame advantages and dividing by `sqrt(frame_skip)`. | Keep physical time, native reward events, reset boundaries, and loss scaling consistent. This heuristic is not evidence of equivalent-computation speedup. |
| Doubles/native | Our rollout, mixed-mode loss weights, team outcomes, and optional win targets use full-rate trajectories and action alignment. | A source port must cover these paths explicitly; no observation-only flag establishes compatibility. |

Decision: preserve full-rate replay data and leave frameskip disabled. A later
implementation should first prove delay, emitted-action sequence, recurrent
state, and terminal alignment on the native doubles path. No preprocessing
change is needed to keep that option open.

## Animation masking

The inspected upstream and local `observations.py` contain the same incomplete
tech filter. It only changes `p1`, the teammate/empty slot in this fork's
canonical doubles/singles views. It does not cover `p2`/`p3` opponents or ledge
getups. The per-character mask table is constructed and then overwritten by an
empty dictionary. Batched filtering uses `<=` where scalar filtering effectively
uses `<`, and does not carry `prev_action` into the next batch.

The local data-source implementation does not wire `ObservationConfig` into its
trajectory path, despite retained upstream JAX launch code referring to that
argument. The native rollout also contains an explicit TODO to use the agent's
observation config. Simply setting the existing default `animation.mask=True`
therefore does not establish working masking in the planned training pipeline.

Before launching a new small model, implement tech **and ledge-getup** masking
at the common training/inference observation boundary, with explicit character
windows and all relevant player slots. Verify scalar/batched/chunked equality,
resets, empty/eliminated slots, and consistent teacher/actor inputs. Persist the
chosen behavior in new checkpoint configuration while old checkpoints retain
their original observation semantics. These are training/inference
transformations; they must not require another full replay parse.

## Metadata and pilot

See [SQLite metadata](sqlite_metadata.md) for storage, migration, SQL examples,
selection, outcome semantics, and replay-grouped splitting. New Parquet schemas
remain unchanged. The stricter winner handling is metadata-only.

The prepared pilot samples at most 1,000 existing replays: 250 each from ranked
singles, Cody's player collection, Milkman's doubles collection, and Phillip
bot recordings. It reads the original archive members and records the sampled
names, source sizes, parse eligibility/errors, winner coverage, output bytes,
and wall time. It then reads sample outputs through the training loader and
checks whole-game train/test separation. These are source strata; actual
singles/doubles counts are verified from parsed metadata.

Prepared artifacts on training-host:
`reports/triage/pretraining_readiness_20260909/` under the NVMe install; pilot
output root `data/pretraining_pilot_20260909`. The full run will use
`data/pretraining_20260909` and the copied `data/Raw` inputs. Full launch depends
on pilot compatibility, measured disk projection, and completed raw transfer.
No IL or RL training is authorized by this preprocessing stage.

## Pilot completion

The user authorized the CPU-only pilot with Discord offline. The same 1,000
sampled replay members were retained throughout diagnosis and retry; no new
replays were added. The first attempt exposed a pre-existing Parquet conversion
failure: the optional, unset `fod_platforms=()` field was treated as a populated
named tuple. Serialization now omits empty optional fields, preserving the
existing replay schema; populated fields still round-trip.

The corrected pass parsed 992 of 1,000 source members. Eight failures comprised
four unsupported three-player recordings, three truncated/unreadable files,
and one replay rejected by peppi's frame-order assertion. There were 908
training-eligible outputs; existing player-name filtering leaves 907 games
with usable perspectives. Compressed Parquet totals 204,108,345 bytes.
Twelve sampled files passed the production reader, including singles empty-slot
checks. The whole-replay split contains 817 training and 90 held-out games.

Outcome checking found that already-eliminated doubles ports stop emitting
frames. The stricter winner rule now accepts a previously observed zero stock
count before that disappearance; unexplained missing stocks still yield no
label. Updating only the affected metadata recovered 377 winners without
rewriting Parquet. Of the 907 usable games, 806 have resolved outcomes. The
remaining 101 remain eligible for action imitation with outcome loss masked.

The corrected parsing/selection/sample-validation section took 9.06 seconds
(excluding interpreter startup and ZIP manifest preparation). The outcome-only
refresh took another 1.88 seconds. These small-pilot timings are not a measured
full-dataset throughput claim. No Discord pauses occurred during the explicitly
authorized offline CPU work.

Fourteen focused schema, outcome, metadata, recovery, selection, and splitting
tests pass locally and on training-host. The separate metadata-only scaling check
verified equivalent final contents and measured 128-record updates at 100,000
rows: pickle rewrite median 265.71 ms; SQLite transaction median 3.33 ms.
See [metadata storage and measured costs](sqlite_metadata.md).

ZIP directory inventory contains 1,885,396 replay members across 205 archives.
Applying the sampled compressed-output/input ratios gives a rough Parquet
planning range of 280–445 GB versus 2.20 TB free. This is not a confidence
interval: player collections differ, and the sample covers four source strata.

The pilot is complete. Full preprocessing launched at 20:03 UTC on September 9
in tmux `pretraining-full`. The user subsequently requested better hardware
utilization and then prioritized finishing the run over further optimization.
The running job now uses 192 CPU workers with the validated changes below.
Local results: `reports/triage/pretraining_readiness_20260909/pilot_result.json`,
`metadata_scaling_result.json`, and `pilot_metadata.sqlite`. Server originals
remain in the paths above.


## Full-run throughput and resume validation

The full run started with 32 workers at approximately 140–180 source replays/s.
The EPYC 9655P has 96 physical cores / 192 hardware threads; the initial run used
only about 27 cores' worth of CPU, with little I/O wait. Raising concurrency to
128 workers reached roughly 290/s before code changes.

Retained optimizations preserve the parsed observations and compression settings:

- Item conversion visits nonempty frames, releasing slots across empty spans
  with exactly the original allocator ordering. All frame arrays matched on
  64 pilot replays across four sources, and compressed Parquet bytes matched on
  one replay per source. Conversion-only time improved 13.22 → 4.46 seconds.
- Each worker caches one immutable ZIP directory and reads members directly,
  avoiding a subprocess/directory scan for every replay. All decoded replay
  bytes matched on 256 pilot members, including SLPZ. Ordinary SLP read time
  approximately halved; SLPZ reconstruction was a separate bottleneck.
- SLPZ payload reconstruction now uses NumPy transposition/scatter instead of
  Python byte loops. All decoded bytes matched on 64 existing sampled SLPZ
  recordings (187.3 MB); decode time improved 20.64 → 1.26 seconds.

Thirty-second live measurements were 561 source members/s and 555 newly eligible
Parquet outputs/s at 128 workers, then 586 members/s and 581 new outputs/s at
192 workers. These are observed windows on different portions of the dataset,
not a controlled whole-pipeline speedup comparison. Twenty-four focused tests
pass locally and on training-host. A proposed scheduling change was withdrawn
before deployment when the user prioritized completion; no further tuning is
planned for this run.

The controlled restarts demonstrated that completed ZIPs remained marked done
and partial ZIPs resumed from committed members. SQLite commits results and
member progress together every 128 records; uncommitted and in-flight work may
repeat after interruption. No completed archive needs to be reparsed.

At 20:26 UTC, 583,178 of 1,885,396 source members had committed progress, with
575,292 eligible Parquet records and five complete archives. The early archives
are large ranked collections, so archive count is not a useful completion
percentage. The job runs independently, then creates the selected dataset with
the singles blacklist and doubles whitelist. GPU visibility is disabled; the
CPU run uses the offline exception discussed with the user. No Discord pauses
were recorded during these measurements.

Attach: `ssh -t training-host 'tmux attach -t pretraining-full'`.
Log: `/mnt/nvme-data/slippi-ai/reports/triage/pretraining_readiness_20260909/full.log`.
Progress database: `/mnt/nvme-data/slippi-ai/data/pretraining_20260909/metadata.sqlite`.
