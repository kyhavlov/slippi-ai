# On-demand checkpoint league

`scripts/checkpoint_league.py` schedules a fixed number of doubles games between
two immutable checkpoints, using `scripts/run_evaluator.py` for simulation and
inference. Both teammates use the same checkpoint. The default is 128 games,
split across the local workstation's two 4090s. Training-host can keep training.
Both model/team assignments are batched together in one pass. Set `--num-envs`
to the games per GPU to put the entire comparison in flight at once.

The persistent bank is `reports/checkpoint_league/league.sqlite3`. It contains
registered models, evaluation jobs, individual games, and TrueSkill ratings.
Raw evaluator JSON, worker logs, configuration, and summaries live under
`reports/checkpoint_league/runs/<run-id>/`. These generated files are ignored by
Git; preserve the bank directory when cleaning local reports.

Use this existing bank for subsequent strength assessments. Register immutable
snapshots and retain fixed historical opponents alongside newer candidates.
New comparisons automatically preserve every game and update their profile's
ratings. Cross-generation comparisons need fresh matches with a shared
supported character/name protocol and simulator; ratings from different
profiles are not a common scale. Preserve the models at their registered paths
as well as the database and raw results.

The completed v34/v35 baseline comparisons, bank audit, and registration of
the older `v21-step1000` anchor are documented in
`reports/triage/rl_v34_v35_20260910/report.md`. The imported v33 head-probe result
has unmeasured combat statistics, represented as null in its summary and
absent keys in the game-stat JSON; these are not zero-damage observations.

## Large fixed matchups with delayed actors

For a complete single-device panel with a common observation filter and
`custom_v1`, use `slippi_ai.sim_env.fixed_evaluation.evaluate_fixed`.
The frame-by-frame league CLI and the batched learner have separate reset and
scheduling requirements. They do not opt in automatically.

* Construct fresh, packed `JaxDelayedAgent` instances on the target device with
  `batch_steps=0`, the actual name codes and seed for each side, and the
  checkpoint-specific precision and temperature. Set `stride=4` to mix
  19/4 looped actors with legacy 18/6 actors. For looped 18/6 use 6.
  All looped actors in one panel must share their decision stride. The
  delay must cover two control pages minus the first visible frame.
* Give each actor a pair of arrays `(port, lane)` in exactly the same order
  as its names and sampling rows. Both indices start at zero. Use contiguous
  blocks of assignments where possible. Lanes are global across shards.
  Preserve the panel, actor order, side swap, simulator seeds, and RNG seeds.
* Pass one `SimBatchedEnvironment` keyword dict per CPU shard, including
  `num_envs`, the assigned players and stages, `stop_after_game=True`,
  `max_frame_id`, `collect_combat_stats=True` and the intended execution
  settings. Pass the native match seed for every global lane as `seeds`.
  The evaluator checks the seed array after resetting each worker.
* Use the `on_game` callback to persist completed records and attach the
  schedule's labels, names, and winning side. Preserve the schedule and the
  model hashes with results. The return list is ordered by global lane. By default, the last 1% of
  each actor matchup are adjudicated on stocks and percent at the next
  barrier. Both sides and all shards share one limit. Keep each shard within
  one matchup. Include the tail fraction in the league profile, retain each
  flagged result and report the count. Explicit zero requests a full clock.
  An optional worker observer gets the decoded action labels in port-major
  order before every step, then a local result to extend before it is sent.
  The first POST is tick zero. A worker must never recycle a lane.

The single inference process consumes prefiltered time-major views while
workers write the next page. Workers decode controller labels using lookup
tables derived from the actual models. Only entire finished actors retire.
The progress callback distinguishes wait, controls and submission seconds.
GPU work is asynchronous. Use elapsed wall time and the sum of actual game
frames for throughput, and distinguish simulation from replayed-input timing.

## Mixed and specialist tags

Include a direct tag comparison when evaluating name-conditioned policies.
Use one checkpoint on both sides, pit two Mixed players against two specialists,
and swap the tags at fixed ports, characters, stages and seeds. Balance characters
first, then draw evenly among each character's trained specialists.

For per-character results, mirror both teams and hold the teammate's character
and tag fixed. Swap only the focal character's tag. Report Mixed win rate and
paired uncertainty separately for the team and individual tests. Keep these
games out of checkpoint ratings.

## Run a comparison

Use `.linuxvenv`, the canonical simulator checkout, and a current native build:

```bash
source .linuxvenv/bin/activate
source scripts/msl_env.sh
```

After changing simulator or adapter code, run `bash scripts/build_msl.sh`
from the Slippi-AI root. The league copies that library into its artifact directory
and records its SHA-256, the raw data digest, Python source digest, package
versions, character/stage pools, and policy settings. A different evaluation
protocol gets separate ratings so incompatible measurements are not pooled.

Register additional archived checkpoints by path (registration hashes the file):

```bash
python scripts/checkpoint_league.py add /path/to/policy_004000.pkl --label=v21-step4000 --step=4000
python scripts/checkpoint_league.py models
```

The imitation model is registered as `imitation-v21`, with RL step zero.
`latest.pkl` is rejected. Archive labels are for convenience; model identity is
the checkpoint's content hash.

Run the next comparison in a named tmux session. Local evaluations use the
workstation's 4090s and run independently of Discordbot on training-host. Do not
forward or consult training-host's activity endpoint to gate local evaluation.
Workloads running on training-host still use its Discord priority guard.

```bash
tmux new -s checkpoint-league
```

Inside that session, with the environment above activated:

```bash
python scripts/checkpoint_league.py run imitation-v21 v21-step4000 --games=128 --gpus=0,1
```

Pass the same checkpoint on both sides for character/roster self-play statistics.
These games are retained normally, but do not affect TrueSkill ratings or rated
game counts. Aggregate both physical teams when calculating character win rates;
the two `model_games` rows still represent two team appearances per game.
Use `--trained-names` to restrict each character to the checkpoint's saved
allowed conditioning names.

Paths can also be supplied directly to `run`, using `--label-a`, `--label-b`,
`--step-a`, and `--step-b` to register them. A fresh seed is chosen when omitted;
use `--seed` to make a job reproducible. Repeating the same scheduled comparison
with the same seed reuses its existing job instead of double-counting evidence.

For larger samples with randomized name conditioning, the following runs all
512 games in one batch on GPU 0. An independent pairing can run on GPU 1 at the
same time:

```bash
python scripts/checkpoint_league.py run v21-step3000 v21-step3500 \
  --games=512 --gpus=0 --num-envs=512 --inner-batch-size=64 \
  --name-pool='Master Player,Cody,Dragunov,Darkatma,Tempo,Ralph,xRunRiot,Amsa'
```

Name choices are balanced and shuffled independently per physical port and
independently of characters. A game's names remain fixed throughout that game.
The same character/stage/name assignment appears under both model/team
assignments, with independently seeded native environments. Per-game `names`
are retained in the raw records for auditing. Name pools are part of the
evaluation profile, so fixed-name and randomized-name ratings stay separate.

For character-specific conditioning experiments, use `--trained-names` instead
of `--name-pool`. Each checkpoint uses its own saved RL character/name rules,
balancing names within each character and port. Thus an unrestricted baseline
can use twenty pairings while a restricted model uses eight. The character and
stage layouts are shared and tested with both team assignments; global name
frequencies can differ between models. Older RL checkpoints use their saved
`agent.name`; IL checkpoints without RL rules fall back to `--agent-name`.

To compare both checkpoints using the same restricted pairs, replace
`--trained-names` with
`--name-allowlist='ALL:Master Player,FOX:Cody,FALCO:Ralph,SHEIK:Darkatma,MARTH:Dragunov'`.
The requested pairs must be allowed by both checkpoints. This rule is saved in
the evaluation profile and result provenance. The direct evaluator spells the
flag `--name_allowlist`. It is mutually exclusive with the other name modes.
Choose a character pool supported by both checkpoints. Resolved rules and game
names are retained in the results. See [dynamic_character_names.md](dynamic_character_names.md).

`resume <run-id>` restarts an interrupted job and reuses completed shard JSON.
Incomplete jobs do not update ratings. Completed games and ratings are committed
together, and completing the same job again is idempotent. Resume requires the
original evaluation source and pinned library; changed code needs a new job.

## Query the bank

Queries and registration do not launch GPU workloads:

```bash
python scripts/checkpoint_league.py rankings
python scripts/checkpoint_league.py runs
python scripts/checkpoint_league.py query "SELECT label, policy_step FROM models ORDER BY policy_step"
```

The `model_games` view exposes one row per model per game: `profile`, `created`,
`run_id`, `game_no`, `model_id`, `opponent_id`, `stage`, `won`, `tied`, and `stats`
(JSON with native counters). For example, wins and punish size against the base
imitation opponent:

```bash
python scripts/checkpoint_league.py query "
SELECT g.profile, m.label, m.policy_step, count(*) AS games, avg(g.won) AS win_rate,
  sum(json_extract(g.stats, '$.punish_damage')) /
    nullif(sum(json_extract(g.stats, '$.punishes')), 0) AS damage_per_punish
FROM model_games g
JOIN models m ON m.id = g.model_id
JOIN models opponent ON opponent.id = g.opponent_id
WHERE opponent.label = 'imitation-v21'
GROUP BY g.profile, m.id ORDER BY m.policy_step"
```

`query` opens SQLite in read-only mode. The underlying `games.record` JSON keeps
the evaluator's complete game record, including characters, stocks, timeout
status, team assignment, and each victim's counters.

## Evaluation and metric definitions

Defaults: four stocks, eight-minute cap, the run's eight-character pool (Fox,
Falco, Sheik, Marth, Falcon, Peach, Puff, Yoshi), the five team stages,
stochastic FP16 JAX inference, and `Master Player` name conditioning for both
models. Character counts are balanced per port; stage counts are approximately
equal. Every initial layout is evaluated with both model/team assignments.
`--name-pool` replaces the fixed name with the balanced random schedule above.
Game quotas are per lane, so short games do not get overrepresented.

Timeouts use the existing evaluator's remaining-team-stocks, then living-team-
percent comparison; an exact tie remains a draw. Reports retain timeout counts.
Win-rate intervals are the existing nominal game-level Wilson 95% intervals;
the paired layout structure can correlate outcomes.

The September 28 V53 audit found that native stockout termination can lag team
elimination by 60 frames. Both recorded draws in that comparison were real V53
wins followed by the survivor dying during the extra simulation time. Original
bank records are retained, with the outcome correction documented in the
[dated audit](experiment_history/2026-09-28.md#v53-draw-accounting--false-draws-confirmed-by-exact-replay).
MSL `54a2f4a4` now resolves stockout at the end of the complete gameplay frame
and freezes finished matches. Slippi-AI also passes the absolute gameplay-frame
limit without subtracting startup. The September 28 evaluation of V53 33,012
uses these validated fixes under new profile `c85a939f1bfc0c51`, with a fresh
V53 25,596–V49 baseline. Keep the older profiles separate.

TrueSkill treats a checkpoint controlling two teammates as one competitor,
uses `tau=0` because checkpoints do not change, and permits draws with probability
`.01`. Ratings use match outcomes only. Recorded games are deterministically
shuffled within each job before rating updates to avoid completion-order bias.
Ratings are rebuilt from retained games; mean, sigma, and conservative
`mu - 3*sigma` are all available. Compare within a profile, and keep fixed-opponent
win rates alongside ratings as the pool grows.

Native damage hooks collect exact accepted damage, including throws, pummels,
and fighter-owned projectiles. Counters are indexed by the damaged player and
converted to offensive team totals when importing results. Nana damage remains
outside these player-percent metrics, as in the reward calculation.

- **Punish:** enemy damage during uninterrupted hitstun, capture, or forced
  grab-release recovery. Actionability or friendly-fire interruption ends it;
  death ends it with a kill conversion. This is a strict control sequence and
  does not include subsequent tech chases after an actionable gap.
- **Damage per punish:** completed-punish damage divided by completed punishes.
- **Passes per punish:** accepted damaging handoffs in completed punishes divided
  by completed punishes. Handoffs follow reward semantics, including a teammate
  hitting someone set up by a grab; repeated hits by the same attacker do not pass.
- **Team-punish fraction:** completed punishes containing at least one handoff.
- **Kill conversion:** completed punishes ending in the victim's death.
- **Handoff damage fraction:** handoff damage divided by all accepted enemy damage.
- **Friendly fire per game:** accepted damage to one's own teammates per game.

Punishes still open when a game ends (including timeouts) are counted in
`open_punishes` and excluded from
completed-punish statistics. Their damage and passes still contribute to the
all-damage/all-handoff counters. Aggregate ratios use summed numerators and
denominators, rather than averaging game-level ratios.

## Validation

```bash
python -m unittest tests.checkpoint_league_test
```

`make -f tests/msl/native.mk check-adapter` covers punish continuity, exact passes, release
boundaries, KO closure, and friendly-fire interruption. Simulator environment
tests cover terminal statistics before reset. The initial comparison and its
provenance are retained in the bank, independently of training checkpoints.

## Explicit team pools

`docs/examples/checkpoint_teams.json` contains the retained 15-team protocol.
Pass it with `--team-pool` when preparing league comparisons. Both team
assignments share the character/name/stage layout; validate conditioning names
against each checkpoint. Preserve existing databases, pinned runtimes and saved
progress pages as historical artifacts. The separate checkpoint-progress
launcher and web application have been removed; select matchups explicitly.

## Batched evaluation across observation layouts

Use `scripts/evaluate_checkpoint_batch.py` to run a pair plan in one inference
process. Every pair specifies `step_a` and `step_b`. Multi-GPU plans require
`device_groups`, which assigns the exact checkpoint paths used by the pairs to
visible GPU indices. Pass both GPUs through `--gpu 0,1`. Each group batches its
compatible checkpoint weights, and simulation workers serve all pairings
concurrently. The V56/V31/V49 plan uses V31+V49 on
GPU0 and V56 on GPU1, with original weights and inputs unchanged.

`--check-frames` runs a bounded full-size validation without importing games.
Health output records actual recurrent-state and output devices, player counts,
checkpoint blocks, one-process ownership and per-pair completion counts. Preserve
an established schedule with `schedule_gpus` and `seed`; `schedule_gpus` defines
logical result shards, while `device_groups` defines physical model placement.
Each pair may override `protocol`, `profile`, `schedule_gpus`, and `seed` to
preserve progression and historical schedules within the same batch. Omitted
fields inherit the plan defaults. Keep different rating pools separate when
publishing results. Set `inference_seed` explicitly for the shared sampling
stream. If batching encounters a blocker, report it before changing the plan.

### Finished games and inactivity adjudication

The shared evaluator runs one scheduled game per lane. Completed native lanes
are held and completed simulation slots are stopped. The CLI keeps inference
shapes fixed. In the evaluator's optional compaction mode, recurrent state and
delayed actions retain stable player identities when finished rows are removed.
Health output separates actual `env_frames`, padded `forward_player_frames`,
and `slot_capacity_frames`. Earlier batched FPS reports used slot capacity,
so compare those older numbers with care.

A batch protocol may set `inactivity_frames` (zero by default). At 1,800, a game
ends after 30 consecutive active seconds without a damage increase or stock
change. Existing stock/percent adjudication resolves it; records and summaries
identify inactivity timeouts separately. This changes gameplay rules and the
profile, independently of finished-game pruning. Report cutoff frequency and
its potential effect when comparing with earlier results.

For a remote rental, check CPU instruction support against the pinned native
binary before transferring checkpoints: the current V55 binary uses AVX-512.
Retain the native/data hashes and policy contents. Inference-only deployment
copies may omit unused training state, but must carry a manifest linking their
actual file hashes and policy-content hashes to the original checkpoint hashes.
Keep remote raw results unchanged when restoring original identities in the
local bank. Use explicit native/data paths, sufficient shared memory and file
descriptors, and verify the intended CUDA devices before scored execution.


### Mixed input layouts in a shared batch

An explicit `evaluate_checkpoint_batch.py` plan can place multiple compatible
model groups on the same device with a `device_groups` list, for example
`[{"device": 0, "paths": ["old.pkl"]}, {"device": 0, "paths": ["new_ref.pkl"]},
{"device": 1, "paths": ["candidate.pkl"]}]`. Each checkpoint must appear exactly
once; policy and observation configurations must match within each group.
Balance total player rows and expected inference work across devices, summing
all groups on each device. Retained device-to-paths mapping plans remain readable.

The batch runner is work in progress. It uses fixed inference shapes by default
and excludes completed comparisons before loading policies. Each attempt writes
completed games to a separate `games-*.jsonl` file, with a matching plan, before
the final league import. A failed attempt leaves that evidence available; partial
files are not automatically resumed or included in ratings.
