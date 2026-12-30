# Training corpus

The sampler reads `data/RegeneratedDataset/corpus.sqlite`. `ParsedArrow/`
contains human replay frames, `SyntheticSingles/` and `SyntheticDoubles/`
contain generated games, `Demos/` contains generated clips, and
`HandPickedScenarios/` contains reviewed human clip indexes. The preprocessing
ledger is `metadata.arrow.sqlite`.

## Add replays

```sh
python -m slippi_db.parse_local --root=data/RegeneratedDataset --arrow_codec=zstd --threads=16
```

The command resumes preprocessing in the ledger, then adds the Arrow recordings
to the corpus. Both databases are created on first use. Re-running the command
also picks up completed preprocessing if a previous import was interrupted.
`--reprocess` refreshes Arrow locations for existing games when their frame
and port layout matches the catalog.

## Add Arrow data

```sh
python -m slippi_db.corpus sources.json data/RegeneratedDataset/corpus.sqlite
```

The JSON lists source manifests. Use `human` with `catalog` and `arrow` paths to
import a preprocessed replay ledger. Other entries are lists of reviewed sources.

| Entry | Source |
| --- | --- |
| `hand_picked_scenarios` | Detector SQLite `path` and selected `categories` |
| `peach` | Peach double-jump land JSONL files |
| `combos` | Team combo JSONL files |
| `edgeguard_banks` | Bank summaries with approved batches and stage exclusions |
| `synthetic_doubles` | Generated doubles directories |
| `synthetic_singles` | Generated singles `directory` and matchup `summary` |

Recordings and labels are deduplicated in the import transaction. Slippi game
IDs are checked against the stage, seed, and physical port lineup. For older
replays with the same start signature, matching game trajectories can establish
identity. Each game and all its clips share a train/holdout split. Eligible
clips retain their original Arrow recording and physical ports. Generated
recordings store the generator's conditioning tag separately from human names.

Keep category definitions in `slippi_db.corpus.CATEGORIES`. Update the category
version when its admission rule or bounds change.

## Repack frame blocks

```sh
python -m slippi_db.repack_corpus path/to/run.toml --replace --workers 16
```

This rewrites Arrow shards into independently compressed 1,024-frame blocks
and verifies every shard before replacing it. Recording addresses and the
catalog stay the same. Running it again skips shards with the same layout
and reward settings. The loader can read either layout and recomputes dense
rewards if the cache key differs from the run's settings. When dense reward
semantics change, update the cache version in
`slippi_ai.corpus_data.reward_cache_key` before repacking.

## Fighter timing and item observations

New recordings store the post-frame animation cursor and remaining hitlag
and hitstun under each fighter's `timing` field, including followers.
The action-state word is only a hitstun counter while the damage flag is set.
Slippi records a floating-point cursor. The policy uses its signed floor
to match MSL, before libmelee's one-based animation adjustments. A masked
animation also hides the timing during its masked startup.

Enable `embed.player.with_timing` for both policy and critic. For recordings
made before the timing fields were added, `dataset.fighter_timing` points to
an indexed directory of Arrow files. Each file covers 512 catalog IDs.
The reader checks the recording key and length, then loads the requested
1,024-frame blocks in physical port order before switching perspectives.
The directory belongs to its catalog. Rebuilding the catalog with different
recording IDs requires rebuilding this index. Repacking existing recordings
in place preserves IDs. Human clips use the timing of their parent game.

The companion format also stores the five post-frame flag bytes, ground ID,
hurtbox status and sparse item motion. The first four flag bytes are packed
little-endian. Item entries use the original Arrow slots and each block's
frame offsets. Reading a mismatched set of occupied slots is an error.
New recordings include these fields inline. Recordings, human clips, and
live observations use one-based physical ports, with zero for unowned items.

Enable `embed.player.with_status` alongside timing for fastfall, script
interrupt, shield, powershield and hurtbox information. The interrupt flag
does not indicate general actionability. Enable `embed.items.with_motion`
alongside status to sort by spawn ID, derive ownership relative to the
viewpoint, and distinguish held turnips, Bob-ombs, Beam Swords and Mr. Saturn.
Held items use the carrier position and zero independent velocity for the
policy. The raw motion remains available. Port and spawn IDs never become
policy features. Turnip face is meaningful only for type 99.
`embed.with_fod` supplies the two moving platform heights.

Live play requires the updated libmelee parser with raw action frame,
hitstun flag, state flags, hurtbox state, ground ID and turnip face.
Missing active-player timing or required status is an error.

## Select characters and policy inputs

`dataset.allowed_characters` selects supervised perspectives. For example,
`[dataset.singles]` with `allowed_opponents = ["fox", "sheik"]` overrides
`dataset.allowed_opponents` for singles games and singles clips. In
`[dataset.doubles]`, `allowed_teammates = ["fox", "sheik"]` additionally requires
a Fox or Sheik ally in 2v2 games and clips. The ally must independently qualify
for supervision. The global filter still applies to all non-focal players.
The teammate filter leaves singles and 2v1 practice unchanged.

For an unconditioned policy, use top-level `max_names = 0` and
`name_whitelist = {}`, omit synthetic and ranked name assignments, and leave
demo name randomization and teammate conditioning off. Player eligibility
filters still apply. In JAX imitation, `[value_function]` with `enabled = false`
omits the independent critic. The detached AWR head and its warmup are
controlled separately by `policy.offline_rl.awr`.

### Restoring missing controller buttons

For a catalog with missing physical button tracks, `dataset.button_repairs`
can point to a versioned SQLite file from a button audit. Use a new path
when replacing it. The reader restores only entirely blank tracks, before
player reordering, including the input history. Processed Z also sets A,
so the fallback interprets that pair as Z. This loses genuine simultaneous
A+Z inputs on restored tracks. A null payload excludes that recording and
port from supervision in full games and clips. The sampler checks recording
keys and lengths against the catalog. Leave the field out to read the
original Arrow data unchanged.

## Filter full human games

Set shared lists in `[dataset.whitelist]` and `[dataset.blacklist]`. Add
mode-specific lists in `[dataset.singles.whitelist]`, `[dataset.doubles.whitelist]`,
`[dataset.singles.blacklist]`, or `[dataset.doubles.blacklist]` as needed.

Shared and mode-specific defaults combine. A character whitelist replaces the
combined defaults for that character. If both scopes specify the character,
the mode-specific list wins. Blacklist entries accumulate across scopes and
take precedence. Entries may use names or connect codes from the same identity
group in `slippi_ai/nametags.py`.

A mode without a whitelist admits all players who pass its other filters.
A mode or character whose combined whitelist is empty admits no perspectives.
The older flat `singles_blacklist` and `doubles_whitelist` keys still work for
existing runs.
These lists apply to the supervised perspective in full human games.

`[sampling.character_shares]` overrides individual pool shares by character.
Each character’s shares must total 100% after applying its overrides.

`[sampling.human_singles_sources]` sets window shares for hand-picked and
ranked Master singles by character. `dataset.ranked_master_name` selects
the conditioning name for human perspectives recorded as `Master Player`.
Ranked Master draws are capped at their share. Hand-picked draws fill any
shortfall within the repeat cap.

`[dataset.synthetic_singles.include_profiles]` lists eligible generator profiles
by focal model and opponent model. Unlisted pairings use the catalog’s
supervised ports, which also constrain the whitelist.

Set `dataset.randomize_demo_names = true` for a uniform draw among
the profiles in `name_whitelist` eligible for the supervised character.
The choice is fixed within each sampled window. It applies to human
edgeguards, hand-picked scenarios, synthetic team combos and synthetic
edgeguards. Full human games keep their name mapping. Full synthetic
games use `dataset.synthetic_game_name`. The older
`randomize_synthetic_demo_names` option includes the empty code and
applies only to generated clips.

Set `policy.teammate_name_conditioning = true` to give the JAX policy a
separate teammate tag from the same name map. The loader resolves it from
the teammate's replay port in human doubles. Singles, generated examples
and teammates outside the name map use the empty code.

## Loading and resuming training

`data.num_workers` sets the reader process count for each of the training
and holdout pools. Each pool reserves shared space for roughly three batches.
At 48 workers, 1,024 windows and 108 frames, allow about 664 MiB per pool
in addition to the prefetched batches. Workers write numeric columns into
exclusive slots. The trainer copies the accepted rows in schedule order
before releasing those slots, including when a read spans two batches.

Changing only the worker count leaves the sampling schedule unchanged.
Use a separate resume TOML with `resume = true` in the same experiment and
check the startup log for `same schedule: True`. The training cursor follows
the last consumed draw, including skips. Prefetched draws are reconstructed.
The holdout keeps the same split and restarts its iterator.

## Preview the training mix

```sh
python -m slippi_db.corpus_epoch path/to/run.toml
```

The shared percentages and repeat caps apply within each character’s base
budget. If one human mode reaches its cap, draws can move to the other human
mode first. Each hand-picked scenario has a separate pool. Its `repeats` counts
passes over eligible windows and an optional `max_draws` caps the pool. Labels
choose the supervised players. The holdout uses the same shares and repeat
caps, with its draw budget scaled by the holdout-to-training split ratio.

Hand-picked scenarios draw the first window of each clip before the next
window of any clip. For short runs, set e.g. `max_lead_frames = 90` on
`armada_shine` to trim the lead-in to at most 90 frames before the labeled
hit. This keeps the hit in the first 84 action targets at delay 18 and skip 6.
The cap never extends a short lead-in or the clip end. It can reduce the
number of eligible windows. Omit the setting to retain the full clip.

Coverage counts windows used at least once. The same replay footage can appear
in multiple pools. The preview counts windows from clip bounds after policy
delay. Arrow controller masks determine which steps provide targets. Use
`--output epoch.md` for a summary or `--output epoch.json` for detailed counts.
