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

## Preview the training mix

```sh
python -m slippi_db.corpus_epoch path/to/run.toml
```

The shared percentages and repeat caps apply within each character’s base
budget. If one human mode reaches its cap, draws can move to the other human
mode first. Each hand-picked scenario has a separate pool. Its `repeats` counts
passes over eligible windows and an optional `max_draws` caps the pool. Labels
choose the supervised players. Per-character singles blacklist entries extend
the default list for full human singles games. The holdout uses the same
shares and repeat caps, with its draw budget scaled by the holdout-to-training
split ratio.

Coverage counts windows used at least once. The same replay footage can appear
in multiple pools. The preview counts windows from clip bounds after policy
delay. Arrow controller masks determine which steps provide targets. Use
`--output epoch.md` for a summary or `--output epoch.json` for detailed counts.
