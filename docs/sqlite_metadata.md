# Local replay catalog

New parsing runs write `metadata.sqlite` alongside `Raw/` and `Parsed/`.
The database holds archive progress, complete replay metadata, and a legacy
selection/export table. IL reads the full eligible catalog directly. Frame data retains the existing sharded Parquet representation, including
its optional outer zlib compression. No observation fields were added.

## Parse and select

Run on training-host from `/mnt/nvme-data/slippi-ai` with `.venv` active, using the
Discord-priority wrapper. Set `CUDA_VISIBLE_DEVICES=""` for CPU preprocessing.
For a fresh dataset root whose `Raw/` contains archives (or links to them):

```bash
python scripts/with_discord_priority.py -- \
  python -m slippi_db.parse_local --root=data/pretraining_20260909 --threads=32
python scripts/with_discord_priority.py -- \
  python -m slippi_db.scripts.make_local_dataset \
  --root=data/pretraining_20260909
```

Use the same wrapper for long CPU preprocessing jobs; an unavailable activity
endpoint waits rather than assuming Discord is idle. Long jobs belong in named
tmux sessions. Report the log and attach command when launching them.

Point the imitation dataset at:

```text
config.dataset.data_dir=data/pretraining_20260909/Parsed
config.dataset.meta_path=data/pretraining_20260909/metadata.sqlite
```

Existing JSON metadata remains readable. New selection writes only the database;
`--export_json=True` explicitly exports a legacy `meta.json`. Tar creation also
exports JSON because the portable dataset format expects it. Old exported JSON
is a snapshot and does not automatically track later database updates.

Preprocessing attempts all replay inputs without consulting any name whitelist
or blacklist. Its existing format and basic game-quality checks tag records
with `is_training`. `make_local_dataset` publishes all eligible records, both
modes and unresolved outcomes, without player filters or saved perspective masks.
An outcome objective must ignore null outcomes. Missing eligible Parquet files
fail publication rather than publishing broken references.

IL reads the full eligible SQLite catalog directly, ignoring its legacy
`dataset` selection table. Select identities and characters at training time:

```text
config.dataset.singles_blacklist=scripts/singles_blacklist.txt
config.dataset.doubles_whitelist=scripts/doubles_whitelist.txt
config.dataset.allowed_characters=fox,falco,sheik,marth
```

The doubles whitelist permits only matching main-player perspectives, not every
player in an admitted game. Singles blacklist matches exclude only that player's
perspective. Names and connect codes use the existing alias normalization. There
is no separate hard-coded name-ban layer. File edits take effect on the next IL
load without preprocessing or rebuilding a selection. Old exported JSON can
only provide games present in that snapshot; its saved perspective masks are
ignored by IL.

## Resume and migration

The parser commits ZIP results in batches of 128 and 7z results by extracted
chunk. Replay rows and completed-member records share a transaction. An archive
is marked processed only after all its results have been committed. A restart
reads member progress and resumes unfinished archives; the small uncommitted
batch and other in-flight work may be repeated. Invalid replay results are recorded too. Investigate
recorded errors and use `--reprocess=True` when explicitly reparsing archives.

Content hashes deduplicate replay metadata across sources. Once a successful
hash is committed, subsequent copies reuse its metadata and existing Parquet
file. Concurrent copies may still compute the same replay before the first
commit; atomic file replacement and the unique hash index keep one output.
Archive-member rows preserve all source locations, while a replay's `raw`/`name`
metadata retains the most recently parsed source, matching the prior parser.

Import trusted local legacy metadata explicitly:

```bash
python -m slippi_db.metadata_db --root=data
```

The importer preserves `parsed.pkl`, `raw.json`, and `meta.json`, builds a
separate temporary database, and publishes it only after a successful import.
It refuses to overwrite an existing catalog. Imported winner values preserve
the old parser's behavior; importing alone does not improve their reliability.
A fresh full parse is required for the stricter outcome rules below.

For the September 2026 full preprocessing pass, use a fresh root with a `Raw`
link to the copied input directory. The previous catalog's processed flags must
not suppress this requested reparse. Keep the old data and metadata available
until the fresh dataset has been validated.

## SQL inspection

The `replays` table stores complete JSON metadata and exposes indexed hash,
training, teams, and winner columns. `players` expands each player into a row.
`archive_members` records source provenance; `dataset` holds the selected hashes
and optional allowed perspective indices. Queries do not need an ORM.

```sql
-- Parse coverage and outcome availability.
SELECT is_training, is_teams, count(*) AS games,
       count(winner) AS resolved_games
FROM replays GROUP BY is_training, is_teams;

-- Archive progress, including partial archives.
SELECT a.location, a.name, a.processed, count(m.name) AS committed_members
FROM archives a LEFT JOIN archive_members m
  ON m.location = a.location AND m.archive = a.name
GROUP BY a.location, a.name;

-- Character and player coverage. `won` is relative to this player's team.
SELECT character, connect_code, count(*) AS games, avg(won) AS win_fraction
FROM players GROUP BY character, connect_code ORDER BY games DESC;

-- All source copies of a replay.
SELECT location, archive, name FROM archive_members WHERE replay_key = :md5;

-- Metadata fields not promoted to indexed columns remain queryable.
SELECT json_extract(metadata, '$.not_training_reason') AS reason, count(*)
FROM replays WHERE is_training = 0 GROUP BY reason;
```

The `players.won` value is null when no winner is known. Singles winners are
indices into the original player array, not controller ports. Doubles winners
are team colors, which need not be 0 and 1. The parser requires a normal resolved game end. Final stocks must be
known; a port that stops emitting after an observed zero is accepted as
eliminated. Unexplained missing stocks, missing end events, quits, timeouts,
simultaneous elimination, and invalid team layouts remain unresolved. Timeouts are intentionally not adjudicated from percent here.

Train/test splitting groups all main-player perspectives and opponent
permutations by replay MD5. A single game cannot populate both partitions.
The seeded split is deterministic for a fixed filtered replay set; adding games
can change membership. `test_ratio=0` explicitly disables the test partition.


## Measured update cost

The September 9 metadata-only check updated 128 records in catalogs derived from
the pilot metadata, without parsing more replays. Five updates per size used
pickle flush/fsync and SQLite WAL with full synchronization; final metadata
contents were compared exactly outside the timed section.

| Catalog size | Rewrite pickle, median | Update SQLite, median |
| --- | ---: | ---: |
| 1,000 rows | 5.37 ms | 4.29 ms |
| 100,000 rows | 265.71 ms | 3.33 ms |

The larger test measured about 80× lower update time for this bookkeeping
operation. Initialization/import and training throughput were not measured by
that comparison. SQLite still decodes JSON for fields outside its indexes and
for the player view; flexible SQL does not make every query an indexed lookup.

The real-replay pilot produced 908 eligible Parquet files (204.1 MB), of which
907 games retain usable perspectives after existing name filters. Twelve
sample outputs loaded through the production reader. Replay splitting produced
817 training games and 90 held-out games with no shared replay hashes.

## Summary command

On training-host, activate `/mnt/nvme-data/slippi-ai/.venv` and run:

```bash
python -m slippi_db.scripts.summarize_dataset \
  --db data/pretraining_20260909/metadata.sqlite --top 30 --top-characters 3
```

This read-only command prints catalog totals, singles/doubles and outcome counts,
separate singles/doubles character and player-name tables. Player names use
`nametags.normalize_name(nametags.name_from_metadata(...))`, matching the older
JSON reports: known aliases merge, unrecognized codes remain codes, and names
without codes retain the existing netplay-name/offline-tag fallbacks. Use
`--scope eligible` to restrict
breakdowns to training-eligible games or `--scope selected` for dataset selection
and its allowed player indices. The selected scope describes the legacy export table and does not define the
current IL input. IL reads the full eligible catalog and applies its own
character and inclusion-file settings; use the run-specific dry run below. `--top 0` prints every player name in each mode.
`--top-characters N` controls the per-player character columns (default 3, 0
hides them). Each cell shows `CHARACTER (appearances)`. Catalog totals
always describe the whole database so failures and selection coverage stay visible.

“Replays” counts each game once within a character/player-name group, after
combining aliases. “Player
appearances” counts the matching player slots; two Fox players in one game
therefore contribute one replay and two appearances to Fox. Groups overlap,
so their replay counts should not be summed to get the dataset size. Unidentified
players share an `(unknown)` row; ranked labels such as “Master Player” remain
aggregate labels. Fullwidth `＃` is normalized to `#` by the existing naming code.

For a report of actual training selection and balancing, use the JAX imitation
entrypoint with `--dry_run=True` on training-host. Unlike the
catalog summary, it applies the run's character filters, current inclusion
files, whole-game train/test split, and production replay sampler. See
[the dry-run instructions](imitation_training.md#dataset-selection-and-dry-run).
