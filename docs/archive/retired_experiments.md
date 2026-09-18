# Retired training experiments

These paths were removed from maintained training code on September 17–18, 2026
UTC with the user's approval. Historical checkpoints for retained architectures
remain usable for inference; the SGU architectures below require archived source.
Resuming a retired training configuration requires its archived implementation;
the current trainer rejects it rather than silently changing the algorithm.

## Captured and rolling punish curriculum

Archived the four-player capture/inspection runner, shared kill/damage banks,
donor replacement, receiver drill scheduling, and their specific tests/flags.
The v47 continuation showed no resolved gain over its starting checkpoint after
7,500 additional updates. These results predate the FP16 critic scaling repair,
and comparisons changed other settings, so retirement does not establish that
captured-state training cannot work. See the dated
[September 11](../experiment_history/2026-09-11.md) and
[September 14](../experiment_history/2026-09-14.md) results.

Fresh [combo practice](../combo_practice.md), its native punish detector,
natural 2v1 starts, input-history restoration, and shared return/reset
correctness remain. Artificial-cut return regressions now live in
`tests/jax_value_returns_test.py`.

## RL frame-based learning-rate decay

Archived the unused native-RL cosine schedule, physical-frame counter and
injected optimizer-rate state. No enabled use was found among the reviewed
recent launches. This is a scope decision, not a measured failure.
IL cosine scheduling, constant-rate Adam/Muon and teacher-KL annealing remain.

## Earlier retirements

GAE and hybrid Muon/Adam were already removed on September 10; full Muon remains.
Prioritized replay and generated-edgeguard integration were removed on September 7.
The [experiment index](../experiment_journal.md) links their preserved results.

## SGU and architecture search — September 18

Retired the uncommitted temporal/player SGU constructors, shared and channelwise
filter kernels, SGU tests, v23/v24 local imitation launchers, and the IL-only
microbatch plumbing introduced for these experiments. The existing LSTM gate/
sequence-projection optimizations, RL microbatching, FP16 critic repair and
other committed production changes remain. The current SGU+FFN run was stopped
at the user's request; its completion follow-up is paused.

The verified source archive is
`reports/triage/architecture_archive_20260918/discarded_code.tar.gz`, retained
both in the workstation checkout and under `/mnt/nvme-data/slippi-ai/` on
training-host. Its manifest records original file hashes and Git base
`0adc01388592d5be409ae39f95297e9d8c3964f2`. Full source copies and a restoration
patch accompany the archive. No experimental implementation remains in the
maintained model registry or learner configuration.

Detailed study scripts, logs and frozen source snapshots remain at their
existing ignored `reports/triage/sgu_v23_20260917/`, `sgu_revised_20260917/`,
`architecture_search_20260917/` and `sgu_ffn_20260918/` paths. Checkpoints stay
on training-host. Use a matching frozen study source to load an archived SGU
checkpoint; the maintained application no longer provides those constructors.
Research reports remain under `docs/research/` and dated observations remain
in the experiment journal. These archives do not authorize further runs.

## Recovery archive

The workstation archive is outside the repository:
`${SLIPPI_ROOT}-cleanup-20260917T035352Z/`.
It contains all 120 pre-cleanup changed/new files, SHA-256 manifests, the original
Git base, the working-tree patch, feature-retirement patches, and validation
records. Reconstruct historical code in a separate directory by extracting
`base.tar` and overlaying `before/`; consult its README for native dependencies
and retired launcher locations.

Ignored run artifacts and persistent league records remain at their existing
paths. They are machine-local evidence, not files shipped in a fresh clone.
