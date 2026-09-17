# Retired training experiments

These paths were removed from maintained training code on 2026-09-17 UTC with
the user's approval. Historical checkpoints remain usable for inference.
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
