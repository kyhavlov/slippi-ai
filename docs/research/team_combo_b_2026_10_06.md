# Team/combo B on Vast — October 6, 2026

B is running from the same original V55 imitation actor and repaired gamma-one
critic as A, with fresh Adam state. Actor LR is **5e-6** and critic LR remains
**1e-5**. Curriculum, character KL multipliers, pure terminal rewards, gamma one,
seed, stages, controllers, 2,304 environments × 80 frames, and 7,488 learning
perspectives in three microbatches of 2,496 match A. The run stops at 3,000
successful policy updates and retains checkpoints every 1,000 updates.

The only learner implementation change is optional `value_learning_rate`.
Omitting it preserves the original shared actor/critic LR. Tests verify default
compatibility, independent critic updates, and unchanged actor warmup/updates.
A and C continue using their unchanged pinned source. B's source is A's snapshot
plus this small LR field and its test. The exact original checkpoint and teacher
are verified by hashes; the native simulator is unchanged.

## Rental and measured performance

Instance **54477812**, machine **96453**, updated offer **53665708**:

- One RTX PRO 6000 Blackwell Server Edition, 96 GB, 600 W limit.
- EPYC 9754; measured CPU cgroup quota 61.44 CPU-equivalents.
- Processes use GPU-local physical CPUs 128–191 on NUMA node 1.
- $1.35185/hour with 50 GB disk, before small bandwidth charges.
- Python 3.11, JAX 0.10.0, Flax 0.12.7, Optax 0.2.8, and NumPy 2.1.3.
- training-host's libmelee/simplekv are copied into the pinned runtime.

All 19 focused remote tests pass. The full-size 24-update trial accepted all
actor/critic updates with finite state/metrics and unchanged teacher. Startup
compilation was substantially slower than training-host's, but steady training is
close enough to retain the rental.

| Matched early steady window | training-host A | Vast B trial |
|---|---:|---:|
| Wall-clock environment frames/s | 43,245 | 41,096 |
| Mean rollout seconds | 1.064 | 1.734 |
| Mean learner seconds | 3.047 | 2.585 |

The CPU/environment side is slower, while the GPU learner is faster. The
matched window uses updates after compilation and before the extra 16-update
full-state verification. A wider trial window including that verification and
its following transient slowdown measures 39,129 environment frames/s.
Production's matched early window measures **42,057 environment frames/s**, about
97.3% of A's measured rate. Roughly 3.7–3.9 hours of training is expected at these
rates; this is an estimate, not a duration guarantee. Initial rental budget is
approximately $6–7 including setup and artifact retrieval.

## Production and access

Production started at **12:22:13 UTC**, W&B
`s9oit9jm`.
Initial verification confirms original weights, zero optimizer moments/counters,
actor LR 5e-6, critic LR 1e-5 and gamma one. Full-state and teacher checks passed
at updates 1, 3 and 16. The first 47 rows are finite with 47 accepted actor and
critic updates and no rejections. Combined combo KO and all/combo/doubles hold
rates and counts are verified in W&B. These are startup checks, not a learning
progress conclusion.

Attach:

```bash
ssh -t training-host 'tmux attach -t team-combo-b'
```

Remote experiment: `/workspace/team-combo/experiment`.
Visible output is retained at `/workspace/team-combo/task/production.log`.
The disposable trial has completed and its tmux session is gone. This rental
has no Discordbot and does not require training-host's Discord priority guard.

## Automatic preservation and complete teardown

The user explicitly requested unattended retrieval and complete rental removal.
Local tmux **`team-b-cleanup`** runs a lightweight Python watcher independently
of model turns. It copies each immutable numbered checkpoint as it appears,
using compressed rsync and SHA-256 verification. On trainer exit, the remote
wrapper seals a manifest of checkpoints, final state, metrics, configs, pinned
source, logs and diagnostics. If final `latest.pkl` duplicates a numbered
checkpoint, it is represented locally by a verified hardlink.

Final files go to
`reports/triage/team_combo_b_vast_20261006/archive/` in the local repository.
The watcher validates every final file's size and SHA-256 before writing
`retrieval_verified.json`. Only then does it call `vastai destroy instance
54477812`, checking the instance's machine/label first, and confirm the instance
is absent from the account listing. Connection/copy/API failures are retried;
destruction is never allowed before artifact verification. The watcher stops a
production trainer that makes no update for ten minutes or exceeds five hours,
then follows the same preservation and cleanup path. Normal completion remains
the 3,000-update limit.

Local tmux **`team-c-handoff`** separately checks A every minute and starts the
already-prepared C after A's saved 3k endpoint and trainer exit. It verifies C's
initial state and first 16 updates. The prior five-minute model polling has been
replaced by these scripts. A **four-hour model backup** checks both watchers,
repairs failures if needed, and retires itself after B is preserved/destroyed and
C has a verified start. No claim about KV-cache retention is needed for routine
checks: they do not invoke the model.

The retrieval verifier was tested against complete/incomplete files and unsafe
paths. Final manifest creation, duplicate-checkpoint handling and destination
hardlink support were checked. Both live watcher probes pass; at the last
observation B was running and C was waiting for A. Teardown is armed, not yet
performed while B is training.

Evidence: `reports/triage/team_combo_b_vast_20261006/`, including
`performance_check.json`, `production_audit.log`, `wandb_metrics_verified.json`,
`cleanup_status.json`, and the watcher/launcher scripts. C handoff status is in
`reports/triage/team_combo_c_20261006/handoff_status.json`.


## Completion and teardown

B completed all 3,000 actor/critic updates at 16:11 UTC, in approximately 3h49m.
All logged metrics and final state are finite, with zero rejected updates and
an unchanged teacher. The local archive contains 479 SHA-256-verified artifacts
(5.88 GiB plus a hardlink for duplicate `latest.pkl`).

The backup check corrected two Vast CLI integration details: destruction needs
`--yes` even with `--raw`, and its response is plain text. After adding the flag,
instance 54477812 was destroyed and independently confirmed absent at
16:20:49 UTC. `retrieval_verified.json`, `deletion_confirmation.json` and
`overnight_completion.json` record the completed outcome. The watcher is finished
and the backup automation is paused. C's handoff and first 16 updates are also
verified; C remains running on training-host toward its 3k cap.
