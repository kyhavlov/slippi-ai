# Pure win/loss joint RL preparation — September 30, 2026

Status: historical preparation and superseded initial startup. The user corrected
batch sizing; see the [final three-microbatch recipe](win_only_joint_2026_09_30.md).
The initial production run `b5nliote` is stopped with its artifacts retained.

## Initialization and counters

- Proposed run: `rl_win_only_2560x80_20260930`, new experiment directory and W&B run.
- Source: critic checkpoint loop step **8,265**, **8,264 accepted value updates**,
  zero policy updates. One earlier rejected critic update accounts for the gap.
- Actor: original v21 IL 900k actor with behavior-preserving clock/LGL migration;
  exact hash matches the frozen critic-run baseline.
- Critic: trained pure-win/loss weights from that snapshot, preserved exactly.
- Teacher: unchanged original v21 IL 900k, frozen; same teacher as warmup.
- Existing model architecture: actor 3 × 1536 `tx_like` layers, separate critic
  1 × 768; LSTM recurrence, GELU, feed-forward multiplier 2. Existing process-set
  opponent pooling (k=256) and simple embeddings remain unchanged.
- Initial run step **0**. Fresh policy and value Adam optimizers: both steps and
  all moments zero. New frame, update, rejection and loss-scale-history counters.
  Policy and value loss scales start at 1024. No additional burnin.
- The source snapshot is retained with its original counters. The launch seed
  contains only actor/critic parameters, their model configuration and name map,
  new RL configuration, step zero, and the explicit gamma-one runtime override.
- First training record is loop step 0; accepted optimizer counts become 1 after
  that first update. The 8,264 warmup updates remain provenance, not an offset.

## Optimizer and rollout

| Setting | Value |
| --- | --- |
| Adam learning rate | 0.00001, policy and critic |
| Policy-gradient weight | 3, raw advantages |
| PPO | 1 epoch, 1 batch per rollout |
| PPO clipping | log probability ratio clipped to ±0.01 |
| Actor KL penalty | beta 0.3 |
| Hard mean actor-KL rejection threshold | unbounded; nonfinite guards remain active |
| Teacher KL | global 0.01, no annealing, character multipliers below |
| Reverse teacher KL / entropy bonus | 0 / 0 |
| Value cost | 1 |
| Separate win-probability head | disabled |
| Policy / optimizer burnin | 0 / 0 |
| Environments × rollout | 2,560 × 80 frames |
| Async environment workers | 40 × 64 environments |
| Learning / frozen perspectives | 7,232 / 256 |
| Learner / teacher / value microbatch | 1,808 each: four main-perspective chunks |
| Policy / teacher / value compute | FP16; dynamic policy and value loss scaling |
| Update protection | policy/value rollback for invalid updates; fatal forward/metric errors stop with diagnostic snapshots |
| Fused / data parallel | false / false |
| Agent inference | GPU, batch_steps 8, packed arguments |
| Reaction delay | 21 frames |
| Seed | 2026093001 |

Teacher KL: Fox multiplier 2 (effective .02); Yoshi, Marth, Jigglypuff and
Peach .5 (effective .005); Sheik, Captain Falcon and Falco 1 (.01).

Controller nerfs remain enabled: shared and independent delay probabilities
.02 each, placement noise 1 unit with 4-frame correlation, SDI repeat 6 frames.

## Objective, clock and match rules

Terminal win/loss/draw reward is **+5 / −5 / 0**. Damage, stock, approach,
ledge, stalling, Zelda, handoff and teammate-help shaping are all zero.
Discount **gamma = 1**, supplied by `runtime_controls.json` with
`reward_halflife: null`. The static legacy half-life field is 60 seconds but is
explicitly overridden; the launcher verifies the effective discount is one.

Full matches last eight minutes (28,800 frames). Genuine simultaneous team
elimination is a terminal zero-reward draw with no bootstrap. Ordinary timeouts
use the existing deterministic stock/percent/physical-port resolver and the
2v1 survivor rule. More than 60 ledge catches by any team member forfeits a
timeout; both teams exceeding the limit falls back to ordinary resolution.
Clock and per-player ledge allowance/exceeded observations are enabled; ledge
counts survive stocks and saved starts.

Fresh practice starts use a uniformly randomized 4–7 minutes remaining and
zero prior ledge catches. Existing practice death-entry, escape and 30-second
cut bootstraps and deferred resets are preserved. No new practice sampler.

## Curriculum

| Scenario | Environments | Learning / frozen IL defender |
| --- | ---: | ---: |
| Combo | 640 | 512 / 128 |
| Edgeguard 1v1 | 320 | 256 / 64 |
| Edgeguard 2v1 | 320 | 256 / 64 |
| Full 2v2 | 640 | self-play |
| Full 1v1 | 512 | self-play |
| Regular 2v1 | 128 | self-play |

Learning self-play policies update each rollout. Frozen IL defenders occupy
20% of each practice family. Full 1v1/2v2 starts use four stocks; combo, regular
2v1 and 2v1 edgeguards use one stock each; 1v1 edgeguards independently sample
1–4 stocks per player. All formats explicitly use the five doubles stages; FoD is excluded everywhere.
Combo attackers/defenders use all eight characters, attacker percent cap 150,
high-percent probability .2; edgeguards retain mixed starts and the approved
sampler. Defender nerfs remain on.

All eight characters and 17 character/name pairings remain enabled:

| Character | Names |
| --- | --- |
| Fox | Master Player, Cody, Ralph, Dragunov |
| Falco | Master Player, Ralph |
| Sheik | Darkatma, Tempo |
| Marth | Dragunov, Master Player |
| Peach | Darkatma, Master Player |
| Captain Falcon | Ralph, Master Player |
| Jigglypuff | Dragunov, Darkatma |
| Yoshi | Amsa |

## Runtime and artifacts

Production has no step, policy-update or runtime cap. Log every 30 seconds,
rolling checkpoint every 120 seconds, retain numbered checkpoints every 1,000
policy updates. No value-only numbered checkpoint interval. Return calibration
and scenario metrics remain enabled. Use the Discord-priority wrapper, disabled
GPU preallocation, and a named tmux session when the user requests launch.

Artifacts on training-host are under
`/mnt/nvme-data/slippi-ai/reports/triage/win_only_joint_prep_20260930/`:
`initial.pkl`, `critic_source.pkl`, `prepared.json`, `joint_config.json`,
`runtime_controls.json`, `launch.py`, `environment.sh`, `joint.sh`, pinned
`source/` and `native/`. The same directory relative to the local repository
contains review copies and the disposable local check. The source/runtime is
copied from the verified critic-guard runtime; no training implementation edits.

Initial checkpoint SHA-256:
`2cd7438bc2b398591a2d4519bfb8652aec58ca0bda29ee16bc1705e6a9c88e5d`.

Validation passed: the actual restore path preserved exact actor/critic/teacher
hashes, both optimizer steps and all Adam moments were zero, both loss scales
were 1024, all rejection/scale-history counters were zero, and effective gamma
was one. The disposable 80 × 80 local check completed three accepted actor and
three accepted critic updates, with metric steps 0, 1, 2, unchanged teacher and
finite parameters/optimizer state/metrics. The prepared production seed hash
is unchanged. Server verification matched all 2,104 runtime manifest entries;
the production experiment directory remains absent. Launcher Python and shell
syntax checks passed. Evidence: `check_local/initial_verification.json`,
`check_local/verification_final.json`, `check_local/metrics.jsonl`,
`server_verification.json`, and `runtime_manifest.json`.

This check used 80 environments and 226-perspective microbatches locally; it
is not a full-size production joint-RL benchmark or a playing-strength test.
The critic-only run was subsequently stopped for the authorized launch below.

## Authorized launch adjustments

The user approved production launch with baseline teacher KL .01, logging every
30 seconds and FoD excluded from every scenario. The prior .0025 / 20-second
local canary remains historical evidence for the unchanged restore/update path;
`launch_tweaks_verification.json` verifies the final recipe and all nine explicit
stage lists. Seed parameter hashes remain identical; its file hash changed only
because the embedded RL configuration changed. Production validation follows.
