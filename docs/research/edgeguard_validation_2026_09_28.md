# Native edgeguard validation — September 28, 2026

The native implementation and bounded local model validation are complete.
The [review gallery](http://127.0.0.1:8017/tools/viewer/) serves 48 clips through
MSL's existing renderer, with format, start-family, defender and outcome filters.
See [environment rules](../edgeguard_practice.md) and [scenario ownership](../sim_scenarios.md).

## Final model sample

Checkpoint: `${SLIPPI_TRAINING_DIR}/discordbot/models/rl_doubles_d21_v6_72k`.
All roles use this same model, its trained character/name assignments, FP16 JAX,
21-frame delay and saved controller nerfs. Six equally sized diagnostic groups
cover both formats and all three families; this allocation deliberately differs
from the default 60/30/10 family sampler. Each group has 16 fixed rosters covering
all eight defenders twice and varied attacker/helper pairings and legal stages.

The final local run used 96 environments × 800 frames, one GPU with JAX
preallocation disabled and memory fraction .15, and bounded CPU affinity. It
completed 351 attempts over 76,800 simulated frames in 38.87 seconds end to end
(13.25 seconds in the rollout section, including warmup). These timing numbers
are workload diagnostics, not an optimization comparison.

| Setup | Completed | Defender recovery | Defender KO | Mean seconds |
| --- | ---: | ---: | ---: | ---: |
| 1v1 launch | 64 | 70.3% | 29.7% | 2.68 |
| 1v1 fall | 68 | 79.4% | 20.6% | 2.45 |
| 1v1 throw | 64 | 93.8% | 6.2% | 2.86 |
| 2v1 launch | 56 | 62.5% | 37.5% | 3.33 |
| 2v1 fall | 57 | 56.1% | 43.9% | 3.13 |
| 2v1 throw | 42 | 78.6% | 21.4% | 4.14 |

Endings were 111 ledge, 123 ground, 25 deep-air escapes, and 92 KOs. There were
seven attacker stock losses, zero timeouts, zero endings before the first
controllable frame, and no nonfinite policy logits or observed positions/percents.
All 48 retained traces replay exactly, including controller execution state.
One of the 96 initial lanes had not completed its first attempt at the bounded
run's end; other lanes also have unfinished final attempts. The rates above use
completed attempts, are length-censored, and describe self-play in this sample.
They do not estimate independent attacker strength or prove training gains.

## Corrections from visual review

The user correctly identified that the original edgeguard allowlist excluded
shield startup, attacks and character-specific actions, allowing a recovered
Peach to downsmash and then be counted as a later KO. The allowlist is removed.
Combo and edgeguard practice now share the forced-state classifier and a
native grounded escape rule: committed attacks, shields, dodges, grabs, item
use and character-specific moves end immediately; ordinary grounded movement
uses four free frames. Edgeguards retain protection during recovery landing
lag. Offstage voluntary moves remain part of recovery; airborne escape requires
deep stage coverage and excludes helpless falling.

Replaying the original `2v1_throw/attempt_007` with the corrected rules ends on
frame **481**, the first grounded **DOWNSMASH** frame, instead of continuing to
frame 731 and reporting a KO. The regenerated gallery contains that recovery.
Native regressions cover shield startup/hold/release/stun/reflect, attacks,
rolls, spotdodges, grabs, specials, protected forced states, landing lag,
offstage aerial continuation and deep onstage aerial escape.

Falling starts now sample 40–70 units beyond the edge, adding headroom for any
inward drift during delayed input so at least a 40-unit gap remains at first
control. Their target height at first control is lowered to −25..20 relative
to the ledge. The character/stage matrix validates the wider separation after
21 neutral frames.

Three launch clips exposed a renderer assumption that a previous frame always
exists for DamageFlyRoll rotation. Initial mid-tumble frames now derive rotation
from recorded velocity. All 48 final clips load without that exception; playback,
seeking and camera framing were inspected on representative clips. No camera
change was needed. The gallery uses the existing eight-minute display clock;
the caption supplies the actual drill duration and clips end at the native cut.

## Validation and provenance

- 2,112 native starts: all eight defender/primary-attacker combinations, legal
  stages, both formats and all three families; initialization, cold input and
  exact save/restore replay pass.
- Native source-check and native-smoke pass, including scenario RNG/copy/reset,
  stock sharing, capture eligibility, attacker-death continuation, truncation,
  escape-state and 30-second boundary checks. WebAssembly smoke/parity passes.
- Full native replay gate: 512/512 recordings, 4,721,700 frames, zero failures or
  errors, with all existing output locks matched. Four workers, 31.30 seconds.
- The full affected application pass had 59 tests. After the visual-review
  changes, 19 combo/edgeguard tests passed, followed by the two final edgeguard
  tests after retaining recovery-landing protection. PPO actor likelihoods,
  mixed scenarios, delayed inputs and exact exported traces are covered.

The final artifacts are under
`reports/triage/native_edgeguards_20260928/final/`; immutable sources/library are
under `final_candidate/`, with `final.log` and `final.exit`. `manifest.json`
contains the roster/name assignments and complete configuration. Native check
logs live in MSL's `reports/triage/native_scenarios_20260928/`; app logs use the
same relative directory in Slippi-AI.

Checkpoint SHA-256: `082cf187abcba0a5bddb8d7d4e826961de87068339d84800a30f8ce30b9fa11f`.

Native library SHA-256: `ff1b4b172bf1f314c0dcd9b712304df3f359a9bc68d0f9dea4f7e47f703491aa`.

Earlier artifacts remain preserved: `local/` is the original 356-attempt sample,
and `review/` is an intermediate 393-attempt sample which counted recovery landing
lag toward grounded escape. Both are superseded by `final/` and must not be mixed
with its rates. The initial server pilot and placement correction are recorded
in the [dated journal](../experiment_history/2026-09-28.md#native-scenario-ownership-and-edgeguard-environment--implementation-and-pilot).
All subsequent validation ran locally. No training or bot runtime was changed,
and no commit or deployment was made.

The local `edgeguard-viewer` tmux session intentionally remains available. To
restart this retained gallery if needed, use the simulator's `tools/viewer/server.mjs`
with `MSL_VIEWER_STATIC_ROOT` set to this task's `web/` directory, `PORT=8017` and
`OPEN=0`. Evaluation tmux sessions have exited; logs and traces remain on disk.
