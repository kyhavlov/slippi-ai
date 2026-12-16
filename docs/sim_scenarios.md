# Native simulator scenarios

All native training environments are explicit scenarios: full-game `1v1` and
`2v2`, fresh or captured `2v1` endgames, and `combo`, `edgeguard_1v1` and `edgeguard_2v1` practice, plus `team_save` drills. Different scenarios
may use the same format. Their names, allocations, setup, policy roles, rewards,
and metrics remain distinct throughout a mixed batch.

## Configuration

For a named run, source `scripts/msl_env.sh` and supply `--run=RUN.toml`
to `python -m slippi_ai.jax.rl.run`. Each `[[config.actor.scenarios]]`
table defines one group. The TOML reader preserves explicit dtype and
animation options. Omitting `max_step` leaves the outer loop uncapped.
Use `config.runtime.max_policy_updates` for a policy update limit.

Pass a JSON list with `--config.actor.scenarios='[...]'`, or load a file with
`--config.actor.scenarios=@path/to/scenarios.json`. The launcher resolves the
file into checkpoint configuration; resumes do not depend on the original file.
The [mixed example](examples/mixed_scenarios.json) shows full games, captured endgames and combos; the [edgeguard example](examples/edgeguard_scenarios.json) adds both edgeguard formats.

Each entry accepts:

| Field | Meaning |
| --- | --- |
| `type` | `1v1`, `2v2`, `2v1`, `combo`, `edgeguard_1v1`, `edgeguard_2v1`, or `team_save`; determines the team arrangement. |
| `name` | Unique identifier for layout, metrics, and capture links; defaults to type. |
| `weight` | Relative environment allocation, rounded to whole workers. |
| `stocks` | Starting stocks; defaults to four for full games/edgeguards and one for 2v1/combos. |
| `max_frames` | Native frame-ID limit; omitted inherits the launcher, `-1` disables it. |
| `policies` | Physical-player order: `main`, `opponent`, or frozen imitation `teacher`. |
| `characters` | Optional character-name list; otherwise inherits `sim_character_pool`. |
| `stages` | Optional stage-name list, cycled within the scenario. |
| `reward` | Overrides for shared `learner.reward` coefficients. |
| `adjudicate_timeouts` | Omitted follows whether this scenario uses terminal win rewards. |
| `capture` | Doubles-only bank settings: `capacity` and `warmup`. |
| `source` | A captured 2v1's doubles source scenario; omitted means fresh starts only. |
| `combo` | Combo-only sampling and defender-controller settings. |
| `edgeguard` | Edgeguard character pools, start family and defender-controller settings. |
| `team_save` | Recoverer and other-player character pools; see [team-save practice](team_save_practice.md). |

Default policy roles put the main learner on team 0 in ordinary matches and on
the attacker team in practice scenarios. Existing shared self-play (`opponent.train=True`)
resolves opponent roles to the main learner. A `teacher` role always stays
frozen and contributes no training rows. For example,
`"policies":["teacher","main","main"]` freezes a combo defender, while
`["main","main","main"]` explicitly trains all three perspectives.
The resolved roles are saved in the scenario list.

Counts use largest-remainder allocation in declared order. Positive entries
that receive no workers are rejected. Microbatch sizes must divide the actual
trained-player count, excluding frozen players. Mixed scenarios require async
environments. Current training policy excludes Fountain of Dreams from every scenario, including singles.

Combo settings are `defenders` (default all eight practice characters),
`attackers` (empty keeps the Fox/Sheik pair), `attacker_max_percent`,
`high_percent_probability`, and `defender_nerfs`. See [combo practice](combo_practice.md)
for distributions and native setup. Combo reward settings require
`handoff_damage_ratio=0`, set globally or in the scenario's reward overrides.

Full games, captured 2v1, combo and edgeguard groups can coexist. See [edgeguard practice](edgeguard_practice.md) for native setup and boundaries. A doubles scenario with `capture`
owns one bank; any 2v1 entry naming it as `source` draws from that bank. An empty
bank uses the existing fresh three-player start. Captures retain exact fighter
state, names, controller execution, and a recorded recurrent/input warmup prefix.
The prefix must cover the policy delay. Banks start empty on process restart.

## Animation visibility

To show techs, tech misses and grounded getups together while retaining
the ledge mask, use the following RL override. Without an override the
checkpoint's observation settings apply. The policy and its KL reference
receive the same observation filter and the saved policy carries it forward.

```toml
[config.animation]
mask_tech_chase = false
mask_ledge = true
```

## Conversion drills

Set `type` on an actor scenario. These drills use a terminal win reward of
one and zero damage and stock rewards by default. Scripted inputs are
excluded from policy training. During the initial action delay players see
the setup while the simulator supplies their inputs.

| Type | Setup and objective |
| --- | --- |
| `tech_chase` | P2 Sheik has down-thrown P1 Fox or Falco. The defender rolls, techs in place or misses the tech, then plays freely. Sheik must regrab or put the defender in hitstun before escape and within 90 frames of release. |
| `rest_punish` | P1 Puff has missed Rest. P2 must hit or grab before Puff wakes, then KO before escape. |
| `rest_wake` | In doubles, P4 must wake teammate P1 Puff with an unambiguous friendly hit. Puff must regain grounded control before an opponent hits or grabs it and live at least 90 frames after the wake. |
| `armada_shine` | P2 Fox must shine an offstage Fox or Falco charging up-B. The scripted defender tries to tech. The shine must be the last hit and kill within 90 frames. |

The Rest drills sample the other roles from the eight practice characters
unless `characters` limits that pool. The native Armada drill generates
starts. Policies trained with stored
fighter state require MSL bindings that expose `MslObservationPlayer.stored`.

## Ownership and extension points

| Code | Responsibility |
| --- | --- |
| `slippi_ai/sim_env/scenarios.py` | Typed scenario/setup configuration, JSON parsing, validation, saved-config migration. |
| `slippi_ai/sim_env/layout.py` | One compiled layout: environment/player slices, scenario IDs, roles, worker allocation, loss weights. |
| `slippi_ai/sim_env/scenario_runtime.py` | Thin `Match`, `Endgame`, and shared `Practice` host adapters. |
| `slippi_ai/sim_env/env.py` | Controller execution, native API calls and observations. |
| `slippi_ai/sim_env/jax_rollout.py` and `multiprocess_env.py` | Carry the layout through inference and CPU workers; transport metadata and report by scenario. |
| `melee-sim-light/src/runtime/scenario.c` and `edgeguard.c` | Seeded setup, counters, capture eligibility, stock-sharing inputs and drill boundaries. |
| `melee-sim-light/src/api.c` and `runtime/batch.c` | Native terminal-frame publication, deferred reset and scenario save/copy/restore. |
| `melee-sim-light/src/runtime/reward.c` | Batched reward dispatch, dense terms, stock weights, and terminal win/loss addition. |
| `slippi_ai/jax/rl/learner.py` | Resolve live defaults and scenario overrides, call C once per trajectory, then run PPO. |

The native scenario state owns fresh endgame percents, combo/edgeguard character
and percent sampling, setup, independent per-lane RNG, input-delay gating, stock
sharing, capture eligibility, end reasons and truncation metadata. Reset/copy/save/
restore preserve the relevant stream and counters. The final frame remains
visible on the ending call; the next step resets that lane without consuming an
old action. Optional `msl_batch_scenario_prepare` exposes the next roster for
host name assignment without clearing the current ending. C-only callers can
configure once and let reset sample automatically.

Python retains policy/name assignment, captured-state bank selection and history
transport (`endgames.py`), RNN/input-queue handling, and attempt reports/traces
(`practice.py`). It does not duplicate gameplay eligibility or escape rules.
Importing a captured endgame with `msl_batch_restore_start` preserves the receiving
scenario's future sampling stream; ordinary restore restores the entire state.
The native sampler retains the prior combo/endgame distributions, but its random
sequence is not NumPy-bit-identical to the former host sampler.

## Rewards and live changes

All final reward arithmetic runs in MSL C. Native rollouts carry full-precision
reward frames and an observation-time `scenario_id`; they do not calculate a
discarded KO-only reward. IDs survive trajectory batching and minibatches. The
learner calls C once per trajectory, selecting the appropriate configuration for
each row; PPO reuses the result across passes.

Shared weights are under `learner.reward`, including `stock_scale` and
`win_reward`. Individual reward coefficients, teacher KL and reward half-life
remain adjustable through `runtime_controls.json`, including absolute-update
ramps. There is no aggregate shaping multiplier.
Live values update shared defaults; explicit per-scenario overrides take
precedence for that scenario. Omitting a reward override reproduces the shared
objective. Independent scenario half-lives are not introduced.

Different numerical objectives for otherwise identical states can require
critic context; different desired actions can also require policy goal context.
The scenario migration itself changes no model inputs or checkpoint parameters.
Optional `value_function.combo_context` supplies a critic-only conditional value
correction for combo attempts, with ordinary-game continuation at artificial
cutoffs; see [credit rules](scenario_outcomes.md). The first edgeguard scenarios
can retain the ordinary combat objective; new objectives need their
model-context decision when designed.

## Metrics and migration

See [scenario termination and learning credit](scenario_outcomes.md) for the
audited ending conditions, terminal rewards, critic bootstraps, timeout/draw
rules and reset handling of every scenario type.

`actor.modes.<scenario>` reports counts, exposure, and warmup. Completed records
include `scenario` plus their existing `mode`/outcome fields. Endgame bank metrics
are keyed by source scenario. Practice artifacts live under
`scenarios/<name>/{attempts.jsonl,summary.json,matchups.json,traces/}`; interval
and cumulative reports use `scenarios` and `scenarios_cumulative`.

The old mix/combo fraction and setup flags have been replaced by the scenario
list. `run_lib.config_from_dict` migrates saved legacy actor settings and moves
the former top-level learner stock/win settings into `learner.reward`.
It preserves counts, physical roles, setup distributions, and capture settings.
Use this loader for old JSON launch configurations; new CLI launches use the
new fields. Historical commands in dated experiment records remain historical.

Rebuild MSL with `make python-release` when updating these bindings. The batched
reward API changed together with its C configuration; source and library must
be deployed together. This local refactor does not modify the running V53 job.
