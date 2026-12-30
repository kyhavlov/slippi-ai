# Native simulator scenarios

All native training environments are explicit scenarios: full-game `1v1` and
`2v2`, fresh or captured `2v1` endgames, and `combo`, `edgeguard_1v1` and `edgeguard_2v1` practice,
plus [replay practice](#replay-practice) and the [conversion drills](#conversion-drills). Different scenarios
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
| `type` | `1v1`, `2v2`, `2v1`, `combo`, `edgeguard_1v1`, `edgeguard_2v1`, `replay_1v1`, `replay_2v2`, [`ledge_save`](#ledge-saves), [`puff_wake`](#generated-puff-wakeups), or a [conversion drill](#conversion-drills). |
| `name` | Unique identifier for layout, metrics, and capture links; defaults to type. |
| `weight` | Relative environment allocation, rounded to individual environments for mixes containing a replay bank or ledge saves and whole workers otherwise. |
| `stocks` | Starting stocks; defaults to four for full games/edgeguards and one for 2v1/combos. |
| `max_frames` | Native frame-ID limit; omitted inherits the launcher, `-1` disables it. |
| `policies` | Physical-player order: `main`, `opponent`, or frozen imitation `teacher`. |
| `characters` | Optional character-name list; otherwise inherits `sim_character_pool`. |
| `stages` | Optional stage-name list, cycled within the scenario. |
| `reward` | Overrides for shared `learner.reward` coefficients. |
| `wake_bonus` | Peak helper credit in doubles stocks. Optional for `2v2` (default off) and `puff_wake` (default 0.1). See [Rest wake bonus](rewards.md#rest-wake-bonus). |
| `adjudicate_timeouts` | Omitted follows whether this scenario uses terminal win rewards. |
| `capture` | Doubles-only bank settings: `capacity` and `warmup`. |
| `bank`, `tasks` | Replay bank path and optional list of task names. |
| `source` | A captured 2v1's doubles source scenario; omitted means fresh starts only. |
| `combo` | Combo-only sampling and defender-controller settings. |
| `edgeguard` | Edgeguard character pools, start family and defender-controller settings. |

Default policy roles put the main learner on team 0 in ordinary matches and on
the attacker team in practice scenarios. Existing shared self-play (`opponent.train=True`)
resolves opponent roles to the main learner. A `teacher` role always stays
frozen and contributes no training rows. For example,
`"policies":["teacher","main","main"]` freezes a combo defender, while
`["main","main","main"]` explicitly trains all three perspectives.
The resolved roles are saved in the scenario list.

Counts use largest-remainder allocation in declared order. Positive entries
that receive no environments are rejected. Microbatch sizes must divide the actual
trained-player count, excluding frozen players. Mixed scenarios require async
environments. Current training policy excludes Fountain of Dreams from every scenario, including singles.

### Historical opponents

Compiled async MSL supports the pool with 18/6 actors and with 19/4 looped
actors. Scripted practice requires chunk recording. The looped path supplies
the committed inputs and observation history for each decision. Other actors
use the 18/6 recorded block.
For one PPO epoch per rollout, set
`config.opponent.type = "self"`, `train = false`, and a positive
`pool_interval` in **accepted actor updates**. Zero (the default) leaves
existing opponent modes unchanged. Assign `main` to every self-play seat.
For games against a frozen policy assign one whole team to `opponent`,
or to `teacher` to pin it to the original imitation model. Split a format
into separately named scenarios to allocate both kinds of game. For example,
`["main", "opponent", "opponent", "main"]` freezes P2 and P3 together.

One actor samples the learners. A second vectorizes the frozen seats in
four equal groups. The first always plays the imitation model. The other
three start from imitation and rotate in order. With `pool_interval = 1000`
the groups at actor update 3000 contain imitation and snapshots 1000,
2000, and 3000. At 4000 the first snapshot is replaced. Allow enough
updates between replacements of the same group for its games to finish.
Only newly starting games use a replacement. The previous weights keep
serving unfinished games, including their delayed inputs and recurrent states.
Names and characters still change only at game boundaries.

Snapshots are saved in the RL checkpoint. Restarting loads those weights
and begins fresh games as usual. Keep the same teacher. Changing a positive
interval to another positive interval preserves all snapshots. The next
rotation replaces the oldest snapshot on the next multiple of the new
interval. The checkpoint records the schedule so subsequent resumes can
still validate every slot against the accepted actor count.
A new run can enable the pool when explicitly restoring a pre-policy
checkpoint from a run without a pool. Verify that the teacher, reward and
discount match and keep the completed critic burn-in threshold.
`actor.opponent_pool.slot_N` reports the snapshot update and how many
seats are still waiting for a new game during that rollout.

For the V72 layout, 612 of 3044 environments use a frozen or scripted
opponent. They supply 986 of the 8448 learner seats before warmup and
other loss masks. The other 896 seats only participate in inference.
The learner, value network and KL teacher each use three batches of 2816.

### Practice settings

Combo settings are `defenders` (default all eight practice characters),
`attackers` (empty keeps the Fox/Sheik pair), `attacker_max_percent`,
`high_percent_probability`, `platform_grabs` and `defender_nerfs`. See [combo practice](combo_practice.md)
for distributions and native setup. Combo reward settings require
`handoff_damage_ratio=0`, set globally or in the scenario's reward overrides.

Full games, captured 2v1, combo and edgeguard groups can coexist. See [edgeguard practice](edgeguard_practice.md) for native setup and boundaries. A doubles scenario with `capture`
owns one bank; any 2v1 entry naming it as `source` draws from that bank. An empty
bank uses the existing fresh three-player start. Captures retain exact fighter
state, names, controller execution, and a recorded recurrent/input warmup prefix.
The prefix must cover the policy delay. Banks start empty on process restart.

## Generated Puff wakeups

The optional `puff_wake` group uses a real Rest KO from randomized doubles
positions. It has a separate bank and scoring path from `rest_wake` and human
`replay_2v2` samples. Build the [native adapter](../slippi_ai/msl/README.md), then generate
both banks using the exact shared library that will restore them.

```sh
source scripts/msl_env.sh
python scripts/experimental/generate_puff_wake.py practice.zip --partition practice --cycles 20
python scripts/experimental/generate_puff_wake.py evaluation.zip --partition evaluation --cycles 4
python scripts/eval_replay_practice.py evaluation.zip outcomes.jsonl \
  --model "$policy" --opponent "$policy" --tasks rest
```

Each cycle gives each of ten helpers five floor, four side-platform and one
top-platform Rest. Practice and evaluation draw from separate seed streams.
The victim starts in airborne hitstun from a seeded downward launch.
Puff takes a short step under the victim, crouches and uses Rest on frames
9–12. Keep only actual Rest KOs with the victim still falling in hitstun
immediately before contact. The helper and onstage opponent dash dance,
hop or attack. The generator checks actual movement in each 12-frame
interval and rejects idle handoffs. The helper is 15–65 units from Puff.
The surviving opponent is at least 90 units from Puff and 60 from the helper.

Half the starts put the remaining opponent off the opposite ledge.
They drift in and may jump before handoff. At handoff the opponent
is 8–25 units outside. From the observation driving the first live
input through handoff, the helper is at least 70 horizontal units from
that ledge and at least 25 units closer to Puff than to that ledge.
Test a separate 60-frame continuation requiring neutral onstage players
to settle safely and offstage opponents to return by holding in and using
their jump if reserved. Discard these inputs before policy play.
The banks use fixed port roles of victim, helper, Puff and remaining opponent.

```toml
[[config.actor.scenarios]]
type = "puff_wake"
bank = "practice.zip"
weight = 8
wake_bonus = 0.1
```

Weight is relative to the other groups. All four seats use the current policy.
Only the helper contributes actor and value targets in this drill. Use the
full ten-character roster. The actor reads the recorded lead-in length from
the bank and aligns it to the policy delay and chunk size. The first live
input always executes at the same handoff within a given opening.

For ordinary games, set `wake_bonus = 0.1` on each desired `2v2` scenario,
including the frozen-opponent group. Each learning teammate can earn the
bonus on each distinct Rest. All normal learning seats retain their losses.

The first unambiguous friendly hit that interrupts the opening Rest pays
only the helper, up to 0.1 of a doubles stock by default. The bonus is the
same at any point during Rest. Hits dealing up to 10% receive full credit.
Credit drops linearly to 50% at 15% damage and stays there for harder hits.

Set `wake_bonus = 0` to disable the bonus. Stock losses still cost the usual
amount. A hit, a positive bonus and
a safe wake are different metrics. Evaluation requires a wake, recovery by the
existing safety check and both teammates surviving the 120-frame wake check.
During training the usual 60-frame aftermath can end early once Puff is awake,
both allies still have their starting stocks and currently satisfy the recovery
safety check, and all four ally–opponent distances are at least 55 units in
the stage plane. A prior safe frame alone is insufficient. These cuts bootstrap
the value function. Events carry `safe_cut` and the live wake diagnostic can
count a recovered friendly wake at this cut. Only completed survival checks
establish the full evaluation result. The cutoff does not apply to other drills.

## Ledge saves

Use a three-seat `ledge_save` group with the full ten-character roster.
Both 18/6 and looped 19/4 policies can play the same scripted openings.
All three seats use the learner.
The opening generator lives in `slippi_ai/sim_env/experimental/ledge_openings.py`.
It also drives the separate paired recovery evaluation.

```toml
[[config.actor.scenarios]]
name = "ledge_save"
type = "ledge_save"
weight = 8
ledge_openings = [
  { type = "occupied", probability = 0.5 },
  { type = "shine", probability = 0.5 },
]
policies = ["main", "main", "main"]
stages = ["POKEMON_STADIUM", "YOSHIS_STORY", "DREAMLAND", "BATTLEFIELD", "FINAL_DESTINATION"]
```

Each lane draws a start type independently at reset. List each type once
and give it a probability. The probabilities must sum to one. Each type
uses its own shuffled roster cycle. The example gives both types equal
probability per start. Shorter episodes consume fewer frames.

Omitting `ledge_openings` selects only `shine`, where Fox shines the recovering
teammate out of a jump and takes the ledge.
Fox has one or two stocks. Each teammate has one. Each cycle shuffles
both ledges and five stages for each of seven recovering characters, with
each of ten savers appearing once per recovering character. The matchmaker
chooses the actual training tags after the characters are known.

Set `ledge_max_percent = 150` inside a ledge-save group to vary damage to
the recovering player. The value caps percent after the opening. Occupied
starts sample uniformly from 0 through the cap. Shine starts sample from
0 through the cap minus five before Fox deals 5%. Zero or an omitted field
keeps the fixed start (0% before the opening). Use `--max-percent 150`
in the roster evaluation for the same distribution. Sampling follows the
roster shuffle, so a fixed seed still picks the same setups and profiles.

Inputs transfer separately. Times below are frames after shine contact.

- The recovering teammate takes over after six frames of hitlag. Marth
  instead uses the +12 setup and scripted side-B into up-B through frame +89.
- The saver takes over at +18 for aerial starts and +30 for grounded starts.
- Fox takes over after the scripted roll input. When a hit or grab interrupts
  a script after the initial shine, the script ends and neutral fills any
  remainder of the current six-frame block. Already queued policy decisions
  still have their ordinary delay.

The adapter aligns the opening to the first predicted input. Mid-block
resets add up to five frames at 18/6 or three at 19/4. Individual scripted
releases can fall inside a four-frame block. Recorded inputs feed action
history. Scripted transitions are masked
out of the policy and value losses. Live play uses the ordinary configured
match reward. A return or death allows 60 follow-up frames. Native match ends
take precedence. Artificial cuts, including the 420-frame limit after contact,
bootstrap from the value function.

The per-attempt log is `scenarios/ledge_save/attempts.jsonl` under the run.
Success requires a teammate hit and a living saver when the recovering player
first reaches safety. If either player enters a KO animation before or on
that frame, the attempt fails even if the stock counter has yet to change.
A death after the first safe return does not revoke credit.
Training and evaluation share the replay edgeguard
check in `replay_scores.recovery_safe`. It accepts ledge, control on stage
or sustained control above center. Touching ground during landing lag or
hitstun is insufficient. The log records `ally_percent` after the opening,
`saver_alive_at_return` on recovery and `survived` at the later cutoff.
Later losses still affect the reward. Hitting only the guard earns no direct
save. A teammate hit need not have caused the recovery.
Use the separate paired evaluation to check whether removing the intervention
changes the result.

Run `tests/ledge_training_test.py` for frame parity and reset checks and
`scripts/experimental/check_ledge_roster.py` for the scripted openings.
Source `scripts/msl_env.sh` from the project root first.

### Occupied ledge (experimental)

Use the matching MSL release build. Every attempt records `opening`.
One group reports aggregate, `shine` and `occupied` metrics separately.
Earlier shine-only logs omit the opening field.
The recovering player falls toward stage with one jump, spends it after 5–10
visible frames (reset alignment), then gets control during descent. The
actor chooses the recovery, including when and how to use up-B. Peach has
spent float and Marth has spent the first side-B lift. No opening hit occurs.

One round contains 140 starts. For each supported pair, the ten savers
are shuffled over five stages and both sides. The clock origin is 18 frames
after the ordinary evaluation lead-in starts. The saver takes control at
+6 on aerial starts and +12 on grounded starts. The approach starts 12 or
18 frames earlier than in the shine setup, respectively, preserving the
saver’s movement and animation frame at handoff. The following times use
the same origin.

| Recovering player | First live input | Ledge guard | Guard roll |
|---|---:|---|---:|
| Falcon | +18 | Fox, Sheik, Falcon or Marth | +60 |
| Marth or Bowser | +30 | Fox, Sheik, Falcon or Marth | +60 |
| Sheik | +30 | Fox | +90 |
| Peach | +48 | Fox | +102 |

The guard is on ledge at the first observation. Fox refreshes with one
or two firestalls, Sheik regrabs during vanish startup, and Falcon and
Marth jump from beneath the lip. All use normal controller inputs.
The guard is handed off on the roll, or earlier on interruption. The
training log uses `guard`, `guard_stocks` and `guard_hit` for
this variant. Shine retains `fox_stocks` and `fox_hit`.

From the Slippi-AI root after sourcing the environment, run
`python scripts/experimental/check_ledge_roster.py --opening occupied`
for deterministic free and blocked recoveries. For a policy check, use
`python scripts/experimental/eval_ledge_roster.py OUT MODEL.pkl --opening occupied --rounds 1`.
Optional `--guard` and `--ally` take uppercase character names. The paired
evaluation tests a free ledge, a blocked ledge without help and live play.
The CSV separates `direct_save` from guard-only and unaided returns.
`survived_60` reports both players alive 60 frames after a return when
that much of the trace is available. It does not gate credit. The additional
`replay_reached` test replays identical teammate inputs under the opposite
ledge condition or without help. It cannot predict how the policy would
respond to a different state.

## Replay practice

The default match-time observation follows the original replay clock through
the recorded lead-in and live control. It is the original frame divided by
28,800 (eight minutes), clamped to [0, 1]. An explicit `max_frame_id` overrides
the clock length, with `-1` for unlimited time. This only changes the observation
on replay-backed starts. The bank, native state, ledge counters and scenario
ending rules stay intact.

A bank contains compressed simulator saves, recent observations and controller
history. Build it from the canonical catalog and one or more roots containing
the regenerated archives. Use the same simulator build for extraction and
playback, including stored fighter fields and contact attribution. Native
saves contain callback offsets. The loader checks the SHA-256 of the loaded
binary before restoring a state. Rebuild the bank from the original replay
sources if the fingerprint is absent or different. Use the
corpus split seed and test fraction from the imitation config.

```sh
python scripts/replay_practice_bank.py "$catalog" source.zip "$regenerated"
python scripts/verify_replay_practice.py source.zip checks.jsonl
python scripts/pack_replay_practice.py source.zip checks.jsonl bank.zip \
  --imitation-seed 53465365 --test-ratio .01
python scripts/eval_replay_practice.py bank.zip outcomes.jsonl \
  --model "$policy" --model "$base" --opponent "$base"
```

To grow practice without changing the benchmark, add `--exclude bank.zip`
and optionally `--tasks rest grab_break_ko` to the first command, check the new
source and pack to a new file with `--extend bank.zip --count 0`. The packer
copies previous entries, rejects existing games and excludes the imitation
test split from practice. Evaluation uses different games from practice but
can include games seen in imitation. Keep the bank with the config for resumes.

The builder records one event per game per task, varying the handoff by zero
to five frames. Verification checks the recorded continuation and a second
branch with the intervention player's controls neutralized. Packing rejects
failed positive controls and outcomes already committed at handoff. Controls
are a screen for obvious automatic conversions. Other players follow the
recording during that screen. The Armada drill also scripts the defender's
recovery during live play.

| Task | Handoff and technique diagnostic |
| --- | --- |
| `dair`, `up_b` | After the previous hit. Marth must hit again and KO before recovery. The human finisher only determines the pool. |
| `marth_gimp` | After the launch, before interception. Finish the stock with a new hit before the spacie recovers. Evaluation and RL practice end on either KO or safe recovery, with a 30-second (1,800 live frame) safety limit. |
| `armada_shine` | After the launch. The defender follows the recorded approach until the interception, then aims toward stage and attempts a wall tech after a shine. Give the scripted defender the teacher slot. In a dedicated `armada_shine` replay group, set `live_armada_defender = true` to give the defender to its assigned policy after the replay lead-in. |
| `sheik_peach_needle_float` | An early or later handoff before a recorded float approach. Both teammates choose their inputs. The replay detector scores the shape of the approach separately from the optional contact reward. Dedicated V72 lanes time the human opening offline. Give a short opening 59 live frames and a longer or untimed opening 120. End on the fixed clock with value bootstrap, or earlier on a real match ending. With 84-frame rollouts the first policy observation normally lands at frame 0 or 6. The decision executes 18 frames later. Recorded history includes at least the previous six inputs. A match ending can temporarily change the phase. |
| `sheik_diagonal_needle_ko` | Opt in with `--tasks sheik_diagonal_needle_ko`. A grounded Sheik faces an offstage recovery before the first jump and downward volley. Track `needle_release`, `needle_hit`, `needle_ko` and ordinary defender `ko` separately. Practice cuts after at most 108 live frames with normal value bootstrap. Evaluation allows up to 1,800 live frames. |
| `fox_shine_gimp` | After the setup. Count a live hit and KO before recovery. The separate `shine_ko` diagnostic requires an offstage shine as the last hit within 90 frames of the KO. |
| `rest`, `shield_break` | Wake the disabled partner with friendly contact, see them recover and keep both partners alive for 120 frames after contact. |
| `teammate_save_candidate` | Hit the helpless offstage partner and get them back to safety within 180 frames. This does not establish certain death without help. |
| `grab_break_ko` | Begin in a hold. The helper must break the grip without also hitting the captive. Require a KO within 300 frames without another hit or recovery. |
| `throw_body_candidate` | Begin in a hold. Detect the thrown player's collision with the other opponent by damage source, throw timing, hitlag, combo or move change and proximity. This is a proxy. |

An example entry for an existing RL config follows. In singles use
`type = "replay_1v1"` and `policies = ["teacher", "main"]`. Use one scenario
per task to control shares separately. A list of tasks samples uniformly
over eligible starts in the combined pool. Set `balance_demonstrations = true`
to draw equal shares of demonstrated and opportunity starts from a bank
containing both. This changes practice sampling only.

Replay groups inherit ordinary combat rewards. Strict technique detection
stops independently of live play. For example, a throw ends the grab-break
attempt in the diagnostic while the policy continues playing for up to
360 frames after release and can earn a KO by any means. Held-out wakeup comparisons retain the full 120-frame check. When
practice cuts earlier, count a wake after both partners survive the full
60-frame recovery tail. The six shine,
grab and rescue drills retain 60 frames after target death or safety
(except that returning to safety does not end a grab punish). A subsequent
death takes precedence. A real match result ends immediately. An artificial
cut uses the critic at the final live observation. `frames` covers live
play, `live_frames` covers the technique diagnostic, and `target_death`
records a stock loss even after the diagnostic ends.

```toml
[[config.actor.scenarios]]
name = "wake"
type = "replay_2v2"
bank = "bank.zip"
tasks = ["rest"]
weight = 0.001
policies = ["teacher", "main", "main", "teacher"]
```

Role order is opponent, initiator, partner, opponent. The grabber initiates
a grab break and the helper initiates a wake or save. Both teams use live
policies from handoff in doubles. For a standard 60-frame bank, alignment
leaves 54–59 recorded frames at 18/6 or 56–59 at 19/4. The first live input
uses the observation 18 or 19 frames earlier, respectively. A grab can already be in
effect when the initial decision still sees its approach. Replay history
contributes no policy or value targets. Training samples the practice
partition and evaluation enumerates the evaluation partition. The evaluation
CLI uses 18/6 policies, a shared name allowlist and SDI limits only.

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
starts. Use the verified replay-practice bank above for human starts.
The early standalone evaluator in `scripts/experimental/eval_armada_shine.py`
can reproduce native-seed experiments and older version-3 Armada banks.
Those archives lack a binary digest. Use only the exact build that produced
them. They are separate from the verified training format. Policies trained with stored
fighter state require MSL bindings that expose `MslObservationPlayer.stored`.

## Ownership and extension points

| Code | Responsibility |
| --- | --- |
| `slippi_ai/sim_env/scenarios.py` | Typed scenario/setup configuration, JSON parsing, validation, saved-config migration. |
| `slippi_ai/sim_env/layout.py` | One compiled layout: environment/player slices, scenario IDs, roles, worker allocation, loss weights. |
| `slippi_ai/sim_env/scenario_runtime.py` | Thin `Match`, `Endgame`, and shared `Practice` host adapters. |
| `slippi_ai/sim_env/env.py` | Controller execution, native API calls and observations. |
| `slippi_ai/sim_env/jax_rollout.py` and `multiprocess_env.py` | Carry the layout through inference and CPU workers; transport metadata and report by scenario. |
| `slippi_ai/msl/native/runtime/scenario.c` and `edgeguard.c` | Seeded setup, counters, capture eligibility, stock-sharing inputs and drill boundaries. |
| `melee-sim-light/src/api.c` and `runtime/batch.c` | Native terminal-frame publication, deferred reset and scenario save/copy/restore. |
| `slippi_ai/msl/native/runtime/reward.c` | Batched reward dispatch, dense terms, stock weights, and terminal win/loss addition. |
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

The adapter computes final rewards in C. Native rollouts carry full-precision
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

### Needle-float variations

Run `scripts/experimental/augment_needle_float.py OUTPUT TAPE_DIR` with
`open-sources.json` and `late-sources.json` in a fresh output directory.
The tape directory supplies `clean-events.jsonl` and `tapes/<game>`.
Use the same MSL release as training. Only practice games get variations.

Percent edits precede the complete recorded history. For early-game
character swaps, replay one opponent from game initialization with the
recorded inputs. Verify the setup, restore the save and replay the suffix.
A variant must reproduce the coordinated approach, which must disappear
when either teammate's live inputs are removed. A rewarded hit is optional.

Draw a human opening uniformly, then a type available for that opening,
then one example of that type. On symmetric training stages, half the
draws reflect the policy view, recorded stick inputs and live controls.
The simulation stays in its original coordinates. Skip Yoshi's Story
because the moving cloud is tied to the game clock. Held-out games
always use the original orientation, roster and percents.

### Needle support

`needle_support_bonus` defaults to zero. The adapter credits both allies once per
Sheik volley when a needle hits an opponent or their shield within 60
units of a floating teammate Peach. Distance is measured between fighter
positions at collision. Float aerials count in either direction. An earlier
miss or distant hit leaves the volley eligible. The opponent receives no
extra penalty. The same rule applies in full games and drills. A value of
`0.02` is in stock units, so each ally receives +0.01 at standard doubles
scaling. Only live transitions pay. The replay formation label is independent.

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

Run `bash scripts/build_msl.sh` when updating these bindings. The batched
reward API changed together with its C configuration; source and library must
be deployed together.

## Target switching

Before selecting or grading starts, read the [gameplay review guide](research/target_switch_review.md).
It records the reviewed counterexamples, including covering an escape route,
coming back to finish an edgeguard and getting carried into range by knockback.

This experiment uses human starts exclusively. Supply validated four-player MSL replay tapes
from deduplicated games, one .bin file per game. The script uses the MSL
replay tape format, not raw Slippi files. Activate the project environment
and use the same MSL library as the actor.

```bash
python scripts/mine_target_switch.py tapes/ switch.zip --clear-rotations --seed 32767 --evaluation-fraction 0.2
```

The active miner collects launches only. The earlier teammate-assist
experiment is archived. Any future assist starts should be an optional
selection mode of this same miner and use the same simulation runtime.
Previously built evaluation banks still load, including historical grab
starts. Use the launch bank for V65 practice.

For a stricter review bank, add `--clear-rotations`. Both players in the
second fight must start at least 60 horizontal units away and remain on
that side at least 45 units from the focal player's original position
through +48 in the human replay. Exclude dashes, runs and special landings
at handoff. Require under 6 units of total horizontal travel in the prior
six frames, counting both directions even on a reversal. A normal attack
or aerial landing at the fork must change action within 18 frames. These
checks preserve the usual 80-unit maximum opponent gap. For launches,
the old opponent must stay at y ≥ 30 through +45 and regain control at
y ≥ 40 within 100 units of the edge. Exclude deaths within 45 frames
including that first free frame. Keep the other pair within 65 units
of one another for the first 36 frames. The filter never checks the model
rollout or requires a human switch. Use the same bank across models.

Use `--holdout FILE` to reserve reviewed games for evaluation. Supply
one manifest `recording` ID per line. It hashes the frame stream, including
controls and RNG. Rebuilding the header for a new patch profile preserves
this ID. The full tape SHA256 stays in `tape` for provenance. An exact
tape hash is also accepted if that tape is present. Unmatched IDs stop
the build. For older archives, compute `recording_id` from the original
tapes before rebuilding. Existing banks retain their stored partitions.
A seeded draw assigns the whole recording to one partition. Deduplicate
different recordings of the same game upstream. Keep the bank and its
original library for paired comparisons.

```toml
[[config.actor.scenarios]]
name = "switch"
type = "target_switch"
bank = "switch.zip"
weight = 0.001
```

The example weight is illustrative. The default is four `main` seats.
All four learn after handoff. The history warms up the actor and is masked
from both policy and value targets. Training samples only practice rows.
The first live input uses the observation at −18 for 18/6 or −19 for 19/4.
The fork restores
the full simulator state with original fighters, percent and ports. The
runtime maps the original controller and observation order into team roles.
Fighters and followers move by storage slot. Item owners refer to source
players and must follow the inverse port permutation. The simulator frame
stays in native order. Unowned items stay unowned.
Both teams play up to 360 live frames, with value bootstrap at timeout.

X is the previous opponent, A the deciding player, B the ally and Y the
other opponent. The scanner requires A to have launched X high with a jump left. It excludes launches that kill X
before they can act, since A has no chase to give up. It rejects idle
prefixes and checks spacing at handoff and 18 frames earlier. The scanner
never requires A to switch successfully in the human continuation. The
evaluation partition includes the recorded human continuation for review.
Treat these as candidates. A may be recovering from an attack and X may
still merit attention. The earlier scripted generator was retired because its
idle openings confounded the decision.

`score_opening` in `slippi_ai/sim_env/target_selection.py` is shared by the
offline replay review and the scenario's completed-episode diagnostics.
The `decision` labels are `none`, `approached_early`, `approached_late`,
`joined_early` and `joined_late`. All times are physical frames from handoff.
Use the stricter bank for these comparisons. The labels measure relocation
and do not determine whether a switch was good play.

- Call `score_opening(frames, stage=stage_id)` with the shared handoff at
  frame 0 in X/A/B/Y order. Measure A’s horizontal travel toward Y’s original
  side. Distances between fighters use both axes unless specified otherwise.
- `motion` dates a confirmed move to the first 8 units after the last return
  to the starting position. A directional roll crossing 8 counts from its
  first frame. Through +45 is early. `commitment` must start by +120.
- The ordinary approach is 20 units for 12 frames. A hit or grab can cut
  that short if A was still advancing. While still 20 units in, A must
  get within 65 of Y or within 65 of B and no more than 45 above Y. Require
  37 units of progress, Y closer than X, or being within 37 of Y. If
  intercepted after 37 units while dashing or running toward B and Y
  with X behind, allow an approach even outside those ranges.
  A shorter check that stays 8 units in for 12 frames with at least 6
  of those frames 20 units in and within 37 of Y can earn partial credit.
- Discount ground gained in an attack within 25 of X while outside 37
  of Y, or rolling under pressure from X (within 37) when B is over 65
  away and Y has closed at least 20 horizontally. Also discount an
  unbroken run under Y (12 or more above A) with X at least 20 ahead
  if A continues another 20 and ends within 37 of X and closer to X.
  Measure subsequent progress beyond that ground.
- `access` records the first contest by +150. The normal test is 20 units
  in and within 37 of Y. For a short direct contest, 12 units can suffice
  when Y is closer than X and A attacks within 37 or advances at least 6
  units over 6 frames (forward in both halves) to within 20. When Y has
  covered more horizontal distance toward A and is still closing, a
  sub-20-unit dash needs follow-through. Check for at least 8 units
  retained through the next 12 frames or until interruption, or a
  swing at Y in that span.
- `coverage` can establish access before direct contact. For 6 consecutive
  frames through +120, A has moved at least 12 units into the lane, is
  inside Y by at most 60 horizontally and within 37 vertically of B. Y is
  on the far half of the stage. B is in an attack or grab animation, within
  45 of Y and at most 8 units inside Y. Both teammates must be over stage
  and at least at floor height minus 2. Exclude hitstun and capture states.
  This geometry approximates the chance to cover an escape. It does not
  check hitbox reach, attack facing or every character-specific special.
- A local hit can set up the switch. Pursuing X at least 20 units out and
  coming within 37 of X before returning to the original spot ends the
  choice, with an exception for a clear second attack. A must stay on
  the stage side of the original ledge, travel at least 20 in and attack
  closer to Y than X within 37 of Y while B remains on the other side
  of the handoff spot and within 65 of Y.
  An already earned join survives a return to the edge. Capture
  or death closes the opportunity. Ignore displacement in hitstun.
  After a major hit (over 15 frames of hitstun) or missed tech, measure
  a new run from the first free position if Y is still on the same side.
  Keep the original deadlines and any earlier partial credit.
- `success` means joined. Unreached milestones are zero. `inward_x36`
  retains raw signed travel at +36. Rescore older traces before comparing
  rules. No decision metric changes the reward or episode duration.

See [the gameplay review guide](research/target_switch_review.md) for
judgments to preserve and cases where the distance tests can mislead.
