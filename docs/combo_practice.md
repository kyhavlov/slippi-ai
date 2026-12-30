# Team-combo practice

Combo practice uses fresh native three-player starts: two attackers attempt to
convert a grab into damage or a KO against one defender. It can share a training
batch with ordinary matches and use frozen or learning defenders. Sampling, setup, boundaries
and reward arithmetic stay native; Python handles configuration, trajectories
and complete-attempt summaries. The captured-state curriculum is
[archived](archive/retired_experiments.md).

## Modes and policy ownership

Add an explicit `combo` [scenario](sim_scenarios.md) with native asynchronous
environments and `handoff_damage_ratio=0` in its reward configuration. Physical
player 1 is the defender; players 2/3 are attackers. Full-game and 2v1 entries
keep their own setup and endings, including captured endgames in the same batch.

Use separate named entries and weights for frozen and learning defenders:

- `"policies":["teacher","main","main"]` uses the frozen imitation defender.
- `"policies":["main","main","main"]` trains the shared policy in every role.
- `"policies":["opponent","main","main"]` uses the configured opponent;
  shared self-play resolves that role to the main learner when opponent training
  is enabled.

Weights allocate whole `actor.inner_batch_size` workers. For equal weights on
singles, frozen combos, learning combos and doubles, each gets 25% of environments.
Frozen players contribute no learner rows or loss.

The frozen and learning combo groups stay distinct. Each group's mean policy/value
loss receives its environment fraction even when frozen players, eliminated
players or reset masks reduce valid samples. With 2,304 environments split into
four groups of 576, inference has 6,912 rows and learning has 6,336 rows;
2,112-row microbatches divide the learning batch three ways. Size microbatches
for the actual training rows and check capacity on the intended checkpoint and
hardware. The [v49 correction](experiment_history/2026-09-18.md#v49-environment-count-correction)
records why that experiment retained 2,304 environments.

`controller_nerfs.enabled` supplies the training override for all players.
`combo.defender_nerfs` overrides only physical combo defenders,
independently of policy ownership, and never ordinary-game port 1. Its default
`None` inherits the controlling policy's setting. For defender-only nerfs, use
`controller_nerfs.enabled=False` and `combo.defender_nerfs=true`.

## Sampling and stages

The supported characters are Fox, Falco, Sheik, Marth, Captain Falcon, Peach,
Jigglypuff and Yoshi. An omitted or empty `combo.attackers` keeps Fox/Sheik;
a character-name list samples both attackers independently at each reset,
including duplicates. `combo.defenders` independently samples the defender;
omitted means all eight, and `["sheik"]` restricts it to Sheik.
`actor.sim_character_pool` must contain the selected attackers and defenders.
All-eight sampling yields 512 ordered rosters uniformly by attempt; differing
attempt durations can still produce unequal frame exposure.

The existing [character/name allowlist](dynamic_character_names.md) applies to
all roles. Names resolve against the controlling model, with balanced reset-time
exposure within each character/port and deduplicated aliases. Characters with
more permitted names do not receive extra character exposure.

`combo.attacker_max_percent` defaults to 0; setting it to 150 samples
each attacker independently from integer percents 0–150. The default defender
starts at 0% with probability 20%, otherwise uniformly at 1–100%.
`combo.high_percent_probability=0.2` instead uses a uniform
101–150% branch 20% of the time, giving overall probabilities 16% zero,
64% 1–100 and 20% 101–150. The high-percent branch defaults to zero.

`config.dolphin.stage=RANDOM_STAGE` selects Stadium, Yoshi's Story, Dream Land,
Battlefield or Final Destination for drills and all ordinary team formats.
Explicit Fountain of Dreams requests are rejected for teams; singles retain
all six stages. By default the grab starts on the solid main floor with
an 8% stage-width ledge margin. With `combo.platform_grabs = true`, the
grabber and captive start on a side platform in 20% of resets (split between
the sides) and the top platform in 10%. An unavailable level falls back to
the main floor. This leaves the character, grabber and percent draws intact.
The free teammate stays on the main floor and is sampled within 60%
of the stage's full width from the grabber, clipped to valid ground. The held
defender follows the native grab pose and may extend beyond the margin.

The initializer uses source grounded Wait, accepted-grab callbacks and the VS
countdown input-unlock routine. Yoshi's CatchPull uses the first source-valid
Catch frame from its extracted attributes. No hidden warmup or captured history
is restored. Normal Sheik/Zelda transformations and the configured Zelda penalty
remain gameplay mechanics.

## Attempt boundaries and returns

Escape is the default outside forced states. Hitstun, all hitlag, capture/release,
knockdown/getup/tech, shield break and forced status recovery preserve the attempt.
Grounded attacks, shields, dodges, grabs and specials end the attempt immediately;
committing to one proves that control returned, regardless of animation
interruptibility. This grounded escape rule is shared with edgeguards. Movement
and landing use four consecutive free grounded frames; six consecutive free air
frames end a combo anywhere, including offstage. A ledge grab ends immediately. New hits/forced states reset both
counters; switching ground/air resets the previous mode's counter. Defender
death ends the drill at death entry, and a 1,800-frame limit classifies stalls.

While the match is unresolved, escapes, duration cutoffs and defender
death-entry cuts bootstrap the final critic value with the configured discount. A KO retains its incoming stock
reward, including bottom deaths, and resets the following frame without waiting
for death animations or adding a drill terminal-win reward. Native resolved
match endings take precedence over coincident practice cuts, retaining the
configured team-win reward (zero for a simultaneous draw) and zero continuation.
The next reset contributes no reward or value to the previous attempt. Other
[reward coefficients](rewards.md) remain configured normally; only the extra
handoff damage reward must be zero, while handoff counters remain available.

Each new attempt supplies neutral input for the policy's action delay (21 frames
in the retained recipes), discarding commands in flight before they enter the
controller executor. These are visible simulation frames. RNN and previous
requested-action conditioning reset at entry; trajectories carry the same neutral
seed and physical-input history so PPO reconstructs actor likelihoods correctly.

## Metrics and replay

Each scenario's `scenarios/<name>/` directory contains `attempts.jsonl`,
`summary.json` and `matchups.json`. Records retain ordered attackers, defender,
physical grabber, stage, starting percents/geometry, end reason, added hostile
damage, KO direction, duration, friendly fire and attacker deaths. Summaries
include all-KO/top-side/bottom rates, overall duration and time-to-KO, defender
character and percent bands 0, 1–25, 26–50, 51–75, 76–100, 101–125 and 126–150.
Missing groups and undefined rates remain absent, not zero success.

Summaries exclude ordinary matches and separate `defender_policy/imitation`,
`defender_policy/learning`, and `defender_policy/opponent`. Mode/name exposure distinguishes `1v1`,
`combo_frozen`, `combo`, `2v1` and `2v2`. `matchups.json` combines attacker order
into up to 288 attacker-pair/defender groups; its detailed keys are file-only.
The launch wrapper also keeps detailed character/name exposure in local
`metrics.jsonl`. W&B `scenarios.<name>` reports each logging window;
`scenarios_cumulative.<name>` reports the current process lifetime. Counters restart
on resume, so compare compatible windows and keep restart segments separate.

Collection waits for worker publication counts so queue feeder threads do not
leave charts behind simulation. Each traced group's first worker records one attempt from up to eight evenly
spaced lanes. Traces retain native state, requested/executed inputs, observations and executor
configuration/state in `scenarios/<name>/traces/attempt_*`. Verify with
`slippi_ai.sim_env.practice.verify_trace`. Frozen-defender, shared-start
comparisons separate attacker progress from changing defense and sampling;
drill success alone does not establish full-game strength.

## Mixed-batch example

Use the host authorized for the workload. While training-host training is active,
keep short, modest validation local; this example does not authorize another
training run. Set `V21_TEACHER`
to an immutable checkpoint, `NAME_ALLOWLIST` to the desired character/name
mapping and `MSL_ROOT` to the matching simulator checkout. The existing launch
script supplies Discord priority and defaults to a bounded 154-step smoke;
choose the runtime limit explicitly for an authorized long run. This illustrates
the mixed-batch API, not the current V53 experiment's reward/learning recipe.

Create `combo_mix.json` with four equal-weight entries: `1v1`, a named frozen
`combo`, a named learning `combo`, and `2v2`. Put sampling settings inside each
combo entry as shown in the [scenario schema](sim_scenarios.md). Then:

```bash
NUM_ENVS=2304 INNER_BATCH_SIZE=64 MICROBATCH_SIZE=2112 \
SCENARIOS=@combo_mix.json \
CHARACTER_POOL='fox,falco,sheik,marth,cptfalcon,peach,jigglypuff,yoshi' \
bash scripts/rl_decomp_demo.sh \
  --config.teacher="$V21_TEACHER" \
  --config.agent.name_allowlist="$NAME_ALLOWLIST" \
  --config.dolphin.stage=RANDOM_STAGE \
  --config.controller_nerfs.enabled=True \
  --config.learner.teacher_mbs=2112 \
  --config.learner.value_mbs=2112 \
  --config.learner.learning_rate=1e-5 \
  --config.learner.policy_gradient_weight=3 \
  --config.learner.kl_teacher_weight=1e-2 \
  --config.learner.reward.handoff_damage_ratio=0 \
  --config.learner.ppo.max_mean_actor_kl=inf
```


## Presentation and optional video export

Use the interactive MSL rollout gallery by default. Export videos only when
requested, for example when clips need to be shared with someone else.
The simulator checkout provides `tools/viewer/export_video.mjs`, which accepts
one or more saved `.msltrace.json` paths and `--output-dir`. It renders silent
720p/60fps MP4s through the same viewer, preserving every trace frame, with a
half-second opening hold and one-second closing hold. No model rollout or
training restart is needed. Its viewer README documents Playwright/FFmpeg setup.

On the current workstation, the bundled Playwright runtime and installed Chrome
can export selected clips without installing another browser:

```bash
export NODE_PATH=~/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules
node /mnt/nvme0/projects/melee-sim-light/tools/viewer/export_video.mjs \
  --browser-path /usr/bin/google-chrome \
  --output-dir reports/triage/combo_videos \
  reports/triage/combo_practice_20260915/sheik_26_50_views/b04_e07.msltrace.json
```

## Experiment history

Dated pages preserve launch configurations, measurements and corrections:

- [September 15](experiment_history/2026-09-15.md): original Fox/Sheik pilots,
  galleries, the update-1,287 interval-metric correction and higher-LR trials.
- [September 16](experiment_history/2026-09-16.md) and
  [September 17](experiment_history/2026-09-17.md): fixed/wider names, critic
  FP16 scaling repair, uncapped continuation, comparisons and retained final run.
- [September 18](experiment_history/2026-09-18.md): all-character and learning
  defenders, escape-detector correction, four-frame ground grace and mixed launch.
  Earlier aggregates/highlights use their recorded detector and six-stage mix.
- [September 19 stage correction](experiment_history/2026-09-19.md#v49-team-stage-restriction),
  [September 21 escape bootstrap](experiment_history/2026-09-21.md#v49-escape-bootstrapping-correction)
  and [September 22 death-entry bootstrap](experiment_history/2026-09-22.md#v51-early-ko-bootstrap-run--validation-and-launch)
  explain the current stage and return semantics.

See the [experiment index](experiment_journal.md) for the active run and open questions.


## Continuing combos into edgeguards

Set `combo.allow_edgeguard: true` on a combo scenario to use the existing
edgeguard escape rules while retaining grabbed combo starts. Offstage freedom
and protected recovery states continue the attempt; ledge attachment and a
qualifying onstage escape still end it. The default is false, preserving normal
combo endings. Policy ownership, reward overrides and combo critic context stay
unchanged through the attempt; no reset occurs merely because it moves offstage.
