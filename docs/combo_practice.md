# Fox–Sheik combo practice

Status: implemented and validated with real-model training and exact trace replay.
Last observed experiment (2026-09-17 UTC): fresh v21 imitation, Sheik-only victim,
1,024 environments, 80-frame rollouts, LR 1e-5 and teacher-KL weight 0.003.
Attacker tags are randomized with balanced reset-time exposure: Fox uses
Cody/Ralph/Dragunov; Sheik uses Darkatma/Tempo. Attacker controller nerfs are off;
the base 21-frame policy delay remains. The frozen original IL defender remains
Sheik/Darkatma with enabled controller nerfs.
The September 16 replacement repairs missing FP16 critic loss scaling, with
all other training settings preserved. Fresh run: iy53qkf0. The preceding
expanded-name run exsofxc8 is retained at update 10,549.
[Repair and launch report](../reports/triage/combo_practice_20260915/wide_tags80_no_nerfs/critic_audit_20260916/report.md).
The previous fixed-name KL .005 run stopped at update 15,000; its checkpoint and
history are retained. The earlier 160-frame run stopped at update 2,924.
The resumed run has no step/time cap, finite actor-KL stop, or automatic rollback.
Its finite actor-KL excursions are logged; nonfinite metrics remain errors.
Historical pilots and their changed settings are recorded in the
[experiment journal](experiment_journal.md).

[Early pilot highlights](http://127.0.0.1:8001/tools/viewer/combo_highlights_2101/gallery.html?clip=b07_e02):
nine selected combos from checkpoint 2,101, with all 64 Fox/Falco/Falcon attempts available.

[Rollout gallery](http://127.0.0.1:8001/tools/viewer/combo_practice_20260915/gallery.html?clip=b01_e07):
64 unfiltered randomized attempts from the resumed checkpoint at update 848.
See the [resume and viewer report](../reports/triage/combo_practice_20260915/resume_and_views.md)
for the launch, throughput, validation and individual inspection links.

Each episode starts on Final Destination with Fox and Sheik on one team and one
opponent chosen uniformly from Fox, Falco, Sheik, Marth, Falcon, Peach, Puff and
Yoshi. Fox or Sheik is the grabber with equal probability. Both attackers start
at 0%, grounded at valid positions; the defender is held in a real native grab.
The free teammate is sampled within 60% of FD's full horizontal width from the
grabber, clipped to valid ground. The defender starts at exactly 0% with 20%
probability, otherwise an integer percent uniformly from 1 through 100.
Both attackers' placement leaves an 8% stage-width margin at each ledge; the
held defender follows the source grab pose and can extend beyond that margin.

Use the earlier punish cutoff: hitstun, hitlag, capture/release and knockdown/
getup/tech states preserve the attempt; actionable ground control or a ledge
grab ends it immediately; six consecutive actionable air frames end it anywhere,
including offstage. New hostile hits restart the air counter. Target death ends
the attempt. A 1,800-frame limit classifies stalls separately. Preserve all KO
rewards, including bottom blast-zone deaths. Report all-KO and top/side/bottom
rates separately. Keep normal reward coefficients and remove only the additional
teammate-handoff damage reward; handoff counters remain available.

The first pilot started from the existing v21 900k imitation checkpoint (1536x3),
with fresh RL optimizer state. A frozen copy controls the defender; only Fox and
Sheik trajectories train. All three players use enabled controller-nerf defaults.
All environments are this scripted task, with no mined-state bank or ordinary
matches. LR is 1e-5, teacher KL .003, reward half-life four seconds, and the budget
was initially 1,000 actual policy updates excluding optimizer burn-in. The
larger resumed run preserves the policy, critic and optimizer states and raises
that target to 5,000, subsequently removed at the user’s request. Keep the eight
existing player-name options, balanced within each fixed character.

Metrics describe complete attempts, independently of PPO rollout boundaries:
added hostile damage, all-KO rate, top/side KO rate, bottom KO rate, duration of
successful attempts and duration overall. Record counts, starting percent,
end reason, grabber, initial geometry, friendly fire and attacker deaths.
Aggregate by defender character and starting-percent band (0, 1–25, 26–50,
51–75, 76–100). Empty groups remain missing, not zero. Retain individual attempts
and sampled replayable traces. Use frozen-defender, shared-seed evaluations of
the initial and final attackers to separate learning from sampling variation.

Implementation checks cover valid native grab links and positions, all sixteen
grabber/defender combinations, percent sampling, terminal reward preservation,
reset/episode boundaries, 21-frame input delay, controller executor reset state,
frozen defender exclusion from gradients, and exact replay of saved traces.
Practice endpoints must end this task's return rather than bootstrap an
imagined full-game continuation; they must not fabricate full-game win labels.

The captured curriculum has been [archived](archive/retired_experiments.md).
This mode uses fresh three-player scripted resets. Its detector
and scalar reward arithmetic stay native; Python handles configuration,
trajectory plumbing and episode summaries.

Set `config.actor.sim_combo_defender_pool=sheik` to restrict practice victims;
a comma-separated subset of the eight supported defenders is also accepted.
Leaving it empty preserves the original uniform eight-character sampling.
`sim_character_pool` must include Fox, Sheik and the selected defenders: the
attacker roster stays Fox/Sheik regardless of the defender restriction.

Enable `config.actor.sim_combo_practice=True`, with `sim_env_mix=2v1:1`,
`async_envs=True`, `sim_endgame_capacity=0`, `sim_2v1_stocks=1`, Fox, Sheik and the selected defenders in
`sim_character_pool`, FD as the stage, and an `other` frozen opponent. Set
`config.learner.reward.handoff_damage_ratio=0`. The main learner controls team1
(Fox and Sheik); team0 is the frozen defender. The training controller-nerf
override applies to all three players in this mode. Normal Sheik/Zelda
transformations and their existing reward penalty remain gameplay mechanics.

The actor writes `combo_practice/attempts.jsonl` and `summary.json` under the
experiment directory. Summaries include all attempts, each victim character,
and each character/starting-percent band. Undefined rates and time-to-KO are
omitted. W&B `combo_practice` receives averages for each logging window, while
`combo_practice_cumulative` retains process-lifetime summaries. Before the
metrics correction at update 1,287, `combo_practice` contained cumulative
averages; those earlier points have a different averaging window. Completion
collection waits for the worker publication counts so asynchronous queue feeder
threads cannot leave the charts far behind simulation. Eight initial lane0
attempts retain native state, input intent, executed input, observations and
executor configuration/state under `combo_practice/traces`; verify them with
`slippi_ai.sim_env.combo_practice.verify_trace`.

The native setup uses the source grounded Wait, accepted-grab callbacks, and
VS countdown input-unlock routine. It does not simulate a hidden warmup or
restore captured replay history. Source smoke, both-grabber/eight-defender
throw checks, 21-frame held continuation, exact replay, sampling/sharding,
reward-component and task-return checks cover the integration.

Every new attempt supplies neutral input for the policy's 21-frame delay,
discarding commands still in flight from the previous attempt before they can
enter the controller executor. These are ordinary visible simulation frames.
The RNN and previous requested-action conditioning reset at the entry state;
the trajectory carries the same neutral seed and physical-input history so PPO
reconstructs the actor's likelihoods correctly. End-to-end tests cover this
boundary across repeated resets, including batched inference and process runahead.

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

The September15 higher-LR trial resumed at3e-5 from update5,578, hit the unchanged actor-KL guard, and restored the exact1e-5checkpoint/settings. The original run continues uncapped. Details: [LR trial result](../reports/triage/combo_practice_20260915/lr3_trial/result.md).
