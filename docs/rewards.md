# Reward framework

Reward arithmetic lives in `slippi_ai/msl/native/runtime/reward.c`. Slippi-AI's
`RewardConfig` supplies coefficients; `slippi_ai/reward.py` packs recorded states
and retains descriptive statistics. The previous NumPy formula exists only in
`tests/reward_reference.py` for regression comparisons.

## Behavior

For native JAX RL, `config.learner.stalling_grace_frames` defaults to 0
(immediate). With 30, the first charge is the 31st consecutive live
transition outside the threshold. Measure distance to the rectangle
between the ledges at heights 0 through 60. Death, inactivity due to
elimination, the revival platform, returning within the threshold, recorded warmup or a reset
clears the streak. Native reward computation carries one counter per
player in each learner perspective across rollout boundaries. The two
critic objectives share this clock and require equal distance thresholds.

Base rewards are zero-sum between the two teams. Teammate-hit credit,
Rest wake bonuses and respawn inactivity penalties apply to individual
learners.

### Respawn inactivity

Set `respawn_idle_penalty = 0.1` in a scenario's reward table to charge the
idling player 0.1 stocks per second. It defaults to zero. A stock costs 1 in
singles or 0.5 in teams, multiplied by the mode and stock scales. No teammate
or opponent receives a corresponding debit or credit.

Only the uninterrupted sequence of 240 RebirthWait frames, normal Fall,
normal Landing, then grounded Wait qualifies. The first 15 Wait frames are
free. The first charge is on entering frame 16 of Wait. A different action,
interruption, scripted input, inactive seat, terminal or reset clears the
clock. Each learner perspective counts its own POSTs across rollout
boundaries, once before PPO. A simulator reset starts fresh. For consecutive
offline calls to `msl.reward.compute`, pass the same `respawn_idle` object
created with `RespawnIdle(batch)`.

`learner.respawn_idle` reports occurrences (first charged frame), frames
(charged frames), and cost (positive undiscounted reward removed). These
are per-update totals over learner seats in metrics.jsonl. W&B averages
updates over the logging interval. This requires Slippi-AI adapter 3.

### Other reward components

- Each KO costs `1` in singles and `0.5` in team formats, before the configured
  mode scale. Percent, remaining stocks and player elimination do not change
  that price. An equal stock trade has zero immediate stock reward.
- Team scenarios can set `peach_downsmash_penalty` and `marth_fsmash_penalty` as
  fractions of a stock. Entering the move costs that fraction times the fixed
  team stock price, even if a teammate has already been eliminated. A direct
  transition into ReboundStop refunds it once. The two terms default to zero.
  Use scenario overrides on both full doubles groups to leave practice unchanged.
  `learner.smashes` counts only learner seats, once per actual entry. Cost is
  the aggregate in raw reward units after clank refunds, before discounting.
- Damage costs `damage_ratio * damage`. An eligible teammate handoff adds
  `handoff_damage_ratio * damage`; its default follows `damage_ratio`, while
  `0` disables the extra reward without disabling handoff statistics.
- Other team-relative shaping uses each team's players with stocks at the
  start of the transition when `team_size_normalization` is enabled. Singles
  and doubles mode scales remain available; three-player teams use the latter.
- Approach shaping applies only to singles with one living player per side.
  It is disabled throughout team games, including their 1v1 endgames.
- Eliminated players contribute nothing. Death and respawn transitions retain
  applicable KO/damage rewards but produce no movement, ledge, Zelda or stall
  shaping. Dying/eliminated opponents cannot attract approach or exempt a ledge
  grab. Offstage geometry uses the current frame's stage.
- Transitions into reset observations yield zero; the preceding terminal
  transition retains its reward.

## Doubles coordination

`config.learner.reward.coordination_per_second` defaults to zero. Set it to
`0.1` for a maximum of 0.1 reward per second before doubles scaling. A
scenario may override the coefficient. The same rule applies in practice
and in full games. MSL reports this component as `coordination`.

On each live post-action frame, a pair scores 75% from teammate proximity
and 25% from proximity to a shared opponent. For each active opponent,
take the distance to their farther attacker and use the smaller of these
radii. Both distances are Euclidean, with full credit through 20 units
and linear falloff to zero at 200. Each teammate earns the pair score
minus the opposing pair score, times the coefficient divided by 60.
There is no extra division by team size or by the six-frame action chunk.

All four fighters must be active. Both teams get zero coordination reward
if anyone is eliminated, dying, in Sleep, respawning or waiting on the
revival platform. Scoring resumes when they leave RebirthWait, even with
respawn invincibility left. Recorded lead-ins and resets also yield zero.
Stock and win rewards still apply normally. Rebuild replay banks with
the exact native library used for training.

## Native JAX damage annealing

Set `config.learner.damage_final_ratio`, `damage_anneal_start_update`, and
`damage_anneal_end_update` to linearly change the shared damage coefficient
from `config.learner.reward.damage_ratio`. Endpoints are inclusive, one-based
policy updates excluding optimizer burn-in. The coefficient holds before and
after the interval; the saved optimizer count preserves progress on resume.
For 5,000 updates after checkpoint N, use start N+1 and end N+5000.

Rewards are recomputed before value and policy learning for every game mode.
The schedule changes damage dealt and received, including friendly fire;
other coefficients remain unchanged. `learner.damage_ratio` logs the applied
value. Leaving `damage_final_ratio` unset preserves fixed rewards.

## Rest wake bonus

In native JAX RL, set `wake_bonus = 0.1` directly on a `2v2` scenario to
reward the learner who interrupts a teammate’s Rest. Specify it on each
self-play or frozen-opponent scenario that should pay. Ordinary games
default to zero. The [Puff drill](sim_scenarios.md#generated-puff-wakeups)
defaults to 0.1 and pays only for the first exit from the opening Rest.

The actor uses the simulator’s single-source friendly hit event. The helper
owns the event and the sleeping ally supplies the damage. Only a live
transition into hitstun earns credit. Enemy hits, ordinary sleep, natural
completion, competing attackers and non-flinching damage earn none.
The actor records this on the input leading into that frame. The learner
adds it before computing both policy and value targets.

The amount is independent of `damage_ratio`. Up to 10% damage earns the
full bonus. It declines linearly to half at 15% and stays there. At the
standard price of 0.5 reward per doubles stock, a peak of 0.1 pays 0.05
through 10% and 0.025 from 15% onward. The helper gets no extra credit for
subsequent hits after Rest ends. The following damage refund is a separate
term and can stack if both are explicitly enabled.

## Teammate-hit credit

`config.learner.reward.teammate_hit_discount` is a damage-unit credit, disabled
at its default `0`. It has no effect when `damage_ratio = 0`. For example,
setting the discount to `10` gives the helper `damage_ratio * 10 / team_size`
on an accepted qualifying hit in addition to normal damage accounting.
Thus a 1% hit yields `+.045`, a 10% hit is neutral, and a 12% hit yields `-.01`
for the helper with damage ratio `.01` and two teammates. The recipient and
enemies retain the normal team-relative damage reward and receive no extra
credit. KO and terminal win/loss rewards are unaffected.

A hit qualifies in either situation:

- Its recipient is a living, airborne teammate strictly beyond the left or
  right main-stage ledge at accepted contact, before hit reaction. There is no
  action-state, vertical-velocity, move-strength or distance restriction.
- It actually interrupts a living teammate Jigglypuff's grounded or aerial
  Rest into hitstun. Ordinary sleep, natural completion, non-flinching hits,
  enemy hits and ambiguous multiple-attacker wake-ups do not qualify.

Each positive accepted offstage hit counts, including fighter-owned projectiles.
A Rest wake-up supplies one credit unless its offstage contact already supplied
it. No credit is given for zero accepted damage. There is no 10% eligibility
cutoff: larger hits naturally have a net cost. This encourages save attempts;
it is not a measured successful recovery.

Native packets keep victim-owned damage statistics and helper-owned
`offstage_teammate_hits`, `rest_wakes` and deduplicated `teammate_help_hits`.
Player remapping preserves those identities; held/warmup/reset frames cannot
repeat an event. The scalar kernel exposes a `teammate_hit` component. Recorded
replays and Dolphin observations lack this event stream and do not infer it.

The reward/event layouts and configuration changed on 2026-09-26. Deploy the
matching native library and Python sources together. Policy checkpoints remain
loadable; older native game-state snapshots need their original pinned runtime.

## Teammate handoffs

The simulator tracks the last damaging attacker independently for each victim.
An opposing teammate's damaging hit earns the bonus while that victim remains
in hitstun, capture, or forced grab-release recovery. Grounded release keeps the
chain through its recovery animation; aerial release keeps it only until the
source input-unlock threshold, even if the animation continues. Throw hitstun
also keeps the chain. Returning to an actionable state clears the chain.
Friendly fire breaks the chain and earns no bonus. Accepted projectile hits
use their actual fighter owner; Nana's attacks belong to her player's identity.
Damage to Nana remains outside the existing player-percent reward.

Captures seed an empty chain with the grabber but do not consume a pending
damaging handoff. Examples below assume uninterrupted control of the victim:

| Sequence | Damage multipliers |
| --- | --- |
| A hits, A hits, B hits, A hits | 1×, 1×, 2×, 2× |
| A grabs, A pummels | 1× pummel |
| A grabs, B hits, A throws | 2× hit, 2× throw |
| A grabs, victim mashes out, B hits during release lag | 2× hit |
| A hits, B grabs, B pummels twice | 1× hit, 2× first pummel, 1× second pummel |

Hooks observe accepted damage in the source collision/throw paths. They do not
infer attackers from post-frame observations or change gameplay damage. The
match owns tracker state, so reset/copy/save/restore preserve its lifecycle.

## Integration and requirements

Build [the adapter](../slippi_ai/msl/README.md) against the simulator
source tree whenever either side changes. Preserve the original library
and Python sources for older game-state snapshots.

```bash
source .linuxvenv/bin/activate
bash scripts/build_msl.sh
source scripts/msl_env.sh
```

Native JAX rollouts carry full-precision percent and exact handoff damage in a
separate host packet. Model observations and embeddings are unchanged. The
learner calculates scalar rewards and drops that packet before device transfer.
The packet follows worker shards, player perspectives, and restored three-player
endgames; held warmup frames cannot repeat a previous handoff bonus.

Recorded/model states, including ordinary Dolphin trajectories, use the same C
kernel at their available percent precision. They have **no handoff bonus**:
post-frame states lack the accepted-hit stream needed for exact attribution.
The bonus is currently integrated into native JAX rollouts.

Rollout metrics report `reward.damage_per_game_frame`,
`reward.handoff_damage_per_game_frame`, and `reward.handoff_damage_fraction`,
counting each physical game once. `compute_rewards(..., components=True)` and
`slippi_ai.msl.reward.compute(..., components=True)` expose the component breakdown.

## Verification (2026-09-07)

- 30 native reward/tracker unit cases and 22 Slippi-AI reward/metadata cases pass.
- 38 real replay transitions, including 15 KOs, match the old base reward after
  removing the extra stock bonuses (maximum absolute difference `8.95e-8`).
  Live shaping also matches a separate NumPy reference where behavior is retained.
- 15 server integration tests pass, covering mixed environments and learner
  plumbing. Scripted native matches produced 30 handoff events; all bonuses were
  bounded by actual damage. Replaying 80 frames after restoring every lane
  reproduced observations and handoff values exactly.
- Five frozen-policy GPU rollouts passed packet alignment, learner reward,
  finite-value, and device-transfer checks, and produced nonzero handoff metrics.
  These were inference checks; no new training run was launched.

The event probe establishes that real hooks fire and restore deterministically;
it is not exhaustive coverage of every character's capture/projectile behavior.
Grab/pummel/alternation rules also have focused tracker tests. No throughput or
gameplay-strength improvement is claimed from these correctness checks.

Run focused local tests with the updated native package installed:

```bash
source .linuxvenv/bin/activate
source scripts/msl_env.sh
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu TF_CPP_MIN_LOG_LEVEL=3 \
  python -m unittest tests.reward_test tests.reward_approach_test tests.test_reward_metadata
python -m pytest tests/msl/test_reward.py
```

Detailed audit, probes, and server logs are under
`reports/triage/reward_audit_20260907/` (ignored local evidence).

## Long-run checkpoints

`config.runtime.save_interval` refreshes `latest.pkl` on a wall-clock schedule.
`config.runtime.save_every_policy_updates` additionally retains
`policy_000500.pkl`, `policy_001000.pkl`, etc. at the requested optimizer-update
interval, excluding zero-learning-rate optimizer burnin. Both writes are atomic.
With multiple PPO epochs, numbered saves occur after the learner loop that crosses
the interval; the filename records the actual update count. Checkpoint `step`
records the next learner loop so resuming does not repeat a completed burnin step.

The 2026-09-07 real run uses 500-update retention, five-minute latest saves, and
50,000 policy updates. Its one PPO epoch requires 50,000 regular learner loops,
plus eight critic and eight policy-optimizer burnin loops. Its launcher subtracts
the saved loop count on restart because `runtime.max_step` counts additional
loops per invocation. The run starts fresh from v21 imitation, keeps the baseline
2,560-env 40% singles/60% doubles layout, and restores Yoshi to v21's eight-character
pool. Launch artifacts live in `reports/triage/v21_rewards_20260907/` on training-host.

### Native JAX terminal wins and live controls

`learner.reward.win_reward` adds +weight/-weight once at a resolved team result, with
full credit to each player including eliminated teammates. A nonzero setting
also enables timeout adjudication: surviving 2v1 favors the two-player side;
otherwise compare summed team stocks, lower living-player percent totals,
and lowest surviving physical port. Unresolved practice drops and death-entry KOs are
critic-bootstrapped cuts: retain the incoming stock reward, then estimate the
remaining return from the final observation. They do not also receive a
terminal win reward. Actual resolved match endings take precedence over coincident practice cuts:
retain terminal rewards (zero for a simultaneous draw) and zero continuation.

`learner.reward.stock_scale` scales only the existing death component. Each dense
reward uses its own coefficient, and terminal wins use `win_reward`. There is no
aggregate shaping multiplier. These objective weights are independent of FP16
loss scaling or advantage normalization.

Native rollouts carry full-precision `reward_data` and leave `Trajectory.rewards`
empty until the learner invokes the adapter's C reward kernel. PPO computes these rewards
once per trajectory and reuses them across its passes. KO reporting remains a
separate statistic. Stock scaling and the terminal bonus also run in
C. [Explicit scenarios](sim_scenarios.md) can override the shared reward
configuration, selected by scenario ID in that same batched C call. Existing
live controls update shared defaults; explicit scenario overrides take precedence.

Native JAX RL reads `<experiment>/runtime_controls.json` before each learner
iteration. A minimal file holding the v51 coefficients is:

```json
{
  "kl_teacher_weight": 0.01,
  "reward_halflife": 16,
  "damage_ratio": 0.0025
}
```

Supported fields also include `ledge_grab_penalty`, `approaching_factor`,
`stalling_penalty`, `zelda_penalty`, and `teammate_hit_discount`.
`teammate_hit_discount=10` offsets 10 damage units per qualifying teammate hit,
including actual Rest wakes, using the current `damage_ratio` and team/mode
scaling. Each field takes a fixed nonnegative number, or an explicit linear ramp
such as
`{"start_update": 10001, "end_update": 14001, "from": 16, "to": 32}`.
Ramp endpoints are inclusive absolute one-based policy updates, excluding
optimizer burnin. Values are sampled at iteration boundaries; v51 uses one
policy update per iteration. Half-life ramps interpolate seconds; a fixed
`"reward_halflife": null` selects no discounting. Numeric half-lives must be
positive. No ramps are installed by default.

Replace the file atomically when editing. Omitted fields retain their last
accepted values or ramps; replace a ramp with a number to hold a value.
Deleting the file does not clear overrides. Invalid edits are logged and
rejected as a whole. Accepted settings are logged and saved in checkpoints;
changing them preserves weights, optimizer state, environments and RNN state.
Effective KL, discount and supported reward weights appear in
learner metrics. Return-calibration cohorts crossing reward/horizon changes
contain mixed objectives and should not be treated as fixed-objective accuracy.

Actor `learning_rate` and critic `value_learning_rate` accept the same fixed
values and absolute policy-update ramps. They are independent: changing only
`learning_rate` leaves the critic at its configured or previously overridden
rate, even when the launch config originally defaulted the critic to the actor's
rate. Zero is allowed; moments and accepted-update counters still advance.
Actor optimizer burn-in still uses zero LR. Live changes preserve optimizer
moments and counters and do not require recompilation. Applied rates are logged
as `learner.ppo_step.<epoch>.grads.learning_rate` and
`learner.value.grads.learning_rate`. For example, a future actor-only anneal
could use:

```json
{
  "learning_rate": {
    "start_update": 30001,
    "end_update": 40001,
    "from": 0.00001,
    "to": 0.000005
  },
  "value_learning_rate": 0.00001
}
```

This example is not installed automatically. LR ramps use the same upcoming
accepted policy-update clock as KL; a rejected policy update does not advance
the schedule. Checkpoints retain accepted named controls, so a restored ramp
continues at its absolute update count. Older optimizer states remain loadable.

The v50 discount/shaping schedule fields and aggregate `shaping_scale` have been
removed. Restoring a checkpoint with the old discount schedule requires an
explicit half-life live setting. Saved shaping controls are discarded; remove
`shaping_scale` from existing `runtime_controls.json` files before using this
version, since unknown fields are rejected.
Older KL and damage launch-config schedules remain supported for historical
runs; live settings take precedence. V51 disables both at launch.

### Completed-return calibration and critic warmup checkpoints

`learner.return_calibration=True` scores pre-update value predictions against
completed, unbootstrapped returns. It samples game ages 0, 120, 600 and 1,800
frames, groups forecasts by mode and 100 learner iterations, and writes counts,
MSE, absolute error, bias and target moments to `return_calibration.jsonl`.
Artificial cuts and resets discard unfinished forecasts. These completed-game
statistics are conditional on finishing; they do not measure censored combo
attempts or playing strength. Forecast queues restart when the process resumes.

Practice terminal calibration also scores the observation immediately before a
real outcome, aggregated only by attacker/defender. Existing JSONL entries keep
counts and target moments; W&B receives only mean prediction and MAE per role.
Artificial cut endpoints are excluded from these terminal summaries.

During critic-only warmup, `runtime.save_every_value_updates` additionally
retains numbered `value_001000.pkl` checkpoints at the configured interval.
The runner saves `policy_000000.pkl` when critic burn-in finishes, before policy
optimizer burn-in. These saves retain the rolling `latest.pkl` behavior.
