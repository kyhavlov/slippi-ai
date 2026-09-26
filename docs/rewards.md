# Reward framework

Reward arithmetic lives in `melee-sim-light/src/runtime/reward.c`. Slippi-AI's
`RewardConfig` supplies coefficients; `slippi_ai/reward.py` packs recorded states
and retains descriptive statistics. The previous NumPy formula exists only in
`tests/reward_reference.py` for regression comparisons.

## Behavior

Base rewards are zero-sum between the two teams. Optional teammate-hit credit
belongs only to the helper and is not zero-sum.

- Each KO costs `1` in singles and `0.5` in team formats, before the configured
  mode scale. Percent, remaining stocks and player elimination do not change
  that price. An equal stock trade has zero immediate stock reward.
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

## Teammate-hit credit

`config.learner.reward.teammate_hit_discount` is a damage-unit credit, disabled
at its default `0`. The new run uses `10`: an accepted qualifying hit gives its
helper `damage_ratio * 10 / team_size` in addition to normal damage accounting.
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

Use a native library and `melee-sim-light` Python package with matching
2026-09-26 reward, event and configuration layouts for fixed stock values and
teammate-hit credit. Rebuild the native library when updating these sources;
an editable Python install alone does not rebuild it. Preserve the original
pinned runtime for older native game-state snapshots.

Install the matching Python package in the environment running Slippi-AI.
For a local source checkout:

```bash
source .linuxvenv/bin/activate
python -m pip install -e /mnt/nvme0/projects/melee-sim-light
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
`melee_sim.reward.compute(..., components=True)` expose the component breakdown.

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
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu TF_CPP_MIN_LOG_LEVEL=3 PYTHONPATH=. \
  python -m unittest tests.reward_test tests.reward_approach_test tests.test_reward_metadata
python -m unittest discover -s /mnt/nvme0/projects/melee-sim-light/tests -p test_reward.py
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
