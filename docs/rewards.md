# Reward framework

Reward arithmetic lives in `melee-sim-light/src/runtime/reward.c`. Slippi-AI's
`RewardConfig` supplies coefficients; `slippi_ai/reward.py` packs recorded states
and retains descriptive statistics. The previous NumPy formula exists only in
`tests/reward_reference.py` for regression comparisons.

## Behavior

Rewards are zero-sum between the two teams. Damage, KO costs, ledge grabs,
offstage stalling, grounded Zelda time, and approach retain their configured
coefficients. This change does not retune coefficients or the learner's discount.

- With percent weighting enabled, a KO costs `100 / (100 + percent)` only when
  the victim's team has more than two stocks immediately before the transition.
  At two stocks or fewer, it costs the full `1`, regardless of percent. This
  applies to singles too: 3→2 remains discounted; 2→1 and 1→0 do not. Team-size
  normalization still applies, and there are no additional final-stock bonuses.
- Damage normally costs `damage_ratio * damage`. An eligible teammate handoff
  adds that amount again by default, making the affected damage worth 2×.
  `handoff_damage_ratio` overrides only the additional coefficient; set it to
  `0` to disable the bonus while preserving normal damage and handoff statistics.
- Team-size normalization uses each team's players with stocks at the start of
  the transition, preserving the last KO's divisor. Singles and doubles mode
  scales remain available; three-player teams use the doubles scale.
- Eliminated players contribute nothing. Death and respawn transitions retain
  applicable KO/damage rewards but produce no movement, ledge, Zelda, or stall
  shaping. Dying/eliminated opponents cannot attract approach or exempt a ledge
  grab. Offstage geometry uses the current frame's stage.
- Transitions into reset observations yield zero; the preceding terminal
  transition retains its reward.

## Offstage teammate-hit exception

`config.learner.reward.offstage_teammate_hit_bonus` is disabled by default
(`None`). Setting it to `0` removes the damage cost for qualifying teammate hits;
setting it to a positive value also adds that coefficient per accepted hit.
The planned full-roster run uses `0.03`.

A hit qualifies when its recipient is alive, airborne, and strictly beyond the
left or right main-stage ledge at accepted contact, before the hit reaction.
There is no distance limit, hit cap, move restriction, or requirement to face
toward the stage. Exactly-on-ledge, grounded, onstage, self-inflicted and enemy
hits do not qualify. Each positive accepted damage event counts separately,
including fighter-owned projectiles; percent-capped damage credits only its
accepted amount. Nana remains outside these player-percent metrics.

Only the qualifying damage is exempted, so an enemy hit in the same frame still
costs damage reward. KO costs remain unchanged, including if a qualifying hit
ultimately kills the teammate. The bonus follows ordinary team-size and mode
normalization: coefficient `0.03` gives `+0.015` shared team reward with two living
teammates and default doubles scale. Rewards remain zero-sum. This is a save-
attempt incentive, not a measured successful recovery; repeated offstage hits
can earn repeated bonuses by the experiment's chosen rule.

The native match owns exact per-victim handoff damage, qualifying teammate
damage and qualifying hit counts. One `msl_batch_reward_events` packet publishes
them through `EnvBatch.buffers.reward_events`. Restored player mappings permute
all fields together, and held/warmup frames cannot repeat an event. The scalar
kernel exposes an `offstage_teammate_hit` component. Rollout metrics include
`offstage_teammate_damage_per_game_frame` and `offstage_teammate_hits_per_minute`.
Recorded/model states cannot infer this exception from percent and position alone.

Rebuild the native library with its Python bindings: the reward frame/config
layouts and event accessor changed on 2026-09-11. Policy checkpoints remain
loadable; native game-state snapshots require the matching match layout. Existing
pinned libraries/source snapshots are retained for their historical runs.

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

The 2026-09-09 last-two-stocks change requires rebuilding the native library.
The running v21 actor-win-head experiment remains on its pinned
`rewards_20260907/python-release/libmelee_core.so`; use a build containing this
change at the next planned reward deployment. Editing Python or restarting with
that same pinned library does not activate it.

Install/build the updated `melee-sim-light` package in the environment running
Slippi-AI. The C library must export the reward kernel and reward-event accessor;
an older library cannot run this reward code. For a local source checkout:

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
