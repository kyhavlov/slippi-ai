# Native curriculum environment review — September 28, 2026

The subsequently authorized refactor is now implemented locally. See
[the final scenario structure](../sim_scenarios.md) and
[implementation/verification record](../experiment_history/2026-09-28.md#explicit-simulator-scenarios--refactor-completed-locally).
The findings below preserve the pre-refactor review and intermediate decisions.

## Assessment

The native JAX path has a sound shared execution core, but adding a new scenario
still requires changes across too many layers. A focused refactor before 1v1/2v1
edgeguard practice is justified. The problem is scattered task-specific wiring,
not separate copies of the simulator or PPO loop for each mode.

This is a review and proposed design, not an implemented refactor. It covers the
current native simulator path; the older Dolphin curriculum is outside this
review. The initial review changed no production code or live V53 configuration;
the subsequent KO-only cleanup is documented below.

## What already works well

- **Player counts and mixed batches:** `SimBatchedEnvironment` and native
  `EnvBatch` support two, three, and four players. `Layout` maps each group to
  environment and player slices; multiprocess workers share one buffer scheme.
  The supported team arrangements are presently fixed by player count.
- **Training weights:** `layout.loss_weights` gives each group's mean its
  fraction of environments, rather than letting four-player games dominate
  two-player games just because they have more player rows. It accounts for
  warmup, delayed actions, eliminated players, and selected training rows.
- **Episode mechanics:** deferred resets preserve the final observation and
  reward. Task endings, resolved match endings, and artificial truncation have
  separate outcome metadata. Controller execution, recurrent state, and delayed
  inputs already have machinery that should remain shared.
- **Reusable pieces:** combo sampling/reporting lives in `combo_practice.py`;
  native save/restore and endgame replay history exist. These are useful building
  blocks, though the endgame collector is specifically a doubles-to-2v1 path.

Sources: `slippi_ai/sim_env/layout.py:108`, `multiprocess_env.py:224`,
`env.py:507`, `endgames.py:154`, and `slippi_ai/evaluators.py:33`.

## Extension blockers

### 1. Scenario identity is inferred from player count and combo flags

`mix_counts` accepts one weight each for `1v1`, `2v1`, and `2v2`.
`Layout` then marks the first qualifying three-player environments as combo or
frozen-defender combo groups. It cannot directly describe regular singles and
edgeguard singles as distinct entries with independent setup and weights.

The launcher, rollout worker, and multiprocess environment each reconstruct the
layout from players plus combo counts. This repeats the interpretation of the
curriculum and requires new flags to be threaded through several constructors.
Metrics use `group.name` as a dictionary key, so simply adding two groups of the
same unnamed format would also overwrite their separate statistics.

Sources: `slippi_ai/sim_env/layout.py:33`, `layout.py:74`,
`slippi_ai/jax/rl/run_lib.py:757`, `slippi_ai/sim_env/jax_rollout.py:118`,
`multiprocess_env.py:224`, and `jax_rollout.py:635`.

### 2. Different reward functions are not currently an environment-level option

The learner's `prepare_rewards` calls `update_rewards` with one shared reward
configuration and shared stock, shaping, and win scales. `update_rewards`
calls MSL's C kernel and replaces trajectory rewards. Supplying a custom reward from a new
environment would therefore not be enough. `Trajectory` has no scenario/reward
identity to retain through batching, slicing, and minibatches; the reward
half-life is also shared.

**September 28 clarification:** the main reward formula is already C, in
`melee-sim-light/src/runtime/reward.c:75`, reached through
`melee_sim/reward.py:88`. It is called once per trajectory at entry to PPO;
teacher, critic, policy epochs, and post-update evaluation reuse that result
(`learner.py:857`). The learner's separate warmup `unroll` consumes fresh
trajectories, rather than recomputing the training trajectory in a second pass.
The earlier wording should not imply repeated full reward computation per PPO
pass or a Python implementation of the main formula.

Some work is still Python/NumPy: optional stock/shaping rescaling and terminal
win/loss reward addition (`learner.py:185`). The initial trace also found KO-only
rollout rewards (`slippi_ai/reward.py:215`) that the training learner replaced;
the follow-up below removes this computation. Native reward events are collected in C;
Python packs the full-precision
reward frames and outcome labels for the kernel. Thus the current path is mostly,
but not entirely, C reward calculation.

Reward routing must reach the learner. If two scenarios assign different
objectives to otherwise indistinguishable observations, the critic also needs
enough context to distinguish their targets; the policy needs goal context when
the desired action changes. Merely selecting a reward by hidden scenario ID does
not solve that ambiguity. Edgeguard starts using the same full-game objective do
not automatically need a new policy input or a separate critic.

Sources: `slippi_ai/jax/rl/learner.py:172`, `learner.py:731`,
`learner.py:947`, and `slippi_ai/evaluators.py:41`.

### 3. Scenario setup and ending rules still leak into shared orchestration

`env.py` checks combo practice during construction, roster selection, reset
preparation, start initialization, initial input handling, termination, and
reporting. Some of those distinctions are necessary, but their owner should be
the task. The launcher currently excludes combo practice and natural endgames
globally, even when they could occupy different groups.

Policy ownership has the same issue: the rollout worker accepts explicit actor
row indices, but the launcher constructs them using a global combo-dependent
main team and a special case for the first player of `combo_frozen`. Different
learner/frozen/opponent roles should be explicit per group.

Sources: `slippi_ai/sim_env/env.py:157`, `env.py:413`, `env.py:480`,
`slippi_ai/jax/rl/run_lib.py:420`, `run_lib.py:735`, and `run_lib.py:764`.

### 4. Edgeguard initialization still needs domain-specific work

Native `PlayerConfig` covers character, team, facing, costume, handicap, and
starting percent. It is not an offstage-state initializer. A generated edgeguard
needs valid fighter action state, position, velocity, recovery resources, and
stage interaction, rather than writes to a policy observation buffer.

Use either a native initializer built from the simulator's actual state machinery
or valid captured states with the necessary input/history restoration. The
existing endgame bank is not already a generic edgeguard capture provider. No
capture source, mining policy, or new experiment is selected by this review.

Sources in `/mnt/nvme0/projects/melee-sim-light`: `melee_sim/config.py:52`,
`melee_sim/env_batch.py:442`; in this repository: `slippi_ai/sim_env/endgames.py`.

## Smallest useful refactor

1. **Describe scenario groups explicitly.** Give each entry a stable name,
   weight/count, existing match format, setup/ending configuration, reward choice,
   and player policy/training roles. Compile this once into the existing layout,
   row ownership, and whole-worker allocation. Pass the result through the actor
   stack instead of reconstructing it from combo booleans. Keep the current
   two/three/four-player formats; arbitrary team arrangements are not needed for
   the proposed drills. The user confirmed that full-game 1v1 and 2v2, endgame
   2v1 (with explicit fresh/captured start configuration), and drills should all
   be explicit scenarios using this same interface.
2. **Give tasks a small shared lifecycle.** Move scenario-specific preparation,
   start initialization, ending decisions, and attempt statistics behind a common
   interface. Keep native stepping, reset timing, controller execution, replay
   warmup, recurrent handling, and loss weighting in their existing common path.
   Adapt match, combo, and natural-endgame behavior first without changing their
   reward or ending semantics. Keep the specialized endgame state machinery.
3. **Make reward ownership explicit.** Preserve scenario identity through
   trajectories and learner batching, route reward construction deliberately,
   and define terminal versus bootstrap behavior for each task. Default all
   migrated scenarios to today's shared reward. Add task-specific reward events
   and model context only when a concrete objective requires them; independent
   discount schedules are not a prerequisite for the first edgeguard task.
   Extend the existing batched C reward interface for scenario configurations
   and events. Keep Python responsible for configuration and dispatch; moving
   final stock/shaping scaling and terminal reward assembly into C would complete
   the user's intended ownership. Audit callers before removing the discarded
   KO-only rollout calculation.

This should remain a small set of typed configurations and task implementations,
not a plugin registry or a second environment engine. Scenario and player roles
should also own metric names so drills can be compared independently.

### Follow-up cleanup — redundant KO-only trajectory rewards removed

The user requested removing the KO-only calculation identified above. It was
inherited from the original native rollout implementation (`30292fd58`), whose
learner already replaced it with configured rewards. Current native training
uses the C result, native evaluation uses completed-game outcomes, and KO
reporting separately derives its statistic from states. No current native caller
needs the preliminary reward array.

Both native trajectory assembly paths now leave `rewards=()` until learner
preparation, carrying the existing full-precision `reward_data` unchanged. The
trajectory annotation documents this pending state. Existing Dolphin rewards
and KO reporting retain their behavior. This local cleanup does not deploy to
or restart V53.

Stock/shaping controls are retained: they independently weight KOs and other
dense rewards, leaving terminal wins/losses separate. Both are one in V53's
launch configuration, so the post-kernel rescaling is bypassed there. Keeping
their meaning is useful for fading shaping without weakening KOs or wins;
moving their arithmetic into C remains proposed work, not part of this cleanup.

Six existing focused tests passed in 24.975 seconds after the cleanup: mixed
rollout weighting/names/likelihoods, native per-port observation recording, native
reward preparation inside PPO, independent stock/shaping/terminal weights, KO
cutoff rewards/returns, and matchmaking across repeated resets. Log:
`reports/triage/env_framework_review_20260928/ko_cleanup_tests.log`.

## Edgeguard follow-through

After existing scenarios pass migration checks, implement one edgeguard task
with 1v1 and 2v1 configurations. Define attacker/recoverer roles, valid starts,
success/failure/timeout conditions, and whether safe recovery ends the task or
continues normal play. That last decision determines what should be rewarded and
whether the critic should bootstrap at the cutoff. It must not be silently
treated as a full-game win or loss.

The first milestone is a deterministic, inspectable episode for each format,
followed by mixed-batch validation and a separately agreed training experiment.
The task should plug into the same shared simulator and rollout path as matches
and combo practice.

## Verification

**15 existing focused tests passed in 5.667 seconds**, using the local Linux venv,
CPU JAX, and native simulator release library:

- All five `tests.test_sim_mixed.MixedLayoutTest` tests.
- All three `tests.jax_value_returns_test.ValueReturnsTest` tests.
- Four `MixedComboTest` tests: five-group partition, exact worker counts,
  frozen actor exclusion, and mixed versus separate games across resets.
- Two `WinRewardTest` tests: independent stock/shaping/win terms, and stock reward
  plus bootstrap at a KO task cutoff without a terminal win.
- The `ComboPracticeTest` check that old commands stay neutral for exactly the
  new episode's action delay.

Log: `reports/triage/env_framework_review_20260928/tests.log` (machine-local).
These checks support the current shared foundation; they do not validate the
proposed refactor or unimplemented edgeguard states. No throughput measurement
or training-strength claim is made.
