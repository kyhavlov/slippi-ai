# Mixed native RL environments

The JAX native-simulator trainer can use fixed groups of 1v1, 2v1 and 2v2
environments in one rollout and learner batch. Each is an explicit
[scenario](sim_scenarios.md), including ordinary full games:

```bash
source .linuxvenv/bin/activate
MSL_ROOT=/mnt/nvme0/projects/melee-sim-light \
NUM_ENVS=1280 INNER_BATCH_SIZE=64 MICROBATCH_SIZE=1280 \
SCENARIOS='[{"type":"1v1","weight":2},{"type":"2v1","source":"2v2"},{"type":"2v2","weight":2,"capture":{"capacity":32,"warmup":128}}]' ./scripts/rl_decomp_demo.sh
```

On training-host, use the app's `.venv` and set
`MSL_ROOT=~/git/melee-sim-light-decomp`. Build the updated native checkout
with `make python-release`; its API must support three-player team matches and
`EnvBatch.step_and_reset(step_mask=...)` and `PlayerConfig.start_percent`.
Starting percents expand match configuration from 48 to 52 bytes; rebuild the
native library together with its Python bindings. Set `MSL_ROOT` to that checkout, with its extracted game
data available under `data/`.

`--config.actor.scenarios` contains a JSON list or `@path` to a JSON file.
Each entry has relative **environment** weight. Counts round to whole
`inner_batch_size` workers using largest remainder; the example allocates 512
singles, 256 three-player and 512 doubles environments. Shared self-play has
3,840 trained player rows in this example; learner microbatch sizes must divide
the actual player batch. Positive groups that round to zero are rejected.
Mixed groups require `async_envs=True`. Scenario names must be unique, so regular
and specialized groups can share a player count without sharing metric keys.

Scenario weights allocate environments, not equal contributions to the loss.
Every eligible learning player-frame has equal weight. Equal numbers of 1v1
and 2v2 environments therefore provide twice as many learning samples from
2v2 before eligibility masks. Frozen-policy rows do not train. Policy and
value each normalize over their full eligible batch before microbatching;
reset, warmup and eliminated-policy masks remain in effect.

The simulator supports six stages for 1v1 and five for team formats. Current
training policy selects Pokémon Stadium, Yoshi's Story, Dream Land, Battlefield
and Final Destination for every scenario, including singles. Explicit requests
for Fountain of Dreams in a three- or four-player simulator environment are
rejected. Stages are distributed within each environment group.

## Update limits

`config.runtime.max_policy_updates` stops after that many successful policy
updates, excluding critic-only warmup, optimizer warmup and rejected gradients.
Set `config.runtime.max_step=None` when this should be the only step limit.
The default single-device behavior and existing iteration limit are unchanged.

## Fresh combo curriculum

Three-player groups can instead use [fresh team-combo practice](combo_practice.md#modes-and-policy-ownership),
including a mixture of frozen imitation defenders and shared learning defenders.
Each scenario owns its setup, escape endings and summaries. Ordinary singles
and doubles keep their usual match rules. Combo and captured-endgame scenarios
can coexist; capture links belong to the relevant source and receiver groups.
Loss weights distinguish frozen and learning combo groups even though both
have three physical players.

## Three-player starts

Before the replay bank fills, 2v1 lanes start ordinary three-player team matches
through the game's normal start flow: one player on one team and two on the
other, with independent uniform integer starting percents from 0 through 100
(inclusive), redrawn on each fresh match reset. They default to one stock each, configurable with
the 2v1 scenario's `stocks` field. Characters are sampled uniformly from
`sim_character_pool` independently per slot when the environment pool is built;
fresh resets reuse those rosters.

With `config.agent.name_allowlist`, fresh resets instead use the
[dynamic character/name sampler](dynamic_character_names.md), which balances
character exposure and chooses only names permitted for that character.

Natural 2v2 games supply replay starts when four surviving players become three.
The lone survivor must have one stock, so its eliminated teammate cannot borrow
a stock and require a fourth controller. The other team's stock sharing remains
available. Each entry keeps the complete native state and 128 frames of public
observations and controller history. It preserves original characters, stocks,
percents, positions and character-specific state; restoring does not transplant
characters. Restored games never feed the bank.
Dynamic conditioning names follow their original survivors through restoration.

The bank keeps the latest 32 events and samples them uniformly on 2v1 resets.
Omit a 2v1 scenario's `source` for fresh starts only. The source doubles
scenario's `capture.capacity` bounds retained starts (up to 4 MiB of native
state per entry, plus history). The bank is shared across workers and lives only for the current run;
checkpoint resumes begin with an empty bank. It requires both 2v1 and 2v2 groups.

During replay warmup, the native state stays frozen at the elimination event
while the current policy and value function process recorded history. Recorded
actions fill the recurrent previous-action and action-delay buffers. Live policy
control begins at the saved event. The source's `capture.warmup` defaults to 128
and must cover the policy delay; batched inference is required. This finite
prefix reconstructs recent memory, not the entire original match history.

## Losses and accounting

Recorded warmup receives no policy or value loss. Eliminated actors receive no
policy loss unless they can borrow a teammate's stock; value learning retains
team credit. Each mode's valid-sample mean contributes its allocated environment
fraction, so four-player games do not silently outweigh singles. Reward team-size
normalization is computed per transition and lane, independent of other games
or trajectory chunk boundaries.

Actor metrics report per-mode environment/player counts and warmup fractions,
plus bank admissions, draws, empty-bank fallbacks and entries. `fps` excludes
held warmup environment frames. `policy_fps` is an approximate player-scaled
throughput metric; it is not a count of unmasked policy-loss samples.
`total_frames` remains the scheduled rollout-frame counter.

## Validation

The September 28 scenario migration adds `tests.sim_scenarios_test`; see
[the scenario interface](sim_scenarios.md). Measurements below describe the
earlier mixed-environment implementation and are retained as historical results.

With the updated native module on `PYTHONPATH` and its library/data environment
variables set:

```bash
python -m unittest tests.test_sim_mixed tests.test_sim_env \
  tests.test_jax_rl_learner tests.jax_agent_batch_test tests.reward_test.RewardTest
```

Checks cover mixed workers against separate games through resets, exact native
state restoration and held warmup, delayed recorded inputs, packed FP16/FP32
inference switching, mode loss weights, stock sharing, masked extreme logits,
and reward independence across lanes/chunks. Native API tests also cover normal
three-player starts across the supported roster.

Final checks passed: 30 app tests, 10 native API tests and native-smoke. The full
teacher's FP16 outputs and recurrent states match exactly through a real
128-frame prefix and 128 live frames. A final 20-step GPU PPO smoke used three
restored starts and produced finite metrics throughout.

After adding randomized fresh-start percents, 11 environment tests and all 10
native API tests pass, along with native-smoke and the generated viewer-schema
check. Tests compare exact seeded draws across initial, partial and automatic
resets, verify they survive entry unchanged, and verify mixed/separate worker
equivalence. The native roster check uses explicit 0/37/100% starts. A new
1,280-environment GPU run (512/256/512) completed 20 policy updates after burn-in
with 783 fresh 2v1 starts and finite metrics throughout. Its 900-frame game limit
kept the bank empty, deliberately exercising repeated fresh starts; the longer
run below and exact-restore tests cover collected endgames.

On training-host, a paired frozen-policy benchmark used 1,280 environments in the
512/256/512 mix above, FP16, 80-frame rollouts and microbatches of 1,280. Both arms
performed the full learner update with learning rate zero; one disabled the bank,
the other recorded events but left reset selection unchanged. After 20 startup
updates, 84 timed updates per arm averaged 0.6857 s without recording and
0.6871 s with recording (+0.20%); medians were 0.6663/0.6712 s (+0.73%). It captured
55 natural events, and final game/action/reset hashes matched exactly. Timing
noise was substantial (eight-update block-bootstrap 95% interval: -4.91% to
+5.57%), so this establishes a small observed cost, not a guaranteed sub-1% bound.
The earlier implementation measured about 2.5% overhead in separate process runs.
The final version uses bulk history copies and omits recorded-action inference
inputs when unused; the paired result is the more controlled measurement.

A separate learning run completed 100 policy updates, admitted 93 natural events
and used 410 restored starts. Warmup held 0.48% of all scheduled environment frames
on average (1.65% in the final rollout). Warmup costs actual inference and reduces
live simulator throughput; its fraction depends on match lengths, mode weights
and prefix length. That run validates operation, not playing-strength gains.
Detailed timing/configuration artifacts are under the ignored
`reports/triage/mixed_envs_20260907/` directory in the isolated experiment checkout.

Combo practice and ordinary randomized 2v1 have independent scenario entries.
For 2,560 environments and worker size 64, weights of 4 singles, 5 frozen combos,
5 learning combos, 1 fresh 2v1 and 5 doubles give the historical 20% singles,
5% ordinary 2v1, 50% drills and 25% doubles allocation.
