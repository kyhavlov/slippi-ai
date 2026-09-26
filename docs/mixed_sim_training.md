# Mixed native RL environments

The JAX native-simulator trainer can use fixed groups of 1v1, 2v1 and 2v2
environments in one rollout and learner batch:

```bash
source .linuxvenv/bin/activate
MSL_ROOT=/mnt/nvme0/projects/melee-sim-light \
NUM_ENVS=1280 INNER_BATCH_SIZE=64 MICROBATCH_SIZE=1280 \
SIM_ENV_MIX='1v1:2,2v1:1,2v2:2' ./scripts/rl_decomp_demo.sh
```

On training-host, use the app's `.venv` and set
`MSL_ROOT=~/git/melee-sim-light-decomp`. Build the updated native checkout
with `make python-release`; its API must support three-player team matches and
`EnvBatch.step_and_reset(step_mask=...)` and `PlayerConfig.start_percent`.
Starting percents expand match configuration from 48 to 52 bytes; rebuild the
native library together with its Python bindings. Set `MSL_ROOT` to that checkout, with its extracted game
data available under `data/`.

Validated native revision: `3a71888cc9b1eda994a62152de03658823b46d23` on
`mixed-rl-20260907` (includes the prerequisite doubles/restore fixes).

`--config.actor.sim_env_mix` contains relative **environment** weights. Counts
round to whole `inner_batch_size` workers using largest remainder; the example
allocates 512 singles, 256 three-player and 512 doubles environments. All three
groups share the policy. Self-play inference has 3,840 player rows in this
example; learner microbatch sizes must divide the actual player batch. Positive
groups that would round to zero are rejected. An empty mix preserves the
`num_players` configuration. Mixed groups require `async_envs=True`.

Random stage selection uses six stages for 1v1 and five for every team format.
Regular 2v1, 2v2 and combo drills use Pokémon Stadium, Yoshi's Story, Dream
Land, Battlefield and Final Destination. Fountain of Dreams is singles-only;
explicit requests for it in a three- or four-player simulator environment
are rejected. Stages are distributed within each environment group.

## Fresh combo curriculum

Three-player groups can instead use [fresh team-combo practice](combo_practice.md#modes-and-policy-ownership),
including a mixture of frozen imitation defenders and shared learning defenders.
Its resets, escape endings and summaries apply only to three-player workers;
ordinary singles and doubles keep their usual match rules. Disable the natural
endgame bank for that mode. Loss weights distinguish the two combo defender
groups even though both have three physical players.

## Three-player starts

Before the replay bank fills, 2v1 lanes start ordinary three-player team matches
through the game's normal start flow: one player on one team and two on the
other, with independent uniform integer starting percents from 0 through 100
(inclusive), redrawn on each fresh match reset. They default to one stock each, configurable with
`--config.actor.sim_2v1_stocks`. Characters are sampled uniformly from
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
Set `--config.actor.sim_endgame_capacity=0` for fresh starts only, or change the
capacity to bound retained starts (up to 4 MiB of native state per entry, plus
history). The bank is shared across workers and lives only for the current run;
checkpoint resumes begin with an empty bank. It requires both 2v1 and 2v2 groups.

During replay warmup, the native state stays frozen at the elimination event
while the current policy and value function process recorded history. Recorded
actions fill the recurrent previous-action and action-delay buffers. Live policy
control begins at the saved event. `sim_endgame_warmup_frames` defaults to 128
and must exceed the policy delay; batched inference is required. This finite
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

Combo practice and ordinary randomized 2v1 can coexist. With
`sim_combo_practice=True`, `sim_combo_practice_fraction` selects the fraction
of three-player lanes that use drills; the rest retain ordinary 2v1 starts.
Both combo and frozen-defender counts must be whole worker blocks.
For 2,560 environments and worker size 64, `1v1:4,2v1:11,2v2:5` plus combo
fraction `10/11` gives 20% singles, 5% ordinary 2v1, 50% drills and 25% 2v2.
