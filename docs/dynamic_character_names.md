# Dynamic character/name assignment

Native JAX RL can resample each port's character and conditioning name when its
game resets. For v22, the intended experiment has eight allowed combinations:

| Character | Conditioning names |
| --- | --- |
| Fox | Master Player, Cody |
| Falco | Master Player, Ralph |
| Sheik | Master Player, Darkatma |
| Marth | Master Player, Dragunov |

## Training configuration

Add these flags to the native RL launch command:

```bash
--config.actor.sim_character_pool=fox,falco,sheik,marth \
--config.agent.name_allowlist='ALL:Master Player,FOX:Cody,FALCO:Ralph,SHEIK:Darkatma,MARTH:Dragunov'
```

`ALL` permits names on every character in the pool. Character entries add names
only for that character; comma-separated names continue the preceding entry.
Aliases such as Cody/iBDW are normalized and deduplicated. Every character must
have at least one permitted name, and every permitted name must exist in the
checkpoint. The resolved union supplies `config.agent.name`, so an additional
name list is unnecessary. Rules and the character pool are saved in `rl_config`.

For the unrestricted comparison with the same dynamic sampler, use:

```bash
--config.agent.name_allowlist='ALL:Master Player,Cody,Ralph,Darkatma,Dragunov'
```

An empty allowlist preserves the existing static assignment behavior. SELF
opponents share the main agent's rules. OTHER opponents can supply independent
rules through `config.opponent.other.name_allowlist`; name IDs are resolved
against each checkpoint separately. This option requires native environments.

`scripts/rl_decomp_demo.sh` also accepts `CHARACTER_POOL` and `NAME_ALLOWLIST`:

```bash
source .venv/bin/activate
CHARACTER_POOL=fox,falco,sheik,marth \
NAME_ALLOWLIST='ALL:Master Player,FOX:Cody,FALCO:Ralph,SHEIK:Darkatma,MARTH:Dragunov' \
TAG=v22_names NUM_ENVS=128 MICROBATCH_SIZE=128 STEPS=1000 \
bash scripts/rl_decomp_demo.sh \
  --config.teacher=/path/to/immutable-v22-checkpoint.pkl \
  --config.learner.learning_rate=1e-5 \
  --config.learner.kl_teacher_weight=5e-3
```

Run workloads in named tmux sessions on training-host, following the repository's
Discord priority requirements. The launcher supplies the priority wrapper.
Resume with the same character pool and allowlist flags. Checkpoints retain
policy/optimizer state and rule provenance; environment state and sampler
history start afresh on resume.

## Sampling and game boundaries

Each simulator worker balances accumulated active frames per character and
physical port. Live games reserve an estimated game's exposure so simultaneous
resets do not all select the same deficit. Each reset scores 32 candidate
rosters, prioritizing character balance with a smaller pairwise matchup cost.
It then chooses the least-exposed permitted name within each character.
Characters with more permitted names do not get more character exposure.

This requires storage quadratic in character count for pairwise statistics,
without enumerating every four-player roster or coordinating every reset across
processes. Balance is approximate over time, rather than an exact batch quota;
small batches, unequal game durations and eliminated players cause variation.
Changing worker partitioning changes the sampled schedule.

The reset owner assigns the new roster immediately before the native reset.
Character/name metadata travels in the same shared buffer and synchronization
as its observation. The actor buffers names for every inference timestep, and
the learner trajectory records all `T+1` names, including its overlap frame.
PPO and teacher evaluation therefore see the name that generated each action.
The existing delayed-action queues and reset loss masks remain in use. Names
are fixed within a game, including when Sheik transforms into Zelda.

Natural 2v1 starts preserve survivor characters and names through player
reordering and recurrent warmup. If a survivor changes policy ownership and the
new policy disallows its original name, it receives an allowed name for its
character. The endgame bank still samples its retained states uniformly, so
restored 2v1 character/name frequencies depend on those states. Omit `source`
from the [2v1 scenario](sim_scenarios.md) when all starts should use the fresh-game
balancing sampler. Scenario policy roles select the allowed names per physical
player, including frozen teacher roles.

`actor.matchmaking` logs observed character/name frame counts and fractions per
mode, plus changed player slots. These are observation counts, including
warmup and eliminated players, rather than exact policy-loss sample counts.
The old static `by_name` matchup indices are disabled for dynamic runs.
Completed-game records carry `names` and `assigned_characters`; the latter
preserves the selected character through transformations.

## Evaluation

Use `--trained-names` with the checkpoint league, or `--trained_names=True` with
`scripts/run_evaluator.py`. Each checkpoint uses its own saved rules. The
restricted model gets eight pairings and the unrestricted baseline gets twenty;
their global name frequencies need not match. Character/stage layouts are
shared and evaluated with both model/team assignments. Names are balanced
within each character and port for each checkpoint independently.

```bash
python scripts/with_discord_priority.py -- \
  python scripts/checkpoint_league.py run baseline-1000 restricted-1000 \
  --characters=fox,falco,sheik,marth --trained-names \
  --games=512 --num-envs=256 --gpus=0,1
```

Use immutable, registered checkpoint labels. Local league evaluations run on
the workstation's 4090s independently of training-host's Discord activity;
training-host workloads use Discord priority. See [checkpoint_league.md](checkpoint_league.md).
`--trained-names` and `--name-pool` are mutually exclusive. Older RL checkpoints
without an allowlist use their saved `agent.name` across the requested character
pool. For an IL checkpoint without RL rules, the explicit evaluation agent name
is the fallback. Evaluation rejects characters outside a saved native RL pool.
Results include each model's resolved rules and every game's actual names;
the league records this choice as part of its evaluation protocol.

For the v32/v33 pruning experiment, the user requested two head-to-head
protocols: randomized assignments from each checkpoint's own legal pairs
(twenty for v32, eight for v33), and a separate comparison using the restricted
eight pairs for both checkpoints. The second comparison isolates the effect
of training focus while matching the available conditioning pairs. It replaces
the earlier proposed Master Player-only comparison. Keep character/stage
layouts paired and swap the model/team assignments in both protocols.

The common-pair protocol uses league
`--name-allowlist='ALL:Master Player,FOX:Cody,FALCO:Ralph,SHEIK:Darkatma,MARTH:Dragunov'`
instead of `--trained-names`. The direct evaluator uses `--name_allowlist`.
It validates that the common pairs are a subset of each model's trained rules.

## Training diagnostics

W&B and the run's `metrics.jsonl` log per-mode character/name assignment counts
and fractions under `actor.matchmaking`. Each of v33's eight legal pairs targets
12.5% in fresh 1v1/2v2 groups; Master Player therefore accounts for 50% overall.
These diagnostics count scheduled slots, including eliminated players and
restored-history warmup. The sampler's internal accounting uses alive frames.
Natural 2v1 starts inherit the endgame bank's distribution.

The production trainer currently drops completed-game records rather than
persisting full matchup rosters. The retained native validation records cover
pairwise matchmaking; see the 2026-09-10 coverage audit in the
[experiment journal](experiment_journal.md). Marginal character/name balance
does not imply uniform exposure to every full four-player roster.

## Validation

With `.linuxvenv` active locally, native library/data paths configured, and
`PYTHONPATH=.`:

```bash
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu python -m unittest \
  tests.sim_matchmaking_test tests.sim_matchmaking_rollout_test \
  tests.jax_agent_batch_test tests.test_sim_env tests.test_sim_mixed \
  tests.run_evaluator_test tests.checkpoint_league_test
```

Tests cover ten-character exposure balancing, asynchronous partial resets,
FP16/FP32 name changes inside inference chunks, survival metadata restoration,
and unchanged-policy PPO likelihood agreement. A deliberately mislabelled
trajectory must produce a measurable KL error. Local v22 training and evaluator
results are recorded in the [experiment journal](experiment_journal.md).
