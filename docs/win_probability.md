# Win-probability head

Native JAX RL can add an optional team-win predictor to an existing checkpoint.
The head has a 128-unit ReLU layer and a sigmoid output. Its zero-initialized
output starts at 50%.

This is an experimental baseline: target/gradient unit tests and native RL runs
exercise the implementation, but improved playing strength has not been established.
Imitation outcome supervision is implemented: resolved replay outcomes train
the optional policy head, while unknown outcomes contribute only action loss.
Its default trunk gradient is zero. See [imitation training](imitation_training.md).

`config.policy.win_probability_state=True` additionally projects stocks,
percents, active character slots, stage and game mode into the head's hidden
layer. Opponent features are canonicalized so their order does not change the
forecast. The projection is initialized to zero when grafted onto an existing
head, preserving its initial predictions. Both checkpoint loaders retain it.

## Actor auxiliary learning

The actor experiment uses these flags with three PPO batches per update:

```bash
--config.learner.win_probability.enabled=True \
--config.learner.win_probability.source=policy \
--config.learner.win_probability.target_batches=3 \
--config.learner.win_probability.loss_weight=1 \
--config.learner.win_probability.trunk_gradient_scale=0.01 \
--config.learner.win_probability.advantage_weight=0
```

The actor's existing recurrent features feed the win head. Binary cross-entropy
trains the head at full weight and sends a scaled gradient into the actor trunk
in the same backward pass as PPO. A scale of 0.01 is an initial experimental
choice, not a claim that this gradient has 1% of PPO's norm. PPO's post-update
KL check includes the effect of the auxiliary update. The imitation teacher and
the separate shaped-reward critic keep their existing objectives.

Detached pre-update forecasts cover all observations, including each rollout's
endpoint. With one-batch targets and zero win-advantage weight, PPO reuses its
existing recurrent prefix and computes only the remaining forecast tail;
other settings use a separate microbatched forward pass. Targets can span
multiple consecutive rollouts collected before updating the policy;
`target_batches` must divide `ppo.num_batches`. Three 80-frame rollouts give a
240-frame target window. `target_batches=1` gives the 80-frame comparison.
Resets and truncations still stop target propagation. This does not increase
recurrent backpropagation length: the head trains on PPO's existing observation
features (59 steps per 80-frame rollout with a 21-frame action delay). Targets
and calibration use forecasts from all 80 steps. Win labels align with the
observation time, independently of PPO's delayed action advantages.

Switching from the critic head initializes a new actor head because their
feature spaces differ. Existing policy/critic weights and Adam state survive;
the old critic head remains in the checkpoint but is inactive. Both JAX policy
loaders restore the optional actor head, including the live evaluation loader.

`scripts/win_probability_trace.py` plots a saved JAX actor head on a doubles
replay using recorded inputs, checkpoint names, observation filtering and the
actor's delay. It emits unsmoothed CSV predictions and a plotted trace; the two
teams' forecasts are independent and are not forced to sum to one.

`learner.value.win_probability` logs the pre-update prediction spread and both
`outcome_target_fraction` and `one_batch_outcome_target_fraction` on the same
rollouts. PPO metrics additionally log the auxiliary loss and outcome coverage
on the steps actually used for training. These coverage numbers diagnose target
construction, not convergence or playing strength.

Calibration also logs `opening` groups by character and own team composition,
separated by player counts. It records one forecast 123 observations after a
native reset (GO time), requiring opening stocks, and pairs it with the eventual
real outcome. Midgame starts, truncations, and games that have already lost a
stock by that observation do not contribute. Counts are player perspectives;
doubles teammates produce correlated forecasts of the same result.

## Original critic-only experiment

Append these flags to the existing RL launch command:

```bash
--config.learner.win_probability.enabled=True \
--config.learner.win_probability.source=critic \
--config.learner.win_probability.loss_weight=1 \
--config.learner.win_probability.trunk_gradient_scale=0 \
--config.learner.win_probability.advantage_weight=0
```

Old checkpoints remain loadable without a head. Enabling it initializes only
the additional parameters and Adam slots; existing weights, moments, and step
counters are restored. Checkpoints save the extended critic configuration, so a
subsequent restore retains the head. A zero trunk gradient isolates the auxiliary
loss from the existing critic, and a zero advantage weight keeps it out of PPO.

Binary cross-entropy trains the head from the current player's **team** outcome.
Every observation in an episode segment receives its final win/loss label if
the game resolves in that segment; otherwise it bootstraps from the detached
endpoint forecast. Targets have no time or death discount. This follows the
segment-target method in [OpenAI Five, Appendix D](https://arxiv.org/html/1912.06680v1).

The simulator supplies outcomes separately from quantized policy observations.
They follow worker shards, player perspectives, rollout overlap, and deferred
resets. One player's elimination does not end a doubles game. Native max-frame
limits and unresolved endings are treated as truncations: bootstrap from the
last pre-reset observation, without inventing a winner from the current score.
These censored games are excluded from outcome calibration. Recorded endgame
warmup frames are excluded from training and forecast scoring.

W&B receives two kinds of metrics:

- `learner.value.win_probability`: training `loss`, mean `prediction`,
  `prediction_std`, `advantage_rms`, `valid_fraction`, and
  `outcome_target_fraction`. The last metric measures how much of the current
  batch has actual outcome targets rather than bootstrap targets.
- `win_probability`: actual-outcome `brier`, `log_loss`, `accuracy`,
  `calibration_error`, `forecasts`, `completed_perspectives`,
  `truncated_perspectives`, and ten probability `bins` with predicted and observed
  win rates. These are also written to `win_probability.jsonl` in the experiment
  directory at each logging interval.

Calibration accumulates pre-update forecasts across rollout boundaries and
scores them only when the actual outcome arrives. It uses bounded sufficient
statistics rather than retaining full games. Each flush reports newly completed
games' forecasts, including forecasts from earlier intervals. Empty intervals
report counts without inventing zero-valued accuracy measurements. Counts refer
to player perspectives and correlated frames, not independent games. This is
online forecast validation, not a separate held-out opponent evaluation.

Judge calibration over many completed games, with the prediction spread and
counts alongside it. Low bootstrapped loss alone is not evidence of accuracy:
a constant 50% predictor can agree with its own targets. Aggregate Brier and log
loss can also change as the mix of game states changes.

## Optional win advantages

Resume the trained checkpoint with a positive
`config.learner.win_probability.advantage_weight`. Select its magnitude by
comparing win-advantage scale and policy KL with the existing objective.

The additional PPO advantage is `endpoint_probability - probability_at_t`, with
the actual 1/0 result substituted at game endings. It uses the same pre-update
head for both predictions, stops gradients through the policy's advantage, and
never crosses an episode reset. It is blended with the existing shaped-reward
advantage; it is not passed through the existing short reward discount. This
policy-training contribution is an extension beyond Five's auxiliary predictor.

## Verification

```bash
source .linuxvenv/bin/activate
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu PYTHONPATH=. \
  python -m unittest tests.win_probability_test tests.test_jax_rl_learner
```

Simulator integration tests additionally require `MSL_DATA_DIR` and
`MSL_CORE_LIBRARY` to point at the configured native data and library. Training
and checkpoint smoke workloads run on training-host in `.venv`, under
`scripts/with_discord_priority.py`, with JAX preallocation disabled.
