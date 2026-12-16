# HAL offline imitation experiments

The Arrow imitation trainer supports AWR and return conditioning independently under `policy.offline_rl`. Both default to disabled. The implementation follows HAL O59 at commit `37045d974116405dd690efea6109a1d83a2da868`. The overall policy timing, sample mix, controller codec, optimizer and separate imitation value function come from the Slippi-AI run config.

[O59 training and conditioning code](https://github.com/ericyuegu/hal/blob/37045d974116405dd690efea6109a1d83a2da868/experiments/059_muon_action_sequence.py) · [O59 reward and return helpers](https://github.com/ericyuegu/hal/blob/37045d974116405dd690efea6109a1d83a2da868/hal/training/returns.py) · [O59 model modules](https://github.com/ericyuegu/hal/blob/37045d974116405dd690efea6109a1d83a2da868/hal/models/action_sequence.py)

## Shared labels

AWR, return conditioning and the separate imitation value network share the replay rewards and discount from `[learner.reward]` and `learner.reward_halflife` when either feature is enabled. For HAL O59 in stock units, use `damage_ratio = 0.008333333333333333`, `stock_scale = 1`, and `win_reward = 0.4166666666666667`. A half-life of 8 seconds gives a per-frame discount of about `0.99856`. Percent resets and transitions across absent human post frames contribute no damage. Labels use the percent precision already stored in Arrow, which is integer percent for the human corpus. In teams, take the difference of the two sides' summed damage and net stock losses. A stock share leaves the side total unchanged, including when the eliminated recipient stops emitting post frames before respawning. Pay the last-stock bonus once when a side runs out.

AWR starts on the transition after the observed frame. With delay 18 and a six-frame block, the first prefix observes row 5, AWR starts on row 6, and the new controller targets are rows 24–29. Return conditioning starts on row 24 and ends on row 83. HAL O59 trains on immediate future offsets and handles queued controls during rollout.

Full-match MC labels require a stockout verified by the corpus. An incomplete game, timeout, or generated practice clip can still supply a 60-frame label where that horizon was captured. A cropped scenario linked to a full replay uses the source continuation. A verified terminal stops rewards and zero-extends a short horizon. Generated practice KOs alone do not establish a full-game terminal.

## AWR

- Regress a separate FP32 512-wide SwiGLU head, with O59's initialization, from stop-gradient RMS-normalized policy trunk features. The target is the MC return through the recorded end, starting with the next physical transition. The loss is the eligible mean squared error in units of 1.25 stocks (HAL’s 150 / 120), with coefficient one. This head shares the policy optimizer and never supplies data to the decoder. The separate value network learns the same recorded return at each frame.
- The head trains from the first update. The first 4,096 actor updates are ordinary cloning. Starting on update 4,097, use `target - stop_gradient(value)`; cap its exponential at 10 with temperature 1.25 stocks, then divide by the mean capped weight over eligible prefixes. The cap precedes normalization. Unavailable returns keep weight one. One weight covers the six supervised actions and the policy denominator counts real actions. Holdout NLL is unweighted.
- O59 predicts up to 28 frames ahead using 16 offsets. It weights its six near offsets by the prefix advantage and applies ordinary cloning to its ten farther offsets. Its near-loss coefficients emphasize the first action and it samples 32 actor prefixes from a 128-prefix suffix. Slippi-AI already deploys and supervises all six actions equally, scores every observed decision prefix, and has no farther auxiliary offsets. It normalizes once over the optimizer batch, across devices if sharded.

## Return conditioning

- Sum 60 discounted rewards from the first newly predicted action, once per chunk. Independently hide 20% of the available prefix labels in training. The holdout feeds available observed labels without dropout. The mask distinguishes absent from a desired return of zero.
- Feed the scalar in stock units to a biased 128-wide linear embedding followed by SiLU, and use zero-initialized affine projections per decoder block and branch. Hold the result constant throughout the action chunk. HAL modulates the RMS norms in its attention and feed-forward decoder branches. Slippi-AI applies the same affine to the residual decoder's recurrent input and existing feed-forward LayerNorm output. An absent signal is exactly neutral, and at initialization the conditioner reproduces the ordinary decoder. Neither the policy trunk nor either value head reads the signal.
- Calibration samples the last supervised chunk of the first 65,536 accepted training windows and records a digest. It reports linear percentiles for all available labels and for strictly positive labels, overall and by game mode. A checkpoint stores the chosen scalar in its config. HAL accumulates the calibration samples inside training and stores them in the checkpoint. The training mask here uses the sampler's deterministic seed and draw index so resuming reproduces the same masks.
- Inference requests the same scalar at every decision. The ordinary doubles evaluator accepts `--p1.ai.return_target=1` or `--p1.ai.return_target=absent` to override it for a port. The published O59 default uses positive-only p90. The blog's higher-return result used a separate fixed target of one stock (120 in HAL’s units). [Calibration implementation](https://github.com/ericyuegu/hal/blob/37045d974116405dd690efea6109a1d83a2da868/hal/training/returns.py#L24-L95) · [Fixed-120 evaluation](https://github.com/ericyuegu/hal/blob/37045d974116405dd690efea6109a1d83a2da868/archive/research-2026-09/outputs/o59-fixed120-eval/comparison.json)

## Implementation boundaries

The shared reward and label pipeline lives in `slippi_ai/offline_returns.py`
and `slippi_db/offline_return_index.py`. AWR uses the policy value head in
`slippi_ai/jax/offline_rl.py`. The optional decoder modulation is isolated in
`slippi_ai/jax/experimental/return_conditioning.py`. AWR and return conditioning
can be enabled independently. Their tests are in `tests/offline_imitation_test.py`.

## Run setup

Use a fresh 18/6 Arrow run config. To enable return conditioning, set `return_conditioning = true` under `[policy.offline_rl]`, run calibration, and set `inference_return` to the chosen value in stock units. Keep the calibration output with the run config.

```bash
python -m slippi_ai.jax.scripts.calibrate_returns --run RUN.toml
```

To enable AWR, set `awr = true` under `[policy.offline_rl]`. For corpus-scale training with either feature, build the compact reward index and set `dataset.offline_return_index` to its path. It stores compressed damage, stock and stockout events, so it can be reused across reward settings. Without it, a worker decodes the full trajectory on a cold miss. The index command reads the catalog and Arrow files, writes a separate SQLite file, and leaves the corpus intact. Use a new index after the source recording addresses or stockout semantics change.

```bash
python -m slippi_db.offline_return_index CORPUS.sqlite HAL_RETURNS.sqlite --workers 8
```
