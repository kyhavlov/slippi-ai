# Native simulator adapter

Use an ordinary melee-sim-light checkout with source extensions. The tested
revision is `3b83f3d2` (public ABI 6). From the Slippi-AI root, with the
project environment active, run

```sh
# Set MSL_ROOT first to override the default local or deployed source tree.
bash scripts/build_msl.sh
source scripts/msl_env.sh
python -m pytest tests/msl
make -j8 -f tests/msl/native.mk check-adapter
```

The build compiles both trees into one library under `build/msl`. It leaves
the simulator checkout and its ordinary Python library alone. On Linux x86-64
with GCC 13.3.0 and extracted data, the default build also profiles generated
matches and recompiles the library automatically. No extra build flags are
needed. Start each exported function that calls simulator internals with
`MSL_RUNTIME_ENTRY();` as in `native/adapter.c`.

Rebuild saved starts and replay banks with the exact library used by workers.
Keep the original library and source snapshot for older experiments.

Use `from slippi_ai.msl import EnvBatch` for rollouts. The public batch owns
input validation, the cursor, replay handoff and simulator buffers. The
adapter binds two extra columns for team passes and reward events. The
`native/` directory owns practice starts, input overrides, reward attribution,
combat statistics and conversion to policy observations. Extension state is
part of the native match, including on copy and restore. Bump the adapter
version on both sides when changing its binary interface.

Adapter 3 adds the optional respawn inactivity reward. Version 2 remains
usable for pinned runs with that reward disabled. Rebuild with the command
above before enabling it. Both support worker-side startup masking.

For single-policy 19/4 self-play, use a
rollout length divisible by four and greater than 19 (tested with 84), async
native environments, no agent step batching, and packed JAX inputs. Each
worker filters its own observations once, including the final row shared
with the next rollout. PPO reuses the actor's inputs on the device.

For a trained V91b policy, FP16 compute now keeps the large memory and
refinement residuals in FP32. Use the same policy dtype for actor and
learner. Check the frozen-policy replay KL before interpreting post-update
KL as an optimizer step. A policy-only imitation checkpoint also needs a
compatible value function for training.

When inputs are already known, `step_and_reset_window(16)` publishes each
terminal and each subsequent reset row. Use this only when the next matchup
is known in advance. Fixed evaluation supports `native_window=True` at the
actor stride. It packs and filters complete pages. Per-step observers, replay
contact scoring, dynamic matches and scripted practice can require decisions
between frames and use the one-step interface.
