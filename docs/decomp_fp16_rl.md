# Decomp simulator and fp16 RL validation — 2026-09-05

The demonstration uses `imitation_v17_2000k.pkl`, converted from TensorFlow
including its separate value function, and trains all four doubles players
through the decomp simulator. The retained run is `decomp_fp16_full_teams`.

## Integration

- Slippi-AI base: fe49f17; integration branch: decomp-fp16-rl.
- Upstream Slippi-AI sim-env-decomp: 6c45fde0, based on main at 577965a7.
  Reused its observation ring, asynchronous rollout, PPO learner,
  compute-dtype wrappers, loss scaling, and argument packing. Retained this
  fork's doubles observations, opponent pooling, item MLPs, and rewards.
- Native simulator perf/decomp-throughput: f3f0f299 (runtime changes through
  8cbd742c), plus the fixes below. Local checkout:
  /mnt/nvme0/projects/melee-sim-light-slippi-rl; training-host checkout:
  ~/git/melee-sim-light-decomp. The original simulator checkout is untouched.
- Actors, policy updates, teacher inference, and value computation use fp16.
  Master parameters, optimizer state, probability/return reductions, and
  gradient accumulation remain fp32; policy loss scale is 1024. Checkpoints retain
  fp32 weights and can run with either compute dtype.

September 16 correction: the FP16 critic previously defaulted to unscaled
backpropagation. FP32 loss reduction does not prevent underflow inside the FP16
network. Both policy and value loss scales now default to 1024 for FP16, while
explicit settings and FP32/BF16 defaults are preserved. Scaling is undone before
the optimizer update; it does not change the objective or learning rate. On an
80-frame, 2,048-player critic probe, scaling reduced relative gradient error
against FP32 from 13.0% to 0.69%. See the
[critic investigation](../reports/triage/combo_practice_20260915/wide_tags80_no_nerfs/critic_audit_20260916/report.md).

The converter validates leaf paths and shapes and converts both networks,
including recurrent layers, item embeddings, and opponent pooling. It starts
fresh JAX optimizers. Retired WIP simulator/benchmark paths are replaced by
the ordinary trainer and scripts/run_evaluator.py; their prior versions
remain in Git at the base revision.

Other integrated fixes include device-resident actor weight updates, safe
observation ownership during delayed inference, separate value embeddings,
worker failure reporting, deferred resets, reset-bounded value returns, and
masking delayed policy actions that cross a reset. Unrelated upstream Dolphin
home-directory and live-service lifecycle changes were left out.

## Native corrections required by the real run

1. Added python-release, preserving the native strict per-source compiler
   profiles in a separate PIC build. The ordinary Python library build was O0.
2. Fixed four-player default construction in EnvBatch.
3. Fixed initialization pool exhaustion during Peach item generation. Source
   limits are 80 character items plus 40 common items; 15 is the observation
   slot count. Reserve Item/DynamicBone objects from those limits and enough
   JObjs for the reached Peach article graphs. Arenas remain sealed at 3 MiB.
4. Fixed doubles ending at the first player's stockout. The source elimination
   criterion requires at most one surviving team. Singles, doubles, and a
   scripted complete team elimination are covered by native regressions.

The initial allocation-crashing run and the earlier decomp_fp16_validated
evaluation are superseded. In particular, its 128–0 result used premature
game endings and is not evidence for complete doubles performance.

## Reproduce on training-host

All workloads must use the Discord priority wrapper, which waits or suspends
the whole process group on activity or endpoint failure. The launchers below
include it. .venv is the installed training-host environment; .linuxvenv is
the local development environment.

```bash
ssh training-host
cd /mnt/nvme-data/slippi-ai
source .venv/bin/activate
export PYTHONPATH=.:$HOME/git/melee-sim-light-decomp
export MSL_DATA_DIR=$HOME/git/melee-sim-light-decomp/data
export MSL_CORE_LIBRARY=$HOME/git/melee-sim-light-decomp/build/melee_core/python-release/libmelee_core.so
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1

python scripts/with_discord_priority.py -- \
  make -C "$HOME/git/melee-sim-light-decomp" -j24 python-release PY="$VIRTUAL_ENV/bin/python"
python scripts/with_discord_priority.py -- \
  python scripts/convert_tf_checkpoint_to_jax.py \
  models/imitation_v17_2000k.pkl models/jax/imitation_v17_2000k.pkl
JAX_DEFAULT_MATMUL_PRECISION=highest python scripts/with_discord_priority.py -- \
  python scripts/verify_jax_checkpoint.py \
  --source=models/imitation_v17_2000k.pkl \
  --converted=models/jax/imitation_v17_2000k.pkl \
  --replay=Game_20250924T083043.slp --frames=1024 \
  --output=reports/conversion_accuracy.json

TAG=my_decomp_fp16_run STEPS=154 NUM_ENVS=512 MICROBATCH_SIZE=512 \
  INNER_BATCH_SIZE=32 BATCH_STEPS=4 scripts/rl_decomp_demo.sh
OUTPUT=reports/my_decomp_eval.json scripts/eval_decomp_demo.sh \
  experiments/jax/rl/my_decomp_fp16_run/latest.pkl
```

The replay is an existing local doubles replay, not a distributed asset;
substitute another real doubles replay if needed. Native extracted data and
the simulator toolchain must be installed in the native checkout. The tested
environment is Python 3.11.11, JAX/jaxlib 0.10.0, Flax 0.12.7, Optax 0.2.8,
NumPy 2.1.3, and the server's TensorFlow 2.20 development build. Hardware:
RTX PRO 6000 Blackwell Workstation Edition, 96 GB, driver 580.82.07, EPYC 9655P.

The historical run used 512 environments, 16 workers of 32 environments,
80-frame rollouts, four-frame inference batches, and learner microbatches of
512 player perspectives. It uses Fox/Peach (the teacher's trained roster),
all six supported stages, four stocks, friendly fire, and an eight-minute
limit. Two value-only and two zero-learning-rate optimizer warmup iterations
precede 150 actual policy updates. DTYPE=fp32 selects a matched fp32 run.
Use a new TAG for a fresh experiment; an existing checkpoint is resumed.
The launcher now defaults to the faster configuration documented in the
[throughput follow-up](fp16_throughput.md).

Evaluation plays both model/team assignments with seeded matchups, fixed
per-environment game quotas, and actual terminal records. It reports wins,
losses, ties, timeouts, team stocks, and a Wilson 95% interval. The interval
is descriptive; side-swapped games share matchup seeds.

## Numerical validation and limits

The trained checkpoint beat its converted imitation initialization **128–0**
over 128 complete doubles games, with zero ties or timeouts: 64 wins in each
team assignment, across all six stages. The descriptive Wilson 95% win-rate
interval is 97.1–100%. Every terminal record was checked against physical
player stocks and had an entirely eliminated losing team. Winners retained
4.22 team stocks on average; mean game length was 8,595 frames.
A second seed set with model arguments reversed produced another **32–0**
for the trained model, again with zero ties/timeouts and all losing teams
fully eliminated. Reports: full_teams_eval.json, full_teams_eval_audit.json,
full_teams_reverse_eval.json, and full_teams_reverse_audit.json.

The completed fp16 run performed 150 policy updates over 6,307,840 unique
environment frames. All floating parameter and optimizer arrays are finite
fp32. Policy parameter RMS movement was 0.000485; final actor KL was 0.0000810,
teacher KL 0.0949, and value unexplained variance 0.2485.

| Throughput measurement | Result |
| --- | ---: |
| Complete process, including startup, cached compilation, saves, and shutdown | 33,722 environment FPS |
| Steady RL loop, iterations 10–153 | 47,449 environment FPS |
| Same steady loop, counting four player perspectives | 189,795 policy FPS |
| Total process time / Discord pause time | 187.05 s / 0 s |

Environment FPS counts each physical match frame once and includes rollout,
inference, teacher/value computation, and policy optimization. The steady
loop excludes startup and checkpoint serialization; the complete-process
number includes them. These runs used an existing persistent JAX compilation
cache, so a fresh-machine startup can take longer.

The original fp16 slowdown was subsequently traced to the controller decoder's
one-hot gather shortcut. Its backward pass used contended fp16 scatter
accumulation, which was both slow and numerically inaccurate for repeated
actions. The follow-up replaces it with the ordinary dense one-hot decoder;
see [the throughput investigation](fp16_throughput.md) for the corrected
measurements, regression check, and larger-batch results. The numbers above
remain the historical integration run, before that correction.

Across 1,024 recurrent real-replay frames, converted fp32 policy output MAE
was 1.75e-6 and value MAE 4.86e-8. Fp16 conditional action KL averaged
2.01e-5 (maximum 0.00108), with value MAE 5.19e-5 (maximum 0.000255).
The verifier reports recurrent-state drift separately and checks action
distributions, values, and finiteness.

The supported native roster contains 16 characters, excluding Yoshi. Native
observations do not yet expose Nana's separate state; her optional embedding
is zero. This demonstration's Fox/Peach teacher does not use that embedding.
The results establish this simulator training path; Dolphin transfer and
broader character coverage need separate experiments.

Evidence files and logs are under reports/triage/decomp_fp16_rl_20260905/
on training-host, with compact reports mirrored locally. The final checkpoint,
metrics JSONL, and pause log live under
experiments/jax/rl/decomp_fp16_full_teams/.

Final checkpoint SHA-256:
`c6806fae1f7a5a0ee28a8cc39ca52b40fb6232bddb414b13c7a151cc61663004`.

Native release library SHA-256:
`5f5bd097ec58ab72b690caae52d594d762cc6341b10151ee84b99fa3af36a176`.
The native changes remain reviewable on the isolated slippi-ai-release-library
branch; melee-sim-light.patch in the evidence directory captures the diff.

Final regression checks passed: eight Slippi-AI unittest checks, ten native
Python API checks, native-smoke, source-check, and runtime-census. The native
checks include all supported four-player constructions, a 512,000-frame
Peach item regression, and a complete scripted doubles stockout. The Discord
monitor check exercises waiting, parent/worker suspension, resumption,
endpoint failure, and shutdown while paused. No test skips were introduced.

Run the targeted Slippi-AI checks from the environment configured above:

```bash
python scripts/with_discord_priority.py -- env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu \
  python -m unittest tests.discord_priority_test tests.test_sim_env tests.test_jax_rl_learner
```

## Teacher-KL annealing over an update interval

To hold the teacher penalty at `0.01` until policy update 14,000, decrease it
linearly to `0.005` at update 18,000, then hold that value:

```bash
--config.learner.kl_teacher_weight=1e-2 \
--config.learner.kl_teacher_final_weight=5e-3 \
--config.learner.kl_teacher_anneal_start_update=14000 \
--config.learner.kl_teacher_anneal_end_update=18000
```

Endpoints are one-based **policy optimizer updates**, excluding optimizer
burn-in; the coefficient is applied to the named update. The schedule follows
the restored optimizer counter, so restarting within the interval resumes at
the appropriate coefficient without restarting the ramp or resetting Adam.
A checkpoint after update 16,000 therefore records a coefficient of `0.0075`.
The coefficient is logged as `learner.post_update.kl_teacher_weight` and printed
alongside measured teacher KL. This schedules the penalty weight, not the
measured policy divergence.

The existing `kl_teacher_anneal_updates` duration option remains supported and
starts at update 1 by default. Specify either a duration or an explicit end
update, not both. With no final weight, the teacher penalty remains constant.
