# v17 fp16 throughput investigation — 2026-09-05

This follows the [decomp integration run](decomp_fp16_rl.md). Measurements use
that same converted v17 policy and value function, four trained doubles
perspectives, 80-frame rollouts, one PPO epoch, and unchanged rewards, learning
rate, loss weights, loss scaling, reset masks, and simulator library. All
server workloads ran through `scripts/with_discord_priority.py`.

## Root cause and correction

`AutoRegressiveComponent._decoder_update` replaced a dense one-hot projection
with `jnp.take(kernel, sample)`. Its backward pass scatters into the selected
weight rows. Repeated controller values caused severe contention and inaccurate
accumulation in fp16. Nsight measured **315.7 ms**, 51.8% of captured GPU time,
in four families of scatter kernels during one warmed 512-environment update.

The fix deletes that shortcut and uses the ordinary dense decoder, as upstream
does. In the same trace, scatter time fell to **37 microseconds** and total
GPU kernel time fell from **608 to 298 ms**. Unprofiled PPO update time fell
from approximately **363 to 123 ms**. This is a compute fix at the original
batch size, independent of the later environment-count sweep.

A GPU regression uses 32,768 identical controller values. The old fp16 gather
produced a weight gradient of **64 instead of 1,024**; the dense implementation
produces 1,024 exactly. The isolated gradient operation took 192.48 ms for the
fp16 gather versus 0.04885 ms for dense. Those microbenchmark timings are not
whole-trainer speedups. Both fp32 implementations produced the correct gradient.
`tests/jax_controller_heads_test.py` retains this check.

A second correctness bug affected the item MLP: the static embedding tree held
an original module while NNX transformed a separately registered module. The
forward pass used fp32 original weights and **all item-MLP gradients were zero**.
`SimpleEmbedModule` now resolves those references to the current NNX modules
when tracing. Saved parameter paths stay unchanged. The regression verifies
fp16/fp32 output, cached-JIT parameter updates, and nonzero finite gradients.
Later runs include this previously missing training work.

## Additional retained changes

- Combine LSTM gate projections while preserving the existing per-gate saved
  parameter layout. During training, project all known inputs together before
  the recurrent scan. Hidden-state recurrence and reset behavior remain intact.
  `tests/jax_networks_test.py` compares outputs, carry, and gradients against
  Flax's original cell in fp32/fp16, including rematerialization.
- Upload each reward-adjusted trajectory once, sharing its device arrays across
  teacher, value, PPO, and post-update evaluation passes.
- Compute approach-reward projections directly from x/y arrays, avoiding stacked
  coordinate arrays and reductions. The regression checks exact agreement with
  the former calculation, including respawns and zero distance.
- Canonicalize item order once per simulator frame, shared by all perspectives.
- Match upstream's fast input-tree mapping, short native observation ring, and
  device-resident value metrics (remove an early synchronization).
- Fill an encoded, time-major inference buffer directly. This removes the raw
  observation copy, packs 128 leaves instead of 1,024 per eight-frame inference,
  and removes GPU stacking. A mutation/reset test covers two consecutive batches
  in fp32/fp16. Existing raw-list callers use the same inference implementation.
- Use a view when logging a single trajectory instead of copying the entire
  observation tree just to insert an axis.

At 512 environments, the LSTM change adds 7.5% throughput after the decoder
fix; the shared trajectory upload adds another 2.2% in these short runs.

## Measurements

“Core FPS” counts physical match frames once and includes rollout and all
learner passes. “Wall FPS” additionally includes per-iteration logging and any
intervening periodic saves, measured between completed iteration timestamps.
Neither steady number includes startup, initial compilation, or final shutdown.
The baseline uses iterations 10–153; short probes use iterations 10–23.

| Configuration | Core match FPS | Wall match FPS |
| --- | ---: | ---: |
| Original fp16, 512 env / 512 microbatch | 47,449 | 44,945 |
| Dense decoder, fp32, 512 / 512 | 54,991 | 52,537 |
| Dense decoder, fp16, 512 / 512 | 69,126 | 65,684 |
| Plus combined LSTM, fp16, 512 / 512 | 74,344 | 70,167 |
| Plus shared device trajectory, fp16, 512 / 512 | 75,980 | 71,641 |
| Retained changes, fp16, 2,048 / 2,048 | 127,766 | 121,964 |
| Early changes, fp16, 4,096 / 4,096 | 133,366 | 126,021 |
| Correct item gradients + reward/rollout cleanup, 4,096 / 4,096, 150 updates | 140,371 | 133,870 |
| Final encoded-buffer/logging cleanup, 4,096 / 4,096, 150 updates | **140,675** | **136,687** |

The matched dense-decoder comparison makes fp16 **25.7% faster than fp32**.
At the original environment and microbatch sizes, retained changes deliver
**1.60×** the original core throughput. Larger runs use eight-frame inference
batches instead of four and are configuration gains, reported separately.
Multiply match FPS by four for this model's trained player-perspective FPS.

## Upstream comparison

The isolated upstream snapshot is `netplay-dev` at `441813ee`. The supplied
`all_d21_imitation_v3.pkl` has **10,582,295 policy parameters**; its initialized
value function has **3,727,361**. v17 has **11,740,337 policy parameters** and
**4,887,713 value parameters**. Both use three 512-wide recurrent network layers;
v17 also has item MLPs and opponent pooling, and observes four players.

Upstream's built-in FPS counts two trained player perspectives per match.
At 2,048 singles environments, eight-frame inference batches, and full learner
batches, fp16 achieved **349,777 match FPS / 699,553 player FPS** in the core
loop (**335,572 wall match FPS**). Fp32 exceeded memory at that full batch;
with a 2,048-perspective microbatch it achieved **224,679 core match FPS** and
**218,619 wall match FPS**. These two upstream runs differ in microbatch size.

The value networks have one 512-wide LSTM layer; the three-layer count above
refers to policies. v17's first projection is 2,373 × 512 versus 1,125 × 512.
Its shared item MLP runs for 15 slots, and its opponent encoder runs twice.
Counting dense matrix work per forward pass (including those repeated uses)
gives **12.34M versus 10.56M policy MACs (+16.9%)**, and **5.51M versus 3.72M
value MACs (+47.9%)**. This excludes nonlinearities and reductions. Parameter
counts alone understate the additional computation, especially in the value
network.

This is not an isolated parameter-count comparison: player count, observation
work, model features, trainer implementations, and runtime versions differ.
Upstream uses Python 3.13.13/JAX 0.10.1/CUDA 12; this fork uses Python
3.11.11/JAX 0.10.0/CUDA 13. Both use Flax 0.12.7 and Optax 0.2.8 on the same
RTX PRO 6000 Blackwell server. The supplied upstream checkpoint's existing
CPU-verified JAX conversion was used; its value function starts fresh. The
user's upstream working checkout was left untouched.

## Matched fine profiling and cleanup

The comparison below holds the trained-player batch at 4,096: 1,024 doubles
matches versus 2,048 upstream singles matches, 32 native workers, 80-frame
rollouts, eight-frame inference, and full 4,096-player learner microbatches.
These are the full models, before the final encoded-buffer/logging cleanup.

| Phase | v17 GPU kernel time (ms) | Upstream GPU kernel time (ms) |
| --- | ---: | ---: |
| Rollout inference | 76.18 | 49.71 |
| Teacher | 61.27 | 39.85 |
| Value training | 83.44 | 48.46 |
| PPO training | 152.75 | 122.07 |
| Post-update evaluation | 48.55 | 37.19 |
| Total | 422.22 | 297.32 |

These are Nsight kernel-duration sums from one warmed update, not throughput
measurements. Separate unprofiled runs with completion barriers give median
wall times of 226/148 ms for rollout, 92/55 ms for value training, and 166/136 ms
for PPO training. Ordinary asynchronous phase timers can attribute pending PPO
work to post-update evaluation; they should not be read as GPU phase durations.
The two trainers already use shared-memory simulator workers, runahead, batched
asynchronous GPU inference, packed arguments, and device-resident actions.
Neither overlaps the next rollout with PPO. There was no missing wholesale
asynchronous architecture to copy from upstream.

The observation tree explains much of the host-side gap: v17 has 128 encoded
leaves and 104.84 MB per trajectory versus 21 leaves and 14.27 MB upstream.
Items account for 75 leaves and about 69.7 MB. Host argument packing took
27.55 ms per rollout versus 4.06 ms; GPU transfer duration itself was only
4.44 versus 1.86 ms over the whole update. The encoded time-batch cleanup
therefore targets redundant copying/packing without changing observations.

An explicit diagnostic that replaced item-MLP outputs with zeros, retaining
network dimensions, achieved 132,120 match FPS versus 121,079 with the full
model over 54 warmed steps (**9.1%**). It still carried item observations, so it
measures MLP computation, not the entire item-data path. It is not a retained
optimization. The subsequent encoded-buffer/logging cleanup achieved 124,179
match FPS with all features active in a comparable 54-step window (**2.6%**).
In the matched fine profile, packing fell from 27.55 to **9.30 ms**, metrics
preparation from 14.97 to **7.32 ms**, and rollout from 238.84 to **208.88 ms**.
The data payload and model computations are unchanged. This is not a claim of
reaching upstream's 700k player FPS.

## Validation

The final source completed a second 150-update run at 4,096 environments:
**140,675 core match FPS / 562,700 player FPS**, and **136,687 wall match FPS**
over 144 warmed iterations. That is **2.96× core / 3.04× wall** relative to the
original 512-environment run. Separately measured compute fixes at the original
batch size account for a 1.60× core gain; the remaining overall gain includes
larger environment/inference batches and the later corrections and cleanup.
The final cleanup alone gives 0.2% core / 2.1% wall over the preceding sustained
run, despite its larger reduction in isolated host work (some of that work was
already overlapped). The full process took 423.53 seconds with no Discord pauses;
its startup used the compilation cache, so all-process timing is not a controlled
comparison with earlier cold runs (119,149 match FPS over the complete process).

The strongest cleanup equivalence check is the saved training state: **all 170
policy, 30 value-network, 343 policy-optimizer, and 62 value-optimizer leaves
match exactly** between the before/after cleanup runs after 150 updates with
the same seed and configuration. All are finite with fp32 master weights and
optimizer state. Every item-MLP parameter changed in both networks, with change
norms 0.00259–0.02242 for policy and 0.00845–0.04856 for value. The final checkpoint
is `experiments/jax/rl/throughput_cleanup_final_fp16/latest.pkl` on training-host;
SHA-256: `c67c238b97140c6ffbbd985e13b6e3963cfb818a892e1170a130d053a540565f`.

The preceding full model completed 150 actual PPO updates after four burnin iterations
at 4,096 environments. The 144 warmed iterations averaged 140,371 physical
match FPS / 561,484 trained-player FPS; including logging and intervening saves,
that was 133,870 match FPS. The complete process took 531.33 seconds, including
startup, compilation, burnin, saves, and shutdown (94,975 match FPS overall).
Live GPU allocation peaked at 33.17 GB; the allocator pool was larger.
All saved parameters and optimizer arrays were finite fp32. Policy and value
weight RMS changes were 0.0005545 and 0.001477. Final logged mean actor KL was
0.0001067, teacher KL 0.1132, and value unexplained variance 0.2319. This validates
training execution and numerical health, not a statistically established skill
gain. This sustained run precedes the last encoded-buffer/logging cleanup.

Eleven targeted GPU/native tests passed after the decoder, recurrence,
embedding-graph, reward, and rollout fixes. A 1,024-frame real-replay TF/JAX
verification passed: fp32 policy MAE 1.37e-6 and value MAE 4.88e-8; fp16
conditional KL mean 2.31e-5 (max 0.001757), value MAE 5.12e-5 (max 0.000213).
All 12 focused tests, including the encoded-buffer regression, subsequently
passed on the server GPU/native runtime (41.61 seconds).

The final checkpoint won **64–0** against the starting checkpoint at seed 3000,
32 games per side assignment, across all six supported stages. There were no
ties or timeouts. Every recorded terminal state was audited for complete team
elimination and correct model/team attribution; the winning team retained an
average 4.875 stocks. This is a self-comparison against the teacher, not a broad
strength rating. Evaluation took 135.53 seconds under the Discord guard.

## Rejected probes and limits

- An isolated JAX 0.10.1/CUDA 12 environment running the same v17 model and
  configuration produced 113,817 wall match FPS versus 113,263 on the original
  runtime. It did not explain the upstream gap; original environments remain.
- XLA `+WHILE` command-buffer capture added only about 1.8% in a short run;
  the flag is not enabled by the launcher.
- A batched item-slot MLP passed small GPU value/gradient checks but triggered
  a CUDA illegal-address error during full value training. The change was
  reverted; it is not included in the reported retained results.
- 8,192 environments with an 8,192 microbatch exceeded GPU allocation limits
  during PPO evaluation, requesting another 49.41 GiB. Increasing environment
  count from 2,048 to 4,096 already showed diminishing returns.

Detailed traces, experiment logs, and rejected probes are ignored artifacts
under `reports/triage/fp16_throughput/`; training metrics and checkpoints are
under `experiments/jax/rl/throughput_*` on training-host. No source checkpoints,
compiled simulator libraries, or generated experiment data are added to Git.

## Reproduce the measured high-throughput configuration

On training-host, from `/mnt/nvme-data/slippi-ai` with `.venv` activated:

```bash
TAG=throughput_repro NUM_ENVS=4096 MICROBATCH_SIZE=4096 \
  INNER_BATCH_SIZE=64 BATCH_STEPS=8 STEPS=154 scripts/rl_decomp_demo.sh
OUTPUT=reports/throughput_repro_eval.json scripts/eval_decomp_demo.sh \
  experiments/jax/rl/throughput_repro/latest.pkl
```

The launcher includes the Discord priority guard. The smaller default of 2,048
environments remains available for lower-memory machines. Batch counts above
refer to matches for `NUM_ENVS` and player perspectives for `MICROBATCH_SIZE`.
