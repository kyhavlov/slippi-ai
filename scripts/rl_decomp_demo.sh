#!/usr/bin/env bash
set -euo pipefail

: "${MSL_ROOT:=$HOME/git/melee-sim-light-decomp}"
: "${DTYPE:=fp16}"
: "${TAG:=decomp_${DTYPE}_full_teams}"
if [[ -z "${SCENARIOS:-}" ]]; then
  SCENARIOS='[{"type":"2v2"}]'
fi
export PYTHONPATH=".:$MSL_ROOT"
export MSL_DATA_DIR="$MSL_ROOT/data"
export MSL_CORE_LIBRARY="$MSL_ROOT/build/melee_core/python-release/libmelee_core.so"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/slippi-ai-jax}"
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1

mkdir -p "experiments/jax/rl/$TAG"
exec python scripts/with_discord_priority.py \
  --log-jsonl "experiments/jax/rl/$TAG/priority.jsonl" -- \
  python -m slippi_ai.jax.rl.run \
  --config.teacher=models/jax/imitation_v17_2000k.pkl \
  --config.runtime.expt_dir="experiments/jax/rl/$TAG" \
  --config.runtime.max_step="${STEPS:-154}" \
  --config.runtime.log_interval=30 \
  --config.runtime.save_interval=30 \
  --config.actor.use_sim_envs=True \
  --config.dolphin.infinite_time=False \
  --config.actor.scenarios="$SCENARIOS" \
  --config.actor.sim_character_pool="${CHARACTER_POOL:-fox,peach}" \
  --config.actor.num_envs="${NUM_ENVS:-2048}" \
  --config.actor.rollout_length=80 \
  --config.actor.async_envs="${ASYNC_ENVS:-True}" \
  --config.actor.inner_batch_size="${INNER_BATCH_SIZE:-64}" \
  --config.agent.batch_steps="${BATCH_STEPS:-8}" \
  --config.agent.name='Master Player' \
  --config.agent.name_allowlist="${NAME_ALLOWLIST:-}" \
  --config.agent.jax.dtype="$DTYPE" \
  --config.learner.policy_dtype="$DTYPE" \
  --config.learner.teacher_dtype="$DTYPE" \
  --config.learner.value_dtype="$DTYPE" \
  --config.learner.microbatch_size="${MICROBATCH_SIZE:-2048}" \
  --config.learner.learning_rate=3e-5 \
  --config.learner.policy_gradient_weight=3 \
  --config.learner.kl_teacher_weight=1e-3 \
  --config.learner.ppo.max_mean_actor_kl=0.01 \
  --config.learner.reward_halflife=4 \
  --config.learner.reward.damage_ratio=0.01 \
  --config.learner.reward.stalling_penalty=0.1 \
  --config.learner.reward.stalling_threshold=50 \
  --config.learner.reward.approaching_factor=1e-3 \
  --config.learner.reward.ledge_grab_penalty=0.02 \
  --config.learner.reward.zelda_penalty=0.01 \
  --config.learner.optimizer_burnin_epochs=2 \
  --config.learner.value_burnin_epochs=2 \
  --config.opponent.type=self \
  --config.opponent.train=True "$@"
