#!/usr/bin/env bash
set -euo pipefail

: "${MSL_ROOT:=$HOME/git/melee-sim-light-decomp}"
: "${OUTPUT:=reports/triage/decomp_eval.json}"
export PYTHONPATH=".:$MSL_ROOT"
export MSL_DATA_DIR="$MSL_ROOT/data"
export MSL_CORE_LIBRARY="$MSL_ROOT/build/melee_core/python-release/libmelee_core.so"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/slippi-ai-jax}"
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1

mkdir -p "$(dirname "$OUTPUT")"
exec python scripts/with_discord_priority.py --log-jsonl "$OUTPUT.priority.jsonl" -- \
  python scripts/run_evaluator.py \
  --sim_envs=True --num_players=4 --character_pool=fox,peach \
  --num_envs="${NUM_ENVS:-64}" --num_games="${NUM_GAMES:-128}" \
  --async_envs=True --inner_batch_size="${INNER_BATCH_SIZE:-16}" \
  --rollout_length=80 --num_agent_steps=4 --seed="${SEED:-1000}" \
  --max_game_frames="${MAX_GAME_FRAMES:-28800}" \
  --agent.path="${1:-experiments/jax/rl/decomp_fp16_full_teams/latest.pkl}" \
  --agent.platform=jax --agent.jax_param_dtype=float16 --agent.name='Master Player' \
  --opponent.type=ai --opponent.ai.path="${2:-models/jax/imitation_v17_2000k.pkl}" \
  --opponent.ai.platform=jax --opponent.ai.jax_param_dtype=float16 \
  --opponent.ai.name='Master Player' --output_json="$OUTPUT"
