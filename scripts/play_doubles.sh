#!/usr/bin/env bash
# Local doubles. P1 is the human and P4 is their teammate.
set -euo pipefail
if (( $# < 3 )); then
  echo "Usage: $0 CHECKPOINT DOLPHIN ISO [eval_doubles flags...]" >&2
  echo "P1 (GameCube adapter) and P4 vs P2 and P3. Pick a character, wait for teams, then press Start and choose a stage." >&2
  exit 2
fi
checkpoint=$1
dolphin=$2
iso=$3
shift 3
for path in "$checkpoint" "$dolphin" "$iso"; do
  if [[ ! -f "$path" || ! -r "$path" ]]; then
    echo "Cannot read $path" >&2
    exit 1
  fi
done
if [[ ! -x "$dolphin" ]]; then
  echo "Dolphin must be executable: $dolphin" >&2
  exit 1
fi

root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
args=()
for port in 1 2 3 4; do
  args+=(
    "--p$port.ai.path=$checkpoint"
    "--p$port.ai.name="
    "--p$port.ai.sample_temperature=0.75"
    "--p$port.ai.jax_param_dtype=float16"
    "--p$port.ai.legacy_observation_compat=false"
    "--p$port.ai.async_inference=false"
  )
done
exec "${PYTHON:-python}" "$root/scripts/eval_doubles.py" \
  --use_gpu=true --fuse_ai_inference=true \
  --dolphin.path="$dolphin" --dolphin.iso="$iso" \
  --dolphin.headless=false --dolphin.render=true \
  --p1.type=human --p2.character=FOX --p3.character=SHEIK --p4.character=SHEIK \
  "${args[@]}" "$@"
