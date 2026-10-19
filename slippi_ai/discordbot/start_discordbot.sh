#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CONFIG_PATH="${DISCORDBOT_CONFIG:-$SCRIPT_DIR/service.toml}"
ENV_PATH="${DISCORDBOT_ENV_FILE:-$SCRIPT_DIR/.env}"

cd "$REPO_ROOT"

if [[ -f "$ENV_PATH" ]]; then
  set -a
  source "$ENV_PATH"
  set +a
fi

if [[ -z "${DISCORD_BOT_TOKEN:-}" ]]; then
  echo "DISCORD_BOT_TOKEN is not set; export it or place it in $ENV_PATH." >&2
  exit 1
fi

export PYTHONPATH=.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 1
fi

exec "$PYTHON_BIN" -m slippi_ai.discordbot --config "$CONFIG_PATH" "$@"
