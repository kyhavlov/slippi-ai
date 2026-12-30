#!/usr/bin/env bash
# Build from a public simulator checkout. All objects live in this project.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/msl_env.sh
if [[ ! -f "$MSL_ROOT/src/runtime/extension.h" ]]; then
  echo "MSL_ROOT must point to a simulator with native source extensions" >&2
  exit 1
fi
case "${1:-python-release}" in
  python-release|python-pgo) target=${1:-python-release} ;;
  *) echo "Usage: bash scripts/build_msl.sh [python-release|python-pgo]" >&2; exit 2 ;;
esac
exec make -C "$MSL_ROOT" -j"${MSL_JOBS:-8}" "$target" \
  BUILD_ROOT="$PWD/build/msl" MSL_EXTENSION="$PWD/slippi_ai/msl/native"
