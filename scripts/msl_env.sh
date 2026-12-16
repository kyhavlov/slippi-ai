# Source from the Slippi-AI root. Explicit MSL_ROOT selects a pinned build.
if [[ -z "${MSL_ROOT:-}" ]]; then
  if [[ -f /mnt/nvme0/projects/melee-sim-light/Makefile ]]; then
    MSL_ROOT=/mnt/nvme0/projects/melee-sim-light
  else
    MSL_ROOT="$PWD/.msl-rl"
  fi
fi
export MSL_ROOT
export PYTHONPATH=".:$MSL_ROOT"
export MSL_DATA_DIR="$MSL_ROOT/data"
export MSL_CORE_LIBRARY="$MSL_ROOT/build/melee_core/python-release/libmelee_core.so"
