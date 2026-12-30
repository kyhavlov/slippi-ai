#!/usr/bin/env bash
# Run from the Slippi-AI checkout with its Python environment active.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Choose a GPU first}"
target=${1:?Pass a new scratch directory}
export R="$PWD"
pilot="$R/scripts/intent_pilot"
study="$pilot/events"
reports="$R/reports/triage"
export PYTHONPATH="$study:$pilot/sweep:$pilot:$R"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mkdir "$target"
cd "$target"
mkdir work fresh
ln -s "$reports/intent-pilot/sample.tar" work/sample.tar
ln -s "$reports/intent-sweep/fresh.tar" fresh/sample.tar
ln -s "$reports/intent-events/timing.tar" timing.tar
(cd work && python "$pilot/data.py")
(cd fresh && python "$pilot/sweep/fresh.py")
python "$study/prepare.py"
python "$study/events.py"
case ${2:-} in
  --restore)
    mkdir fits
    cp "$reports/intent-events/encoder"/xy-both.{npz,json,npy} fits/
    ;;
  "") python "$study/fit.py" ;;
  *) echo "Unknown argument $2" >&2; exit 2 ;;
esac
python "$study/smooth.py" xy-both
if [[ ${2:-} == --restore ]]; then
  cmp fits/xy-both-cost16.npy "$reports/intent-events/encoder/xy-both-cost16.npy"
fi
python "$study/assess.py" test
