#!/usr/bin/env bash
# From the repository root with the local Python environment and CUDA_VISIBLE_DEVICES set.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Choose a GPU first}"
: "${1:?Pass a new working directory on a native Linux filesystem}"
export PYTHONPATH="$PWD:$PWD/scripts/intent_pilot"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
pilot="$PWD/scripts/intent_pilot"
code="$pilot/sweep"
source_dir="$PWD/reports/triage/intent-pilot"
additional="$PWD/reports/triage/intent-sweep/fresh.tar"
test -r "$additional"
test -r "$source_dir/sample.tar"
test -r "$source_dir/intent_review.html"
mkdir "$1"
cd "$1"
mkdir work fresh
ln -s "$source_dir/sample.tar" work/sample.tar
ln -s "$additional" fresh/sample.tar
cd work
python "$pilot/data.py"
python "$code/inputs.py"
python "$code/sweep.py" grid extra views persistence replicate pooled simple confirm last match halves sizes
python "$code/baselines.py"
python "$code/parents.py" > parents.txt
# Hold the test sample separate until all vocabulary fits are complete.
primary='w42k8 w42k16 w42k32 w42k64 w42k64:merged w24k64 w66k64 w90k64 ctx24-64 ctx64 ctx66-64
ctx90-64 mix42-64 mix-s100 km42-64 hybrid:parent hybrid h42 h42:parent broad:parent
broad flow-compact64:parent space-compact64:parent weight65 compact64 compact32
ordered-self ordered-full time1-self8 time1-self16 time1-self32 time1-self time1-full
time1-last time1-path time1-actions time1-noact ctx-bag1 balance-full64 predictCtx
anchor64 own64 pooled-hier-self pooled-hier-self:parent'
replicas='time1-self-seed8 time1-self-seed9 time1-full-seed8 time1-full-seed9 time1-self32-seed8
time1-self32-seed9 time1-self16-seed8 time1-self16-seed9 ordered-self-seed8
ordered-self-seed9 ordered-full-seed8 ordered-full-seed9 ctx64-seed8 ctx64-seed9
w42k64-seed8 w42k64-seed9 mix42-64-seed8 mix42-64-seed9 mix-s100-seed8 mix-s100-seed9
hybrid-seed8 hybrid-seed9 hybrid-seed8:parent hybrid-seed9:parent compact64-seed8
compact64-seed9'
late='time2-self time2-self-seed8 time2-self-seed9 time2-full time2-full-seed8
time2-full-seed9 time3-self time3-self-seed8 time3-self-seed9 time2-self16 time2-self32
time2-self8 time2-self8-seed8 time2-self8-seed9 time2-self16-seed8 time2-self16-seed9
time2-self32-seed8 time2-self32-seed9'
names="$primary $replicas $late"
timed='w42k64 w24k64 ctx64 ctx24-64 ctx66-64 ctx90-64 hybrid hybrid:parent ordered-self
time1-full time1-self time1-self8 time1-self16 time1-self32 predictCtx time2-self
time2-full time3-self time2-self32 time2-self16 time2-self8'
residual='w42k8 w42k16 w42k32 w42k64 ctx64 hybrid hybrid:parent ordered-self ordered-full
time1-full time1-last time1-self8 time1-self16 time1-self32 time1-self time1-actions
time1-noact km42-64 compact64 pooled-hier-self pooled-hier-self:parent'
cd ../fresh
python "$code/fresh.py" $names
python "$code/robustness.py" time1-self time1-full time1-self32 time2-self time2-full time3-self w42k64 ctx64 hybrid ordered-self ordered-full time1-last time1-actions time1-noact
cd ../work
python "$code/probe.py" --fresh $names
# Score the remainder on validation only. Use the coarse view of post-hoc groupings.
python "$code/probe.py"
python "$code/probe.py" $(cat parents.txt)
python "$code/prior.py" w42k64 ctx64 hybrid hybrid:parent w24k64 ctx66-64 time1-full time1-self compact32 compact64 balance-full64 flow-compact64:parent predictCtx w42k16 w42k8 w42k32 km42-64 ctx24-64 ctx90-64
python "$code/dynamics.py" --split validation time1-full time1-self ordered-self ordered-full time2-full time2-self time3-full time3-self part-bag1 part-bag2 part-bag3 part-bag7 ctx-bag1 ctx-bag2 ctx-bag3 ctx-bag7 mix-s100 w42k64 hybrid hybrid:parent
python "$code/prior.py" --split fresh $timed
python "$code/timing.py" --split fresh $timed
python "$code/timing.py" --seed 63 --split fresh w42k64 ctx64 time1-self time2-self time2-full time3-self time2-self16 time2-self32 ordered-self hybrid hybrid:parent time2-self-seed8 time2-self-seed9
python "$code/stats.py" > screen.txt
python "$code/transfer.py" $(awk 'NR>1&&$1!="none"&&$1!="random"{print $1}' screen.txt)
python "$code/transfer.py" --split fresh $names
python "$code/dynamics.py" $residual $replicas $late
python "$code/residual.py" $residual $late
python "$code/tables.py"
python "$code/gallery.py" "$source_dir"
python "$code/audit.py"
