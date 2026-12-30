# Singles intent study

Exploratory, offline follow-up to the [first pilot](../README.md). No policy weights, tactical labels or reward signal. The recognizer assigns a hindsight code to each player trajectory. There is no live policy hook.

[Local results](../../../reports/triage/intent-sweep/results.md) · [Offline comparisons](../../../reports/triage/intent-sweep/compare.html)

## Rerun

From the repository root, with the pilot sample, viewer and additional local sample already present, use a **new** scratch directory on a native Linux filesystem. Intermediate files include colons and occupy several GB. Choose the GPU explicitly. The full sweep takes several minutes. Work from saved samples only.

```sh
source .linuxvenv/bin/activate
CUDA_VISIBLE_DEVICES=1 bash scripts/intent_pilot/sweep/reproduce.sh /tmp/new-intent-comparison
```

For a short test, set up the work directory with the first pilot’s sample and train just the finalist. Use a fresh directory each time you change a definition. Runs skip cached artifacts by name.

```sh
source .linuxvenv/bin/activate
export PYTHONPATH="$PWD:$PWD/scripts/intent_pilot" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
pilot="$PWD/scripts/intent_pilot"
sample="$PWD/reports/triage/intent-pilot/sample.tar"
cd "$(mktemp -d)"
ln -s "$sample" sample.tar
python "$pilot/data.py"
python "$pilot/sweep/inputs.py"
PYTHONPATH="$pilot/sweep:$PYTHONPATH" python -c "from sweep import trials, run; run([m for m in trials('simple') if m.name == 'time2-self'])"
python "$pilot/sweep/probe.py" time2-self
python "$pilot/sweep/stats.py"
```

The additional 100-game sample uses the pilot selection procedure with seed 641205, 3,000 candidate IDs, all 500 old IDs excluded and one 100-game review split. The saved sample is the reproducibility boundary. The corresponding private archives and HTML contain replay data.

## Code map

- `inputs.py` builds game-bounded, paired positions and controller labels for the diagnostics. The recognizer sees only pilot game rows.
- `sweep.py` defines the vocabulary fits in `trials()`. The ordered encoder uses six-frame projections. The pooled variants project each frame independently, average within each temporal section, then concatenate section averages. Both use a normalized 32-dimensional codebook, straight-through quantization, moving-average centers and a shared reconstruction loss. The hierarchy chooses a parent, then one of four parent-specific residuals. On half the training examples the decoder sees only the parent.
- `baselines.py` and `parents.py` cover k-means, products, Ward merging, equal-size grouping by geometry and equal-size grouping by transitions. The last two use pairwise swaps from 24 random partitions.
- `fresh.py` applies the saved encoders to new games. `probe.py` measures the extra information supplied by a frozen code, conditioning on the starting state or the policy’s delayed information. `prior.py` predicts the code itself at the first decision.
- `timing.py` uses separate decoders per offset and side. `follow.py` is the earlier check sharing a decoder across offsets. Its numbers depend on the shared model’s ability to use the offset, so prefer the separate fits for timing conclusions.
- `transfer.py`, `residual.py` and `dynamics.py` estimate cross-character behavior from training means. `robustness.py` perturbs encoder inputs without retraining. `stats.py` and `tables.py` summarize raw labels, paired uncertainty and per-game results.
- `gallery.py` reuses the pilot’s offline viewer assets and recorded frames. `audit.py` checks the comparison membership and physical game boundaries. Open the generated `work/compare.html` directly.

Changes to the pilot’s feature order, six-frame stride, action grouping, browser bundle or splits require rebuilding the dependent artifacts. No modification of the training corpus is needed.
