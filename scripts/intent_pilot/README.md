# Singles trajectory clustering

A standalone offline experiment. The encoder reads all 42 frames. Its output is a hindsight label and cannot select a plan in live play.

Run from the repository root with the project environment. Set `MSL_ROOT` to an existing local simulator checkout with the viewer bundle and character archives. The example uses GPU 1. All generated files stay in the working directory.

```sh
source .linuxvenv/bin/activate
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
pilot="$PWD/scripts/intent_pilot"
mkdir -p reports/triage/intent-pilot
cd reports/triage/intent-pilot
python "$pilot/data.py"
python "$pilot/train.py" start kmeans vq masked motion pooled alone --test
python "$pilot/compare.py" test alone pooled masked motion vq kmeans
python "$pilot/analyze.py"
python "$pilot/pack.py" "$MSL_ROOT"
```

The local pilot already has `sample.tar`. For a fresh sample, run `python -B scripts/intent_pilot/sample.py` from a corpus checkout and redirect its binary stdout to a new local `sample.tar`. It does read-only catalog lookups and copies the selected compressed Arrow records, including the legacy timing tracks for the review games. Sampling depends on the catalog snapshot. Keep the tar for exact repeats.

Open `intent_review.html` locally in a modern browser. Each grouping has its own numbering. The six comparison buttons hold the clip fixed. The cluster list and examples use raw assignments. The smooth indicator uses a switch cost of 1.5 times the median validation margin between the nearest two centers, computed independently for each model.

## Training

The local input table contains both physical player perspectives per game. Stride is six frames. The model orients horizontal features toward the opponent at the first frame. It uses displacement, self velocity, relative positions, changes in horizontal gap, distance from the stage edge, height, grounded state, facing, jumps and 31 coarse action groups. It never reads buttons, name codes, tactical labels or rewards. The geometry is approximate on moving stages.

The encoder projects each six-frame block with shared weights and mixes all seven blocks with an MLP. It picks one of 64 normalized 32-dimensional vectors. The decoder sees the selected vector and, in the conditioned variants, the first observation and character IDs. Training uses straight-through assignment, a commitment term and online centroid updates. Masks hide zero, one or two consecutive six-frame blocks from the encoder. Every frame remains a reconstruction target.

| CLI | Review | Training difference |
|---|---|---|
| `start` | Metrics only | Start observation, no code |
| `kmeans` | K-means | Fixed weighted k-means on 65,536 training windows, then fit a decoder |
| `vq` | Unmasked | Framewise movement, relation, state and action reconstruction |
| `masked` | Masked | Add random block masks |
| `motion` | Motion | Lower framewise action loss coefficient from 0.55 to 0.12 |
| `pooled` | Window + start | Weight framewise actions at 0.05 and whole-window action frequencies at 0.24 |
| `alone` | Window only | Same as pooled, with the decoder's start input zeroed |

The other training options in `LOSSES` are validation ablations. Run e.g. `python "$pilot/train.py" alone pooled --seed 8` to compare initializations without scoring the test split. Keep trial outputs separate if reusing the same seed. The common reported loss uses the original framewise coefficients and omits the commitment penalty. The cluster comparisons use the raw codes without access to decoder inputs.

The browser reconstructs recorded motion with the existing MSL / Slippi Lab viewer. The focal player is red in both perspectives. The view includes all 50 review games, so treat the file as replay data. No web service or model checkpoint is needed.
