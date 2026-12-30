# Event-based intent pilot

Offline singles experiment. The encoder assigns a hindsight code to each focal-player event. The default model uses five events and 64 codes. It reconstructs coarse action frequencies, ordered transitions, stage and opponent spacing, horizontal travel and vertical range. Viterbi decoding costs 0.16 per change in the review. The output uses future events and cannot serve as a live controller input.

[Results](../../../reports/triage/intent-events/results.md) · [Offline replay review](../../../reports/triage/intent-events/review.html)

From the checkout root with the previous two samples and this study’s timing records present, choose a GPU and a new scratch directory.

```sh
source .linuxvenv/bin/activate
CUDA_VISIBLE_DEVICES=0 bash scripts/intent_pilot/events/run.sh /tmp/new-intent-study
```

- `states.tsv` names the states for the sampled roster. `events.py` joins phases, cuts interrupted sequences and generates a table of all reconstruction targets. Unknown states fail extraction.
- `fit.py` trains the default recognizer. `smooth.py` compares switch costs and merges related codes. `fits/xy-both-cost16.npy` holds the review variant. Every row corresponds to the same row of `events.npz`. Code numbers can permute between fits.
- `assess.py` writes held-out comparisons. Run in a new directory after changing model definitions or data. Results are cached by name.
- To restore the review model instead of fitting a new one, run the same command with a second argument of `--restore`. This also checks the raw and smoothed codes against the saved assignments.
- See the local study directory for the full exploratory sweep, matching checks and viewer exporter. Reuse the saved encoder for the specific code numbers shown in the report.
