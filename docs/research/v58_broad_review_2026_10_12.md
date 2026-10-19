# V58 broad log review — October 12, 2026

The user requested a broader search for anomalies and standout behavior beyond
previously requested probes and head-to-head results. This review uses existing
training logs and saved evaluation records only. No model inference, training
hooks, parameter changes, or new scheduled work were introduced.

V58's snapshot reaches 9,620 actor / 9,619 critic updates. V57 is the closest
comparison: same initial actor/critic, reward half-life, reward coefficients,
character KL multipliers, batch size and early KL. Its practice ending mixture
differs. E/F provides historical context but differs in horizon, curriculum,
critic initialization and KL schedule, so its losses are not directly comparable.

## Findings at matched ages

Most comparisons below use accepted actor updates 7,501–8,000. Counts are
obtained from differences of logged cumulative counters, not averages of
percentages. Means of learner diagnostics use the recorded update rows.

| Quantity | V57 | V58 |
| --- | ---: | ---: |
| Normal-combo attempts in the 500-update window | 185,081 | 365,447 |
| All practice attempts, including enabled continuations in V57 | 324,575 | 365,447 |
| All practice holds eligible for the Fox-helper diagnostic | 44,541 | 49,825 |
| Normal self-defender hold charge rate | 4.61% | 6.50% |
| Normal frozen-defender hold charge rate | 6.49% | 9.82% |
| Ordinary doubles charged holds | 48/4,372 (1.10%) | 88/4,457 (1.97%) |
| Normal self-defender KO rate | 18.34% | 20.41% |
| Normal frozen-defender KO rate | 24.91% | 27.56% |
| Normal self-defender team passes / game-minute | 14.59 | 16.45 |
| Normal frozen-defender team passes / game-minute | 16.11 | 18.10 |
| Ordinary doubles team passes / game-minute | 3.51 | 3.41 |
| Practice bonus squared error per active practice row | .02914 | .02731 |
| Ordinary-scenario squared error per ordinary row | .09016 | .08834 |
| Total combined bootstrapped prediction squared error | .13269 | .14440 |
| Mean teacher KL | .07278 | .07880 |
| Mean per-update actor KL | 9.182e-6 | 1.011e-5 |

### Broader normal-combo gains, not just the Peach fixture

V58's normal-combo advantage occurs against both frozen and learning defenders.
Against the frozen defender, KO rate is higher for all eight defender characters
and all seven starting-percent bands. The largest absolute gains are in the
upper bands: 101–125% goes from 56.68% to 62.58%, and 126–150% from 72.92% to
77.86%. This does not establish a new charging mechanism, but the aggregate
improvement is not explained merely by a shift toward easier percent bands.
Character/name frame exposure remains similar; for example, frozen-combo Sheik
occupies 14.44% of player-frames in V57 and 13.82% in V58, with no large new
concentration on the fixed fixture's characters.

The charging difference is also not confined to a more cooperative frozen
opponent: normal self-play holds improve from 4.61% to 6.50%. Conditional on a
hold containing up-smash, charging rises from 19.29% to 25.24% for self defenders,
and from 20.66% to 28.98% for frozen defenders. Thus it is not merely selecting
up-smash more often. Mean hold lengths are close across runs: self 44.62 versus
44.99 frames, frozen 49.32 versus 50.28.

### Some charging transfer to doubles, without broad teamwork gains yet

Ordinary doubles hold charging is higher in V58 despite identical doubles
allocation: 88/4,457 eligible holds versus 48/4,372. It remains higher in the
9,001–9,500 window, 70/4,532 (1.54%) versus 38/4,188 (0.91%). These holds are
correlated observations from one training run; the raw counts are not independent
replicates. Absolute charging remains rare, and logs do not attribute ensuing
KOs to these charged attacks.

Broader doubles cooperation is largely unchanged. Online team-pass rates are
3.41 versus 3.51 per game-minute at 7.5–8k. In the already-completed direct V58
versus V57 8k games, handoff damage is 3.929% versus 3.886% of offensive damage,
and team-punish fractions are 3.838% versus 3.910%. Full-game strength was
255–257. The overall training handoff-damage fraction, 19.10% versus 15.52%,
would be misleading as a claim about doubles: it pools the altered practice mix.

### Effective practice exposure changed, but not by a factor of two overall

V58 has nearly twice as many normal-combo attempts, but only 12.6% more practice
attempts overall and 11.9% more eligible practice holds. V57's enabled attempts
last about 3.01 seconds with self defenders and 3.40 with frozen defenders,
versus 2.30/2.52 seconds for its normal attempts. V58's normal durations are
2.31/2.57 seconds. Removing longer offstage continuations therefore increases
reset/start exposure and normal-combo weighting. These logs cannot separate
that effect from removing the critic's ambiguity about ending rules.

### No aggregate evidence for a dramatic critic-accuracy improvement

Practice-bonus error per active row is about 6.3% lower in V58, while ordinary-
scenario error is about 2.0% lower. Total combined prediction squared error is
8.8% higher, and the practice-only combined training loss is also higher.
By 9–9.5k, combined prediction error remains about 10% higher. This is not a
contradiction: components, covariance and visited targets differ. These are
bootstrapped on-policy losses, not common-state observed-return calibration.
They neither prove better calibration nor rule out a useful local improvement
from a single practice-ending rule. In particular, the behavior improvement
should not be described as a demonstrated general repair of the critic.

### V58 is not simply staying closer to imitation

With equal KL coefficients, V58's mean teacher divergence is about 8.3% higher
and its update KL about 10.1% higher near 8k. Entropy is similar. Therefore the
better charging cannot be explained from these logs as globally weaker learning
or greater adherence to the teacher. These aggregate divergences also depend on
visited states and do not isolate updates to Fox's charge decisions.

## Ongoing concern and numerical checks

Online charge rates still decline. V58's pooled practice-hold charging is about
10.3% around 3–4k, 8.09% at 7.5–8k, and 5.73% at 9–9.5k; V57's last matched
window is 4.23%. In V58, up-smash occurrence is comparatively stable while the
charged fraction falls. This remains a retention concern, although the last
fixed probe at 8k retained 27/32 any-charge attempts. No 9k or 10k fixed probe
was run for this review. F also showed falling online hold charging alongside
strong fixed-fixture charging, so the online decline alone does not settle it.

The V58 log has one rejected critic update at actor count 7,707 and no actor
rejections through the snapshot. The next critic update succeeds; no broad
numerical failure appears in the recorded learner scalars. V57's matched first
10k has one rejected actor update. Character/name frame shares remain balanced
in ordinary matches. A field named `unexpected_reset` is a mean of ordinary
`needs_reset` indicators in the source; practice cuts contribute to it, so its
nonzero value is not evidence of unexpected environment failures.

Descriptive stage/character slices of the existing V58–V57 games were inspected.
Stage win rates range roughly 44–55%. Character slices are small, overlapping
and selected after seeing results; none is used here as convincing evidence of
a new character-specific strength change. Counts are retained for transparency.

## Methods and limitations

`analyze.py` streams logs up to 10,000 accepted actor updates, aggregates selected
500-update windows, and differences cumulative scenario/hold counters. Metrics
rows can repeat an actor counter when an update is rejected; the actual counter
bounds and row counts are saved. All per-character attempt/KO counts reconcile
to scenario totals, summed scenario attempts reconcile to pooled practice, and
charged/up-smash/hold count inequalities were checked. Rates are count pooled.
Practice activity is approximately 45.1% of learner rows in both V57 and V58;
masked losses were normalized by this fraction when comparing conditional errors.

All comparisons are observational, with one training lineage each. The curriculum
change changes visitation and value targets. Numerical losses do not identify
causes of a particular action, and repeated on-policy holds are not independent
samples. Aggregate combo conversion and strength are reported as separate
findings, not substitutes for the charge-learning proxy.

Artifacts: `summary.json`, `summary.txt`, `key_findings.json`, `input_manifest.json`,
`validation.json`, `h2h_character_slices.json`, and the analysis scripts in
`reports/triage/v58/broad_review_20261012/`. Input manifests identify the captured
V58/V57 logs and retained E/F logs by path, size and hash. Original server logs
remain in their respective experiment directories. No optional server mirroring
or new experiment was performed.
