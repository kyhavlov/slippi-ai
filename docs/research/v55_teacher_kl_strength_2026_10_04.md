# V55 teacher KL as a strength predictor — October 4, 2026

The user asked whether measured teacher divergence predicts checkpoint TrueSkill,
and at what divergence the model might reach the low-to-mid 60s. Existing V55
data support a strong logarithmic relationship. This is a conditional forecast,
not a training change or a forecast of how quickly KL will rise.

## Data and alignment

The analysis uses 29 evaluated main-line checkpoints from 1,500 through 56,000
accepted policy updates. Ratings are the current unified V55 progression scale,
including the compatible original and optimized evaluation profiles. Each rating
is paired with the mean of the preceding 200 accepted updates' logged
`learner.post_update.teacher_kl`, ending at that checkpoint. The metric is forward
KL(policy || teacher), summed over controller components and averaged with
ineligible frames masked to zero. It is distinct from the penalty coefficient,
which is currently 0.001, and from reverse KL.

A read-only scalar extraction from the main production metrics log retained
57,230 records through policy update 57,212. Eighteen repeated optimizer-update
records are excluded from the analysis windows. Optimizer update numbers are
contiguous and monotonic. The separate small-batch branch is excluded. The
original lineage's penalty reductions and batch/weighting changes are retained
as part of its actual history. Step zero has no preceding training window and
is excluded; the logarithmic fit is a post-adaptation model, not an explanation
of the initial jump from imitation.

At 56k, measured KL is 0.22007 and TrueSkill is 50.9144. The latest extracted
200-update KL mean, at 57,212, is 0.23296; there is no new strength measurement
at that update.

## Relationship and retrospective validation

The all-checkpoint fit is:

`TrueSkill ≈ 66.774 + 10.197 × ln(measured teacher KL)`

Pearson correlation with log KL is 0.9944, Spearman correlation is 0.9936,
and explained rating variance is 98.89%. Approximately doubling KL corresponds
to 7.07 additional TrueSkill points in this fit. Correlation between adjacent
changes in log KL and rating is 0.745. After removing a linear update-count
trend from both variables, residual correlation is 0.804. Thus the relationship
contains information beyond their shared monotonic progress, although this
single lineage cannot establish causality.

Expanding-window checks fit only earlier checkpoint pairs, starting with eight
training points, then predict the next rating from its measured KL. These are
conditional rating predictions, not predictions of future KL. The final-six
check fits through 44k once and predicts 46k–56k.

| Predictor | In-sample RMSE | Expanding-window RMSE | Final-six holdout RMSE |
|---|---:|---:|---:|
| Log teacher KL | 0.463 | 0.592 | 0.603 |
| Linear teacher KL | 1.134 | 1.593 | 3.162 |
| Square-root teacher KL | 0.767 | 1.043 | 1.800 |
| Linear policy-update count | 0.699 | 0.817 | 0.864 |
| Log policy-update count | 1.562 | 1.928 | 3.061 |

These checks use the current jointly fitted league ratings. They do not
reconstruct the exact ratings available at each historical cutoff, and the
checkpoint errors are correlated. Their RMSE is evidence for usefulness within
the observed range, not a calibrated forecast interval for the 60s.

## Conditional KL targets

Rating thresholds come from the preceding 56k held-out analysis: 234/512 wins
against nerfed V31 and 308/512 against V49 72k, anchored at TrueSkill 50.9144.

| Goal | Target rating | All 29 checkpoints | Fits starting at 24k / 42k |
|---|---:|---:|---:|
| 95% versus V49 | 59.09 | 0.471 | 0.512 / 0.561 |
| 95% versus nerfed V31 | 61.24 | 0.581 | 0.642 / 0.717 |
| 99% versus V49 | 63.11 | 0.698 | 0.780 / 0.886 |
| 99% versus nerfed V31 | 65.26 | 0.862 | 0.978 / 1.131 |

For both opponents, a useful working hypothesis is measured KL around 0.6–0.7
for the 95% target, and roughly 0.9–1.1 for the 99% target. These ranges summarize
fit-window sensitivity, not statistical confidence intervals. The observed
rated KL range is only 0.043–0.220. The extrapolation is therefore large and
compounds uncertainty in the TrueSkill-to-win-rate tail forecast.

Changing the KL averaging window to 100 or 500 updates changes the all-history
V31 targets only to 0.577–0.585 and 0.854–0.870. Recent eight-point fits are less
stable: across these windows they give 0.672–0.717 and 1.040–1.131. Dividing
logged KL by valid fraction gives essentially the same relationship
(R² 0.9886), with a rescaled KL axis. The table uses the original logged metric.

The measured KL comes from changing on-policy states and a mixed training
curriculum. Increasing that scalar by another mechanism need not improve skill.
KL can plateau under a fixed penalty, so this analysis does not support a
calendar date or update count for reaching the targets. Predictions concern
the evaluated aggregate native-simulator team mixture, not every character
matchup or Dolphin. No training, league ratings, schedules, or evaluation
workloads were changed.

## Evidence

Local artifacts: `reports/triage/v55_kl_strength_20261004/` contains the scalar
extraction and provenance, frozen rating snapshot, aligned checkpoint CSV,
reproducible `analyze.py`, `analysis.json`, and PNG/PDF plots. Numerical checks
verify update alignment and chronological fit partitions. The PNG was visually
inspected. Original target calculations remain in
`reports/triage/v55_56000_eval_20261004/trueskill_95_99_forecast.json`.

The next unresolved question is whether later checkpoints continue to follow
this log-KL curve as divergence moves beyond the current evaluated range.


## Later October 4 — first fresh validation at 58k and 60k

Before the requested evaluations returned, the original fit was frozen and
applied to newly extracted checkpoint KL. It predicted52.024 at58k
(KL0.235408) and52.547 at60k (KL0.247781). Actual jointly fitted ratings are
50.858±0.189 and51.401±0.231: prediction errors of+1.166 and+1.145points.
These fresh errors are roughly twice the earlier chronological RMSE. They
qualify the earlier optimism about absolute prediction accuracy; the sample
is two correlated checkpoints, not enough to establish a permanent offset.
The58k→60k rating gain0.543 is close to the predicted0.522.

Direct results are58k versus56k252/512 (49.22%),60k versus56k291/512
(56.84%),and60k versus58k263/512 (51.37%). Thus58k is approximately flat
against56k;60k has evidence of improvement over56k, but the direct comparison
with58k is inconclusive. Keep the original fit/forecast as recorded; do not
replace its predictions with a hindsight fit. The far-out KL targets remain
working hypotheses with substantial calibration uncertainty.

Evidence:`reports/triage/v55_58000_60000_eval_20261004/complete_results.json`
and`kl_prediction_before_results.json`. No training changes.


## October 5 — fresh 62k/64k validation

At measured KL 0.257089/0.264951, the original frozen model predicted
TrueSkill 52.9226/53.2297. New progression evaluations give 51.4085/51.8282,
errors of +1.5141/+1.4015 points. Absolute overprediction continues beyond
the first 58k/60k check, so the original distant KL thresholds remain optimistic
working hypotheses. Historical-opponent performance nevertheless improves:
64k scores 53.52% versus V31 and 70.12% versus V49, up 7.81/9.96 percentage
points from 56k on matched layouts. The two historical models remain outside
the progression rating fit. Original predictions and fit are preserved.

Evidence: `reports/triage/v55_62000_64000_eval_20261005/complete_results.json`
and `kl_prediction_before_results.json`. No training modification.
