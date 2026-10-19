# E: combo KO credit with critic-only context

Authorized October 6, 2026. Status: accepted 256 corrected critic updates; joint RL launched at
21:54 UTC from fresh step zero; first 16 joint updates verified healthy. D was stopped after preserving its 1,472-update checkpoint.

## Objective and comparison

Use C as the completed control: actor/critic LR 1e-5, 120-second half-life,
2,304 environments, 50% doubles / 25% self combo / 25% frozen combo, the same
7,488 trained perspectives in three 2,496-row microbatches, fixed base teacher
KL .01 and the A–D character multipliers. Original imitation actor and repaired
V55 critic initialization, not a continuation of D's trained actor.

The headline metric remains `combo_practice.all.ko_rate`. Added damage is a
companion metric, best interpreted with starting-percent and KO/escape slices.
The identical Marth-hold /32 probe is a targeted behavior diagnostic. Existing
initial-actor/V49 controls will be reused, not rerun.

Only combo scenarios override `stock_scale` to 2, which produces an immediate
stock/KO reward of +1 to each attacker for the lone defender's death, with
corresponding negative victim-team credit. Other deaths retain the symmetric
stock incentive. Existing terminal ±5 remains additive; full doubles keeps
the pure terminal objective. Damage and other shaping remain zero.

Every artificial cutoff, including pending top KO, escape and practice timeout,
retains ordinary game continuation. Every detected KO receives its immediate
stock reward whether or not the game has resolved. Only an actual game
terminal removes the bootstrap, and then pays terminal reward as well.

## Critic implementation

The optional model field `value_function.combo_context` adds a conditional
linear correction over the existing critic features. It is initialized to zero
(769 new parameters), preserving all original critic and actor parameters and
initial predictions. The actor gets no context input or architecture change.
The learner obtains the context from scenario IDs and clears it at cuts and
actual terminals. The native kernel computes both total rewards and ordinary
rewards with combo overrides removed; their difference supplies bonus targets.
The ordinary head and bonus correction have separate squared-error targets.
The policy receives the sum of both advantages. At a cut, only the ordinary
component bootstraps; incoming KO credit remains. This requires no second
recurrent unroll. Model configuration and parameters are checkpointed.

Six new tests cover zero-initialization and save/restore, context boundaries,
incoming reward plus ordinary cut continuation, true-terminal handling,
native ±1 stock arithmetic and unchanged doubles rewards, critic updates
without actor/teacher changes, and isolation of the ordinary head from direct
bonus-error gradients. Together with existing learner, terminal,
nonfinite-value, hold, damage-schedule and scenario tests, **43 tests pass**. Small calibration-harness
checks cover observed-return scoring, FP16 inference and mixed NumPy/JAX batch
extraction. Actor and original critic arrays in the migrated seed are exact.

## Calibration protocol

Start with 256 critic-only updates at LR 1e-5, checking at 128/256. Policy and
policy optimizer remain frozen at zero updates. Extend only if the measured
errors justify more calibration; do not assume another 11k preparation phase.
The critic starts with gamma-one preparation, so the discount change as well
as new reward/context needs assessment.

A stratified 384-perspective first rollout is excluded from updates and scored
at 0/1/16/128/256. It supplies fixed-input bootstrapped-error checks. Observed
terminal-return errors are reported only where an actual terminal occurs in
the batch; initially that fixed batch has no such cases. Independent online
pre-update forecasts are also scored against completed, unbootstrapped returns
through the existing return-calibration logger. Artificial escapes remain
censored from those observed-return scores. Report these distinctions rather
than treating bootstrapped loss as proof of calibration.

After accepting a calibration checkpoint, preserve its critic and original
actor in a new seed with only policy/value weights, step zero and fresh Adam
states. Joint RL stops at 3,000 successful actor updates. Retain 250/500 snapshots
in addition to the standard 1k/2k/3k checkpoints so early transient behavior can
be tested directly.

## Startup and artifacts

Two startup issues occurred before optimizer updates: the newly written seed
needed its original teacher path retained in RL metadata, and the holdout
extractor needed explicit host-array conversion before NumPy indexing of JAX
state. Both were corrected; failed-start records and logs are retained.
The failed holdout process group was cleaned up before restarting. A missing
Python source path also affected D's post-stop checkpoint inspection; retrying
the inspection verified its preserved 1,472-update state after clean exit.

Local task directory: `reports/triage/team_combo_e_20261006/`.
Remote task directory: `/mnt/nvme-data/slippi-ai/reports/triage/team_combo_e_20261006/`.
Calibration tmux: `team-combo-e-calibration`, guarded for Discord priority;
log `calibration.log`, current separate-target W&B
`vntxnsoi`.
Initial actor/critic source provenance remains in `prepared_context.json`;
held-out data and assessments are retained alongside calibration checkpoints.

### Preliminary calibration rejected

The first 256-update frozen-actor pass used a single loss on the sum of ordinary
value and correction. Terminal prediction error improved, but fixed combo
bootstrap errors rose. Inspecting the same held-out cut states showed a pending
KO's ordinary continuation rising from 5.156 to 5.633, beyond the ordinary
terminal-reward bound of five. A bonus error could directly update the ordinary
head under that loss, despite disabling the correction at the cutoff.

That pass was not accepted as the joint seed. Its complete source, checkpoints,
W&B `tetvd516`, holdout
and diagnostics are retained under `calibration_combined_loss/`. Separate reward
components and loss targets now train ordinary continuation and practice credit
explicitly; the added gradient test catches the former coupling. The corrected
calibration restarts from the original zero-correction seed, not the rejected
critic. No actor updates occurred in either preliminary or corrected calibration.

## Accepted warmup and joint launch

The corrected 256-update phase is accepted as a bounded initial adjustment,
not full critic convergence. Actor and teacher hashes remain identical, policy
optimizer count is zero, and the complete learner state is finite. All 256
critic updates were accepted at LR 1e-5. No accelerated head-only fit was used.
The discarded preliminary 256 updates are not part of the accepted lineage.

Fixed-input total prediction MSE changed from .1852 to .2402 (self combo),
.2814 to .3307 (frozen combo), and .001649 to .001052 (doubles). Ordinary
component errors changed from .1852 to .1919 and .2204 to .2369 in the two
combo groups. Thus the warmup did not improve every diagnostic. The fixed
rollout has no completed terminal outcomes; these are bootstrap-consistency
checks, not empirical return calibration. At update 128 the sampled pending-KO
cut's ordinary continuation was 4.945, versus 5.156 initially and 5.633 under
the rejected summed-loss implementation.

Independent pre-update terminal forecasts, pooled over the first and final
32-update windows, are recorded in `calibration_acceptance.json`:

- Attacker: MSE 1.366 → 0.549, bias -1.093 → -0.624; 1,560 → 2,306 forecasts.

- Defender: MSE 1.512 → 0.861, bias +1.105 → +0.783; 401 → 560 forecasts.

Residual bias is explicitly retained as a limitation. E is the requested
exploratory 3k run, with early 250/500 checkpoints to inspect any transient.
The seed contains only original policy and calibrated critic weights;
optimizer moments and counts are freshly initialized for joint training.
W&B: E joint run (W&B `x0su9kdq`).

The existing heartbeat `start-c-after-a-completes` is repurposed as
“Monitor combo KO reward E,” active every 90 minutes. It retrieves new metrics,
compares pooled KO conversion and added damage against matched A/B/C windows,
and runs only new E 250/500/1k/2k/3k fixed-hold probes via `probe.py`. It reuses
initial/V49 controls, verifies replay and pauses after the saved 3k endpoint
and final comparisons. Normal unchanged progress stays quiet.

Initial verification confirms exact source actor/calibrated critic parameters,
unchanged teacher and zero Adam counters/moments. At update 16 both actor and
critic have changed, both counters equal 16, all state is finite and the
discount remains 0.9999037385. Subsequent logged update 17 has no critic
rejections and takes 4.34 seconds; approximately 3.6 hours to the 3k cap if
that throughput holds. These startup checks do not establish policy quality.

## First monitor: 1,859 updates and early fixed probes

Checked October 7 around 00:20 UTC (October 6 PDT). E remains active; the
retrieved log has 1,859 accepted actor and critic updates, all logged metrics
finite and zero rejected updates. Full-state verification at 1k confirms finite
parameters and unchanged teacher. The priority log contains no Discord pause
events. Latest inner step time is about 4.43 seconds. Training configuration and
the 3k cap remain unchanged. This is an interim comparison, not the endpoint.

### Count-pooled online outcomes

The same completed 1,000–1,500 window is available for A/B/C/E. D stopped at
1,472, so no partial D window is inserted into that comparison.

| Run | Combo KO | Added damage | Self KO | Frozen KO | Combo-hold charge |
|---|---:|---:|---:|---:|---:|
| A | 14.17% | 15.78 | 12.89% | 15.49% | 3.61% |
| B | 12.58% | 14.96 | 11.68% | 13.51% | 4.51% |
| C | 16.84% | 15.50 | 15.41% | 18.33% | 5.06% |
| E | 19.28% | 14.91 | 17.20% | 21.49% | 7.87% |

E has 63,969 KOs / 331,756 attempts, versus C's 54,625 / 324,324. E's
advantage occurs against both defender types, while mean added damage is lower.
In the later completed 1,500–1,750 window, E is 20.43% KO / 15.25 damage
versus C 17.84% / 15.94; self/frozen KO rates are 18.17%/22.83% versus
16.09%/19.66%. E's mean attempt duration is 2.329s versus C's 2.401s.

For the earlier 500–1,000 window, D is 14.03% KO / 13.71 damage / 8.26%
combo-hold charging; C is 15.61% / 14.78 / 7.29%, and E is 18.09% /
13.91 / 8.83%. D remains a stopped partial run, not a completed endpoint.

Starting-percent slices at 1,000–1,500, pooled over defender characters:

| Starting percent | C KO | E KO | C added damage | E added damage |
|---|---:|---:|---:|---:|
| 0 | 1.26% | 1.35% | 16.13 | 15.79 |
| 1-25 | 3.05% | 3.28% | 17.12 | 16.71 |
| 26-50 | 7.07% | 7.55% | 17.62 | 17.15 |
| 51-75 | 11.73% | 12.65% | 15.91 | 15.29 |
| 76-100 | 23.70% | 27.03% | 14.01 | 13.12 |
| 101-125 | 39.79% | 47.10% | 12.99 | 12.13 |
| 126-150 | 53.63% | 62.55% | 12.78 | 12.09 |

The largest absolute KO gains are in the upper-percent bands. Added damage is
lower within every listed band; this is not just a different starting-percent
mixture. The available aggregate damage fields do not separate KO from escape
outcomes, so they cannot establish why damage fell. Band counts and KOs
reconcile exactly with the pooled all-character totals.

E's online combo charge rate peaks at 12.53% in 250–500, then is 8.83% in
500–1,000, 7.87% in 1,000–1,500 and 8.88% in 1,500–1,750. Thus it has an
early transient but has retained a higher rate than C so far. At 1,500–1,750,
Marth-only combo charging is 10.09% versus C's 5.40%; real-doubles charging
is 1.72% versus .85%. These opportunity-conditioned rates do not establish
general doubles strength or an optimal global charging frequency.

### Fixed Marth-hold results

Only E250/E500/E1k were evaluated, 32 trials per facing: 192 new attempts,
exact native-observation/controller replay, finite logits, unchanged checkpoint
hashes, no cap endings, all finished by frame 283. Retained checkpoint counters
match 250/500/1,000 exactly. Local batched rollout took 46.85 seconds including
load/output; its tmux session has exited. Initial/V49 and A–D controls were
reused without reruns.

| E checkpoint | Toward charge | Toward KO | Toward first attack up-smash | Toward Marth throw | Away charge | Away KO |
|---|---:|---:|---:|---:|---:|---:|
| 250 | 4/32 | 3/32 | 25/32 | 0/32 | 2/32 | 1/32 |
| 500 | 4/32 | 2/32 | 29/32 | 0/32 | 0/32 | 5/32 |
| 1k | 13/32 | 6/32 | 18/32 | 0/32 | 0/32 | 1/32 |

At 1k, the toward-facing sample is more encouraging than C1k (6 charges,
4 KOs), A1k (2 charges, 2 KOs) and B1k (8 charges, 1 KO). It is in the range
of the retained early V49 1k sample (12 charges, 3 KOs), but these independent
32-attempt samples do not establish a ranking or a reliably learned skill.
V49's mature reference is much stronger (30 charges and 23 KOs in the reused
72k sample). E has not yet demonstrated persistence through 2k/3k.

E's toward-facing median initial hold is 64.5/66/81 frames at 250/500/1k.
Up-smash hits before/on initial hold exit fall from 17/16 to 4 attempts, even
as charges rise at 1k. Charges and eventual KOs are therefore not evidence of
more immediate on-hold hits. KO counts describe the entire attempt and are
not attributed to the charged attack. The global 250–500 charge spike also
does not correspond to many fixed-fixture charges at those snapshots.

### Critic diagnostics and limits

Within E, attacker terminal forecast MSE/bias improves from .343/-.385 in
0–100 to .160/-.128 in 1,500–1,750; defender MSE/bias goes from .695/+.623
to .338/+.239. Residual bias remains. E has different reward targets and a
component loss, so its raw loss or terminal MSE is not a directly equivalent
calibration score to C's. Artificial-cut continuation quality remains unmeasured
by these censored terminal forecasts. No causal explanation for the charging
transient follows from these aggregates.

Evidence: `monitor_comparison_1859.json`, reproducible `analyze_monitor.py`,
refreshed `run_snapshot/`, and `fixed_hold_250_500_1000/` under the E task
directory. `probe.log` retains the completed local run and exact replay proof.
The 90-minute monitor remains active for E2k/E3k and final comparison.

## Away-period monitoring and proposed F

The user is preparing to leave and requests no CPU/GPU-intensive work while
away. Local-only versus both-host scope was asked for clarification. Pending
that answer, the monitor is restricted to lightweight log/status/metric checks,
with no new intensive jobs on either host. The already-running E job remains
unchanged; the latest read-only check found 2,022 updates and a saved 2k
checkpoint. E2k/E3k fixed probes are deferred. On E completion, the monitor
will record available metrics and pause, with deferred probes explicitly noted.

F is proposed by the user's research agent, **not authorized to launch**:
resume E's full learner checkpoint at 3k, preserve optimizer state, continue
with base teacher KL .01 through 6k, then .005 through 9k; retain every 1k.
The pinned runtime supports checkpoint optimizer restoration and update-based
KL controls, so the boundary can be scheduled exactly rather than relying on
a periodic monitor to catch6k. A6k snapshot should precede the first lower-KL
update (6,001). This is a useful persistence/development test, but a sequential
before/after comparison does not cleanly isolate KL from training age and
changing visitation; that would require a continued-.01 control branch.
No continuation launch, training change or new probe was performed.

Clarification: the user means no **additional** intensive work on either the
local computer or training-host while training continues. Use metrics until F is
done, then run the deferred grab/hold assessments on freed training-host. They
also allow assessment before F if particularly needed; our proposed workflow
defers it. This specifies evaluation timing/location; F remains a discussed
proposal pending the user's continuation instruction.

## F now authorized and queued

The user explicitly authorized the E3k→F9k continuation. A lightweight
server-side handoff is armed, preserving full learner/optimizer state and
scheduling KL .01 through 6k, .005 starting6,001. This supersedes the earlier
proposal-only status and the plan to pause monitoring at E completion. No
additional intensive work on either host during E/F training; deferred holds
will run on freed training-host after F. A separate macro-decision evaluator is
being prepared by another agent; all checkpoints are retained for it. See
[the F protocol and management plan](team_combo_f_2026_10_06.md).

## E training complete; F running

E finished3k at October 7 01:46:30 UTC, with finite state/metrics, unchanged
teacher and no rejected updates. All five numbered checkpoints are retained.
Over2,500–3,000, E combo KO is 21.84% versus C19.28%, self/frozen19.46%/24.38%
versus 17.35%/21.30%; added damage 16.25 versus 17.05. Online combo charging
is 11.26% versus 4.19%. Gains mainly concern higher-percent conversion. Fixed
E2k/E3k behavior remains deferred, so this is not a completed skill assessment.
F automatically restored the full E3k learner state and is healthy near3.4k
at the first follow-up. See [F's detailed monitor update](team_combo_f_2026_10_06.md).

Continuation update, October 7 03:52 UTC: F is healthy at 4.6k, 4k checkpoint
verified, KL still .01. Its latest completed 4k–4.5k window reaches 23.03% KO
and 17.23 added damage versus E's endpoint 21.84% / 16.25. Online charging
has eased to 8.31% from E's 11.26%; fixed persistence remains deferred. See
[F's detailed continuation record](team_combo_f_2026_10_06.md).

October 7 05:25 UTC continuation: F is healthy at 5.8k, 5k checkpoint verified,
KL .01 with the scheduled cut still pending. The latest 5k–5.5k window has
23.60% combo KO / 17.76 added damage and 7.64% online charging. Metrics-only
monitoring continues; see [F's pre-cut record](team_combo_f_2026_10_06.md).

User-authorized minimal local follow-up: E3k and F6k were tested together on
the exact holds (128 attempts, all replay-verified). Toward-facing E3k has
10/32 charges and5/32 KOs; F6k has21/32 and12/32. The earlier E1k result
was13/32 and6/32. F6k therefore looks more promising despite lower online
aggregate charging. Both away-facing cases have0 charges and5 KOs /32.
Only these two checkpoints were tested; [F's full probe record](team_combo_f_2026_10_06.md)
contains details and caveats. E2k remains deferred; E3k must not be rerun.

## E/F evaluation complete

F finished 9k at October 7 09:27 UTC, with finite state and no rejected updates.
All planned E/F hold checkpoints are now assessed and replay-verified, including
E2k (9/32 toward charges, 2/32 KOs). F9k has 14/32 initial-hold charges but
26/32 charged up-smashes anywhere in the attempt and 11/32 KOs; much of the
endpoint difference concerns timing after the hold ends. The final online
KO/damage window is 25.01% / 19.49 versus E's 21.84% / 16.25.
See [the final F report](team_combo_f_2026_10_06.md) and its checkpoint inventory.
No further training or hold evaluation remains scheduled for this experiment.
