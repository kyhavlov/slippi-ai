# F: continue E from 3k to 9k, halve teacher KL after 6k

Authorized October 6 PDT / October 7 UTC, 2026. Status: **completed at 9k; all planned fixed-hold assessments verified**.
Training and evaluation have exited. Checkpoints are retained for the separate
macro assessment; preparation and dated progress records follow.

## Question and schedule

E's 1k fixed-hold result is encouraging but could be transient. F extends the
same lineage to test whether the coordinated behavior persists/develops, then
makes one modest teacher-regularization reduction:

| Successful policy updates | Base teacher KL | State/config |
|---|---:|---|
| E through 3,000 | .01 | Existing E run, unchanged |
| F 3,001–6,000 | .01 | Restore E3k full learner state, continue unchanged |
| F 6,001–9,000 | .005 | Halve only base teacher KL |

Save the 6k checkpoint before the first reduced-KL update. Stop at absolute
policy update 9,000, not 9,000 additional updates. Retain F4k/5k/6k/7k/8k/9k,
plus E250/500/1k/2k/3k and all existing historical checkpoints. Full restoration
preserves policy, critic, teacher, Adam moments/counts, scales and other saved
learner variables. There is no additional critic warmup or fresh optimizer.
As with a normal process restart, simulator episodes and rollout recurrent
histories restart; this is not a bit-for-bit uninterrupted environment stream.

All other settings remain E's: 120-second half-life, actor/critic LR1e-5,
combo-only immediate KO credit, critic bonus context and separate targets,
ordinary continuation at artificial cuts, 2,304-env curriculum, 7,488 trained
perspectives, controller execution, teacher, and character KL multipliers.
See [E's protocol and evidence](team_combo_e_2026_10_06.md).

The first phase tests persistence at fixed KL. The later phase tests operational
behavior after lowering it. A sequential before/after comparison does not
cleanly isolate KL from training age and changing visitation; that would need
a continued-.01 control branch. No extra control branch is authorized here.

## Preparation and verification

Local task directory: `reports/triage/team_combo_f_20261006/`.
Server task directory:
`/mnt/nvme-data/slippi-ai/reports/triage/team_combo_f_20261006/`.
Server experiment:
`/mnt/nvme-data/slippi-ai/experiments/jax/rl/rl_team_combo_F_2304x80_20261006`.

The task's pinned source copies E's unchanged runtime, excluding caches/W&B
output; all 350 files are hash-verified identical to E. No core training code
changed. `config_diff.json` records only experiment identity, restore path and
the absolute update cap. Runtime controls schedule KL .01 through 6k and .005
at 6,001 using the existing update-based mechanism:

```json
{
  "reward_halflife": 120,
  "kl_teacher_weight": {
    "start_update": 6000,
    "end_update": 6001,
    "from": 0.01,
    "to": 0.005
  }
}
```

This is an exact one-update boundary, not a gradual multi-update ramp or a
wall-clock edit made by a periodic monitor. Character multipliers stay fixed.

`launch.py` loads and hashes E's immutable `policy_003000.pkl` only after E exits,
requires both optimizer counts to equal3,000, checks finite state and expected
critic configuration, then verifies every restored learner component. The only
intentional initial saved-variable difference is making the formerly implicit
live KL coefficient explicitly .01; ordinary H120s is unchanged. Adam moments
and counters are checked by full component hashes. The source hash/provenance
is recorded in `resume_source.json`.

The launcher checks the expected coefficient before every update and records
full-state/teacher verification at 3,001/3,003/3,016, each numbered1k checkpoint,
and 6,001. Standard checkpoint saving retains every 1k; successful9k completion
writes `completion.json`. This wrapper is separate from E's fresh-start launcher.

Seven small CPU-only tests pass locally and on training-host: no launch before a
complete verified E endpoint, no overlap while E still runs, no blind relaunch
of failed F, full-state startup proof requirements, unexpected exit reporting,
exact KL boundary and config-diff scope. Python/shell syntax checks pass.
The first server test invocation pointed at the older repository root rather
than the pinned runtime; correcting the test path produced the passing result.
No GPU test, full checkpoint load or training benchmark was run during E.
The actual restoration checks will execute as part of F startup, not an extra
concurrent workload. More than 20 GiB free space is required before automatic
launch; preparation observed roughly 225 GB available.

## Server-side handoff and management

Named tmux `team-f-handoff` runs `watch_handoff.sh` / `watch_handoff.py` on
**training-host**, with visible output retained in `handoff.log`. It polls lightweight
JSON/status once per minute and survives local computer sleep. A file lock
prevents duplicate watcher instances.

It requires E's3k checkpoint, E's3k finite/unchanged-teacher verification,
matching actor/value counts, and E trainer-session exit. Only then does it start
`team-combo-f` through `production.sh`. It verifies exact restored state and the
first16 continuation updates, writes `handoff_status.json`, and exits. Incomplete
E or failed F startup produces a needs-attention record instead of silently
promoting an incomplete checkpoint or resetting optimizer state.

Watcher attach:

```bash
ssh -t training-host 'tmux attach -t team-f-handoff'
```

F attach after automatic start:

```bash
ssh -t training-host 'tmux attach -t team-combo-f'
```

F's visible output is retained at
`/mnt/nvme-data/slippi-ai/reports/triage/team_combo_f_20261006/production.log`.
Training uses the existing Discord priority guard, retains pause records in
`production_priority.jsonl` and disables JAX preallocation. At approximately
4.4 seconds/update, 6,000 more updates take about 7.4 hours before Discord pauses,
startup and incidental overhead. This is an estimate, not a completion promise.

The existing heartbeat ID `start-c-after-a-completes` is now named
**Manage E to F continuation**, active every 90 minutes. It checks the handoff and
training, repairs routine launch issues within this plan, reports meaningful
comparisons/failures and records durable evidence. It does not implement the
KL cut; the trainer's update-based schedule does that.

## Compute restrictions and evaluation plan

The user is away and explicitly wants **no additional CPU/GPU-intensive work
on either the local computer or training-host while E/F trains**. Use lightweight
metrics only. Do not run inference, fixed probes, benchmarks or model-loading
analyses alongside training. Necessary F startup verification is part of the
authorized training launch. Do not add local background evaluation jobs.

Monitor pooled combo KO first, attempt-weighted added damage, self/frozen
defenders, starting-percent bands, online hold diagnostics, update KL and
teacher KL before/after 6k, critic/terminal forecasts, finite-state/rejection
signals, throughput and Discord pauses. Changing visited states and censored
escape outcomes remain interpretation limitations.

After F's9k save and trainer exit, run the remaining fixed holds **on freed
training-host**, guarded for Discord. Batch E2k/E3k and F4k/5k/6k/7k/8k/9k in one
inference process using the established exact fixtures, frozen defender,
32 attempts per facing, native/controller protocol and replay verification.
Server adaptation must preserve the verified native binary/data and fixture
provenance and accommodate the server GPU layout. Do not silently substitute
independent serialized jobs or a new evaluation protocol.

Reuse completed E250/500/1k and historical initial/V49/A–D controls. They were
already evaluated and must not be rerun. Record finite logits, unchanged hashes,
exact replay and any cap outcomes. The monitor may prepare/adapt the existing
runner after training ends; no server inference has been preflighted alongside E.

A separate agent is building a **macro evaluation** of decision making across
many situations. Preserve all these checkpoints and their lineage/KL metadata
so that evaluator can be applied later. Its rubric/implementation is not yet
supplied here; do not invent it or mark macro evaluation complete. The proposed
checkpoint inventory is `expected_checkpoints.json`; entries marked expected
are not claims that future files already exist. All existing A/B/C/D and V49/V55
archives remain intact for broader comparison if requested.

After training and the authorized deferred hold comparison are verified and
documented, notify completion and pause the heartbeat. Mention the macro eval
as pending if its implementation is still unavailable.

## E completed; F restored successfully — October 7 02:20 UTC

E finished3,000 accepted actor and critic updates at 01:46:30 UTC and exited.
The server handoff started F at 01:46:44 UTC without overlap. E's numbered3k
checkpoint is retained, SHA-256
`96cbfdb57ceb5d1d0e8e25303db867e09950596534176c7adbd6b667397e128d`.
F startup verifies exact actor, critic, teacher, both optimizer states, loss
scales and saved counters; only explicit live-control representation changed
as planned. All first 16 continuation updates pass, no rejections. The handoff
watcher has completed and its tmux session exited.

W&B: F continuation (W&B `hgnbfbzz`).

The retrieved F snapshot has **3,394** accepted actor/critic updates, all
logged metrics finite and zero rejected updates. Base KL remains .01; the
6,001 cut is still pending. There are no Discord pause events. Measured
steady wall-clock time after update 3,050 is 4.589s/update, including
loop overhead between log timestamps. No model evaluation or checkpoint load
was performed by this monitor.

### E endpoint versus prior completed controls

Counts are pooled over matched2,500–3,000 windows:

| Run | Combo KO | Added damage | Self KO | Frozen KO | Combo-hold charge |
|---|---:|---:|---:|---:|---:|
| A | 17.07% | 17.23 | 15.53% | 18.67% | 3.57% |
| B | 15.06% | 16.13 | 13.74% | 16.43% | 5.06% |
| C | 19.28% | 17.05 | 17.35% | 21.30% | 4.19% |
| E | 21.84% | 16.25 | 19.46% | 24.38% | 11.26% |

E records70,738 KOs /323,821 attempts versus C60,798 /315,317. Its KO
advantage is strongest in high-percent starts: at 101–125%,52.49% versus
44.32%; at 126–150%,69.25% versus 57.80%. Low-percent gains are small or
absent (1–25%:3.78% versus 3.85%;26–50%:9.25% versus 9.36%). Added damage
is lower in every starting-percent band. Outcome-conditioned damage is not
available in these aggregate logs, so this does not identify the reason.

At the endpoint, E's Marth-only combo charge rate is 12.06% versus C4.98%;
real-doubles charging is 2.23% versus 1.00%. Thus online charging has not
collapsed like C's early peak through 3k, but E2k/E3k fixed behavior and full-game
strength remain unassessed. The deferred tests, rather than charge frequency
alone, must determine whether the target behavior persists in the fixed spot.

E's sampled update KL is 7.53e-6 versus C6.44e-6, and teacher divergence is
.0502 versus .0461 on each run's visited states. E's final terminal attacker
MSE/bias is .155/-.106 and defender.328/+.207. These improve relative to E
startup but retain bias; reward/target differences preclude treating raw
C-versus-E errors as equivalent calibration scores.

### First F continuation window

Over3,000–3,250, F is 22.03% KO /16.62 added damage, versus E's final
2,750–3,000 window21.86% /16.28. Self/frozen KO is 19.41%/24.82% versus
19.52%/24.34%. Combo charging is 10.15% versus 11.07%. These adjacent
windows span an environment restart and are not an independent comparison.
There is no abrupt failure in the initial continuation metrics.

F's sampled update KL is 7.46e-6 and teacher divergence .0517 at unchanged
base coefficient .01. Attacker terminal MSE/bias is .147/-.103; defender
.329/+.217. The planned6k change will be assessed separately when reached.

Evidence: F `run_snapshot/`, `resume_source.json`, `handoff_status.json`,
`run_status.json` and the dated-count comparison JSON; E `run_snapshot/` now
contains its complete3k logs. All E checkpoints remain on server; none were
downloaded/unpickled by this monitor. Deferred holds and the pending macro
evaluator remain unchanged.

## Monitor at 4.6k — October 7 03:52 UTC

F is healthy at 4,615 accepted actor and critic updates. The 4k checkpoint
is saved and its full-state verification confirms finite state, unchanged
teacher, H120s, base KL .01 and zero rejected updates. All retrieved logged
metrics are finite, with no actor/critic rejections or Discord pauses. The
6,001 KL change remains pending. No evaluations, model loads or checkpoint
downloads were run; this update uses metrics only.

The continuation's completed 500-update windows show improving conversion and
damage. These are successive windows on the same lineage, not age-matched
independent controls:

| Window | Combo KO | Added damage | Self KO | Frozen KO | Combo charge | Marth combo charge |
|---|---:|---:|---:|---:|---:|---:|
| E 2500-3000 | 21.84% | 16.25 | 19.46% | 24.38% | 11.26% | 12.06% |
| F 3000-3500 | 22.09% | 16.78 | 19.47% | 24.89% | 9.36% | 10.01% |
| F 3500-4000 | 22.40% | 16.99 | 19.90% | 25.07% | 7.49% | 9.13% |
| F 4000-4500 | 23.03% | 17.23 | 20.47% | 25.77% | 8.31% | 9.52% |

At 4,000–4,500 there are 75,465 KOs / 327,704 attempts. Compared with E's
final window, KO conversion and added damage are higher in every retained
starting-percent band. Examples: 26–50% starts move from 9.25% KO / 18.98
damage to 10.01% / 20.54; 101–125% moves from 52.49% / 12.75 to 54.57% /
13.05. Self and frozen splits both improve. Full-game strength is unassessed.

Online combo charging has eased from E's 11.26% endpoint to 8.31% in the
latest window, with an intervening 7.49% window. It is not a monotone collapse,
but the 1k fixed-hold result still cannot establish later persistence. Latest
Marth-only charging is 9.52%, real-doubles charging 1.94%, combo throw rate
57.93% and mean hold duration 47.64 frames. These opportunity-distribution
changes are distinct from skill quality on a fixed position.

Sampled update KL stays near 7.50e-6 versus E's final 7.53e-6; teacher KL rises
from .0502 to .0553 while the coefficient remains .01. Terminal attacker
MSE/bias improves from .155/-.106 to .135/-.088, defender from .328/+.207
to .271/+.185. These are diagnostics, not evidence that a particular charge
or throw received the correct advantage.

Evidence: `monitor_comparison_4615.json`, refreshed `run_snapshot/`, 4k
verification and updated checkpoint inventory in the F task directory. Keep
training unchanged; deferred fixed holds remain scheduled after F's exit.

## Before the KL change — October 7 05:25 UTC

F has 5,823 accepted actor and critic updates, with 4k and 5k checkpoints saved.
The 5k full-state check passes; all logged metrics are finite with zero
rejections and no Discord pauses. Base KL is still .01 and the unchanged
runtime schedule reduces it to .005 on update 6,001. No manual KL edit or
auxiliary intensive workload was performed.

| F window | Combo KO | Added damage | Self KO | Frozen KO | Combo charge |
|---|---:|---:|---:|---:|---:|
| 4000-4500 | 23.03% | 17.23 | 20.47% | 25.77% | 8.31% |
| 4500-5000 | 23.19% | 17.62 | 20.59% | 25.99% | 7.60% |
| 5000-5500 | 23.60% | 17.76 | 20.85% | 26.57% | 7.64% |

The latest completed window has 77,145 KOs / 326,819 attempts. Compared with
4k–4.5k, both KO and added damage improve in every starting-percent band,
including low-percent starts; frozen and self defender splits both improve.
This is continued learning within one lineage, not a new independent control.

Online charging is now roughly stable across the last two windows at 7.60%
and 7.64%, below E's final 11.26%. Latest Marth-specific combo charging is
9.14%, doubles charging 1.71%, combo throw rate 58.74%, and mean hold length
47.40 frames. Fixed-hold persistence remains untested after 1k.

At unchanged base KL .01, sampled update KL is 7.82e-6 and teacher divergence
.0573, compared with 7.50e-6 and .0553 at 4k–4.5k. Latest terminal attacker
MSE/bias is .123/-.076; defender .261/+.190. These provide a pre-cut reference
for the scheduled change, without explaining the coordinated-action advantages.

Evidence: `monitor_comparison_5823.json`, updated status/inventory and the
5k verification in F's `run_snapshot/`. Continue through the scheduled change
and 9k cap; hold evaluations remain deferred until training exits.

## Requested minimal local hold check: E3k versus F6k

The user explicitly authorized a small local assessment during training to
distinguish the online charge decline from the fixed-position behavior. Scope
was limited to two checkpoints, 32 trials per facing: **128 new attempts total**.
E3k and the latest saved checkpoint at selection time, F6k, ran together in one
inference process on one local GPU. Initial/V49/A–D and E1k controls were reused.
No additional checkpoint or fixture sweep was run. The training run was unchanged.

All 128 attempts replay exactly, including native observations and executed
controllers. Logits are finite, checkpoint hashes unchanged, and no attempts
hit the 900-frame cap; all finish by frame 295. Batched rollout wall time is
**35.00 seconds**, including loading and output, excluding checkpoint transfer
and separate verification. The named local tmux session exited on completion.

### Toward-facing fixed position

| Checkpoint | Charge initiated during hold | KO | First attack up-smash | Marth forward throw |
|---|---:|---:|---:|---:|
| E1k, historical | 13/32 | 6/32 | 18/32 | 0/32 |
| E3k, new | 10/32 | 5/32 | 13/32 | 3/32 |
| F6k, new | 21/32 | 12/32 | 29/32 | 3/32 |
| V49 72k, historical reference | 30/32 | 23/32 | 32/32 | 0/32 |

The online aggregate decline did not translate into a continued decline in
this sampled fixed behavior: F6k is more encouraging than E3k and the earlier
E1k result. These are small stochastic samples, with historical rows from
separate batches; they do not establish a precise underlying success rate or
a mature strength ranking. The E1k→E3k difference alone is especially small.

F6k's toward-facing median initial hold is 83 frames versus E3k's 64; median
charge duration is 41.5 versus 25.5 frames. Mean added damage is 19.44 versus
13.90. Both checkpoints forward-throw only 3/32 times. Up-smash hits before/on
hold exit are only 5/32 versus 3/32, so many useful connections still occur
after release. Whole-attempt KOs must not be attributed automatically to
the charged attack. E3k often chooses up-tilt first (16/32); F6k instead
chooses up-smash first in 29/32. Both attacker roles change across checkpoints,
so this does not isolate Fox's policy from Marth's contribution.

Away-facing charges are 0/32 for both; KOs are 5/32 for both. The distinctive
charge behavior remains orientation-dependent.

F6k is the **pre-cut** checkpoint. The server's verification files confirm
base KL .01 at update6,000 and .005 at6,001, with finite state, unchanged
teacher and zero rejections. Thus this fixed-probe improvement occurred
before the KL reduction. F was around6.9k when the local probe was selected;
no post-cut checkpoint was evaluated in this bounded batch.

Artifacts: `fixed_hold_E3000_F6000/` (plan, behavior, audit, full traces and
replay proof), `probe_minimal.py` and `probe_minimal.log` in the F task directory.
The checkpoint inventory and monitor now exclude E3k/F6k from future reruns.
Remaining deferred holds are E2k and F4k/5k/7k/8k/9k, to be batched on freed
training-host after training. This local exception does not authorize more
unattended auxiliary work while training continues.

## Progress handoff at 7.6k — October 7 07:43 UTC / 00:43 PDT

A fresh read for the user's research-agent summary finds F at 7,627 accepted
actor and critic updates. F4k/5k/6k/7k are saved. The 7k full-state check
confirms finite state, unchanged teacher, H120s and base KL .005. All logged
metrics remain finite, with zero rejections or Discord pauses. The exact KL
boundary is independently recorded by .01 at6,000 and .005 at6,001. The9k
cap remains unchanged. This follow-up used only lightweight metrics/status.

| Window | Base KL | Combo KO | Damage | Self KO | Frozen KO | Online combo charge |
|---|---:|---:|---:|---:|---:|---:|
| C 2500-3000 | 0.010 | 19.28% | 17.05 | 17.35% | 21.30% | 4.19% |
| E 2500-3000 | 0.010 | 21.84% | 16.25 | 19.46% | 24.38% | 11.26% |
| F 5500-6000 | 0.010 | 23.65% | 18.02 | 20.86% | 26.64% | 7.59% |
| F 6000-6500 | 0.005 | 24.05% | 18.63 | 21.22% | 27.08% | 7.61% |
| F 6500-7000 | 0.005 | 24.40% | 18.99 | 21.15% | 27.92% | 6.40% |
| F 7000-7500 | 0.005 | 24.68% | 19.16 | 21.53% | 28.09% | 6.50% |

F's latest window contains 79,861 KOs /323,526 attempts. KO and added damage
improve in every starting-percent band relative to the final pre-cut500-update
window; both defender splits improve. The largest absolute conversion remains
in high-percent starts (126–150%:74.09% KO), while lower-percent damage grows
as well (26–50% starts:23.21 added damage versus21.73 before the cut).

Sampled update KL rises from7.63e-6 at5.5k–6k to8.70e-6,9.60e-6 and
1.10e-5 in the next three500-update windows. Teacher divergence similarly
rises .0575→.0649→.0736→.0777. The first100-update comparison across the
boundary shows no abrupt KO failure:23.56%→23.87%, with update KL
7.43e-6→8.30e-6. These are own-state sequential measurements, not clean
causal attribution to KL or common-history option-retention scores.

Online combo charging is6.50% in the latest window (Marth-only7.97%,
real-doubles1.22%); this must not be substituted for fixed-fixture behavior.
The latest fixed result remains **pre-cut F6k:21/32 toward charges and12/32
KOs**, versus E3k10/5 and earlier E1k13/6. No post-cut fixed checkpoint
has been evaluated yet. General macro decisions and full-game transfer remain
unassessed by these metrics.

Latest attacker terminal MSE/bias is.109/-.073; defender.260/+.191. The
critic remains finite and its aggregate loss roughly stable, but that does
not establish correct values for the hold/charge/throw/escape alternatives.

Evidence: `monitor_comparison_7627.json`, refreshed F `run_snapshot/`,
updated `run_status.json` and checkpoint inventory. Remaining planned fixed
probes are E2k and F4k/5k/7k/8k/9k after training. Existing E3k/F6k results
are explicitly excluded from reruns. The separate macro evaluator is pending
its other-agent implementation; all checkpoints remain retained for it.

## Completed: 9k endpoint and all planned holds — October 7 09:35 UTC

F finished at **09:27:22 UTC**, with 9,000 accepted actor and critic updates,
finite state/metrics, unchanged teacher and zero rejected updates. The .01→.005
KL change occurred exactly at update 6,001; no other training setting changed.
There were no Discord pauses. Continuation wall time was approximately 7h41m
from its 01:46:44 launch. All E/F numbered checkpoints are retained.

The final deferred hold batch ran only after training exited, on training-host,
with the Discord guard: E2k and F4k/5k/7k/8k/9k, 32 attempts per facing,
**384 new attempts in one inference process on one GPU**. Native core/data,
fixture and frozen-defender hashes match the prior protocol. All observations
and controller transformations replay exactly, logits are finite, checkpoint
hashes unchanged, and no attempts hit the cap; all ended by frame 359.
The rollout took 68.56 seconds including model loading and output; the guarded
job including preflight/replay/analysis took 79.62 seconds, with no pauses.
Its tmux session exited. No existing control or completed checkpoint was rerun.

The isolated evaluation runtime needed the repository's `slippi_db` dependency;
the first launch stopped on that import before any scored rollout. It was
added and the same batch completed. Failed-start logs are retained. The
evaluation source is separately snapshotted and hashed, including the local
probe's policy-batching support absent from F's older training snapshot. No
training source or trained parameters were changed. Raw traces remain on
training-host; summaries and audit metadata are also retained locally.

### Online outcome at the end

| Window | Base KL | Combo KO | Added damage | Self KO | Frozen KO | Online charge |
|---|---:|---:|---:|---:|---:|---:|
| C 2500-3000 | 0.010 | 19.28% | 17.05 | 17.35% | 21.30% | 4.19% |
| E 2500-3000 | 0.010 | 21.84% | 16.25 | 19.46% | 24.38% | 11.26% |
| F 5500-6000 | 0.010 | 23.65% | 18.02 | 20.86% | 26.64% | 7.59% |
| F 8500-9000 | 0.005 | 25.01% | 19.49 | 21.64% | 28.66% | 5.92% |

F's final window contains 80,331 KOs / 321,258 attempts. KO and damage
improve in every starting-percent band relative to the last pre-cut window.
Final examples: 26–50% starts have 11.01% KO / 24.01 added damage, and
126–150% starts have 74.98% / 12.75. These are sequential lineage outcomes,
not age-matched independent controls or a causal estimate of the KL cut.

Final sampled update KL is 1.17e-5 and teacher divergence .0893, versus
7.63e-6 / .0575 before the cut. Online Marth-only combo charging is 8.16%
and real-doubles charging 1.41%. Terminal attacker MSE/bias is .104/-.070,
defender .228/+.184. Those diagnostics do not establish the conditional
advantages of waiting, charging, throwing or escape continuation.

### Complete toward-facing fixed history

Every row has 32 attempts. Earlier completed batches are reused. “Initial-hold
charge” requires initiation before Marth leaves the initial hold; “any charge”
counts a charged up-smash anywhere in the attempt. Neither implies a hit
during the hold or attributes the whole-attempt KO to that attack.

| Checkpoint | Initial-hold charge | Any charged up-smash | KO | Added damage |
|---|---:|---:|---:|---:|
| E_250 | 4/32 | 4/32 | 3/32 | 15.30 |
| E_500 | 4/32 | 4/32 | 2/32 | 16.56 |
| E_1000 | 13/32 | 14/32 | 6/32 | 15.96 |
| E_2000 | 9/32 | 11/32 | 2/32 | 10.29 |
| E_3000 | 10/32 | 11/32 | 5/32 | 13.90 |
| F_4000 | 12/32 | 16/32 | 6/32 | 13.86 |
| F_5000 | 20/32 | 22/32 | 10/32 | 18.23 |
| F_6000 | 21/32 | 27/32 | 12/32 | 19.44 |
| F_7000 | 23/32 | 24/32 | 9/32 | 19.02 |
| F_8000 | 19/32 | 21/32 | 10/32 | 19.12 |
| F_9000 | 14/32 | 26/32 | 11/32 | 21.13 |

The lineage develops substantially more charging and conversion by 5k–7k
than at E3k. The narrower initial-hold charge count then falls from 23/32
at 7k to 19/32 at 8k and 14/32 at 9k. However, **F9k charges somewhere in
26/32 attempts** and still gets 11/32 KOs. Twelve attempts contain charging
only after the initial hold has ended, compared with one such attempt at 7k.
Thus the endpoint change is partly a timing shift, not disappearance of the
charged action. This distinction matters when interpreting the online decline.

At 9k Fox's first attack is up-smash in 27/32 attempts; Marth forward-throws
in only 3/32. Median initial hold is 83 frames, and median charge duration
47.5 frames. Only 4/32 attempts have an up-smash hit before/on initial hold
exit. This is not mature V55's universal early-throw pattern. It also remains
short of the reused mature V49 sample (30/32 initial-hold charges, 23/32 KOs).
The 7k/8k/9k KO counts are 9/10/11, so lower initial-hold charging is not
accompanied by lower sampled conversion across those three snapshots.

All later away-facing initial-hold charges are zero. Away KO counts for
E2k/F4k/F5k/F7k/F8k/F9k are 5/4/4/2/5/3 out of 32. The distinctive strategy
remains orientation-dependent. Each row is a small stochastic sample; batches
are not paired, and a single training seed plus sequential KL phases cannot
establish exact underlying rates or isolate the cause of timing changes.

### Final artifacts and follow-up

All 11 E/F checkpoints now have completed hold assessments: 704 attempts
across the three retained batches, without rerunning initial/V49/A–D controls.
The unified `hold_comparison.json` / `.csv` retain source paths and historical
labels. `checkpoint_inventory.json` records actual checkpoint paths, hashes,
KL phase and completed-probe locations; `expected_checkpoints.json` is kept
in sync for existing readers. `monitor_comparison_9000.json` preserves the
final count-pooled metrics. `deferred_hold/audit.json` and replay proofs record
verification. Server raw artifacts are under
`/mnt/nvme-data/slippi-ai/reports/triage/team_combo_f_20261006/deferred_hold/`.

No further training is authorized or running in this experiment. The E/F
monitor is now paused after this final record. The separate macro evaluator
has not been run by this task; all checkpoints are ready for that assessment.
General decision quality and full-game strength remain open beyond these
combo metrics and the two fixed fixtures.
