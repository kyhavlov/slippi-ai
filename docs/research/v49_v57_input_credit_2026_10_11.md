# V49 versus V57: initiation, rewards and learning credit — October 11, 2026

The input mechanism is now clearer, but this audit does **not** identify a
proven training-level culprit. V49 strengthens an up-then-A initiation; V57
increasingly uses a walking C-stick up-smash. Both reward structures and both
trained critics still prefer the charged alternative on the same outcomes.

## Behavior and matched inputs

Same FD Sheik80 fixture, frozen original defender, both teammates controlled
by the checkpoint,32 trials per facing, all four V49 checkpoints in one batch.
V49 labels are archived labels; actual actor counters are label+8.

| Checkpoint | A+up first smash | C-stick first smash | Initial charge | KO |
| --- | ---: | ---: | ---: | ---: |
| V49 8k |27/32|5/32|27/32|18/32|
| V49 17k |32/32|0/32|32/32|29/32|
| V49 23k |32/32|0/32|32/32|23/32|
| V49 56k |32/32|0/32|32/32|28/32|
| V57 10k, retained |25/32|7/32|25/32|18/32|
| V57 20k, retained |7/32|25/32|7/32|6/32|

In V57,25/25 A-start cases at10k and6/7 at20k start from jump squat; all25
20k C-stick cases start from walking. The useful sequence usually tilts the
main stick up one frame before pressing A. This corrects the earlier emphasis
on releasing an existing charge: the policy increasingly takes a different
movement/input route before the charge window.

All four actor checkpoints were scored on identical recorded histories. On
V57-10k's25 recorded up-preparation histories, mean P(main-stick up) is:

| Policy | Probability |
| --- | ---: |
| V49 8k |52.15%|
| V49 23k |73.78%|
| V57 10k |26.43%|
| V57 20k |20.77%|

These are probabilities at selected preparation moments, not whole-attempt
charging probabilities. Full previous scheduled controller history, recurrent
state and21-frame delay are preserved. V49's existing zero-extension migration
adds only zero-weight clock/ledge columns for the batched comparison.

## Same outcomes under both objectives

Reuse the prior20k counterfactuals:16states×4paired continuations per arm.
Natural control yields12/64KOs; a two-command A+up initiation followed by
fully natural control yields44/64; A+up followed by immediate release yields0.
The common corpus contains192 ordinary trajectories plus384 retained branches;
all six critics score every trajectory in one batched forward pass.

Mean raw advantages at the initiating input, averaged over possible valid
rollout positions (remaining horizons1–59 for80-frame chunks and21-frame delay):

| Critic / historical objective | Natural | A+up then natural | Immediate release |
| --- | ---: | ---: | ---: |
| V49 23k |−0.237|+0.084|−0.299|
| V57 20k |−0.221|+0.049|−0.272|

Both rank the useful choice correctly. V57 is not assigning a positive mean
advantage to the bad C-stick route here. On its own20k traces, C-stick
initiation has mean short advantage−0.291 at its first upward C-stick command;
A-route preparation has+0.058. These are frozen probe estimates, not captured
production minibatches, and the forced branches are not on-policy PPO samples.

The completed-attempt target gain from switching natural→A+up is+0.403 under
V49's dense/H4/zero-cutoff objective and+0.506 under V57's H3600/bootstrap
objective. The short-target gains are+0.321 and+0.269 respectively: approximately
80% versus53% of their respective completed-target gaps. This is weaker early
credit in V57, **not a reversed objective**. It is not by itself a root cause;
prior mature-V49 audits also found substantial short/completed target gaps.

Recomputing identical physical outcomes with the archived V49 C reward kernel
attributes+0.379 of its+0.403 gain to stock reward,+0.030 to damage,+0.010 to
approach, with remaining terms slightly offsetting it. V57's observed practice
bonus alone gains+0.500 (H3600); at H4 that same sparse bonus gains+0.379.
Thus adding dense damage is not necessary for the useful choice to win in
this fixture. Cross-objective numerical scales are not calibration rankings.

All576 corpus endings are unresolved native match endings. Combo KOs are
usually death-animation entry, so V57 ordinary value continues at the cut while
its practice correction ends. The ordinary bootstrap contributes only about
+0.006 to the paired20k target gain; it does not cancel the practice incentive
here. These completed-attempt targets are not fully observed eventual-match
returns. Reward/outcome handling was reconstructed from exact retained inputs,
including384 branch endpoints replayed without policy inference.

## Teacher pressure and what remains unexplained

V49's actual Fox teacher coefficients are.01 at8k,.005 at17k,.003 at23k/56k.
V57 uses.02 through20k because its base.01 is multiplied by2 for Fox. V49
therefore reaches reliable charging under much less Fox regularization, but
many other recipe variables differ and the half-KL continuation does not
isolate Fox or undo earlier learning.

On observed A-route preparation commands, the mean local upward-logit effects
from PPO and teacher KL are respectively:

| Model | PPO ascent | Teacher ascent | Combined |
| --- | ---: | ---: | ---: |
| V49 23k |+0.1490|−0.0010|+0.1479|
| V57 10k |+0.0500|−0.0062|+0.0438|
| V57 20k |+0.1151|−0.0083|+0.1067|

These derivatives use the production policy-gradient coefficient3, actual
checkpoint Fox KL, PPO ratio1, the observed autoregressive prefix and raw
phase-averaged advantages. The direction uniformly raises bins above.7.
They are **local output-logit derivatives**, not full network gradients or Adam
steps. Trunk coupling, other controller components, teammates, other scenarios
and the actual historical minibatches are excluded. Teacher pressure opposes
the preparation, but does not overwhelm its mean measured local reinforcement.
The A-button-only derivative gives the same qualitative conclusion.

The strongest supported account is a drift away from the preparatory input
sequence despite that sequence retaining a favorable payoff. We have evidence
for weaker early credit and stronger regularization, but cannot name either
as the demonstrated cause. The next discriminating measurement is the effect
of actual shared-network updates on this preparation probability, decomposed
by PPO/KL and scenario, rather than another scalar-KL sweep or a claim that
the critic simply rewards immediate smashes. No such training/update test was
performed or launched by this audit.

## Validation and artifacts

256 new V49 gameplay/controller replays exact. Six-critic returns match the
production combat-return implementation across561,924 valid comparisons with
maximum error2.34e−5. Matched-actor migration/replay numerical errors and
central finite-difference checks of the analytic local derivatives are retained
in audit_validation.json. No optimizer was created or advanced; checkpoints,
training settings and periodic monitor are unchanged. All evaluation sessions
exited. Gameplay, critics, teacher and cross-actor passes each use one inference
process with compatible policies batched together; all workloads ran locally.

Artifacts: reports/triage/v57/v49_mechanism_20261011/result.json,
critic_records.json, critic_arrays.npz, critic_returns.npz,
input_pressure.json, teacher_pressure.json, cross_actor_summary.json,
audit_validation.json, checkpoint_configs.json and the scripts/logs.


## October 11 — what replaced charging in the retained Sheik80 fixture

Read-only reanalysis of the existing exact-replayed10k/20k toward trajectories;
no new rollout, model update or training change. At20k, all25 C-stick-up starts
produce a first Fox-attributed9% damage event (median frame62), no subsequent
defender damage from either attacker before the probe cutoff, and25 air escapes,
zero KOs. All25 initial holds end with Marth in a damage action. This does not
by itself establish damaging friendly fire as the mechanism of release.
The7 A+up starts charge and yield6 KOs/1 air escape; first Fox-hit medianframe94,
mean damage11.623%. At10k A/C counts25/7, with16/2 KOs respectively. These are
observational subsets, not independent route interventions or broad training
behavior frequencies; the earlier forced-initiation experiment remains the
causal evidence that useful follow-through persists.
After the first smash,20k C-route Fox enters standing in23/25 traces, dashing
in11, jump squat in10, forward jump in6, double jump in3, neutral-B action in2,
and up-air in1 (overlapping occurrence counts). None connects another damaging
hit before closure. Physical action-at-hit labels can differ from the move
that created a lingering hitbox/projectile; damage itself is observed directly.
The retained probe stops at FIRST NATIVE COMBO WINDOW CLOSURE, including air
escape. It does not observe complete offstage continuations under enabled
edgeguard rules. Thus the measured immediate replacement is early uncharged
up-smash followed by movement/occasional attacks and an escape, not demonstrated
successful edgeguarding. Successful-alternative-route learning elsewhere remains
untested. Artifacts:reports/triage/v57/sheik80_20261011/decision_diagnostics/
alternative_behavior.json and analyze_alternative_behavior.py.
