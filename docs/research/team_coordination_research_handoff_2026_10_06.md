# Research handoff: learning coordinated team punishes in Slippi-AI

Prepared October 6, 2026, approximately 22:46 UTC / 15:46 PDT.

This is a catch-up brief for a separate exploratory research agent. The primary agent and user are continuing the direct implementation, experiments and monitoring. Your role is to look for useful explanations, relevant research, analogous problems and discriminating experiments—including ideas outside the obvious imitation/RL literature. You do not need to agree with our current hypotheses. Identify what the evidence actually supports and what would change our minds.

This document is a dated snapshot. The E experiment is running and its eventual results are not known here. Historical reports sometimes retain their original “proposed” or “running” text; later dated findings and the status below supersede those labels.

## 1. The problem and the user's intended outcome

We train agents for Super Smash Bros. Melee, primarily doubles (2v2). The project is a fork of Slippi-AI with native simulation, imitation initialization and recurrent PPO-style reinforcement learning. Several characters share a policy; character/name conditioning, delayed actions and controller execution constraints are part of the setup.

The user wants strong, varied team play that develops useful coordinated punishes. A motivating example is Fox assisting Marth when Marth has grabbed an opponent: Fox approaches, initiates up-smash, sometimes charges it, and the two players' timing produces a strong punish or KO. This is a diagnostic example of coordination, not a request to maximize charging everywhere.

The central correction from the user is:

> The concern is that V55 never learned these situations as robustly as V49—not that V55 necessarily mastered the skill and then forgot it.

The imitation actor already contains useful ingredients, but it does not reliably convert them into the coordinated skill. We want to understand when training reinforces those ingredients into a useful sequence versus steering toward simpler local alternatives.

The user's broader gameplay observations include V55 favoring rapid, frame-tight local actions over positioning and team coordination, and Sheik continuing slow chaingrabs instead of handing an opponent to a nearby teammate, even when the next throw allows a platform escape. Those Sheik observations remain unquantified. The controlled work so far is mainly the Fox/Marth example.

Aggregate strength and this specific skill can move differently. A prior 1,024-game comparison found V55 74k beating V49 72k 790–234 (77.15%, with adjudication caveats in the October 5 journal), while V49 is much better in the toward-facing held-Peach diagnostic. Neither the win rate nor the diagnostic alone answers whether the agent has desirable general team play.

## 2. Practical context and division of work

Local repository:

`${SLIPPI_ROOT}`

Training repository on SSH host `training-host`:

`/mnt/nvme-data/slippi-ai`

Read the repository's [AGENTS.md](../../AGENTS.md) and [experiment journal](../experiment_journal.md) before interpreting or proposing changes to experiments. The modern experiment path is `slippi_ai/jax/rl/`, not just the older TensorFlow/Dolphin RL paths mentioned in some general documentation.

The side research assignment is intentionally broad. Useful work includes reading existing artifacts, inspecting relevant code, researching primary sources, critiquing our assumptions, and writing a concrete research memo. This handoff does not request that you launch training, change the active run, rent hardware, edit reward/optimizer code, rerun evaluations, or duplicate its monitor. Coordinate any proposed intervention with the primary agent/user first. Keep your research output in a separate file so both agents can work without overwriting each other's reports.

Operational context matters if you inspect the system:

- E currently trains on training-host alongside Discordbot. Do not add compute workloads there while training is active.
- The local workstation has been used for short, modest batched diagnostics. The existing checkpoint league has its own authorization and protocols; that is not blanket permission for new experiments.
- Long jobs use named tmux sessions, visible output retained through `tee`, and Discord priority protection on training-host. JAX preallocation is disabled to reserve Discord memory.
- Local Python is `.linuxvenv/bin/python`; server Python uses `.venv`. Do not use the system Python for model work or load gigabyte checkpoints merely to obtain metadata already present in JSON reports.
- The working tree contains substantial pre-existing changes. Running experiments use pinned source snapshots. Current root code, historical source, checkpoint configuration and runtime overrides can differ; identify which one supports a claim.
- Existing initial-actor and V49 fixed-probe controls were explicitly requested to be reused. Do not rerun them as a routine “fresh baseline.”

## 3. What the fixed diagnostic actually measures

The core fixtures are two immutable Final Destination states:

- Peach starts grabbed by Marth at 60% damage.
- Fox is at the same moderate distance; the two cases differ in whether Marth faces toward or away from Fox.
- Frozen original v21 Peach, name `Darkatma`, is the defender. Marth uses `Dragunov`, Fox `Cody`.
- Both attacker roles use the checkpoint under test. Thus an outcome is behavior of the policy pair, not an isolated Fox policy comparison.
- Same 21-frame action delay, neutral startup, controller nerfs, native grab states and native combo-window ending. There is a 900-frame cap; the completed reported batches had no capped attempts.
- Trials are stochastic. Historical controls and separately batched checkpoints use different sampling streams; do not present them as paired random trials.
- Requested controllers, executed controllers, observations, sampled logits and outcomes are retained. Native replay and controller transformations were verified exactly for the reported batches.

“Charged up-smash initiated during the initial hold” means an up-smash began before Marth first left catch/pummel states, and the action contained at least two stationary charge-animation frames with A held and no hitlag. It does **not** guarantee the charge overlapped the entire hold, connected with the held opponent, was well positioned, caused the KO, or was optimal. Many V49 hits occur after grab break.

The online tracker is slightly different: a closed opponent hold is eligible when there is a living Fox teammate; charging must overlap that hold with at least two qualifying charge frames. It counts each hold once. Short holds and early throws remain in the denominator. It reports all/combo/real-doubles scopes, self/frozen groups and a Marth-holder subset. Online and offline counts must not be silently mixed.

The user specifically pushed back on treating a larger global charge rate as inherently better. The optimum global frequency is unknown. Our desired outcome is successful, appropriate coordination and conversion.

## 4. Historical behavior: V49 versus V55

Both lineages start from the same original v21 imitation actor. A “k” checkpoint label usually denotes thousands of policy updates, but consult metadata: historical V49 labels exclude eight zero-learning-rate optimizer burnin updates, and a retained V55 1.5k file actually has 1,508 updates.

### V55 progression on the toward-facing fixture

Selected results, each n=32:

| Checkpoint | First attack up-smash | Charge initiated during hold | Marth forward throw | KO |
|---|---:|---:|---:|---:|
| Initial actor | 22 | 4 | 3 | 0 |
| V55 1.5k | 19 | 5 | 2 | 2 |
| V55 3k | 14 | 4 | 0 | 2 |
| V55 8k | 10 | 2 | 9 | 3 |
| V55 16k | 10 | 2 | 17 | 6 |
| V55 23k | 15 | 2 | 15 | 1 |
| V55 26k | 13 | 3 | 28 | 2 |
| V55 50k | 2 | 0 | 32 | 6 |
| V55 74k | 3 | 0 | 32 | 8 |
| V49 72k, reference in this sweep | 32 | 30 | 0 | 23 |

Late V55 reliably chooses a pummel followed by forward throw in this fixture, with Fox often following through with back-air/up-tilt. This is a different learned strategy, not proof that a formerly mastered charged punish disappeared.

The V55 history sweep contains 960 exactly replay-verified attempts. The earlier, separate 64-trial-per-facing mature comparison also showed a strong toward-facing difference. Keep its counts separate from this table.

### V49 develops the behavior early

A separate V49 progression study provides age-matched evidence. Toward-facing charge/KO counts:

| Checkpoint | Charge during hold | KO | n |
|---|---:|---:|---:|
| Initial | 4 | 0 | 32 |
| 250 | 9 | 2 | 32 |
| 1k | 12 | 3 | 32 |
| 3k | 12 | 6 | 32 |
| 8k | 17 | 6 | 32 |
| 23k | 30 | 15 | 32 |
| 56k | 30 | 23 | 32 |

V49 therefore starts reinforcing useful ingredients well before mature training. However, it also has a temporary throw-heavy period around 66k: two batches together show 12/64 charges and 42/64 forward throws, followed by recovery to 26/32 charges and zero forward throws at 68k. It is not a monotone skill curve. The late V49 samples also vary appreciably across batches.

Facing away changes strategies sharply. Charged up-smash during the hold is rare for both lineages; throws are common. Do not generalize the toward-facing advantage to all orientations or held-opponent situations.

Sources: [V55 history](v55_hold_dynamics_2026_10_06.md), [V49 progression](v49_hold_dynamics_2026_10_06.md), and their corresponding artifact directories listed below.

## 5. Important differences between the historical training regimes

These are confounds and candidate mechanisms, not an identified causal explanation.

### Exposure and loss weighting

Early main-phase V49 has 2,304 environments, including 1,152 combo lanes, of which 576 have a frozen defender. Early V55 has 2,624 environments, including 640 combo lanes, of which only 128 have a frozen defender. V55 added other scenario types, including edgeguards, and changed the self/frozen mix.

The pinned early implementations weighted group mean losses by environment fraction. V49 therefore had 50% total-combo / 25% frozen-combo nominal objective share versus V55's 24.39% / 4.88%. V49 had 4.5× as many frozen-combo lanes and 5.125× their nominal objective weight, despite a smaller trained-player batch (6,336 versus 7,488 perspectives).

By approximately 35.6k, early-allocation V55 would accumulate the frozen-combo frame budget V49 had by 8k; nevertheless V55's 40k fixed probe has no charges. Equal cumulative raw exposure is not equal state coverage or equal interleaving with competing gradients.

The current A–E screening runs use equal eligible-player-frame weighting, not that old group weighting. Their 50% combo environment allocation yields nominally 38.46% combo learning rows and 15.38% frozen-combo rows. Do not call the new curriculum an exact restoration of V49's objective weighting.

### Actual update size, not just nominal LR

V49 and original V55 both use nominal LR 1e-5, 80-frame unrolls, one PPO epoch, PPO clip .01, actor-KL penalty .3 and policy-gradient coefficient 3. Advantages are not standardized in the inspected learner.

Measured post-update KL on each run's own visited states is about 1.62× larger in V55 at updates 2,751–3,000, and 1.75× at 7,751–8,000. Teacher KL is also higher. This motivates investigating conservative updates, but those are not common-state policy divergences and do not isolate the cause. Neither entropy nor teacher KL is a skill or strength metric.

Reward scale, advantage scale, critic adaptation and scenario weighting can change policy-gradient pressure relative to a fixed teacher penalty. Matching scalar LR/KL settings does not necessarily match realized movement.

### Teacher regularization and histories

The inspected learner penalizes KL(policy || teacher); the teacher is unrolled on actor trajectories and actor-provided controller prefixes. Reverse-teacher-KL and entropy coefficients were zero in these configurations. Both V49 and V55 use this direction, so the direction alone does not explain their difference.

A KL(policy || teacher) penalty does not strongly protect every low-probability teacher option from disappearing. More importantly, a teacher penalty applied on actor-visited histories cannot directly protect coordinated histories the actor ceases to visit. In the autoregressive controller head, enabling the existing component-wise reverse term would still condition on actor prefixes; it is not automatically exact joint teacher-to-policy KL averaged over teacher prefixes.

Do not interpret sampled conditional A-button logits as a marginal probability of a counterfactual up-smash. Candidate action probabilities require the candidate autoregressive prefix, and recurrent comparisons require replaying the appropriate observation/action history with each model's own hidden state. Requested actions and executed inputs are distinct because of delay/nerfs.

V55's base teacher coefficient remained .01 through update 23,999, then changed to .005, .0025, .001 and .0005 at documented later points. The strategy change starts before the first cut; forward throws become universal in the tested samples before several later cuts. V55's original Fox multiplier was 2 and Marth's .5. The A–E screen changes Marth to 1 and holds all selected multipliers fixed. A simplistic “KL was lowered and the skill vanished” account is unsupported.

### Rewards, discount and practice boundaries

Early V49 combines dense damage/approach/stock rewards with a four-second reward half-life. Its direct lone-defender KO reward is +1 per attacker and its damage coefficient is .01. Early V49 also zeroed continuation at combo drops, a historical behavior later repaired. That made failing to finish the current practice attempt much more consequential.

V55 uses terminal match win/loss ±5, gamma one, and ordinary critic continuation at artificial practice cuts. Escaping the combo can leave a 2v1 that is still highly favorable. The policy may therefore receive nearly the same eventual-win value after dropping the immediate punish. That can be an objective distinction, not necessarily a bad critic.

Gamma one removes explicit reward timing preference; it does not remove finite-unroll bootstrap dependence or solve sparse temporal credit assignment. Conversely, copying V49's four-second half-life into a terminal-only full-match objective would heavily discount distant wins. The user selected a much gentler 120-second comparison.

The historical zero-continuation behavior is explanatory evidence, **not an endorsed fix to restore**.

## 6. The A–D screening experiments

All start from the original V55 imitation actor and its repaired gamma-one critic, not from a mature V49/V55 actor or from one another. Both optimizers start fresh. The critic seed records 11,000 prior value updates, including 2,736 repair updates; inspect provenance before treating all preparation as a clean homogeneous run.

Common setup:

- 2,304 native environments × 80 frames: 576 self-combo, 576 frozen-defender combo, 1,152 doubles.
- 7,488 trained perspectives in three microbatches of 2,496, plus 576 frozen-teacher inference rows.
- Combo has one stock; normal doubles has four. Five stages, excluding Fountain of Dreams.
- Equal eligible-player-frame weighting. No new mode reweighting.
- Fixed base teacher KL .01; Fox 2×, Falco/Falcon/Marth/Sheik 1×, Puff/Peach/Yoshi .5×.
- Pure terminal ±5 reward, no damage/approach/stock shaping, correct artificial-cut continuation.
- Same seed and unchanged PPO/controller settings. One training seed per condition.

| Run | Actor LR | Critic LR | Half-life | Status |
|---|---:|---:|---|---|
| A | 1e-5 | 1e-5 | Infinite / gamma one | Completed 3k |
| B | 5e-6 | 1e-5 | Infinite / gamma one | Completed 3k |
| C | 1e-5 | 1e-5 | 120 s | Completed 3k |
| D | 5e-6 | 1e-5 | 120 s | Stopped for E at preserved 1,472 updates |

C/D did not receive a separate discount-specific warmup before their joint runs. E does receive additional calibration. B ran on a temporary Vast machine; its artifacts were verified and the rental was destroyed. Do not try to reuse its old connection details.

### Online outcomes

Final 2,500–3,000 windows: A combo KO conversion 17.07%, B 15.06%, C 19.28%. A's combo-hold charge rate is 3.57%, B's 5.06%, C's 4.19%. These pool event counts; they are not averages of interval percentages.

At matched 1,500–2,000 updates, C's combo KO rate is 17.91%, versus A 15.09% and B 13.86%, with gains against both frozen and learning defenders. Reduced actor LR appears to retain more online charging, but the discount arm improves broader KO conversion more strongly in this screen.

C has a pronounced early charge transient: combo-hold charging goes from 5.13% in updates 0–100 to 9.07% at 250–500, then 3.48% at 1,500–2,000 and 4.19% at 2,500–3,000. The Marth subset peaks at 11.95% at 250–500. Holds lengthen and throws decline during the peak. Critic loss and near-terminal forecast errors do not show a catastrophic failure that explains the later decline; terminal errors improve as charging falls.

This motivated a critic-adaptation hypothesis, but we have not measured conditional advantages on matched charge/throw/escape histories. C's exact 250/500 checkpoints were not retained, so we cannot retroactively run the fixed fixture on the peak.

### Fixed holds do not validate the desired skill in A–D

New toward-facing results, n=32 each:

| Checkpoint | Charge initiated during hold | Any Marth throw | KO |
|---|---:|---:|---:|
| A 1k | 2 | 1 | 2 |
| A 3k | 0 | 2 | 1 |
| B 1k | 8 | 3 | 1 |
| B 3k | 2 | 3 | 2 |
| C 1k | 6 | 0 | 4 |
| C 2k | 3 | 0 | 2 |
| C 3k | 2 | 1 | 1 |
| D 862 | 6 | 0 | 5 |

All 512 new attempts across both facings replay exactly, have finite logits, unchanged checkpoint hashes and no cap endings. Historical initial/V49 controls were reused. Every new away-facing initial-hold charge count is 0/32.

These early runs still commonly initiate ordinary up-smash and generally retain the hold, but rarely charge in the fixed target position. This is different from mature V55's nearly universal early forward throw. B's online charge advantage does not establish acquisition of the desired punish. D was an early sample, not a proven winner or a completed 3k comparison.

The user explicitly selected **C**, not D, as the basis for E. Do not quietly substitute the smaller actor LR because D looked promising in a small probe.

## 7. Current experiment E

E asks whether direct finishing credit in combo practice, on top of C's mild timing preference, helps learn useful conversion. It retains C's actor/critic LR 1e-5, 120-second half-life, curriculum, weighting, KL and original actor initialization.

New pieces:

1. Immediate +1 credit per attacker for a lone-defender KO in combo scenarios, with corresponding team stock arithmetic for other deaths.
2. A critic-only context-dependent bonus head so the critic can represent practice rewards that are absent from ordinary doubles.
3. A bounded critic-only adjustment before fresh step-zero joint RL.

These are a package. E versus C does not isolate the KO reward from critic architecture and calibration changes.

### Exact boundary intent

The user's instruction is that **all artificial practice endings retain ordinary continuation**, including escape, timeout and pending top KO. Immediate KO credit is paid when the native KO event is detected, even if the full game has not resolved. Only an actual resolved game terminal removes ordinary bootstrap continuation and pays terminal ±5, regardless of blast direction.

A practice reset is not a game defeat. A pending top KO is not automatically an already resolved terminal. “KO event,” “combo attempt ending,” “actual game terminal” and “reset/new scenario” must remain distinct.

Full doubles still has the terminal objective without the combo-specific KO bonus. `stock_scale=2` is the combo override required by existing team-size normalization to obtain the intended +1 per attacker; it does not mean the reward is +2.

### Critic representation and targets

The ordinary critic is extended with a zero-initialized linear bonus correction (769 new parameters) over its existing features. The actor architecture/inputs are unchanged. The scenario-derived context mask is active during combo practice and clears at artificial cuts and actual terminals; a fresh combo attempt can activate it again.

Conceptually:

`V_total(s, context) = V_ordinary(s) + mask(context) * V_bonus(s)`

Rewards are split by computing native total rewards and ordinary rewards with the combo overrides removed, then taking their difference. The ordinary and bonus components have separate return targets and squared-error losses. The actor uses the sum of their advantages.

At an artificial cut, the bonus continuation is zero but ordinary continuation remains. Incoming KO credit is retained. At a true terminal, both continuations are zero and immediate terminal/KO rewards remain additive.

Separate losses prevent bonus prediction error from directly training the ordinary output head. They do not mathematically eliminate interference through the shared critic representation; that remains a reasonable topic for scrutiny. This change uses a single recurrent critic unroll.

Relevant implementation: `slippi_ai/jax/value_function.py`, `slippi_ai/jax/rl/learner.py`, `slippi_ai/jax/rl/run_lib.py`, `slippi_ai/jax/train_lib.py`, `slippi_ai/evaluators.py`, and `tests/combo_value_context_test.py`. There were 43 passing relevant tests, including zero-head preservation, save/restore, masks, reward arithmetic, terminal/cut handling and direct gradient isolation.

### Calibration: a rejected pass and the accepted one

The first 256-update frozen-actor pass used one squared error on the summed value. We rejected it: bonus errors could raise the ordinary head, and a fixed pending-KO cut's ordinary value rose from 5.156 to 5.633 even though ordinary terminal reward magnitude is five. The complete source and artifacts are archived under `calibration_combined_loss/`. Those weights are **not** in E's lineage.

After separating targets, we restarted from the same original zero-bonus-head seed. The accepted phase has 256 critic updates at LR 1e-5 and zero actor updates. Actor/teacher hashes remained exact and state stayed finite. No accelerated head-only fit was performed.

Near-terminal pre-update forecasts, comparing the first and final 32-update windows:

| Quantity | First window | Final window |
|---|---:|---:|
| Attacker forecast count | 1,560 | 2,306 |
| Attacker MSE | 1.366 | .549 |
| Attacker bias | -1.093 | -.624 |
| Defender forecast count | 401 | 560 |
| Defender MSE | 1.512 | .861 |
| Defender bias | +1.105 | +.783 |

Thus it still underpredicts positive returns and the magnitude of negative returns near resolved KOs. This was accepted as an initial adjustment, not full convergence.

The fixed first-rollout holdout contains 384 stratified perspectives and is excluded from updates. It has **zero actual terminal cases** in that short batch. Its total bootstrapped prediction MSE worsened from .1852 to .2402 in self-combo and .2814 to .3307 in frozen combo, while doubles improved from .001649 to .001052. These are consistency checks with moving bootstrap targets, not ground-truth return calibration. At update 128, the sampled pending-KO ordinary cut value was 4.945, rather than the rejected phase's inflated value.

The online completed-return logger provides separate empirical evidence, but artificial escapes are censored. Improved terminal calibration does not establish correct values or advantages at the crucial escape/hold/throw branch points. This is one of the biggest unresolved limitations.

### Live state as of this handoff

E started October 6 at 21:54 UTC. The seed contains only original actor and accepted calibrated critic weights, with fresh Adam moments/counters and joint step zero. The first 16 joint updates passed full-state verification. A read-only check around 22:44 UTC found **622 successful actor and critic updates**, retained **250/500 checkpoints**, and a latest full-state checkpoint verification at 500 with finite state, unchanged teacher and correct discount. This is a snapshot, not an assertion of the current counter whenever you read this.

W&B: E joint run (W&B `x0su9kdq`). Corrected calibration: `vntxnsoi`. Rejected calibration: `tetvd516`.

Server experiment:

`/mnt/nvme-data/slippi-ai/experiments/jax/rl/rl_team_combo_E_2304x80_20261006`

Task artifacts on each host are under `reports/triage/team_combo_e_20261006/`. The running source is the task directory's `source/`. Local `run_snapshot/` and `run_status.json` initially describe the first 16 updates and may lag; distinguish them from live server metrics. The 622-update observation above came from a fresh server read.

Attach: `ssh -t training-host 'tmux attach -t team-combo-e'`.

Log: `/mnt/nvme-data/slippi-ai/reports/triage/team_combo_e_20261006/production.log`.

The run stops at **3,000 successful policy updates**, retaining 250/500 and 1k/2k/3k checkpoints. The existing “Monitor combo KO reward E” heartbeat checks every 90 minutes, compares metrics, evaluates only new E fixed-hold checkpoints and pauses after completion/final comparison. Its automation ID is `start-c-after-a-completes` despite the old name embedded in that ID. Do not create a second monitor.

At this handoff, E's new fixed-hold probes have not been reported. The scheduled helper is `reports/triage/team_combo_e_20261006/probe.py`; its existence is not proof its future evaluations passed. The side research agent should leave those evaluations to the primary workflow.

## 8. How we judge progress

The headline training metric is **`combo_practice.all.ko_rate`**, pooling KO counts and completed-attempt counts across self/frozen defenders. Added damage is a companion, interpreted with starting-percent bands and outcome slices. Self-play results can change because the defender changes; the frozen-defender split is especially useful.

The fixed Marth-hold diagnostic checks a specific conditional skill that aggregate metrics can miss. Report actual KO outcomes alongside charge occurrence, first attack, hold duration and throw behavior. Do not replace the user's metric priority with global charge frequency.

Full-game strength, positioning, mixed teammates and transfer into ordinary doubles remain important. The current short screening panel is not a complete strength/coordination evaluation. Neither 3k failures nor zero observed successes prove permanent inability to learn. Large within-run event counts do not substitute for independent training seeds.

When comparing logs, pool counts, align windows by actual successful updates, account for runtime overrides, and distinguish interval/cumulative metrics. Raw critic losses across different rewards/discounts are not directly comparable calibration scores.

## 9. Open questions worth researching

These are leads, not established answers or a mandatory implementation agenda. Explore adjacent ideas if they offer a better explanation or a cheaper test.

1. **Coordination discovery and learning dynamics.** When multiple compatible actions must occur, can early gradients reinforce individually adequate shortcuts and suppress the joint sequence before its value is learned? How do shared parameters, simultaneous teammate adaptation, nonstationarity and exploration interact? Relevant analogies may include cooperative multi-agent learning, relative overgeneralization, stochastic coordination games and equilibrium selection. Map any theory to our actual shared-policy/recurrent setting rather than importing labels loosely.
2. **Objective preference versus estimation error.** Under terminal-only winning reward with favorable escape continuation, should the policy prefer the faster coordinated punish at all? How much does H120 distinguish a several-second improvement? Could a perfectly calibrated critic still favor or be indifferent to the observed shortcut? Distinguish this from a critic failing to learn a better route.
3. **Finite-unroll credit and boundary semantics.** How do sparse terminal outcomes, truncated recurrent rollouts, practice resets, correct continuation and scenario-specific rewards affect credit for waiting/charging/approach? Is there relevant theory or practical guidance on continuing tasks sampled through practice episodes? What diagnostic would separate bootstrap bias from intended objective behavior without restoring zero-bootstrap bugs?
4. **Critic adaptation versus policy timescales.** Could the C charge spike and subsequent decline reflect a moving value landscape rather than ordinary loss of exploration? What evidence would distinguish this from critic convergence toward the true objective, shared-representation interference, or changing state distribution? Consider delayed actor updates, two-timescale methods, auxiliary heads and calibration methods, but identify what would be isolated by each experiment.
5. **Actual PPO movement and regularization balance.** With unstandardized advantages, different reward/return scales and a separately weighted teacher penalty, what should be matched when comparing “conservative” updates? Nominal LR, update KL, gradient norms, objective ratios or some combination? How can this be measured on common trajectories?
6. **Coverage and retention of useful sequences.** What does actor-state teacher KL protect, and what does it miss once useful histories disappear? Compare forward/reverse KL carefully, sequence imitation, teacher-prefix coverage, on-policy distillation and replay. The user previously discussed specialist combo teachers, but deferred complex distillation interventions in favor of understanding simpler dynamics. Research is welcome; implementation is not preselected.
7. **Practice curriculum and transfer.** How do frozen versus learning defenders, loss weighting, useful-state visitation and full-doubles interference change acquisition? Would matching effective objective exposure differ from matching lane count? What are the risks of learning long isolated punishes that fail under second-opponent pressure?
8. **Behavioral causality and evaluation.** Would mixed V49/V55 teammate roles, holding one role fixed, short forced prefixes, or matched-history action/value scoring reveal whether the bottleneck is opportunity, conditional choice, timing or credit? Separate natural successes from assisted ones. Which minimal test has the highest information value?
9. **Broader team-play analogues.** The Sheik handoff observation may involve the same coordination/credit problem or a different objective/representation issue. Research how agents learn to relinquish locally rewarding control to a teammate, including opportunity cost, waiting, complementary roles and temporally extended actions. Avoid assuming the Fox result generalizes before measuring.

A useful research result need not be a new algorithm. A clear argument that our objective predicts the observed behavior, an overlooked confound, a better measurement, or a small falsifiable comparison could be more valuable.

## 10. Previous proposals and what they do not authorize

The user asked about a team-combo specialist producing trajectories for distillation alongside normal PPO. Prior discussion distinguished teacher-generated demonstrations from student-state kickstarting/on-policy distillation and from a particular “OPSD” privileged-context self-distillation setup. A sequence replay or specialist auxiliary objective was proposed, but **not implemented**. The user then preferred investigating existing curriculum/update dynamics first.

The earlier V55 report's recommendation to prioritize fixed-history option retention is therefore historical advice, not the current selected next action. Do not treat an old recommendation as user approval or as a conclusion that simpler methods failed conclusively.

No common-trajectory critic/advantage comparison, mixed-role causal probe, broad distance/percent sweep, specialist training or teacher-sequence retention branch has been completed in this investigation. Those can be proposed, with costs and discriminating predictions.

## 11. Suggested research deliverable

Write a standalone memo with:

- A small set of plausible mechanisms ranked by relevance to the actual observations, with contradictions and uncertainty included.
- Primary sources supporting each mechanism or method. Distinguish theoretical results, empirical analogies and your own inference; verify what a cited paper actually claims.
- A mapping from each idea to our rewards, histories, teammate interaction, teacher regularization and practical simulator setting.
- Two or three low-cost discriminating tests: what is held fixed, what changes, what outcomes would support/refute the explanation, and what logs or artifacts are needed.
- Any promising intervention, its failure modes and transfer risks, and why it is preferable to simpler controls.
- Explicit limitations. In particular, do not claim critic causation from aggregate loss, option extinction from sampled logits, or reliable skill acquisition from charge frequency alone.

A broad exploratory section is welcome, but keep actionable conclusions separate from interesting tangents. The desired result is useful new understanding, not an exhaustive generic RL reading list.

## 12. Evidence and navigation map

Paths below are relative to the local repository unless shown absolute. These reports and their raw artifacts are preferable to reconstructing results from conversational summaries.

### Read first

1. [October 6 experiment record](../experiment_history/2026-10-06.md): chronological decisions, user corrections, proposed versus executed work, A–E sequence.
2. [V55 fixed-hold history](v55_hold_dynamics_2026_10_06.md): progression, KL timeline and conditional-logit caveats.
3. [V49 progression and early dynamics](v49_hold_dynamics_2026_10_06.md): age-matched comparison, exposure, actual update size and historical reward/continuation differences.
4. [A–D fixed-hold results](team_combo_fixed_hold_2026_10_06.md): completed controlled checkpoint probe and interpretation.
5. [E protocol and calibration](team_combo_e_2026_10_06.md): exact current implementation, calibration limits and launch evidence.
6. [A protocol](team_combo_a_2026_10_06.md) and [B protocol/archive](team_combo_b_2026_10_06.md): configuration and execution provenance; their early running-status text is historical.

### Artifact directories

| Directory | Contents/use |
|---|---|
| `reports/triage/v55_hold_punish_20261006/` | Original two-fixture mature V49/V55 comparison, settings and raw traces |
| `reports/triage/v55_hold_dynamics_20261006/` | V55 checkpoint plans, 960 attempts, behavior, sampled logits, replay verification and plots |
| `reports/triage/v49_hold_dynamics_20261006/` | 1,344 V49 progression/follow-up attempts, early exposure/update metrics, combined tables and plots |
| `reports/triage/team_combo_findings_20261006/` | A/B/C online summaries, analysis/plot scripts, C spike comparison and retained metrics; check extract endpoints before calling a snapshot final |
| `reports/triage/team_combo_fixed_hold_20261006/` | A–D 512-attempt probe, exact fixture plan, immutable checkpoint metadata, behavior and replay proof |
| `reports/triage/team_combo_a_20261006/` | A config, initial provenance, launch and preservation records |
| `reports/triage/team_combo_b_vast_20261006/archive/` | B verified complete archive; neighboring cleanup records confirm rental deletion |
| `reports/triage/team_combo_c_20261006/` | C config and handoff records |
| `reports/triage/team_combo_d_20261006/` | D config and startup records; final stopped-state evidence is also in E's directory |
| `reports/triage/team_combo_e_20261006/` | E source/config, accepted/rejected calibration evidence, seed provenance, startup snapshot, probe helper and current monitoring artifacts |

High-value E files: `prepared_context.json`, `prepared.json`, `calibration_acceptance.json`, `calibration_assessment_0000.json`, `calibration_assessment_0256.json`, `calibration_boundary_audit.json`, `calibration_snapshot/return_calibration.jsonl`, `local_validation.json`, `run_status.json`, `d_stopped.json`, `config.json`, `runtime_controls.json`, `probe.py`. The server additionally contains the active experiment and full calibration checkpoints. Retain distinctions between the accepted `calibration/` lineage and `calibration_combined_loss/`.

### Code/docs entry points

- `slippi_ai/jax/rl/learner.py`: PPO, KL direction, teacher unroll, reward preparation, independent actor/value LR and value updates.
- `slippi_ai/jax/value_function.py`: recurrent value predictions, return construction, ordinary/bonus targets and masks.
- `slippi_ai/jax/rl/run_lib.py`: scenario wiring, runtime controls, logging, checkpoint behavior.
- `slippi_ai/jax/train_lib.py`: optional critic model configuration.
- `slippi_ai/evaluators.py`: trajectory fields and batch dimensions.
- `slippi_ai/sim_env/`: native environment/scenario layout and policy-row mappings; final reward arithmetic belongs in the native simulator kernel.
- [Scenario configuration](../sim_scenarios.md) and [outcome/continuation semantics](../scenario_outcomes.md).
- `tests/combo_value_context_test.py`: focused current-context/bonus behavior and gradient tests.
- Historical V49/V55 pinned `source/` directories referenced by their research reports: use these for historical-code claims.

The repository reports contain additional provenance and audit detail if a particular hypothesis needs it. Prefer narrow reads and existing summaries over dumping full metrics or loading large checkpoints. Do not expose credentials, user tokens or unrelated private data in research notes.

## Update: F authorized after this brief was written

The user has authorized [F, a full-state E3k→9k continuation](team_combo_f_2026_10_06.md),
with KL .01 through6k and .005 starting6,001. It is queued on training-host behind
E. While the user is away, no additional intensive workloads on either local
or server machines during training: use metrics only. Deferred hold probes
will run on freed training-host after F. Another agent is preparing a macro
evaluator; E/F and historical checkpoints remain available for that later
assessment. This update supersedes the original brief's E-only next-step scope.

## Completion update — October 7 09:35 UTC

F has completed9k, and every planned E/F hold checkpoint is now assessed.
The final online window reaches25.01% combo KO and19.49 added damage.
Toward fixed-hold charges/KOs rise to21/12 at6k and23/9 at7k, then end
14/11 at9k (all /32). F9k charges anywhere in26/32 attempts;12 attempts
charge only after the initial hold ends, so the lower hold-specific metric
reflects timing as well as action frequency. No causal KL claim or general
macro-strength conclusion follows. See [the final F report](team_combo_f_2026_10_06.md)
and `reports/triage/team_combo_f_20261006/checkpoint_inventory.json` for all
retained checkpoints, exact replay proofs and the complete history.
