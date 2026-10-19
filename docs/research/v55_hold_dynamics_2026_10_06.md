# V55 checkpoint history: holding useful options until coordination can improve

Completed October 6, 2026 UTC. User question: did V55 retain the base actor's useful choices long enough to learn V49-like held-victim punishes, and how does this relate to KL reductions? This follows the two-fixture V49/V55 probe; it does not assume V55 once mastered this skill.

## Result

The initial actor already tries up-smash often (22/32 first attacks) and sometimes charges during Marth's initial hold (4/32), but gets **zero KOs** in the toward-facing fixture. Early V55 retains rare charging without developing reliable conversion. Later it increasingly chooses one pummel, forward throw and Fox back-air/up-tilt. V49 has a different mature solution: first up-smash 32/32, charging during the initial hold 30/32, no voluntary Marth throw, 23/32 KOs.

This supports the user's distinction between retaining useful ingredients and having learned a reliable coordinated skill. It establishes a change in the policy pair's sampled behavior; it does not measure Fox's action probabilities under identical recurrent histories or isolate whose policy changes initiate the shift.

## Protocol and validation

Actual initial V55 actor, 13 V55 checkpoints, and V49 72k; 32 repetitions per checkpoint for each of the original two FD fixtures, 960 total. Peach starts held by Marth at 60%, Fox at the same moderate distance, Marth faces toward or away from Fox. The immutable snapshots, frozen v21 Peach, controller execution nerfs, names, 21-frame delay and neutral startup are identical to the previous probe. All checkpoint policies were finite; hashes remained unchanged. Every requested-to-executed controller trace and native observation in all 960 attempts replayed exactly. No attempt reached the 900-frame cap; the last ended at 471 frames. A first loading attempt exceeded memory and was interrupted without scored results. The corrected run batched seven V55 checkpoints per GPU with V49/defender separately on GPU0, one process and all attempts concurrent. CPU stacking preserves float32 parameters; inference remains float16. The final run took 106.63 seconds including loading and output, with 53.74 seconds to finish simulation/inference (including first-call compilation), no Discord gating on this workstation.

Checkpoint labels are the retained filename ages. The 1.5k file has 1,508 optimizer updates; the V49 72k file has 72,008. These counters and full hashes are retained in plan.json. Other selected V55 optimizer counters equal their labels. Different policy batching changes sampling streams; the prior 64-trial late-checkpoint study and this 32-trial history study are separate samples, not paired attempts.

## Facing toward Fox

| Checkpoint | Base KL | Fox first attack up-smash | Charged up-smash started during hold | Marth forward throw | KO |
|---|---:|---:|---:|---:|---:|
| Initial actor | — | 22/32 | 4/32 | 3/32 | 0/32 |
| V55 1.5k | 0.01 | 19/32 | 5/32 | 2/32 | 2/32 |
| V55 3k | 0.01 | 14/32 | 4/32 | 0/32 | 2/32 |
| V55 8k | 0.01 | 10/32 | 2/32 | 9/32 | 3/32 |
| V55 16k | 0.01 | 10/32 | 2/32 | 17/32 | 6/32 |
| V55 23k | 0.01 | 15/32 | 2/32 | 15/32 | 1/32 |
| V55 26k | 0.005 | 13/32 | 3/32 | 28/32 | 2/32 |
| V55 40k | 0.005 | 8/32 | 0/32 | 24/32 | 3/32 |
| V55 42k | 0.0025 | 9/32 | 1/32 | 23/32 | 3/32 |
| V55 50k | 0.0025 | 2/32 | 0/32 | 32/32 | 6/32 |
| V55 54k | 0.0025 | 5/32 | 0/32 | 32/32 | 3/32 |
| V55 56k | 0.001 | 0/32 | 0/32 | 32/32 | 7/32 |
| V55 70k | 0.001 | 1/32 | 0/32 | 32/32 | 7/32 |
| V55 74k | 0.0005 | 3/32 | 0/32 | 32/32 | 8/32 |
| V49 72k | .001 (different training) | 32/32 | 30/32 | 0/32 | 23/32 |

“First attack” includes an attack initiated after the initial hold. Charging is at least two stationary up-smash animation frames with A held and no hitlag. It is an action occurrence, not proof of a well-positioned attack or a hit on the held victim. Only 2/32 V49 up-smashes actually hit before/on initial hold exit in this sweep; many successful hits follow grab break. The initial actor has seven initial-hold up-smash hits but no KOs. We must not equate the charged-up-smash count with coordinated on-hold kills.

Marth's median initial hold is 61.5 frames at initialization, 82 at 1.5k, 76 at 3k, 64.5 at 16k, 53 at 26k, and 51 at 74k. V49 is 84.5 frames. The late V55 opening is one pummel followed by forward throw in all 32 attempts at every tested checkpoint from 50k onward. At 16k, 17/32 already forward-throw while base KL remains .01.

## Facing away

The initial actor has one charge started during the hold, three charged up-smashes anywhere in the attempt, and zero KOs. It initially mixes no throw (15), down (10), forward (5), back (1), and up (1). By 1.5k, down throw accounts for 28/32; by 3k, 32/32. Down throw remains dominant through 50k. From 56k, back throw becomes common (19/32 at 56k, 17/32 at 70k and 74k). Initial-hold charges are zero at every tested RL checkpoint and in the V49 reference. V55 away-facing KO counts rise from 0 initially to 14/32 at 74k; V49 gets 8/32 in this new small sample. The earlier 64-trial study had 15/64 versus 21/64, so these small samples do not establish an away-facing ranking. Facing changes the strategies sharply; the strong toward-facing advantage should not be generalized to every hold.

## Relationship to KL

Verified base coefficients: .01 through update 23,999; .005 from 24,000; .0025 from 40,181; .001 from 54,214; .0005 from 71,001. Fox's multiplier is 2, Marth's .5, so .01 base means Fox .02 and Marth .005. The penalty is not equally strong for both pieces of the interaction.

- A substantial shift toward forward throw is already present at 16k/23k, before any KL cut. Away-facing throw choices narrow by 1.5k/3k.
- The first post-cut 26k sample still has 3/32 initial-hold charges versus 2/32 at 23k; there is no measured immediate charge cliff at the first cut.
- Charges become very rare by 40k, which is **before** the second cut at 40,181. Forward throw reaches 32/32 at 50k, before both the sample-weighting transition at 51,246 and the cut at 54,214.
- Later cuts therefore did not start the opening-strategy change. Earlier KL relaxation could still have accelerated consolidation; chronology does not isolate that effect. The high original KL did not prevent the earlier change.

## Mechanism supported by code; causal hypotheses remain separate

The learner explicitly computes KL(policy || teacher), with reverse-teacher-KL and entropy weights zero in the inspected configurations (`slippi_ai/jax/rl/learner.py`, `_compute_kl`, `_unroll_teacher`, and `ppo_loss`). Teacher logits use actor trajectories and actor-supplied controller prefixes through `Policy.unroll` / the autoregressive head. Both V49 and V55 use this direction, so direction alone cannot explain their difference.

This regularizer rewards closeness but does not specifically protect every teacher-supported option. For a simplified binary useful option with teacher probability .10, driving the policy probability toward zero leaves KL(policy || teacher) approaching only log(1/.9) ≈ .105 nats. Conversely, KL(teacher || policy) keeps penalizing suppression of teacher mass. This is a mathematical illustration, not a measured option probability here. In the implemented autoregressive head, simply enabling the component-wise reverse term still conditions on actor prefixes; it is not exact joint teacher-to-policy KL averaged over teacher prefixes.

Reduced combo allocation also changes a shared policy's relative gradient contributions; it does not merely stretch an otherwise identical learning trajectory in time. Other scenario updates continue shaping the same weights. As holding becomes less common and throws come earlier, the training policy visits fewer extended-hold histories, and Fox receives fewer chances to practice and reinforce a well-timed response. Both teammates must produce compatible actions for the rewarding sequence to occur. This feedback mechanism fits the chronology, but we have not attributed individual gradients or run a controlled training intervention.

V55's pure terminal ±5 reward / gamma-one setup differs from V49's dense damage/approach/stock reward and four-second half-life. Gamma one avoids reward discounting; it does not make sparse sequence credit immediately accurate. The critic bootstraps finite 80-frame unrolls and artificial practice cuts (`slippi_ai/jax/value_function.py`, `combat_returns` and `ValueFunction.loss`), so partial unsuccessful coordination depends on estimated continuation value. This is another plausible mechanism, not a finding that the current critic undervalues charged up-smash. No common-trajectory critic comparison has been performed in this sweep.

Current configuration shares previously verified: V55 combo 24.39% of environments, frozen-defender combo 4.88% overall; V49 combo 50%, frozen-defender combo 25% overall. These are environment shares, not lifetime state exposure or effective gradient shares. The 51,246 weighting change and doubled batch are additional late confounds.

## Recommended next experiment, not launched

Prioritize explicit **option retention on fixed histories** over another blind KL schedule adjustment. Use a small, fixed replay set of original human/teacher sequences, with relevant doubles interactions represented, and teacher-to-policy distillation on teacher action prefixes (or ordinary teacher/human action likelihood). Recurrent sequences matter: an isolated controller choice does not preserve holding, moving and attacking as a compatible sequence. This gives retention a training signal even after the actor stops visiting those histories.

A controlled branch from the original/early actor should keep reward, curriculum, learning rate and the existing KL schedule matched to a control; vary the retention objective alone. Measure (1) held-out teacher-sequence likelihood and useful action probabilities on common histories, (2) these rollout behaviors and actual KO conversion, and (3) full-game strength. Preserving randomness or primitive frequency is not sufficient; successful coordinated conversions must eventually increase. This is a proposed causal test, not a proven fix. Turning on the existing reverse-KL flag is a smaller partial test, but leaves the history/prefix-coverage limitation unresolved.

The most informative remaining diagnostic is to score matched hold/charge and throw histories across checkpoints and inspect the corresponding V55 advantages/critic continuation estimates. That separates reduced opportunity from changed conditional action preference and weak credit. It is not necessary to reinterpret this sweep as a regression of a previously mastered skill.

## Artifacts

All machine-local artifacts are under `reports/triage/v55_hold_dynamics_20261006/`: `plan.json`, `prepare.log`, `rollout.py`, `run.sh`, `rollouts.log`, `verify.py`, `verify.log`, `analyze.py`, `behavior.json`, `plot.py`, `table.txt`, `checkpoint_dynamics.png` / `.svg`, and `rollouts/` with raw observations, actions, sampled logits and replay verification. Failed loading evidence remains `failed_load1.log` / `failed_load1/`. Completed tmux session exited automatically. No training settings changed.
