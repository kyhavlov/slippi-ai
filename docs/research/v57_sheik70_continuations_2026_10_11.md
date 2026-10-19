# Sheik70/80 after 20k: V57 KL continuations — October 11, 2026

The existing continuations show different charging trends at Sheik70. Fixed base KL .01 preserves frequent initial-hold charging through 22k. Immediately halving it to .005 loses much of that behavior by 22k. Gradual annealing preserves it at 22k but loses much of it by 26k. Whole-attempt KO counts at 70% change substantially less than charging counts. These are checkpoint behavior comparisons in one fixture, not a general strength ranking or proof of the original pre-20k regression's cause.

## Matched results

Each cell has 64 trials. Charging means at least two native up-smash charging frames during Marth's initial hold. KOs count over the full attempt until normal native combo closure.

| Checkpoint | 70% initial charges | 70% KOs | 80% initial charges | 80% KOs |
| --- | ---: | ---: | ---: | ---: |
| Original 10k | 47/64 | 27/64 | 47/64 | 38/64 |
| Common 20k | 48/64 | 26/64 | 22/64 | 16/64 |
| Fixed KL, 21k | 45/64 | 20/64 | 8/64 | 7/64 |
| Fixed KL, 22k | 53/64 | 23/64 | 22/64 | 18/64 |
| Halved KL, 21k | 46/64 | 31/64 | 31/64 | 28/64 |
| Halved KL, 22k | 21/64 | 22/64 | 12/64 | 12/64 |
| Gradual anneal, 22k | 55/64 | 27/64 | 27/64 | 27/64 |
| Gradual anneal, 26k | 26/64 | 24/64 | 23/64 | 22/64 |

At 70%, the common 20k checkpoint charges 48/64 (75.0%). Fixed KL remains 45/64 at 21k and 53/64 (82.8%) at 22k. Half KL goes 46/64→21/64 (32.8%). Gradual annealing gives 55/64 at 22k, then 26/64 (40.6%) at 26k. The 22k fixed-versus-half difference is 50 percentage points; its paired-trial bootstrap interval is reported below. There is no matched 26k fixed-KL checkpoint in this selected set, so the data do not establish indefinite preservation.

At 80%, the large 10k→20k decline is reproduced (47→22 charges). Fixed KL dips at 21k and returns to 22 at 22k; it does not recover the 10k level. Half KL goes 31→12, and the annealed checkpoints give 27 and 23. Thus the strong 70/80 dependence persists, while the reduced-KL continuations eventually lose charging at 70% too.

KO rates at 70% remain 26/64 at 20k, 23/64 for fixed22k, 22/64 for half22k and 24/64 for anneal26k. None of these differences versus 20k has a paired-trial 95% interval excluding zero. The decline in charging is much clearer than a decline in KO frequency. There are some KOs without a charged Fox up-smash (1 at 20k versus 7 at half22k and 3 at anneal26k); these counts do not identify which alternative action caused each KO.

## Any charging during the attempt

This includes charges after the initial hold ends.

| Checkpoint | 70% any charge | 80% any charge |
| --- | ---: | ---: |
| Original 10k | 51/64 | 47/64 |
| Common 20k | 51/64 | 22/64 |
| Fixed KL, 21k | 46/64 | 8/64 |
| Fixed KL, 22k | 55/64 | 22/64 |
| Halved KL, 21k | 47/64 | 31/64 |
| Halved KL, 22k | 25/64 | 12/64 |
| Gradual anneal, 22k | 57/64 | 28/64 |
| Gradual anneal, 26k | 32/64 | 23/64 |

## Uncertainty

Paired bootstrap resamples the 64 shared trial IDs, preserving model pairing (20,000 resamples). Intervals describe simulation sampling in this fixture, not uncertainty across training seeds; they are individual intervals, not multiplicity-adjusted claims.

| Comparison | Initial-charge difference | Paired bootstrap 95% interval |
| --- | ---: | --- |
| Fixed22k minus half22k, 70% | +50.0 pp | [+37.5, +62.5] pp |
| Fixed22k minus half22k, 80% | +15.6 pp | [+1.6, +29.7] pp |
| Gradual anneal, 26k minus common20k, 70% | -34.4 pp | [-51.6, -17.2] pp |
| Halved KL, 22k minus common20k, 70% | -42.2 pp | [-56.2, -26.6] pp |
| Fixed KL, 22k minus common20k, 70% | +7.8 pp | [-3.1, +20.3] pp |

## Protocol and validation

Eight immutable V57 checkpoints, each controlling Marth/Dragunov and Fox/Cody against the original frozen v21 Sheik/Darkatma defender. Toward-facing FD grab start; one stock, friendly fire, 21-frame input delay and established controller nerfs. Native normal-combo ending only; no self-play defender or enabled-edgeguard continuation in this comparison. All checkpoints/percent conditions share sampling random keys and controller-execution random streams per trial/port/frame. Four compatible checkpoints per GPU, one inference process. No action interventions or optimizer updates.

Initial observations differ only in defender percent. The native match clock starts at .2765625 (132.75 seconds elapsed in an eight-minute match), and the 80% fixture exactly matches the prior finite-clock control. This is a fresh 64-trial cohort; old 32-trial unlimited-clock counts are not directly interchangeable with it.

All 1,024 final trajectories pass exact replay of native observations, scenario statuses and controller execution. Per-frame assertions verify every selected lane advances exactly one frame and every held lane remains at its previous frame. All checkpoints retain their original hashes, sampled A logits remain finite, and every attempt closes by frame514 without hitting the900-frame cap. Successful rollout including load/writes took105.40 seconds locally. Training and scheduled monitors were unchanged.

The first attempt was discarded after replay verification caught a lane failing to advance. The pinned standalone EnvBatch.step converts boolean masks to a temporary uint8 array but retains only its raw address. The probe and verifier now retain an explicit uint8 owner across the call. Production training's separate step_and_reset call already retains its mask; this finding is not evidence of a training failure. No pinned simulator or training code was edited. Invalid first-attempt artifacts are preserved under invalid_mask_attempt and excluded from every result above. Preparation also initially used an incomplete data directory; that preflight failed before simulation and was corrected to the existing complete v55 data directory.

Artifacts: `reports/triage/v57/sheik70_continuations_20261011/` contains plan, fixtures, raw traces, behavior, paired comparisons, result.json, validation, scripts and logs.


## Why 70% KO counts hold up as charging falls

Read-only decomposition of the same verified trials answers the user's follow-up. The gradual-anneal comparison combines fewer charged attempts, higher observed conversion among those attempts, and several successful alternative sequences.

| Outcome category | 20k | Anneal22k | Anneal26k |
| --- | ---: | ---: | ---: |
| Initial-hold charged attempts | 48 | 55 | 26 |
| KOs among those attempts | 22 | 26 | 19 |
| Conditional KO rate | 45.8% | 47.3% | 73.1% |
| KOs with charging only after initial hold | 3 | 1 | 2 |
| KOs with no charged up-smash | 1 | 0 | 3 |
| Total KOs | 26 | 27 | 24 |

From22k→26k, initial-charge attempts fall by29, but KOs among those attempts fall by7. Other attempts gain4KOs, leaving a net decline of3. The non-KO initial-charge attempts fall29→7. This does not prove each charge became intrinsically better: the model now selects a different set of histories in which to charge.

The opening attack also changes. At22k, Fox's first attack is up-smash61/64, up-tilt2/64, up-air1/64. At26k it is up-smash30/64, up-tilt32/64, up-air1/64, no attack1/64. Seven of the26k KOs start with an up-tilt;17start with an up-smash. In contrast all27 of the22k KOs start with up-smash. This later70% change is therefore not adequately described as the early uncharged-up-smash replacement previously observed in the80% fixture.

Three26k no-charge KOs have concrete alternate sequences:

- Trial3: three Marth pummels, Fox12% up-tilt, then13% up-air, followed byKO.
- Trial10: Marth pummels plus Fox up-tilt raise Sheik to about87.1%; a later uncharged18% up-smash is the final hit beforeKO.
- Trial25: pummels and two Fox up-tilts raise Sheik to about89.1%; a later uncharged18% up-smash is the final hit beforeKO.

Two more KOs come from charging after the initial hold. Most26k KOs still occur in attempts containing an initial charged smash (19/24), so the results do not show that charging has become unnecessary.

The remaining charged hits also occur later: among first initial-hold charged smashes that connect, median hit frame103at22k versus116at26k. Conditional successful cases often have additional pummels before contact. This is a plausible contributor, not an isolated causal finding; a high-level charge count omits timing, positioning and which histories the policy selects. Similar KO totals in64trials are not an equivalence test.

Artifact: `reports/triage/v57/sheik70_continuations_20261011/ko_preservation.json`. No new rollout, critic evaluation or training change.
