# Team-save practice

A native MSL scenario for one doubles skill: hitting an endangered teammate to
refresh its recovery. Player 0 (the recoverer) recovers with up-B toward a
ledge that player 1 (Fox) is hogging. Without a teammate's hit, it falls
helpless past the occupied ledge and dies. Player 3 is the saver, and player 2
is the opponent's free teammate. Teams follow the doubles layout (0/3 vs 1/2).
Source: MSL `src/runtime/team_save.c`. Report and clips:
`reports/triage/team_save_scenario_20261007/`.

## Configuration

```json
{"type": "team_save", "name": "team_save", "weight": 1,
 "team_save": {"recoverers": ["fox", "falco", "cptfalcon", "sheik", "marth"],
               "others": ["fox", "falco", "sheik", "marth", "cptfalcon", "peach", "jigglypuff", "yoshi"]}}
```

`recoverers` must be a subset of Fox, Falco, Falcon, Sheik and Marth. `others`
samples the saver and the free opponent. Empty pools keep the launcher's
roster, as `scripts/eval_team_save.py` does to fix per-lane rosters. Pool
characters must belong to the run's character pool. Fox is always the hogger.
Policies default to self-play for all four players. The defaults are in
[team_save_scenarios.json](examples/team_save_scenarios.json).

## Each reset

* **Recoverer.** Percent is 0–40 (70%) or 41–120 (30%). It falls with sampled
  drift and fall speed, double-jumps in half the starts, and then up-Bs after a
  sampled delay. Falcon and Marth aim up-and-in. Fox, Falco and Sheik aim high
  and fall past the ledge. Start distance and height boxes are per character,
  measured so that 30–65% of samples pass the checks below.
* **Saver.** It starts from mid-stage to the far side, never farther than 90%
  of its own run speed covers before the recoverer arrives (at least 30% of
  stage width, relaxed in late retries for slow savers).
* **Free opponent.** It starts on the stage, on a platform, in the air over the
  far side, or high offstage beyond the far ledge, always farther from the save
  than the saver.
* **Fox.** He starts on the ledge. He firestalls only on his first actionable
  ledge frame, stops 12 frames before the recoverer's first possible catch, then
  getup-rolls (L) as intangibility runs out. The script ignores the saver, so
  the checks below see exactly what the attempt does.
* **Percents** for Fox (30–120) and the others (0–100) are uniform. The side is
  random. Every stage except Fountain of Dreams works.

## Checked start bank

Resets never simulate ahead or retry. A reset picks a recoverer start from a
table compiled into MSL (`src/runtime/team_save_starts.c`): 128 starts per
recoverer and stage, 3,200 in all. `tools/team_save_starts.py` (MSL) generates
the table by running the two native checks in
`team_save.c::msl_team_save_search` from a fresh reset, the same state a batch
reset hands to the scenario:

1. **Ledge free.** The recoverer must catch it after its up-B, no earlier than
   frame 50. The catch frame times Fox's stalls at runtime and bounds the
   saver's distance.
2. **Ledge hogged.** The recoverer must die without being touched; punish
   contact tracking catches low-percent hits that cause no hitstun. Fox must
   stay intangible whenever the recoverer is within 30 units out and 35 below
   to 60 above the ledge, so knocking Fox away cannot be the save.

The checks cannot depend on the saver, the free opponent or percents: nobody
else acts, nobody is hit, and Fox's script ignores the saver. A reset therefore
only samples those placements around a stored entry. It prefers entries
whose arrival frame lets the saver start at least 30% of the stage width away.
Regenerate the table whenever physics, the recovery or hog scripts, or the
check rules change. Generating it takes about 90 seconds on one core.

Measured on October 9, 64 lanes on Battlefield, neutral inputs:

| | Per-lane reset | Simulator throughput |
|---|---|---|
| Plain match reset | 0.27 ms | — |
| team_save, checks at reset (before) | 15.05 ms | 7.1k lane-frames/s |
| team_save, start bank (now) | 0.91 ms | 25.3k lane-frames/s |

The plain match reached 37.8k lane-frames/s without resetting. Of the 0.91 ms,
most goes to placing fighters, Fox's few ledge-catch frames and the first
scripted step.

## Scripts, endings and learning

The recoverer's recovery and Fox's stalls are scripted until the recoverer
takes a hit or dies; then every player is its policy. The scenario reports
which players' inputs it replaced in each step (`MslScenarioStatus.scripted`,
which also covers every player during the input delay). The reward frame
carries this as `practice_forced`, and `layout.loss_weights` gives those
actions zero policy weight. Value targets still use those frames.

Endings use the edgeguard KO and escape classifier on the recoverer. A
600-frame cap bootstraps like other practice cuts. An escape pays
`escape_reward` once, on the cut frame: +X to the recoverer's team and −X to
the opponents. For team_save the default is 0.5, one doubles stock; set
`reward.escape_reward` in the scenario to override it. The bonus is a scenario
reward override, so `value_function.combo_context` learns it in the practice
correction head.

Attempts and traces go to `scenarios/<name>/`. W&B logs
`team_save_practice/all` (ko_rate is the failure rate);
`practice_metrics.jsonl` breaks results down by recoverer character and
percent band.

## Evaluation

`scripts/eval_team_save.py --models key=path ... --reference path --output dir`
runs one inference process: each tested checkpoint is the saver, and the
reference plays the other roles. Lanes get seeded random rosters and stages,
shared across checkpoints. It writes attempts, summaries by recoverer and
stage, verified traces for the viewer, and an audit of escape marks against
escape endings.

## Known limits

* About 15% of saves in the October 8 eval came from the free opponent's
  projectile hitting the recoverer.
* The hogger is always Fox, with one script.
* The viewer side panel shows combo-practice labels.
