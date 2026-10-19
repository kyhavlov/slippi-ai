# Team/combo baseline A — October 6, 2026

A tests whether a focused team/combo curriculum learns coordinated Fox up-smash
charging during teammate holds within 3,000 successful policy updates. It starts
from the original V55 imitation actor and repaired gamma-one critic, with fresh
Adam state. User authorization covers A on training-host; B/Vast is deferred.

## Configuration

- 2,304 environments × 80 frames: 1,152 doubles, 576 self-combo, 576 frozen-defender
 combo. This is 50/50 doubles/combo by environment and 50/50 self/frozen within
 combo. With 36 workers × 64 environments, the learning batch is 7,488 perspectives
 in **three microbatches of 2,496**, plus 576 frozen teacher inference rows.
- Equal eligible-player-frame weighting is preserved: nominal learning rows are
 61.54% doubles and 38.46% combo. No mode reweighting was added.
- Actor and critic LR 1e-5, gamma 1, pure terminal win/loss ±5; base teacher KL .01
 fixed. Fox 2×; Falco/Falcon/Marth/Sheik 1×; Puff/Peach/Yoshi .5×.
- Rollout, seed 2026093001, approved character/name pool, five stages excluding
 FoD, input delay/nerfs, one-stock combo/four-stock doubles, terminal handling,
 timeout adjudication and PPO settings match V55's starting configuration.
- Stop at 3,000 successful policy updates. Retain 1k/2k/3k checkpoints and rolling
 `latest.pkl`. No additional critic warmup or intermediate offline screening.

The machine-readable diff against V55's original configuration is
`reports/triage/team_combo_a_20261006/config_diff.json`. The initial checkpoint
SHA-256 is `9943554f9935ae20cca3ad39f8666f6a33cc970eec671cbbaf910ec8b21c5a37`.
The source is the active V55 pinned Python runtime plus only new metric plumbing;
the native simulator is unchanged.

## Metrics and validation

`combo_practice.all.ko_rate` pools completed attempt and KO counts across self and
frozen combo. `team_holds.{all,combo,2v2}.charge_rate` is charged holds divided by
eligible completed holds with a live Fox helper. Corresponding `holds` and
`charged_holds` counts are retained, along with up-smash/throw rates, average hold
length, self/frozen breakdowns, and `.marth` holder slices. Cumulative versions
are under `combo_practice_cumulative` and `team_holds_cumulative`.

An event requires at least two actual up-smash charging frames overlapping the
same hold, with A held and no hitlag. Short holds and early throws stay in the
denominator; each hold counts once when it ends. The holder is read from native
capture data, accounting for the simulator's source-player slot ordering.

All 256 original recorded attempts replay with exact native frames. The strict
charge-overlap definition finds 50/64 V49 toward-facing charges and 0/66 V55 holds
(two regrabs); unlike the earlier offline probe, charging after release does not
qualify. These diagnostic fixtures are not a production learning result.
Root 29 tests and pinned 24 relevant tests pass. A broader historical test set
contains one pre-existing mismatch between its later warmup-weight test and the
older pinned loss-weight API; the later training behavior was not imported.

The full-size 16-update startup check passed with 16 actor and 16 critic updates,
finite parameters/metrics, unchanged teacher and zero rejections/Discord pauses.
Steady throughput measured from consecutive metric timestamps, including loop
logging, is **43,245 environment frames/s / 140,548 learning-player frames/s**
(updates 5–15, after compilation and hash-check warmup). The inner step profiler
reports 44,142 environment frames/s. Observed GPU free memory with Discordbot
loaded was 16,767 MiB. All/combo/2v2 and self/frozen hold counters reconcile.

## Launch and preserved V55 state

V55 stopped after a fresh atomic save at 11:30:05 UTC; stop completed 11:30:08 UTC.
Its original experiment remains intact, with an additional snapshot on training-host:
`/mnt/nvme-data/slippi-ai/reports/triage/team_combo_a_20261006/v55_final.pkl`, SHA-256
`4a1ff46f1ff08c5ae8ec5a676df17beda9da89b8de58ad4a2db549d8aecf7275`.

A production started 11:35:31 UTC, W&B
`v8yrytyw`, from fresh
initial weights again. The production initial verification confirms preserved
actor/critic/teacher, zero optimizer moments/counters and gamma 1.

Server experiment:
`/mnt/nvme-data/slippi-ai/experiments/jax/rl/rl_team_combo_A_2304x80_20261006`.
Attach with `ssh -t training-host 'tmux attach -t team-combo-a'`.
Visible pane output is retained at
`/mnt/nvme-data/slippi-ai/reports/triage/team_combo_a_20261006/production.log`;
Discord pause records are in `production_priority.jsonl` beside it. Production
runs through the Discord priority guard with JAX preallocation disabled.


The first 16 production updates pass full-state/teacher verification; a subsequent
18-row audit finds all metrics finite and 18 accepted updates for both optimizers.
Measured production throughput is 43,248 environment frames/s / 140,556 learning-
player frames/s, with zero Discord pauses. The rolling checkpoint exists. W&B
API verification confirms `combo_practice.all.ko_rate` and hold/charged counts
and charge rates for all/combo/2v2. At the verified logged step 7, the interval
contains 752 eligible holds (660 combo + 92 doubles), confirming both paths reach
the online metric stream. These are startup measurements, not evidence of
learning progress. No additional run or cloud instance has been launched.
