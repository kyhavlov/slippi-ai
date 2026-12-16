# Experiment journal

Last recorded state: **December 16, 2026**. This is a navigation page, not a live
monitor. Run status and settings below describe the last saved observation.

## Current experiment

**December 16, 2026 · Local replay adapter correction and cleanup.**
MSL `slippi-ai-rl` is consolidated at `bcf97a91`. Replay practice and
natural 2v1 starts now remap player-owned items and followers in Slippi-AI.
On the prior 44-tape sample, 70 of 141 decisions with owned items had the
wrong owner before the fix and zero afterward. This measures observation
correctness only. The sample included 1,010 total decision frames.

The current simulator's validator writes a different patch bit in the tape
header. The old full-tape hash would have changed the practice/evaluation
assignment for 11 of 23 candidate starts at seed 32767 and a 50% holdout.
The target-switch miner now hashes the frame stream for partitioning and
retains the full hash for provenance. Old and fresh encodings gave identical
forks, histories, pads, retained references and partitions (15 practice,
8 evaluation). Re-encoding with the pre-cleanup and cleaned readers on the
same binary matched exactly on all 44 games. Existing banks were untouched.
The scripted idle-opening generator was retired. This candidate set still
needs gameplay review before using it to judge coordination. No change
to V40 or the training server. Local evidence is in
`reports/triage/cleanup-20261216/human.log`.

**December 16, 2026 · RL simulator consolidation and V40 observation check.**
Use `/mnt/nvme0/projects/melee-sim-light` on `slippi-ai-rl`, rebased onto
`1d29a7e6` with 11 local commits and the restored RL working changes.
This supersedes the separate simulator builds mentioned below. Source
`scripts/msl_env.sh` from this project. The local release uses ABI 5 and
256-byte replay rows. Rebuild the practice bank on the final training binary.
[Local verification](/mnt/nvme0/projects/melee-sim-light/reports/triage/rl-rebase-20261216)
covered 533 validation replays, native smoke tests, 115 focused MSL tests,
63 Slippi-AI tests and 44 cached doubles tapes with 456,529 identical frames
across the 13 saved fighter fields.

V40 imitation and libmelee preserve physical ports when reordering players.
All 492 binary-event and perspective cases passed, including unowned items.
Before replay-based RL, remap item owners with the fighter roles in
`ReplayPractice.logical`. A separate 44-tape smoke sample produced 23 starts
and 70 wrong owner assignments among 141 owned-item observations. A copy-only
remap reduced this to zero. No production adapter change yet.

Proposed specialist mix at 2,160 four-learner environments is 1,836 full
doubles, 216 launch switches and 108 assists when the teammate is grabbed
(85/10/5). Keep the proposed 0.1/s rule across all three. Wait for the V40
head-to-head and scenario evaluations before selecting the base. No remote
deployment, launch, active config change or training interruption.

**December 16, 2026 · Coordination specialist preparation, local only.**
Implemented `coordination_per_second` in MSL and Slippi-AI. Default off.
Proposed 0.1/s to encourage creating two-on-ones across full doubles and
practice. Same 75/25 rule as below. Tested on the local doubles checkout
(ABI 3) and a separate local build from the V63 simulator sources (ABI 4).
Use the latter for V40 observations and 256-byte tapes. Preserve the V63
snapshot. Rebuild the bank against the final training binary.
[Local evidence](/mnt/nvme0/projects/melee-sim-light-decomp-port-dev/reports/triage/coordination.ylceP6h1) includes
`v63-coordination.patch` against the training host's V63 snapshot, the
rebuilt pilot bank, offline checks and scratch layouts. Neither V64's
draft nor the training server was changed.

Both builds matched all 4,320 recorded transitions from the four reviewed
cases. The disabled term preserved earlier local outputs across 53,760
randomized transitions. Reward kernel only, 84 × 8,640 repeated S2 frames,
local CPU median 63.6 ms off and 87.5 ms on. No trainer FPS measured.
The real launcher injected a full-game time limit into the drill. Fixed
and checked config serialization, 18/6 mixed rollouts with a tiny policy
using V40 embedding settings, four learner seats, warmup and truncation.
The pilot rescan omitted all 50 auto-KO cuts and retained 79 other cuts
with the same splits (30 launch and two grab starts in practice).
Proposed 1,944 full doubles, 144 launch and 72 grab lanes once expanded.
Found a separate V40 replay-adapter risk. Item owner ports do not follow
the player permutation in 309 of 1,088 sampled item-bearing observations
across pilot histories and evaluation references. Resolve before launch.

**December 16, 2026 · Offline positioning reward check and revival fix.**
Rescored existing V63 10k paired trials against the planned V64 base,
with 0.05/s maximum, 75% teammate spacing and 25% common target, linear
from 20 to 200 units. Require four stock holders. A temporary 2v1
scores only the active pair. No training change. At S2 (+90), Darkatma
averaged +0.01873 vs Mixed +0.00284, ahead in all six pairs. At K3
both averaged about +0.0635. The user flagged that choice as automatic.
Keep those as controls when assessing switching. G1 trial 5 reversed
by +60 when the intervention also sent Falcon away. E3 is illustrative
only, with V38d 550k supporting seats and different draws. The local
MSL reward source now excludes both revival states from stall penalties
and streaks. All 46 reward tests passed in an isolated build. Removed
a spurious +0.01167 in K3. Viewer (local `coordination-pilot/switch-reward.html`) and
values (local `coordination-pilot/switch-values.csv`). The spacing incentive remains a proposal.
Check whether ordinary deep recoveries are being overpenalized.

**December 16, 2026 · Correction and human-start pilot completed.**
The user flagged the idle opponent pair. In all 12 generated Sheik/Puff
starts both supporting players stood still together at close range for
at least 12 frames, versus 0/339 similar human openings. Withdraw the
generated comparison below as evidence of the decision. From 215 local
validated tapes the new scanner retained 129 candidates in 99 games.
Reserved the earlier review sources. The example bank has 59 practice
and 70 evaluation starts. Four learning seats are the new default.
Human review (local `coordination-pilot/live.html`) and
results (local `coordination-pilot/live/report.md`) cover 20 cuts including controls.
All four seats used one checkpoint per rollout, V38d 550k or V63 10k.
Six matched draws for each focal tag at 18/6, 480 continuations in 47s
including startup. At the approved S2 handoff, V63 Darkatma moved 12
units toward Fox by +48 in 6/6 trials versus 0/6 Mixed. Timing mattered
and other starts varied. No training or reward changes. Next question is
whether an always-on team positioning incentive improves decisions without
rewarding bad double commitments. No user review of the new cases yet.


**December 16, 2026 · Target switching, local evaluation completed.**
Tested whether the choice to leave a recoverable Puff in human S2 carries
to generated openings. V38d 550k and V63 10k each played Mixed and named
profiles in the deciding seat. Three live V38d seats, 18/6, six matched
draws per profile, 52 pilot starts, 1,248 continuations in two batches
(52s and 49s including setup). On eight generated Sheik openings,
movement ≥12 units toward the other fight at +36 occurred in 5/48 vs
24/48 (V38d Mixed vs Darkatma) and 6/48 vs 31/48 (V63). The difference
largely disappeared in four forced-KO examples. Position, attack and timing
also differed. Movement is a proxy and late returns can fool access.
Removed ambiguous templates and rejected idle prefixes for subsequent
generation. No training, reward or launch changes. Next question is
whether the retained opportunities justify a short proximity bonus for a
specialist. Review and pilot measurements (local `coordination-pilot/generated/report.md`).


**V40 launched December 15, 2026 at 04:11 Pacific.** W&B `orkiiq5b`
and `experiments/jax/doubles_imitation_v40/launch.toml` record the run.
V40 starts fresh from V38's settings. At 18/6 it tests whether signed
animation age, hitlag, gated hitstun, selected fighter flags, hurtbox state,
moving platform heights and consistent item observations improve decisions.
Tech and grounded getup options are visible immediately. Ledge startup
remains masked. Human and generated demonstrations draw a profile from
Mixed and the character's specialists. The learning rate follows a
500k-step cosine from 2e-4 to 2e-5 and then stays there. Results measure
these changes together. Training retained the V38 name registry, which
treats IBGW#917 separately from Cody. The desktop registry differs.

The expanded pilot recovered 4,800 recordings. MSL and Slippi agreed on
the tested fields across 54,656 active fighter rows and 8,614 item rows.
The full update verified all 3,824,451 recordings and 25,790,925,048
frames against the catalog and decoded checksums. Two replays required
parsing their complete event stream without an unreadable metadata trailer.
Both matched every original Arrow column. Only the new companion index
was published. Production-size preflight read 16,384 windows per split
and checked policy, critic and AWR targets. The epoch plan draws
306,349,076 training and 3,094,149 holdout windows.
Evidence is under `reports/triage/timing-20261215/` in the training
workspace. Gameplay strength remains unassessed.

**V40 loader update, December 15, 2026, Pacific.** Paused at step 50,000
at 07:43 after an eval loss of 0.721656. Resumed the same W&B run at
08:02 using `resume-loader.toml`. The optimizer counts were both 50,000,
the LR was 0.000195595 and the sampler resumed after draw 51,687,580
with the same schedule. Only the worker count changed from 24 to 48 per
pool. The original launch config and name registry remain unchanged.

The working hypothesis was that sending all the new columns through one
process-pool pipe was limiting throughput. A prototype that serialized
whole batches into shared memory regressed from 109.3 to 83.1 training
MPS. Direct writes to shared numeric columns with ordered gathering
instead reached 117.8 MPS. For 120 warm steps from the same checkpoint,
training went from 218.60 to 202.77 ms per update, including a drop
from 15.58 to 6.99 ms of data wait. Holdout batches went from 179.60 to
97.37 ms. These short runs exclude logging and saving. No Discord pauses.
Hashes matched for eight raw and encoded batches per split, the complete
learner state after one update, and the final metrics and sampler cursors.
Evidence is in `reports/triage/v40-throughput-20261215/` under `base.log`,
`shared.log`, `columns.log` and `tests.log`. After the first rolling save,
production intervals ending at steps 50,971 and 51,521 measured 109.79
and 109.27 MPS, with 9 ms cumulative data wait. The pre-pause median at
30k–45k was 102.65 MPS with 20 ms cumulative wait. The holdout iterator
restarted within its original split. Future gameplay remains unassessed.

**V64 draft, December 14, 2026, Pacific.** No run launched. The draft in
`runs/rl/v64.toml` tests whether a longer horizon and removing the damage
incentive help team decisions relative to V63. Keep stock 1 and win 5/12,
use a 30-second half-life and reduce the grounded Zelda penalty to 0.001
per frame. Tentatively allow 1,000 critic-only updates before 10,000
policy updates. All 288 combo slots permit an edgeguard continuation.
Keep the two pure edgeguard groups, eight Armada shine slots and 16 Rest
wakeups. Move the remaining replay scenarios to evaluation only. This
also changes the training mix, so a comparison cannot isolate reward.
The config and bank checks passed for 2,880 environments and three
2,880-player learner microbatches. Confirm the imitation base (currently
V38d 550k), matched simulator build and throughput before launch.

**Next imitation investigation, December 14.** Samples from all five Arrow
banks contain action IDs but omit animation position, hitlag and hitstun.
A repeated ID can span frozen or fractional animation frames. One singles
and one doubles game matched the regenerated human files on all frame IDs
and per-port actions, including missing states under the parser's fill rule.
Test timing extraction and replay of generated inputs against stored frames
before any corpus update. Check indexing across MSL, Slippi and live play.
The curated demo name experiment below remains open. Other ideas include
a full-run cosine schedule and sampling rare decisions across situations.

**V63 finished at 10k on December 14, Pacific time.** Both optimizers
accepted all 10,000 updates. End-to-end throughput was 126,784 live
learner player frames/s over 15h33m without Discord pauses. The final
policy in `experiments/jax/rl/v63/policy_010000.pkl` won 494/960 versus
V62, 531/960 versus V61 with matched controls, 938/960 versus imitation,
367/960 versus V49 72k and 138/960 versus V58 117k.

Across six decision alignments Sheik converted 803/1,476 techs in place
versus 62 for V62. Down-smash accounted for 689. Combo continuation KOs
were 454/1,024 versus 457. Human-opening saves were 29/500 versus 30.
The separate paired probe gave 33/500 live and 261/500 with human
helper inputs. Gameplay review of example 35033 corrected the initial interpretation.
The saved player reaching safety can leave the helper exposed. Both
players were in hitstun at the cutoff. The diagnostic tests execution.
Whether intervention improves the team's position is unresolved.
See the [results and replay comparisons](../reports/triage/v63-20261214/results.md).
No successor launched.

**V63 launched December 14, 2026, 14:34 UTC.** W&B `15c062a9ef76`,
session `v63`, log `experiments/jax/rl/v63/train.log`. No KL changes
are scheduled. The preflight averaged 132,938 trained player frames/s over
27 warm updates on 46 workers with no Discord pauses. The reward test
measured 13.5 ms of additional work per 84-frame rollout for the 30-frame
grace interval. Global settings restore V49's ledge, distance, singles
approach and grounded Zelda terms while retaining the V62 damage, stock,
win and discount settings. Tech chases and grounded getups are visible
immediately. The ledge mask stays on.

The first rebuild exposed an incompatibility between serialized callback
offsets and a changed native binary. Recreated all 21,718 starts under the
final library, verified identical observation and input histories, and
blocked mismatched or unsigned banks before restore. Use `native-starts.zip`
and `msl/` under the V63 report directory together. All 999 historical
Armada positive controls passed. The new bank also passed 418 player resets
and all six phases on the actor/learner check. All 32 full-size test updates
were accepted. The final wakeup diagnostic separately checked the 47 early
recoveries the old 120-frame criterion would have missed. The final
comparison is recorded above.

**V63 preparation, December 14.** Test whether replay practice, extended
team combos, visible tech chases and restored anti-stalling incentives
improve V62 without losing full-game strength. The 10k comparison starts
fresh from V38d 550k. Configuration in `runs/rl/v63.toml`, checks and
validated starts in `reports/triage/v63-20261214/`. The six replay groups
use 72 lanes, with 8,496 trained players overall. Keep the simulator under
that directory, the scenario archive and the V62 evaluation plans together.

With V62, the additional grab opportunities produced 7/3,178 strict KOs
against 15/352 on proven starts. Even the closer opportunities yielded only
4/1,357. V63 uses 214 demonstrated grabs and reserves 200. Shield wake
contact was 146/526 versus 53/175. Balance these opportunities against
110 demonstrated starts with 100 separate evaluation cases. All 3,820
Armada starts reproduced the human shine frame against the scripted
defense. The 999 historical evaluation sources were excluded by canonical
game. The final bank reserves 500 teammate saves. Use this split for
comparisons across all models. The split protects against reuse in RL,
and does not imply holdout from imitation.

**V62, December 13, 2026.** W&B `046edeb41954` started fresh from V38d
550k. It tested broader practice, SDI-only controller limits and half-strength
teacher KL on Luigi and Bowser against V61. All roles
use the live learner. Of 2,880 environments on 40 workers, 40% each are
singles and doubles, 10% are team combos and 5% each are 1v1 and 2v1
edgeguards. Ordinary games use ten characters and practice uses eight.
Adam beta1 stays at 0.99. The 8,496 players split into three 2,832-row
microbatches. Compiling the action reset mask and caching the cast
neutral output increased warm training throughput from 131k to 140k
player frames/s with matching actor and learner metrics on all 22 updates.
V62 finished 10k accepted updates on both optimizers without rejections
or Discord pauses. It averaged 137,696 trained player frames/s over 14h24m.

V62 won 539/960 against V61 with saved controls and 497/960 with both
limited to SDI restrictions. The latter interval includes 50%. It won
938/960 against imitation and 161/960 against V58 at 117k. Of 8,640 games,
25 used the tail cutoff. Mixed won 2,618/3,840 individual tag comparisons.
Drunk beat Mixed Bowser 214/384. Mixed Fox beat specialist Fox 14/18
with Drunk on both sides, using nine paired starts.

The first practice build lacked stored fighter observations. Reject those
scores and the original 5/999 Armada result. The corrected simulator matched
1,536 training-build attempts exactly. All 999 human starts reproduced
the recorded tapes. Mixed at V38 300k got 49 shine KOs with complete inputs
versus five with them masked. V62 improved edgeguarding and recovery over
V61. Both models rarely punished Fox teching in place. The new drills passed
isolated PPO and logging checks after V62 finished. Which training changes
caused the improvements remains open.

On December 14, the animation mask matched across imitation, RL and
evaluation. In the singles drill the first response to Fox's unmasked
tech animation was too late for a stationary jab. V62 converted 1/121
Fox techs in place and 17/125 Falco techs in place. Its one Fox conversion
was an early up-smash read. Testing all six offsets showed the original drill aligned Fox with
the three offsets where a jab after the unmasked label is too late.
Across both characters the stationary jab worked at 3/6 offsets with
masking and 6/6 without. See the timing follow-up in the report.

The six-offset rerun on December 14 supersedes the fixed-offset Sheik
rates. On 1,024 paired starts × six offsets, V62 got 49.5% overall and
4.2% on tech in place. V61 fell from 28.9% to 3.3% on tech in place
between 1k and 5k as early up-smash reads declined. V62 training already
covered all offsets across 2,629,901 combo and edgeguard episodes. Its
training mix did not include the tech-chase drill. See `tech-phases/` and
`training-phases.json` in the same report directory.

Config and evidence are in `runs/rl/v62.toml`, `experiments/jax/rl/v62/`
and `reports/triage/v62-20261213/results.md`.

**December 14, replay practice and conversion checks.** No V63 run.
On 7,527 validated human openings against V38d 550k, V62 reached
77.1% and 64.2% on Marth's two finisher pools. V61 reached 77.4% and
63.2%. Both improved over imitation. V62 specialist helpers got 223/501
safe Rest wakes versus 79/499 for Mixed on randomized starts. V62 broke
the grab for a KO 12/352 times. The separate 277-position timing check
found that throwing early and the partner hitting both players cost
opportunities. The corrected V49/V58 native comparison replaces the
historical pass with an incorrect startup stick input. The unmasked
frozen-policy comparison and a paired Rest tag swap remain unmeasured.

A disposable eight-update PPO check mixed nine replay tasks with four
existing scenarios on 144 environments. All 122 logged replay attempts
reconciled. The saved tech and ground override preserved ledge masking.
The final small-batch update ran at 17.4k trained player frames/s with no
Discord pauses. Full-scale cost is unknown. See
`reports/triage/replay-practice-20261214/results.md` for methods, the
bank, controls, limitations and V63 suggestions. Keep its matching
simulator build and `reports/triage/v62-20261213/` dependencies.

**December 14, practice opportunities.** The original evaluation and
imitation labels are unchanged. The new training-only bank is
`reports/triage/replay-practice-20261214/opportunities/practice-balanced.zip`.
It contains 3,240 ledge grabs (540 per handoff offset) and 561 shield
breaks. It includes the previous 60 and 31 practice starts. This candidate pool preceded the V63 controls. Only 62 and
35 respectively met the strict human success criteria. The new entries
require time to intervene, independent of what the human chose. I verified
every restore, role, controller history and split. See the adjacent
`summary.json`, `scan.log` and `balance.log`. The V63 split and continuation rules above supersede this pilot.

**Next imitation experiment to consider.** For curated demonstrations,
sample uniformly from Mixed and the specialists eligible for the supervised
character. Keep that selection fixed across the window. Preserve identity
on ordinary human games. Evaluate transfer to Mixed on teammate wakes and
saves as well as full-game strength. This proposal is separate from name
dropout and has not been applied to any run.

**V61, December 12, 2026.** W&B `aa15cc6b4504` starts fresh from V38d
550k. The first synchronized PPO update uses the equal-policy gradient.
The logged actor KL and replay clip fraction still use recorded scores.
A frozen 8,064-player check gave gradient cosine 0.99999988 against
the equal-score reference. The reward matches imitation at 1/120 per
damage, 1 per stock, 5/12 for a win and an eight-second half-life.

The other training settings match `v60-fp16-1k`. Both the objective and
reward changed, so their individual effects on strength remain uncertain.
The run stops for paired evaluations at 1k, 5k and 10k policy updates
with optimizer state retained. Each comparison uses 480 lineups and swaps
sides. The historical opponent is the V58 continuation at 117k with a
shared roster. The other comparisons use all 31 character/tag pairings.
Config and evidence live in `runs/rl/v61.toml`, `experiments/jax/rl/v61/`
and `reports/triage/v61-20261212/`.

The 1k stop had 1,000 accepted updates on both optimizers, no rejections
and 151k trained player frames/s including startup and saves. V61 won
855/960 against the base, 665/960 against the previous FP16 1k and
49/960 against the V58 continuation at 117k. Five games across the
three comparisons used the tail cutoff. V61 resumed at step 1,000
with the same W&B ID, optimizer state and fresh simulator episodes.

At 5k on December 13, V61 won 907/960 against imitation, 631/960 against
its 1k checkpoint and 83/960 against the historical opponent. Seven games
used the tail cutoff. All 4,000 policy and critic updates since 1k were
accepted, averaging 157k trained player frames/s. The run resumed at
step 5,000 without changing the learning rate or teacher KL weight.

V61 stopped at 10k on December 13 with 10,000 accepted updates on each
optimizer, no rejections or Discord pauses, and 155,943 trained player
frames/s including launches and saves. It won 925/960 versus its base,
572/960 versus 5k, and 95/960 versus the V58 continuation. The 7,680 games
passed the assignment checks and 23 used the tail cutoff.

In [direct tag comparisons](checkpoint_league.md#mixed-and-specialist-tags)
at 10k, two Mixed players beat two specialists 734/960. On mirrored teams,
changing only the focal tag gave Mixed 2,534/3,840. Drunk won 250/384 as
Bowser and Solobattle went 95/192 as Puff. The other characters favored
Mixed on average. The first two stops matched tag categories and do not
measure tag strength. Plans, results and scripts are under
`reports/triage/v61-20261212/eval-10000/` and its parent.

**V60 is stopped.** It started December 12 from `models/imitation_v38d_550k.pkl`. That base
won 57.3% against V27 365k and scored 45.3% against V38 300k over 3,360
side-swapped doubles games per pair. V38 300k led overall, and 550k scored
53.1% head to head with both sides on Mixed.

The original V60 launch used 4,032 native environments, 24 workers, and seven
1,680-row microbatches for the policy, teacher, and critic. The mix is
75% doubles, 25% singles, and one-third frozen-base opposition within each.
Adam beta1 is 0.99 and teacher KL is 0.01. Full-PPO benchmarks measured
59,305 physical frames/s with 65.4 GiB peak GPU usage, versus 56,067
frames/s for the best 2,688-environment candidate. The launch config is
`runs/rl/v60.toml`, and W&B run `fk5uwlhv` holds the training metrics.

The 48-update benchmarks ran before frequent game resets. In live V60,
resetting one lane copied the full delayed action queue and reduced throughput
to 32,100–34,300 physical frames/s. The retained lazy reset handling kept
the same output values and recovered about 45,400 frames/s after resets became
frequent. Device-side masking was slower in the live trial and was removed.
V60 resumed from each completed rolling save with the same run ID and optimizer
state. After restoring the retained implementation at step 481, it passed
500 accepted policy updates without numerical rejections.

V60 stopped at 2,507 accepted policy updates. The unchanged BF16 actor
and learner already disagreed on six-action likelihoods in both V60 and
the earlier V38 1k run. In a full-size GPU probe, 5.53% of FP16 chunks
and 1 of 55,440 FP32 chunks fell outside the PPO clip band before an
update. The FP32 diagnostic won 412/480 games against its imitation
base after 152 updates. Evidence is in `reports/triage/v60-kl-20261212/`.

**FP16 validation, December 12.** `v60-fp16-1k` (W&B `wq5swvbl`) is a
bounded test of actor likelihood replay and learning from V38d 550k.
`experiments/jax/rl/v60-fp16-1k/launch.toml` uses V58's FP16 compute,
loss scaling, win-only full-game reward, H3600 and character KL weights.
Adam beta1 is .99. Each of 24 workers handles 112 games. Equal singles
and doubles give 8,064 learning players in three microbatches. The critic
starts from imitation, unlike V58's adapted critic. The 18/6 policy
makes 14 decisions in 84 frames and PPO scores 11 with observed outcomes.
All 1,000 actor and critic updates were accepted. Throughput was 154,647
trained player frames/s over 73 minutes including startup and saves,
with 66.1 GiB peak GPU usage and no pauses. Median post-update actor KL
at steps 100–1,000 was 5.24e-6 versus 5.89e-6 for V58. Teacher KL ended
at .0182. The startup buffer and per-frame KL peak fixes followed launch
and do not affect the loss or KL mean.

`policy_001000.pkl` beat its own base 810–150 on 480 paired doubles
lineups with models swapping sides. Wins out of 320 were 238 on Mixed,
266 with one specialist per team and 306 with two. One game used the
tail cutoff. This tests the imitation matchup only.

In six frozen batches, rounding activated PPO clipping on a median 3.67%
of decisions before any update. Gradient cosine similarity to a same-score
reference was .9274, or .9998 with clipping disabled in the diagnostic.
Training retained V58's PPO settings. Resolve how to handle clipping on
a synchronized first update before extending the run. Checks and evaluation
records are under `reports/triage/v60-fp16-20261212/`.

**V58 continuation from 16k is stopped**, per the user on October 25. The user
stopped training manually; the subsequent Discordbot restoration did not restart
it. Its last recorded configuration uses normal combo practice, 25% singles and 25%
doubles. The original annealed V58 is stopped and preserved. The continuation
retains separate ordinary/practice value targets and H3600; actor LR is 5e-6,
critic LR 1e-5, and teacher KL was .00015625 after the requested immediate
halving at update 202,684. Adjacent ordinary metric rows verify .0003125 at
202,683 and .00015625 at 202,684. The prior 120k reduction was effective;
its exact boundary was not inspected in this check. See the
[V58 report](research/v58.md) for configuration, provenance and dated changes.

The completed 117k assessment retained 2,048 games: 68.8% wins against V49 72k,
47.5% against V55 74k, 56.6% against continuation 90k, and 52.3% against 98k.
There is an advantage over 90k, but no clear further gain over 98k; historical
opponent results moved in opposite directions, with essentially unchanged
average performance. These comparisons precede the scheduled 120k KL change.
[Results, uncertainty and protocol](research/v58.md#october-19-1905-pdt--117k-progression-assessment-completed).
No evaluation is queued.

## Imitation training

December 5–7, 2026. V23 established the Arrow training path. The indexed repack
preserved recording addresses and sampled batch contents. Shard verification
covered 142,673 files. Arrow loading and learner optimizations raised warm
throughput from 0.71–0.72 to about 4.7 updates/s. See
`reports/triage/v23-loader-20261205/` and
`reports/triage/v23-launch-review-20261205/` for the loader comparison and
resume checks. V24, V25 and V26 are stopped. Their run directories retain
launch configs, logs and checkpoints.

V27 launched fresh on December 7. Full synthetic games use Master Player, and
generated demo windows draw from the focal character's eligible tags, including
Master Player and the empty tag. The first 10 minutes of warm training ranged
from 4.72 to 4.79 updates/s with 8–10 ms data wait. The second rolling save
completed with finite policy and critic losses. W&B run `bh07k8n5` and
`experiments/jax/doubles_imitation_v27/` record the launch. The next gameplay
comparison is by character and tag against V24 and V26.

December 7, 2026. Implemented opt-in HAL O59 AWR and return conditioning for
18/6 Arrow imitation. The test run trained, evaluated, saved and resumed.
O59 singles label parity and indexed replay reads passed on local samples.
No full experiment has launched. See [HAL offline imitation](research/hal_offline_imitation.md)
for the protocol and adaptation details.

December 7, 2026. Evaluated V27 at 50k in one local batch of 7,632 paired
doubles games. Master won 83.9% against empty in focal mirrors and beat all 14
specialist tags. Master teams won 61.9% against V24 50k Master, 93.7% against
V26 50k Master, and 24.3% against the V21 900k anchor. V27 won 57.2% of
same-tag focal specialist games against V24 and 33.1% in the full specialist
lineups. See `reports/triage/imitation-v27-50k/summary.md` for the full protocol
and breakdown. This eval leaves the training run on its existing schedule.

December 7, 2026. Prepared V28 from V27 for a stricter full-game human
dataset. The draft preserves V27 eligibility until the player lists are
curated. Planned follow-up ablations enable AWR and return conditioning
individually on V27-derived configs with matching reward settings for those
two runs. The three comparisons will use 50k checkpoints.

December 7, 2026. Added 31 explicitly archived players to the V28 whitelist
draft, with six shared, 24 singles-only and Openzmindz doubles-only.
The shared Bowser and Luigi overrides still control those two characters.
The first singles roster review added 72,060 eligible perspectives
across 71,609 games. V28 remains a draft.

December 8, 2026. The second V28 singles roster review added four marked
codes and 2,774 eligible perspectives.
The temporary synthetic singles profile filter was reverted after the matchup
review. V28 uses all previously eligible synthetic singles perspectives.
The follow-up keeps the existing supervised sides and excludes profiles at
least eight points behind the leader in nine checkpoint pairings. Ranked
Master singles are capped at one third of Sheik draws and half of Puff
and Peach draws within their human singles pools.

December 8, 2026. Enabled optional teammate name conditioning for V28.
The 18/6 preflight passed on real train and holdout windows with the full
policy and critic. Teammate tags affected policy predictions and left the
critic unchanged. V27 50k and V21 900k still loaded and sampled. See
`reports/triage/imitation-v28-teammate/preflight.log`.

December 8, 2026. Launched `doubles_imitation_v28` fresh with the audited
30M-window character budgets, stricter replay filters and teammate conditioning
at 18/6. Warm training ran at 4.69–4.76 updates/s with 9–10 ms data wait and
zero Discord pauses during the initial check. At 2,720 updates the train
and held-out batch policy losses were 0.8826 and 0.8733, and the rolling
checkpoint had been refreshed. W&B run `4xwkllti` and
`experiments/jax/doubles_imitation_v28/` retain the metrics and launch
snapshot. The numbered 50k checkpoint is the planned ablation comparison.


December 8, 2026. Stopped V29 and withdrew the provisional V27 baseline
decision after finding that the first V28 evaluation supplied Mixed as a
teammate identity. The replacement compares the two numbered 50k checkpoints
in 7,840 head-to-head games. All 28 team compositions per model play each
opposing composition across five stages and both side assignments. V28 uses
its teammate's named profile for specialist partners and the unknown identity
code for Mixed partners. The run stopped after 7,822 games with 18 left.
V28 won 45.2% overall (paired 95% interval 43.9–46.6%), 48.2% with two
generalists per team, 44.2% with one specialist per team, and 33.0% with
two specialists per team. The result favors V27 at 50k. Training ablations
remain on hold. See
`reports/triage/imitation-ablations-20261208/v27-v28-matchups/report.md`.

December 8, 2026. The subsequent 50k ablation sequence selected V31 as the
imitation baseline. V31 added AWR to V30 and won 58.47% of 7,840 games against
V30, including 69.32% with two Mixed players per team. The separate direct
comparison against V27 was 53.88% (paired 95% interval 52.59–55.20%). V32 with
return conditioning won 42.98% against V31. V33 Muon was stopped during startup
after the warm learner step settled near 462 ms. V31 retains AdamW. The AWR
strength comparisons did not measure edgeguard or recovery conversion. The
[ablation report](../reports/triage/imitation-ablations-20261208/v30-sequence.md)
records the protocol, throughput, disposition, and proposed source-mix controls.

December 9, 2026. Completed a local, replay-only pilot using the frozen V27
350k separate value network (`step_000350000.pkl`). The hypothesis was that
realized minus predicted discounted return might distinguish Cody, Aklo and
Hax beyond wins and stock differential against Zain’s Marth. The fixed sample
contains 24 completed games from six recording days per Fox, scored under the
same `Master Player` conditioning. Day-weighted return residuals were −0.070
for Cody, −0.406 for Aklo and −0.361 for Hax. Cody led on both the residual and
the scoreboard. The day bootstrap did not separate Aklo and Hax by residual.
The current catalog split marks one game as held out, so this is an
exploratory corpus comparison. The successful local CPU run took 52.5 seconds
and used no training-host compute. The remaining question is whether these
residuals identify useful windows beyond simple outcome features.
[Protocol, scores and logs](../reports/triage/zain-fox-value-v27-20261209/report.md).

December 11, 2026. Resumed V38 from `best.pkl` at step 480,000
(`eval.policy.loss = 0.679242`). The continuation restores AdamW state
and the corpus position at epoch 1.619739. The learning rate follows a
50,000-update cosine from 2e-4 to 2e-5, then stays at 2e-5.
Step 480,001 ran at 2e-4 and saved successfully. The continuation has
separate checkpoints and logs in
`experiments/jax/doubles_imitation_v38/decay-480k/` and W&B run `on0u6nmp`.
The question is whether the tail improves the RL starting policy. Gameplay
and RL warm-start comparisons are pending.

December 12, 2026. The V38 continuation from 300k stopped at 380k after
leveling off at the LR floor. On the fixed V27 doubles slate, constant-LR
300k scored 66.4%, early-decay 350k and 370k scored 58.7% and 58.9%, and
late-decay 675k scored 53.3% (3,360 games each).

V38 300k then completed 1,000 accepted 18/6 PPO updates in 768 native
environments. The 500- and 1,000-update checkpoints won 73.3% and 81.8%
against their base in 960 side-swapped doubles games each. At 1,000 updates
the results were 71.6% for Mixed teams, 80.3% with one specialist per team,
and 93.4% with two. Warm throughput was about 25,000 physical frames/s.
Results and configs are in `reports/triage/v38-frameskip-rl-20261211/`;
W&B run `m258wm58` holds the training metrics.

## Decisions and evidence

| Topic | Canonical record |
| --- | --- |
| Current V58 and its earlier annealed run | [V58](research/v58.md) |
| V57, fixed-KL controls and charge-retention diagnostics | [V57](research/v57.md) |
| V56 and its fixed-hold plateau | [V56](research/v56.md) |
| V55 win-only training and historical strength | [V55](research/v55_win_only_2026_09_30.md) |
| A–J team-practice experiments | [Research index](research/README.md) |
| Abandoned shared-critic K; implementation removed | [K](research/shared_critic_k_2026_10_08.md) |
| Separate-critic capacity and readiness checks | [Critic readiness](research/critic_readiness_2026_10_09.md) |
| Deferred combo replay proposal; no active replay learner | [Design and unresolved questions](research/combo_replay_design_2026_10_08.md) |
| All launches, corrections, negative results and operational history | [Dated history](experiment_history/README.md) |

Full-game strength and the user's coordination observations are separate
criteria. Online practice metrics, critic accuracy, entropy and KL do not by
themselves establish playing strength. Preserve failed experiments and dated
corrections; do not revive their settings from an old “running” entry.

## Implementation references

[Scenarios](sim_scenarios.md), [outcome semantics](scenario_outcomes.md),
[rewards](rewards.md), [combo practice](combo_practice.md),
[edgeguards](edgeguard_practice.md), [team saves](team_save_practice.md),
[dynamic names](dynamic_character_names.md), [controller nerfs](controller_nerfs.md),
[checkpoint league](checkpoint_league.md), and [win prediction](win_probability.md).

## Updating the record

Keep this page short. Update the current state only for material changes.
Put each experiment's detailed evidence in its canonical research report;
dated history should link to that evidence rather than duplicate it. Keep
unique operational decisions, artifact paths and corrections in dated history.
Raw logs, checkpoints and launch scripts remain in ignored artifact directories.
Recording a result does not authorize a new run or a change to training.
