# V40 checkpoint evaluation · December 16, 2026

**V38d 550k is the strongest doubles imitation policy in this comparison.**
It beat V40 500k in 499 of 800 games and V38 300k in 528 of 800. The old V38
results depended on missing observations. The controlled check below reproduced
the reversal while holding the simulator constant.

**V40 500k is the strongest V40 candidate by opponent scores.**
It scored 58.8% against 300k and 51.75% against 400k (approximate 95% interval
48.6–54.9%). Its lead over 400k is uncertain. Performance against V27 and
both V38 anchors increased at every 100k checkpoint. V40 training stopped after
the 500k save. The five-evaluation loss average rose from 0.67084 to 0.67128
in the final 25k, despite a good last reading of 0.6704. The single lowest
reading came at 460k. The comparison uses scheduled milestones only.

**Which policy to keep depends on the decision.** V38d is the full-game
reference. V40 500k is worth keeping for RL tests with the new observations.
These results measure imitation strength before RL. V40 changed several
things together, including both the observation set and training schedule.
A match cannot tell us how much of the gap comes from any single change.

- V40 500k’s deficit against V38d was widest when both teams played Mixed
  (30.5% score) and smaller with two specialists each (44.0%). In team
  mirrors, Mixed still won 322/400 against the V40 specialists. Switching
  both players at once measures the team, so this cannot pick the best tag
  for an individual character.
- In the Sheik drill, V40 500k gained most against forward rolls (63.7%
  vs 37.7% for V38d). It regrabbed 304 of 1,476 techs in place vs 118
  for V38d. Overall conversion against missed techs barely changed.
- From the same Armada openings, V40 500k converted more KOs by any
  move (443 vs 400), while the specific shine KO was roughly level
  (112 vs 119). V40’s improvement on recorded Rest wakes also did
  not carry through to the synthesized drill.
- On the five reviewed decisions, V40 500k improved on two Fox cases
  and lost ground on S2. With the same V38d supporting policies, Darkatma
  turned back on S2 in 19/48 attempts compared with 40/48 for V38d.
  Repeated controller samples measure consistency on a particular start.
  Five starts cannot establish a general coordination gain.

## Why the historical result differs

The archived V38 300k vs V27 evaluation pinned an MSL runtime without the stored fighter-state structure. Both checkpoints request this input. The earlier series gave V38 300k 66.4% against V27 over 3,360 games. The subset of that run matching this panel’s compositions, tags and sides scored 65.8%.

In a separate check, the same two V38 models each played V27 under both conditions. The test kept current MSL constant and varied only the stored fighter-state channels for both sides. Each cell has 840 games, with identical policy seeds, simulation seeds, rosters and sides in the two arms. The difference interval treats the 140 underlying matchup groups as the units. Timings are simulated seconds per game. The blank observations are a diagnostic only and excluded from the strength rankings.

| Played vs V27 | Complete % | Blank % | Complete − blank (pp) | Complete length | Blank length |
| --- | ---: | ---: | ---: | ---: | ---: |
| V38 300k | 56.4 | 65.8 | -9.4 [-14.0, -4.8] | 172 | 224 |
| V38d 550k | 76.5 | 53.5 | 23.1 [18.6, 27.6] | 168 | 232 |

## Doubles games

31,760 games, 120 cut off at the tail, 0 reached the frame limit, 3 ties. Percentages score a win as one and a tie as half. Game results include timeout adjudications.

### Head-to-head score (%)

| Row vs column | V27 365k | V38 300k | V38d 550k | V40 100k | V40 200k | V40 300k | V40 400k | V40 500k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V27 365k | – | 44.5 | 22.6 | 75.5 | 56.2 | 45.7 | 36.0 | 32.7 |
| V38 300k | 55.5 | – | 34.0 | 76.2 | 63.5 | 54.2 | 49.9 | 42.9 |
| V38d 550k | 77.4 | 66.0 | – | 87.0 | 76.8 | 69.2 | 66.0 | 62.4 |
| V40 100k | 24.5 | 23.8 | 13.0 | – | 34.5 | 27.4 | 19.9 | 18.2 |
| V40 200k | 43.8 | 36.5 | 23.2 | 65.5 | – | 41.2 | 33.6 | 29.5 |
| V40 300k | 54.3 | 45.8 | 30.8 | 72.6 | 58.8 | – | 43.8 | 41.2 |
| V40 400k | 64.0 | 50.1 | 34.0 | 80.1 | 66.4 | 56.2 | – | 48.2 |
| V40 500k | 67.3 | 57.1 | 37.6 | 81.8 | 70.5 | 58.8 | 51.8 | – |


### Historical opponent

Each checkpoint plays V27 365k on 280 compositions repeated across three profiles, both sides. The original V38 comparison used 560 compositions. This subset halves the stage and character counts exactly. Intervals use the variation across 280 paired groups. The games are fresh on the current simulator.

| Model | Overall with 95% interval | Mixed | One specialist | Two specialists |
| --- | ---: | ---: | ---: | ---: |
| V38 300k | 55.5 [52.9, 58.0] | 57.1 | 56.6 | 52.7 |
| V38d 550k | 77.4 [75.1, 79.6] | 79.6 | 76.1 | 76.4 |
| V40 100k | 24.5 [22.1, 26.9] | 21.2 | 24.6 | 27.5 |
| V40 200k | 43.8 [40.8, 46.7] | 42.3 | 42.0 | 47.0 |
| V40 300k | 54.3 [51.2, 57.3] | 50.8 | 52.3 | 59.7 |
| V40 400k | 64.0 [61.1, 67.0] | 60.2 | 61.8 | 70.2 |
| V40 500k | 67.3 [64.5, 70.0] | 60.9 | 67.0 | 73.9 |


### V38 opponents

Other pairings use 400 compositions in four equal groups played both ways. Cross pairs two Mixed players with two specialists on opposite teams. The models trade team assignments in the return game.

| Model | Opponent | All | Mixed | One specialist | Two specialists | Cross |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V38 300k | V38d 550k | 34.0 | 32.0 | 32.5 | 26.0 | 45.5 |
| V38d 550k | V38 300k | 66.0 | 68.0 | 67.5 | 74.0 | 54.5 |
| V40 100k | V38 300k | 23.8 | 17.0 | 20.0 | 26.0 | 32.0 |
| V40 100k | V38d 550k | 13.0 | 7.0 | 8.5 | 12.0 | 24.5 |
| V40 200k | V38 300k | 36.5 | 27.0 | 33.0 | 45.5 | 40.5 |
| V40 200k | V38d 550k | 23.2 | 13.0 | 17.0 | 32.0 | 31.0 |
| V40 300k | V38 300k | 45.8 | 38.0 | 39.0 | 63.0 | 43.0 |
| V40 300k | V38d 550k | 30.8 | 25.0 | 28.0 | 33.5 | 36.5 |
| V40 400k | V38 300k | 50.1 | 43.0 | 48.0 | 66.5 | 43.0 |
| V40 400k | V38d 550k | 34.0 | 25.0 | 29.5 | 43.5 | 38.0 |
| V40 500k | V38 300k | 57.1 | 45.5 | 58.0 | 76.5 | 48.5 |
| V40 500k | V38d 550k | 37.6 | 30.5 | 35.0 | 44.0 | 41.0 |


### Within-checkpoint team mirrors

Same characters on both teams, 200 starts played twice per checkpoint. Table shows the generalist team’s score against its own specialists, using Master Player on V27 and Mixed otherwise.

| Checkpoint | Generalist score (%) |
| --- | ---: |
| V27 365k | 96.8 [95.0, 98.5] |
| V38 300k | 96.0 [94.1, 97.9] |
| V38d 550k | 95.5 [93.2, 97.8] |
| V40 100k | 83.5 [79.4, 87.6] |
| V40 200k | 79.8 [75.2, 84.3] |
| V40 300k | 79.5 [74.9, 84.1] |
| V40 400k | 80.0 [75.7, 84.3] |
| V40 500k | 80.5 [76.0, 85.0] |


The intervals approximate 95% sampling uncertainty across matchups. They do not cover a fresh training seed. The controller execution follows the imitation checkpoint settings for these games. Scenario evaluations use the shared SDI restriction from the earlier practice tests.

## Sheik tech chase (%)

V61 10k on defense. The same 1,024 starts run across each of the six possible decision alignments. A conversion can be a read. Phase and position repeat, so the 6,144 results are not independent draws.

| Opponent and landing | N | V27 365k | V38 300k | V38d 550k | V40 100k | V40 200k | V40 300k | V40 400k | V40 500k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 6144 | 33.2 | 33.2 | 36.8 | 41.2 | 42.4 | 46.8 | 47.7 | 47.5 |
| Fox  | 2952 | 33.3 | 32.8 | 36.8 | 40.5 | 42.3 | 46.1 | 48.1 | 48.1 |
| Fox missed_tech | 756 | 33.3 | 38.2 | 36.8 | 36.5 | 35.2 | 34.3 | 29.9 | 32.4 |
| Fox tech_back | 660 | 44.5 | 41.8 | 50.0 | 48.6 | 52.9 | 58.6 | 66.8 | 63.8 |
| Fox tech_forward | 810 | 30.5 | 29.5 | 36.7 | 48.4 | 58.1 | 62.0 | 71.4 | 65.1 |
| Fox tech_in_place | 726 | 26.2 | 22.5 | 24.9 | 28.5 | 22.6 | 29.2 | 24.2 | 31.1 |
| Falco  | 3192 | 33.1 | 33.6 | 36.9 | 41.9 | 42.4 | 47.5 | 47.3 | 46.9 |
| Falco missed_tech | 852 | 31.1 | 28.3 | 31.7 | 40.1 | 30.3 | 43.5 | 32.5 | 36.4 |
| Falco tech_back | 828 | 40.6 | 42.0 | 49.2 | 33.0 | 48.4 | 45.4 | 57.9 | 51.3 |
| Falco tech_forward | 762 | 33.5 | 37.4 | 38.8 | 59.7 | 61.9 | 62.5 | 66.4 | 62.3 |
| Falco tech_in_place | 750 | 26.7 | 26.3 | 27.3 | 35.7 | 29.6 | 39.2 | 33.1 | 38.4 |

### Tech in place by offset

The first two columns separate regrabs and other hits. The six offsets show all conversions. Each offset covers the same 246 positions. Offset 0 is a decision at the handoff.

| Model | Grab % | Hit % | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V27 365k | 14.6 | 11.9 | 25.2 | 23.6 | 19.5 | 26.4 | 30.1 | 33.7 |
| V38 300k | 6.5 | 17.9 | 24.0 | 22.4 | 20.3 | 25.6 | 24.8 | 29.3 |
| V38d 550k | 8.0 | 18.2 | 23.6 | 28.0 | 23.6 | 25.2 | 26.0 | 30.5 |
| V40 100k | 11.9 | 20.3 | 31.3 | 32.1 | 32.1 | 33.3 | 31.7 | 32.5 |
| V40 200k | 14.0 | 12.2 | 24.4 | 30.9 | 22.8 | 26.4 | 25.6 | 26.8 |
| V40 300k | 15.8 | 18.5 | 32.9 | 41.9 | 35.4 | 31.3 | 33.3 | 30.9 |
| V40 400k | 17.2 | 11.5 | 27.6 | 41.5 | 26.8 | 26.4 | 25.6 | 24.4 |
| V40 500k | 20.6 | 14.2 | 35.0 | 47.6 | 32.5 | 31.7 | 29.3 | 32.9 |

## Generated practice (%)

1,024 starts per row and checkpoint. The other roles are played by V61 10k under the same SDI-only execution settings. The two combo rows use identical starts. Survival is the fraction without a KO during the exercise.

| Task | V27 365k | V38 300k | V38d 550k | V40 100k | V40 200k | V40 300k | V40 400k | V40 500k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Team combo KO | 27.9 | 25.8 | 30.7 | 25.9 | 28.0 | 30.6 | 31.3 | 29.8 |
| Combo + edgeguard KO | 34.2 | 31.9 | 38.3 | 31.3 | 35.2 | 37.6 | 38.7 | 37.0 |
| KO in 1v1 edgeguard | 6.3 | 5.8 | 7.9 | 4.6 | 6.1 | 6.2 | 6.2 | 6.8 |
| KO in 2v1 edgeguard | 32.4 | 32.3 | 33.9 | 26.6 | 28.5 | 30.8 | 30.2 | 32.7 |
| Survive combo | 62.1 | 64.4 | 65.3 | 64.5 | 64.3 | 64.0 | 65.7 | 66.4 |
| Survive 1v1 edgeguard | 68.5 | 68.5 | 73.5 | 62.6 | 67.1 | 71.2 | 70.7 | 72.9 |
| Survive 2v1 edgeguard | 49.2 | 48.7 | 50.8 | 46.4 | 51.1 | 51.1 | 52.2 | 54.9 |
| Rest punish | 20.9 | 20.7 | 23.1 | 17.4 | 18.8 | 21.9 | 24.0 | 26.1 |
| Rest wake | 13.6 | 14.5 | 16.4 | 8.1 | 10.7 | 11.2 | 7.7 | 9.2 |

## Recorded human openings (%)

One rollout per start per checkpoint. V38d controls the opposing side. Armada starts replay the defender’s recovery setup and use the scripted wall tech. A strict shine needs the qualifying hit and KO within 90 frames. Any conversion allows a different finishing hit. The broad grab death count includes other causes. Teammate help is sometimes a poor trade, so a higher technique count alone does not establish better play. These are held out from RL practice. Some source games can have appeared in imitation.

| Task | N | V27 365k | V38 300k | V38d 550k | V40 100k | V40 200k | V40 300k | V40 400k | V40 500k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Armada shine KO | 999 | 7.6 | 8.1 | 11.9 | 5.8 | 7.2 | 11.0 | 11.5 | 11.2 |
| Armada start, any conversion | 999 | 33.7 | 34.7 | 40.0 | 26.8 | 32.1 | 42.1 | 41.7 | 44.3 |
| Other Fox shine KO | 1000 | 3.4 | 4.6 | 5.4 | 3.1 | 3.8 | 3.4 | 4.6 | 4.3 |
| Other Fox, any conversion | 1000 | 15.9 | 14.2 | 18.1 | 11.4 | 13.7 | 15.5 | 17.3 | 19.8 |
| Marth gimp | 1000 | 18.1 | 15.5 | 17.6 | 11.4 | 15.9 | 17.6 | 19.2 | 19.3 |
| Marth dair start, any KO | 1000 | 46.5 | 49.9 | 52.3 | 37.4 | 43.0 | 45.1 | 51.8 | 52.1 |
| Marth up-B start, any KO | 1000 | 33.7 | 34.4 | 41.7 | 28.9 | 35.6 | 37.7 | 41.4 | 43.0 |
| Rest wake and survive | 1000 | 24.1 | 27.1 | 30.7 | 23.5 | 35.4 | 36.4 | 34.5 | 41.4 |
| Shield break wake and survive | 100 | 11.0 | 13.0 | 22.0 | 10.0 | 19.0 | 10.0 | 22.0 | 28.0 |
| Teammate save | 500 | 3.4 | 4.4 | 4.6 | 2.8 | 4.4 | 4.6 | 4.6 | 7.4 |
| Grab break KO | 200 | 2.0 | 2.5 | 5.0 | 7.0 | 7.0 | 10.0 | 10.0 | 10.0 |
| Held opponent dies during rollout | 200 | 29.0 | 32.0 | 42.5 | 37.0 | 38.0 | 41.0 | 45.5 | 40.5 |
| Throw one opponent into the other | 1000 | 19.4 | 18.9 | 20.5 | 17.4 | 20.5 | 20.6 | 20.7 | 23.2 |

### Rest wake by starting separation

Percentages for the recorded starts use absolute horizontal distance from the helper to Puff. Median separation was 26.9 stage units here and 66.6 on generated starts, of which 992 out of 1,024 began at least 40 units apart. Recorded starts give the evaluated policy both teammates against V38d. In the native drill the candidate controls only the helper against V61 while the other roles are fixed to V61. The two tests also have different lead-ins and success criteria.

| Model | <20 (356) | 20 to <40 (332) | ≥40 (312) | Generated, all |
| --- | ---: | ---: | ---: | ---: |
| V27 365k | 26.1 | 24.7 | 21.2 | 13.6 |
| V38 300k | 30.3 | 26.8 | 23.7 | 14.5 |
| V38d 550k | 31.2 | 30.7 | 30.1 | 16.4 |
| V40 100k | 29.8 | 22.9 | 17.0 | 8.1 |
| V40 200k | 39.6 | 36.7 | 29.2 | 10.7 |
| V40 300k | 41.3 | 36.1 | 31.1 | 11.2 |
| V40 400k | 36.2 | 36.4 | 30.4 | 7.7 |
| V40 500k | 46.3 | 41.3 | 35.9 | 9.2 |

## Choosing the other fight

Five reviewed positions, 48 draws on each generalist and 48 on the focal specialist per position. Marth has Zain (Dragunov on V27), Sheik has Darkatma, and Fox has Cody. The decider had the original 54-frame warmup, recorded earlier controls and first free input at +1. No later hit or stock is required. The first comparison changes only the focal policy, leaving the other three seats to V38d. A separate self-play check gives all four seats to the indicated checkpoint.

### Same other three policies (%)

The switch column checks sustained inward movement in the first 36–54 frames. Coverage additionally requires four frames in the complementary lane by +54 to +68, depending on the position. Per-position columns show the initial switch.

| Checkpoint | Switch | Coverage | A1 | S2 | N1 | N2 | N3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V27 365k | 32.7 | 12.3 | 59.4 | 39.6 | 9.4 | 35.4 | 19.8 |
| V38 300k | 40.8 | 12.5 | 57.3 | 34.4 | 15.6 | 63.5 | 33.3 |
| V38d 550k | 37.9 | 13.3 | 58.3 | 52.1 | 13.5 | 42.7 | 22.9 |
| V40 100k | 30.8 | 12.5 | 50.0 | 13.5 | 17.7 | 42.7 | 30.2 |
| V40 200k | 37.9 | 15.4 | 46.9 | 25.0 | 25.0 | 41.7 | 51.0 |
| V40 300k | 40.6 | 15.6 | 54.2 | 28.1 | 20.8 | 56.2 | 43.8 |
| V40 400k | 37.9 | 15.2 | 57.3 | 11.5 | 16.7 | 51.0 | 53.1 |
| V40 500k | 42.1 | 15.2 | 59.4 | 24.0 | 29.2 | 51.0 | 46.9 |


| Checkpoint | Generalist switch | Named switch | S2 generalist | S2 Darkatma | All seats switch | All seats coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V27 365k | 28.3 | 37.1 | 14.6 | 64.6 | 34.2 | 11.0 |
| V38 300k | 34.2 | 47.5 | 8.3 | 60.4 | 40.8 | 10.8 |
| V38d 550k | 31.7 | 44.2 | 20.8 | 83.3 | 36.5 | 13.8 |
| V40 100k | 26.7 | 35.0 | 2.1 | 25.0 | 31.5 | 11.5 |
| V40 200k | 32.1 | 43.8 | 4.2 | 45.8 | 40.8 | 14.2 |
| V40 300k | 33.8 | 47.5 | 8.3 | 47.9 | 44.8 | 17.3 |
| V40 400k | 33.8 | 42.1 | 4.2 | 18.8 | 41.0 | 16.5 |
| V40 500k | 34.6 | 49.6 | 8.3 | 39.6 | 45.2 | 16.0 |


### Exploratory replay sample (%)

476 additional human openings from distinct matches, 425 high launches and 51 teammates held in a grab. Each received four focal rollouts per model, two per profile class, with three V38d seats. Recorded human actions appear once per start. The shared movement diagnostic checks at least 12 units of active progress toward the other fight for three frames, with access requiring four frames within 30 units. These are opportunities, not adjudicated obligations to turn. Source games were already selected for human practice drills, so this sample cannot estimate the rate in ordinary full games.

| Model | Launch move | Launch access | Grab move | Grab access |
| --- | ---: | ---: | ---: | ---: |
| V27 365k | 52.9 | 22.1 | 55.4 | 42.2 |
| V38 300k | 54.0 | 23.8 | 53.9 | 36.8 |
| V38d 550k | 53.8 | 23.6 | 60.3 | 41.2 |
| V40 100k | 53.0 | 23.6 | 57.8 | 40.2 |
| V40 200k | 54.6 | 25.1 | 60.3 | 42.6 |
| V40 300k | 54.9 | 23.2 | 60.3 | 39.2 |
| V40 400k | 54.4 | 24.8 | 60.8 | 46.1 |
| V40 500k | 56.0 | 27.0 | 62.7 | 43.1 |
| Human | 56.9 | 28.0 | 56.9 | 41.2 |


### Other support examples (%)

Movement only, with V38d in the other seats. Especially on E2 and N4 the general rule can undercount help, so these do not enter the primary score. H4 and automatic KO openings are excluded.

| Case | V27 365k | V38 300k | V38d 550k | V40 100k | V40 200k | V40 300k | V40 400k | V40 500k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 | 51.0 | 68.8 | 79.2 | 51.0 | 63.5 | 70.8 | 68.8 | 77.1 |
| H2 | 87.5 | 88.5 | 89.6 | 97.9 | 93.8 | 97.9 | 95.8 | 96.9 |
| H3 | 78.1 | 91.7 | 87.5 | 72.9 | 76.0 | 75.0 | 75.0 | 80.2 |
| E1 | 32.3 | 25.0 | 38.5 | 34.4 | 40.6 | 41.7 | 39.6 | 49.0 |
| E2 | 67.7 | 54.2 | 55.2 | 78.1 | 64.6 | 79.2 | 82.3 | 84.4 |
| E3 | 74.0 | 67.7 | 71.9 | 85.4 | 84.4 | 87.5 | 90.6 | 77.1 |
| N4 | 58.3 | 59.4 | 71.9 | 56.2 | 72.9 | 51.0 | 65.6 | 77.1 |

## Reproduction and limits

- training-host ran one 31,760-game round robin on the RTX PRO 6000. The
  simulation loop took 2,948 seconds. Controllers used 18-frame delay,
  six-frame action chunks and each checkpoint’s own observation mask.
  The 86 CPU simulation workers shared grouped buffers to stay under the
  host file limit. The initial allocation attempt recorded zero games.
- The dedicated control used another 3,360 games with fresh draws. Both
  original V38 comparison logs used the MSL runtime in
  `reports/triage/v38-300k-v27-365k-20261211/msl-runtime`. The control
  shows that missing stored fighter state is sufficient to reverse the
  historical ordering against V27. It cannot establish that every other
  runtime change was immaterial. It has no bearing on which inputs were
  present during training.
- Replay checks rebuilt the 6,800 historical evaluation starts, 999 human
  Armada starts and 12 movement cases from regenerated recordings on the
  current MSL binary. No handoffs were discarded. Checks included role
  order, restore equality, historical input and position comparisons when
  available, and the recorded charge and hit on Armada starts.
- V27 used its original Master Player and available character specialists.
  For drills, replacement tags were confined to V27. The profile choice
  in each V38 and V40 lane stayed the same for checkpoint comparisons.
  In the movement trials, support profiles vary across draws. They match
  across checkpoints within a draw, and can differ between focal tags.
- Full-game IDs, per-game records and metadata are in the training-host
  checkpoint league. The evaluation folder is
  `/mnt/nvme-data/slippi-ai/reports/triage/v40-panel-20261216`. See
  `results/duels/league.json`, `results/stored`, `results/native`,
  `results/tech`, `results/human-*.jsonl` and `results/switch.jsonl`.
  Do not combine the diagnostic games with the full-input league.
