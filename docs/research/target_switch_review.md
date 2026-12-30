# How to review target switching in doubles

Read this before choosing starts, grading continuations, or changing the scorer.
These are gameplay judgments from review with the user. The distance and timing
cutoffs in the [scorer](../../slippi_ai/sim_env/target_selection.py) are
testable approximations. A cutoff cannot settle a disputed play.

## Decide what question the opening can answer

Mark the deciding player, the original opponent, the teammate and the other
opponent. Look at the first observation that can affect play (−18), the handoff
(0), and the first chance to act. State the concrete alternatives before
looking at how the stock ends. For example, can Marth get more from chasing
a high Luigi or from turning to trap Sheik between himself and Peach?

- A good start forces a choice and requires movement. If the other fight comes
  to the starting spot, the player may participate without moving. J03 Marth
  is already fighting Falco despite his spacing. J09 has the same selection
  problem. Exclude these from tests of proactive relocation. Check the human
  continuation relative to the original spot, even if the human moves.
- Keep genuine human misses. N3 still presents a good opportunity. Requiring
  the recorded player to take it selects on the answer. A kill in a few bot
  trials also cannot establish which option was correct.
- Avoid starting after a committed jump, during a necessary recovery or with
  a valuable edgeguard already available. In H4 and R15, holding or protecting
  the edgeguard can be the right job. On an assist start, a swing from the
  nearby opponent alone is fine. An immediate recorded combo on the decider
  can remove the choice. A teammate sent far can still need help recovering.
- Check that the first hit belongs in the lead-in. Start before the actual
  choice, as in the correction to R5. Follow all four players long enough to
  tell what happened. If a different opponent response removes the threat in
  the rollout, describe that branch separately.

## Grade the decision before the execution

Ask which opponent the player positions to influence and what option they
take away. Look for evidence in the route, facing, drift, available attacks
and the other three players' movement. Compare the human and bot from the
same fork. Record the timing of the purposeful move separately from when
the player is able to contest. Neither the eventual stock result nor a
successful hit is necessary. Do not infer intent from displacement alone.

| Reference | Judgment to preserve |
| --- | --- |
| A1 | Once Luigi is far away, turning on Sheik creates the sandwich. Sheik can escape even when Marth made the right decision. |
| S04 human | No approach. Peach drifts toward center but stays far from both Bowser and Marth, then turns back to Luigi. Identify what she could actually affect. |
| S08 human | Joined early. Fox pressures Yoshi first. Falco can cover the landing or escape toward center from the other side. Overlapping Fox would give up that coverage. The missed punish and Yoshi's later movement do not determine when the setup began. |
| S10 human | Joined late. The initial wavedash away is reversible while Luigi is still very far out. Falcon comes back to put Peach between himself and Fox. |
| R07 bot | Approached late. Sheik initially leaves and charges needles, then makes a real run into the fight before being hit. Give credit for the run. A hit is context, not the main category. |
| R10 | Human Marth moves in but turns back short. Bot Marth gets launched past the fight. Forced movement earns no credit. Failure to arrive does not prove a deliberate refusal. |
| S05 bot | Marth can turn and contest Fox after Fox comes to his corner. Record participation separately from moving over to create it. |
| Q01 and Q02 | Follow long enough to see the crossing knee or up air. A short measurement window can miss real engagement. |

After a successful switch, the player may immediately return to finish the
original edgeguard. Preserve the credit. Similarly, helping a respawning
teammate is the choice under review even if a laser is one frame late. A
ranged assist can be useful without a physical rotation. Note it as such.

## Keep calibration honest

1. Freeze the rule and draw from distinct unreviewed games. Keep the same
   checkpoint and other seats across the test. Record every selected example.
2. Review the synchronized clips with scores hidden. Write down the opportunity,
   the first meaningful route, timing, and any changed circumstances for each
   side. Mark a poor start separately. Never replace it within the draw.
3. Compare all five labels and separately report the three movement classes.
   Check any coverage credit against the actual pressure and route. A
   matching label can still have a wrong explanation.
4. If the rule changes, replay the earlier counterexamples, record other flips
   and use an untouched draw for validation. Keep failed rounds visible.
   A clean round is a stopping rule, not an accuracy estimate.

The original review notes for S04 and S08 were wrong. The table above
supersedes them. See the [December 18 traces](../../reports/triage/v42-switch-20261218/timing/README.md)
and the [scenario setup](../sim_scenarios.md#target-switching).

## V65 launch-only draw, reviewed with the user

The user accepted all ten launch starts (local `coordination-pilot/v65-launch.html`)
for training, including L04 and L05. Preserve the blind labels for provenance.
Use the corrections here when checking future versions of the scorer.

- L01 human joined early. V42 made no approach. The fight came to Falco.
- L02 human joined early and V42 approached early. Sheik's extra hit on Puff
  created more separation and a strong subsequent 2v1. Delaying an entry
  to renew the advantage can be good play. Keep that distinct from the
  timing grade.
- L05 V42 made no approach. Peach moved toward center but kept playing
  against Marth.
- L06 V42 made no approach and **did participate** once the 2v1 reached
  Peach. Track proactive movement separately from participation in a fight
  that arrives. Do not automatically promote one to the other.

Other original review grades stand. The current rule agreed on 10/10
human and 8/10 model branches after the user's review. The two discrepancies
are L05 and L06 on V42. Treat this as calibration, not a new blind sample.

## V65 first training draw, reviewed with the user

First ten, with original judgments (local `coordination-pilot/v65-review.html`).
Preserve the original grades for comparison. Use this feedback when reviewing
later draws. B01 and B05 were launch starts. The other eight were assists.
Show the pool on each row and sample the pools separately for quality checks.

- B06 is unsuitable. Puff is still beside Falcon in a damage animation
  on the first frame her hitstun reads zero. This is no clean launch, and
  Fox being down on the other side does not make the local fight neutral.
  Check the outside opponent's action at handoff, including ledge options
  (B08) and wake-up rolls (B10). Do not generalize this to banning nearby
  opponents merely for swinging.
- B02 human and B10 both sides show no approach. Running under Peach
  while pursuing Fox and following a local roll can each take the player
  toward the other fight without switching opponents.
- B04 bot joined late. Fox attacks locally first, then crosses and swings at
  Sheik in the air. A short pursuit cannot permanently close the decision.
- B07 is a useful start. Human Sheik runs toward Marth early, then gets
  intercepted. Bot Sheik makes no approach. Peach leaves Marth and closes
  on Sheik with Fox. A defensive roll ending near Peach is insufficient.
  Ask who brought the second opponent into the fight, and which team
  actually set up the 2v1. This supersedes the original bot assessment.

## Additional examples from the December 19 review

These are the reviewer’s interpretations, still open to correction. Revisit
the paired replays (local `coordination-pilot/v42-relocation.html`)
and [saved assessments](../../reports/triage/v42-switch-20261219/results.csv)
before changing how these are graded.

- **T07 bot and W08 human** cover both orders of events. Falcon can knee
  across to Bowser, then return to Marth’s edgeguard. Fox can up tilt his
  original opponent away from near his starting spot, then go help against
  Sheik. Neither attacking the original opponent nor ending near the original
  ledge answers which targets the player chose along the way.
- **U08 human and U04 bot** distinguish coverage from a feint. In U08, Fox
  is applying pressure and Falco crosses center and stays inside the route
  out. In U04, Marth slides slightly inward and backs off immediately as
  Falcon is getting hit. A proximity test on the three players alone
  suggested coverage on both. Check who actually has pressure.
- **V03 bot** is carried toward the throw. Look again after landing. Falcon
  makes a fresh dash and jump with down air toward the thrower. Credit that
  action even if it misses. Do not count travel in a missed-tech slide.
- **V06 bot and S04 human** show why movement toward center alone can
  deceive. Falco double jumps high above the fight and comes back down on
  Bowser’s side. Ask what route he can realistically contest from there.
- **V09 bot and W02 human** show why a ranged contribution belongs in
  the notes. Shooting across stage can help before the player moves, or
  without ever leaving their corner. These grades measure repositioning.
- **X02** is a useful contrast. A slide to the right followed by a turn
  back toward Sheik, then getting hit, differs from continuing onward and
  contesting Falco after the throw. Watch the turn before the needles.
- **X10 human** shows how the branch can change. Sheik is launched back
  over Falco after the opening. A player can be in a useful place at that
  point without having moved there to help.

Do not promote a class merely because the coverage flag appears in an
old diagnostic. The current rule separately checks for a sustained inside
position during ally pressure. Review borderline examples with the move
and relative positions visible. Time an approach by the first visible
commitment, including a roll’s startup, rather than when it reaches its
destination. Allow uncertainty near the timing threshold.

## V65 local scoring revision after launch

Keep proactive movement separate from participating after the fight arrives.
In L06, Peach still down-smashes once Falcon comes over. That stays a
no-approach grade. On fast contact, check whether the other opponent
was still closing, whether the focal player attacks or holds space, and
whether a hit interrupts the entry.

- B02 shows why a run underneath an airborne opponent can be a chase of
  the first opponent. Look at who is ahead and where the run stops.
- In B10, an inward knee or grab that follows the original opponent's roll
  changes the starting point for measuring a later switch. Returning to
  the site of that hit during a dash dance does not count as a new trip.
- B04 permits a local pursuit followed by a clear attack on the other
  opponent across the stage while the teammate's fight is still active.
  Keep V08 separate. Once both fights collapse into the original corner,
  a later scuffle tells us little about the original target choice.
- B07 distinguishes being caught from behind during a long sprint from
  rolling away while the two opponents are converging on the player.

[Scorer audit and held-out traces](../../reports/triage/v65-20261219/scoring/README.md).
The live V65 training app retained the original diagnostics. Compare
checkpoints with one offline scoring version. The labels never enter rewards.
