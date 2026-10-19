# Scenario termination and learning credit

Updated September 30, 2026 after the win-only curriculum audit and terminal
precedence repair. Native match results take precedence over coincident practice
cuts. Pending death-entry bootstrapping remains intentional; the old blanket
rule that even already-completed practice KOs must bootstrap was incorrect.
The [September 30 audit](research/win_only_7k_credit_audit_2026_09_30.md) records
the evidence; historical decisions and superseded measurements remain in the
[dated journal](experiment_history/2026-09-30.md).

## Common credit rules

All six scenario types use `learner.update_rewards` and the same native C reward
kernel. The global `RewardConfig` supplies defaults; explicit `scenario.reward`
fields override them. Practice reporting does not add an extra reward.

* A **resolved match** pays `+win_reward` to each winning-team perspective and
  `-win_reward` to each losing-team perspective, in addition to ordinary rewards
  on the incoming transition. The return stops there without a critic bootstrap.
  The terminal coefficient is not divided by team size.
* An **artificial cutoff** retains ordinary reward into its final observation and
  bootstraps that observation's critic value. It supplies no direct terminal
  win/loss reward. This includes a pending practice defender KO, even on the last stock,
  when the native match has not yet completed. A coincident actual match result
  pays its terminal reward instead.
* An **unfinished rollout** bootstraps its last observation normally. A rollout
  boundary is not itself an environment reset or a match outcome.
* A **reset** occurs on the step after the final observation. Reward across that
  reset is zero; return calculation prevents the next episode's rewards/value
  from entering the previous one. For a cut, the outgoing reset continuation is
  replaced with the cut state's own value. The actor excludes delayed actions
  that cross a reset; recurrent state and controller execution are reset.

Immediately before a cut, the return is `r_into_cut + gamma * V(cut)`.
Immediately before a resolved win/loss it is `r_other + signed_win_reward`.
The advantage is the return minus the earlier state's value. Thus a win-only
practice KO can have zero immediate reward while still training earlier actions
through the critic. The approximation depends on critic calibration.

An optional `config.value_function.combo_context` conditions only the critic on
whether a combo attempt is active. It adds a zero-initialized value correction
using the existing critic features; actor inputs and parameters are unchanged.
The ordinary head learns the shared game rewards and the correction learns the
extra combo rewards with separate squared-error targets; the policy advantage
uses their sum. This prevents extra KO credit from directly training the
ordinary head toward the larger practice payoff. At an artificial cutoff the
correction is disabled, but the ordinary critic value still bootstraps.
Incoming stock/KO reward is retained. Actual game
terminals remove continuation as usual. In team formats, a scenario override
`reward.stock_scale=2` gives a stock event magnitude of one per perspective;
an actual terminal win/loss reward is additive. No reward coefficients change
merely by enabling critic context.

The stock term is detected on entry into death actions, not merely from a stock
counter decrement. At default format scales and `stock_scale=1`, each death is
worth +/-1 in singles or +/-0.5 in any team format, including 2v1. Team-format
stock value does not rise when a teammate is eliminated. Damage and most shaping
terms use living-team normalization when enabled. The per-helper teammate-hit
credit is perspective-specific. Setting only `damage_ratio=0` does not disable
stocks or other shaping; a pure win/loss objective must zero those coefficients
too. All scenarios inherit that change unless explicitly overridden.

## Every scenario

| Scenario | Starting stocks and setup | Ending and outcome | Critic credit |
| --- | --- | --- | --- |
| `1v1` | Four each by default; configurable. | Runs until one side has no stocks, or a configured frame limit. A death with stocks remaining continues through respawn. | Actual winner/loser receives terminal credit; frame limits follow the timeout rules below. |
| `2v2` | Four each by default; configurable. | Runs until an entire team has no stocks, or a frame limit. One teammate's elimination is not a match loss. | Same team terminal outcome for both teammates, including an already eliminated teammate. |
| `2v1`, fresh | One each by default; configurable. Random starting percent 0–100 per player. | Ordinary team match: ends when the lone side is eliminated or both opponents are eliminated, or at a frame limit. One opponent dying does not by itself end the match. | Ordinary match terminal credit, not a practice cutoff. |
| `2v1`, captured (`source`) | Restores a natural 2v1 from a configured doubles bank, retaining captured stocks, percent, position and runtime state. Empty bank falls back to a fresh 2v1. | Same ordinary team-match endings. Capturing an endgame does not terminate the source doubles game. | Same terminal credit after live continuation. Recorded history warms recurrent state and is excluded from actor/value losses. |
| `combo` | Exactly one stock each, two attackers and one grabbed defender. | Defender KO, ground/air/ledge escape, timeout, or actual attacker-team elimination. | Unresolved KO/escape/timeout bootstrap. Any actual completed match pays its result. |
| `edgeguard_1v1` | Current source samples each player's stocks independently from 1 through `stocks` (default maximum 4). Launch/fall/throw starts. | Defender KO, recovery/escape, timeout, or actual attacker elimination. An attacker death with stocks left can continue. | Unresolved KO/recovery/timeout bootstrap. A game-ending KO or attacker elimination pays the actual result. |
| `edgeguard_2v1` | Current source forces all three players to one stock. Launch/fall/throw starts. | Same edgeguard cutoffs. Losing one attacker continues unless another cutoff happens; losing both can complete the match. | Same edgeguard credit rules; actual attacker-team elimination can pay a defender win. |
| `team_save` | Four players at four stocks; recoverer 0–120% (mostly 0–40), sampled saver and free-opponent placement; checked natively (see [team-save practice](team_save_practice.md)). | Recoverer KO, edgeguard-style escape, a 600-frame cap, or the actual match end. Scripted recoverer and hogger inputs are excluded from policy losses. | Same cutoff credit as edgeguards, plus `escape_reward` (default 0.5) paid +/- by team on an escape. |

`combo` and both edgeguard types use the following exact endings. The defender
is source player 0. KO and escape checks precede the attacker-team-out fallback;
the practice report retains that reason, but actual match completion takes
precedence when constructing learning outcomes.

| Ending | Combo condition | Edgeguard condition | Direct win/loss and continuation |
| --- | --- | --- | --- |
| Defender KO | Defender enters a death state, has no stock, or loses stock relative to the punish-window start. | Defender enters a death state or loses stock relative to its sampled initial stock count. | Recorded as a drill KO. Keep incoming ordinary rewards. Pay an actual completed match result; otherwise bootstrap the remaining game. |
| Ledge escape | Defender enters ledge catch or ledge wait. | Same. | No automatic defender win; bootstrap recovery-state value. Ordinary ledge shaping can still apply. |
| Ground escape | Free of forced states and not hit this frame: four consecutive free grounded frames, or an action proving control (attack/shield/dodge/grab/etc.). | Same grace/action rule, additionally excluding recognized recovery/landing lag. | No automatic winner; bootstrap the resulting state. |
| Air escape | Six consecutive free airborne frames, wherever the defender is. | Free onstage aerial attack ends immediately when horizontally over the stage and at/above the lower ledge height; otherwise six free airborne frames in the central half of stage width, at or above the lower ledge height. Recognized recovery lag is excluded. | No automatic winner; bootstrap the resulting state. |
| Timeout | 1,800 frames from the punish-window start, or an earlier configured frame limit. | 1,800 scenario frames, or an earlier configured frame limit. | The drill limit bootstraps while the game is ongoing. An actual match-clock limit follows the configured timeout-adjudication rule. |
| Attacker team out | Native match has ended and no earlier defender-ending reason won priority. | Same. | Resolved terminal: defender +W, attackers -W; simultaneous total elimination is a zero-reward draw. No bootstrap. |

The free-state predicate excludes hitstun, hitlag, being held, death/respawn,
forced throws/captures, knockdown/tech and other imposed status recovery.
Combo deliberately treats voluntary actions as regained control. Edgeguard
adds recovery protection for Sheik up-B, Fox/Falco side-B and up-B, special fall,
ordinary/special landing and aerial landing lag. Being offstage alone does not
end an edgeguard.

All team formats enable automatic stock stealing after a two-second dead wait
if a teammate has more than one stock. The default one-stock combo/fresh 2v1
and current 2v1 edgeguard therefore have no available donor. Eliminated actors
without a possible donor are excluded from policy loss; their value targets can
still learn their team's eventual result.

Frozen-defender and self-play variants change policy ownership, not termination
or reward arithmetic. A teacher defender's rows are excluded from the learner;
self-play defender rows train alongside attackers. Each eligible learning
player-frame has equal weight across scenarios. Policy and value losses each
use a single normalization over their eligible samples before microbatching;
invalid actions and replay warmup stay masked. Equal counts of full 1v1 and
2v2 environments therefore supply twice as many learning samples from 2v2,
before differences in sample eligibility.

## Time limits, draws and reporting

The training layout defaults ordinary games to 28,800 frames (eight minutes),
or unlimited when `infinite_time=True`; a scenario `max_frames` overrides that.
The independent 1,800-frame practice limit still applies with infinite time.

For ordinary match frame limits, `adjudicate_timeouts` defaults to whether the
effective scenario `win_reward` is nonzero, and may be explicitly overridden.
Enabled: assign a winner and terminal reward, then stop the return. Disabled:
bootstrap the cutoff without terminal reward. This is resolved when building
the layout; a later live reward-coefficient edit does not rebuild the setting.

Timeout winner order is: two surviving teammates beat one surviving opponent;
otherwise greater team stock total; otherwise lower summed percent of surviving
players; otherwise lowest physical surviving port. Thus exact timeout ties have
a deterministic winner, not a half-win reward. A unique natural winner takes
precedence over timeout adjudication in the learner outcome adapter.

A simultaneous elimination with no surviving team is a resolved zero-reward
draw, with no bootstrap. A coincident practice reason or clock limit does not
override that result. Enabled actual match-clock adjudication also takes
precedence over practice cuts; disabled adjudication retains a cutoff.

Reporting is separate from credit. Practice `ko_rate` counts defender-KO endings;
escape is not a paid terminal defender win. Ordinary completed-game reporting
can record a stock/percent leader at an unadjudicated frame cutoff even though
the learner treats it as truncated. `result` alone is not a terminal label: the
reward kernel requires `terminal=True`. The current outcome writer leaves the
legacy `episode_terminal` field false; it does not silently zero practice cuts.

## Historical September 29 runtime and verification

The now-retired pinned `qje89hpw` run had four equal groups: 1v1/2v1 edgeguards against a
frozen teacher or a learning defender. All four have **four stocks per player**,
no scenario reward overrides, global terminal coefficient 5, stock coefficient
1, damage .01, and the preserved V53 shaping settings. Its reward half-life is
60 seconds and ordinary time is infinite; practice still has its 30-second cap.
The local one-stock 2v1 / random-stock 1v1 change has not been deployed to it.

Compared the pinned archive's outcome adapter, scenario runtime, practice
reporting, learner, layout builder and value-return code against current files:
identical at that audit. The September 30 outcome adapter subsequently changed
terminal precedence as documented above. Native observation, punish, reward and scalar code were identical.
Native scenario/edgeguard differences are the requested stock changes. Escape
and learning-credit rules above therefore apply to both.

The September 22 V51 continuation audit had already checked 1,403 distinct KO
events. On 637 paired learning-defender events, attacker prediction/actual
remaining return averaged +4.540/+4.531, defender -4.162/-4.530. Top KO tails
averaged 2.794 seconds. This is historical evidence for the approximation and its
known bias; it is not a new calibration measurement of V53 or of a win-only critic.
With multiple defender stocks, the cutoff value includes the continuing game,
not merely the delay until a guaranteed match win.

Verification: 15 existing tests passed in `tests.win_reward_test`,
`tests.jax_value_returns_test` and `tests.sim_scenarios_test`, including native
resets, mixed workers and a tiny learner integration. The initial invocation
omitted `MSL_DATA_DIR`; rerunning against the existing native extracted data
passed. Additional synthetic adapter probes cover all six scenario types,
practice endings, both winners, draws, timeout settings and reset suppression.
A pure win-only return probe retains a nonzero cutoff bootstrap while excluding
a deliberately huge next-episode value. These check implementation arithmetic,
not gameplay strength or critic calibration. Artifacts:
`reports/triage/scenario_credit_audit_20260929/`.

Source anchors:

* `slippi_ai/sim_env/scenarios.py`, `scenario_runtime.py`, `observations.py`,
  `practice.py`, `layout.py`, `endgames.py`, `env.py`.
* `slippi_ai/jax/rl/run_lib.py::ActorConfig.build_layout`,
  `learner.py::update_rewards`, `learner.py::valid_policy_step_mask`,
  `slippi_ai/jax/value_function.py::combat_returns`.
* MSL `src/runtime/scenario.c`, `edgeguard.c::msl_edgeguard_finish_frame`,
  `punish.c::msl_punish_finish_frame`, `observation.c::msl_core_match_write_terminal`,
  `reward.c::msl_reward_compute_batch`, `match.c::msl_core_resolve_match_outcome`.
