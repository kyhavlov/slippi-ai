`reward_replay_frames.npz` contains 38 pairs of adjacent, final (rollback-deduplicated)
Slippi frames from the user-supplied `Game_20260906T233912.slp`. It includes every
KO transition and 24 distributed damage transitions. Only fields needed by the C
reward kernel are retained; there are no player names, identifiers, or inputs.

`expected_base` was computed with the NumPy reward at commit d2236db1, subtracting
its now-removed extra final-team-stock bonuses. `slippi_frame_ids` records the
original frame numbers. Every column is an independent two-frame transition;
columns must not be concatenated into a continuous match.

The reward regression test applies the 2026-09-09 last-two-stocks rule to three
historical expectations: frame 9699 costs -0.5, frame 13316 earns +0.5, and frame
15712 earns +1.0. Those KOs have full unit cost before team-size normalization.
The archived fixture and its original NumPy goldens remain unchanged.

The fixture tests replay reward arithmetic, scaling, and symmetry. Slippi's final
post-frame rows do not identify every within-frame hit, so this fixture deliberately
contains no inferred handoff events. Native event tests exercise those separately.
