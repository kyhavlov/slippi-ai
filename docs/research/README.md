# Research and experiment reports

Start with the [current experiment index](../experiment_journal.md).
Each report retains its original question, evidence, limitations and dated
corrections. Historical recipes and proposals are not active defaults.

For the transition from imitation V92b to RL V73, see the
[December 29 record](../experiment_history/2026-12-29.md).
The shared critic in V73 is separate from the retired K experiment.

| Report | Record |
| --- | --- |
| Reviewing human target-switch opportunities | [Review criteria and corrections](target_switch_review.md) |
| Exploration proposals | [Research notes](exploration_ideas.md) |
| Offline singles intent experiments | [Trajectory clustering](../../scripts/intent_pilot/README.md), [comparison](../../scripts/intent_pilot/sweep/README.md), [event codes](../../scripts/intent_pilot/events/README.md) |
| V64 paired RL comparison and focused Bowser and Luigi checks, December 17, 2026 | [v64_paired_rl_2026_12_17](v64_paired_rl_2026_12_17.md) |
| V38 decay and V40 round robin, December 16, 2026 | [v38_decay_2026_12_16](v38_decay_2026_12_16.md) |
| V40 checkpoint comparison and V38 observation correction, December 16, 2026 | [v40_checkpoints_2026_12_16](v40_checkpoints_2026_12_16.md) |
| Architecture search — 2026-09-17 | [architecture_search_2026_09_17](architecture_search_2026_09_17.md) |
| Cody execution calibration — September 14, 2026 | [cody_execution_calibration](cody_execution_calibration.md) |
| Combo replay design for later implementation | [combo_replay_design_2026_10_08](combo_replay_design_2026_10_08.md) |
| Combo replay: applied buffer audit and proposed 3k integration | [combo_replay_integration_2026_10_07](combo_replay_integration_2026_10_07.md) |
| Frozen-base combo replay survey | [combo_replay_survey_2026_10_07](combo_replay_survey_2026_10_07.md) |
| G/J3k: frozen investigation of advantage credit across rollout boundaries | [credit_audit_gj_2026_10_08](credit_audit_gj_2026_10_08.md) |
| Separate H120/combo-KO critic readiness — October9,2026 | [critic_readiness_2026_10_09](critic_readiness_2026_10_09.md) |
| Generated edgeguard sampler: September 29 polishing audit | [edgeguard_polish_2026_09_29](edgeguard_polish_2026_09_29.md) |
| Edgeguard starts — human replay profile, September 28 | [edgeguard_replay_profile_2026_09_28](edgeguard_replay_profile_2026_09_28.md) |
| Edgeguard sampler breadth: evidence and proposed settings | [edgeguard_sampler_proposal_2026_09_28](edgeguard_sampler_proposal_2026_09_28.md) |
| Uniform edgeguard sampler: implementation and 128-case review | [edgeguard_uniform_review_2026_09_29](edgeguard_uniform_review_2026_09_29.md) |
| Native edgeguard validation — September 28, 2026 | [edgeguard_validation_2026_09_28](edgeguard_validation_2026_09_28.md) |
| Native curriculum environment review — September 28, 2026 | [env_framework_review_2026_09_28](env_framework_review_2026_09_28.md) |
| HAL status and training-speed comparison — 2026-09-17 | [hal_status_2026_09_17](hal_status_2026_09_17.md) |
| Review of newly supplied SGU evidence — September 18, 2026 | [keith_sgu_review_2026_09_18](keith_sgu_review_2026_09_18.md) |
| Model architecture options for Slippi-AI | [model_architecture_research](model_architecture_research.md) |
| Spatial Gating Unit / gMLP investigation — 2026-09-15 | [sgu_architecture_research](sgu_architecture_research.md) |
| SGU plus residual FFN comparison — September 18, 2026 | [sgu_ffn_test_2026_09_18](sgu_ffn_test_2026_09_18.md) |
| SGU fidelity and next-step review — September 18, 2026 | [sgu_fidelity_review_2026_09_18](sgu_fidelity_review_2026_09_18.md) |
| Revised SGU architecture proposal — September 17, 2026 | [sgu_revised_design](sgu_revised_design.md) |
| SGU v23 architecture review — 2026-09-17 | [sgu_v23_architecture](sgu_v23_architecture.md) |
| Shared-critic experiment K — October 8, 2026 | [shared_critic_k_2026_10_08](shared_critic_k_2026_10_08.md) |
| Team/combo baseline A — October 6, 2026 | [team_combo_a_2026_10_06](team_combo_a_2026_10_06.md) |
| Team/combo B on Vast — October 6, 2026 | [team_combo_b_2026_10_06](team_combo_b_2026_10_06.md) |
| E: combo KO credit with critic-only context | [team_combo_e_2026_10_06](team_combo_e_2026_10_06.md) |
| F: continue E from 3k to 9k, halve teacher KL after 6k | [team_combo_f_2026_10_06](team_combo_f_2026_10_06.md) |
| A–D fixed Marth-hold probe — October 6, 2026 | [team_combo_fixed_hold_2026_10_06](team_combo_fixed_hold_2026_10_06.md) |
| Research handoff: learning coordinated team punishes in Slippi-AI | [team_coordination_research_handoff_2026_10_06](team_coordination_research_handoff_2026_10_06.md) |
| G/H: mixed team practice and stronger teacher KL | [team_practice_gh_2026_10_07](team_practice_gh_2026_10_07.md) |
| I/J: more mixed-practice experience and practice-only damage | [team_practice_ij_2026_10_08](team_practice_ij_2026_10_08.md) |
| Mature V49 critic control — October 8, 2026 | [v49_critic_comparison_2026_10_08](v49_critic_comparison_2026_10_08.md) |
| V49 progression and early training dynamics versus V55 | [v49_hold_dynamics_2026_10_06](v49_hold_dynamics_2026_10_06.md) |
| V49 versus V57: initiation, rewards and learning credit — October 11, 2026 | [v49_v57_input_credit_2026_10_11](v49_v57_input_credit_2026_10_11.md) |
| V55 checkpoint history: holding useful options until coordination can improve | [v55_hold_dynamics_2026_10_06](v55_hold_dynamics_2026_10_06.md) |
| V55 practice values at policy update 2,000 — October 1, 2026 UTC | [v55_practice_values_2026_10_01](v55_practice_values_2026_10_01.md) |
| V55 teacher KL as a strength predictor — October 4, 2026 | [v55_teacher_kl_strength_2026_10_04](v55_teacher_kl_strength_2026_10_04.md) |
| V55 fresh joint training — September 30, 2026 | [v55_win_only_2026_09_30](v55_win_only_2026_09_30.md) |
| V56 — October 9, 2026 | [v56](v56.md) |
| V57 — singles, doubles and combo-to-edgeguard practice | [v57](v57.md) |
| V57 combo-attempt duration audit — October 11, 2026 | [v57_attempt_duration_2026_10_11](v57_attempt_duration_2026_10_11.md) |
| V57 ending-rule credit and clock controls — October 11, 2026 | [v57_edgeguard_credit_2026_10_11](v57_edgeguard_credit_2026_10_11.md) |
| Sheik70/80 behavior, advantages and local calibration — October 11, 2026 | [v57_sheik70_80_2026_10_11](v57_sheik70_80_2026_10_11.md) |
| Sheik70/80 after 20k: V57 KL continuations — October 11, 2026 | [v57_sheik70_continuations_2026_10_11](v57_sheik70_continuations_2026_10_11.md) |
| V58 — normal combo practice with singles retained | [v58](v58.md) |
| V58 broad log review — October 12, 2026 | [v58_broad_review_2026_10_12](v58_broad_review_2026_10_12.md) |
| Win-only 7k curriculum credit audit — September 30, 2026 | [win_only_7k_credit_audit_2026_09_30](win_only_7k_credit_audit_2026_09_30.md) |
| Paired critic comparison at practice endings — September 30, 2026 | [win_only_critic_comparison_2026_09_30](win_only_critic_comparison_2026_09_30.md) |
| Pure win/loss joint RL — September 30, 2026 | [win_only_joint_2026_09_30](win_only_joint_2026_09_30.md) |
| Pure win/loss joint RL preparation — September 30, 2026 | [win_only_joint_prep_2026_09_30](win_only_joint_prep_2026_09_30.md) |
| Pure win/loss critic preparation and launch | [win_only_prep_2026_09_29](win_only_prep_2026_09_29.md) |
| Terminal repair and critic-only recalibration — September 30, 2026 | [win_only_terminal_repair_2026_09_30](win_only_terminal_repair_2026_09_30.md) |
