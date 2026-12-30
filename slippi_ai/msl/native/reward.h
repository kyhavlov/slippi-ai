#ifndef MSL_REWARD_H
#define MSL_REWARD_H

#include <stddef.h>
#include <stdint.h>
#include "api.h"

/* Reward observations are independent of model embeddings and gameplay state.
 * edge_x is supplied by the caller's stage geometry; team IDs are 0 or 1.
 * practice_escape marks the observation that ends a practice attempt with the
 * endangered player (scenario player zero) escaping: 1 when that player is on
 * this frame's team 0, 2 when it is on team 1. */
typedef struct MslRewardPlayer {
    float percent;
    float x;
    float y;
    float handoff_damage;
    float offstage_teammate_damage;
    uint32_t offstage_teammate_hits;
    float rest_wake_damage;
    uint32_t rest_wakes;
    uint32_t teammate_help_hits;
    uint32_t needle_support;
    uint16_t action;
    uint8_t stocks;
    uint8_t team;
    uint8_t invulnerable;
    uint8_t on_ground;
    uint8_t character; /* FighterKind, as in the native observation. */
    uint8_t present;
} MslRewardPlayer;

typedef struct MslRewardFrame {
    float edge_x;
    uint8_t is_teams;
    uint8_t is_resetting;
    uint8_t practice_escape;
    /* This perspective's input into this frame was scenario-scripted; the
     * kernel ignores it and learners exclude the action from policy losses. */
    uint8_t practice_forced;
    MslRewardPlayer players[MSL_MAX_PLAYERS];
} MslRewardFrame;

typedef struct MslRewardConfig {
    float damage_ratio;
    float ledge_grab_penalty;
    float approaching_factor;
    float stalling_penalty;
    float stalling_threshold;
    float zelda_penalty;
    float singles_scale;
    float doubles_scale;
    uint32_t team_size_normalization;
    float handoff_damage_ratio;
    float teammate_hit_discount;
    /* Maximum team spacing advantage per second in four-player doubles.
     * Dense fields must precede stock_scale for paired objective reuse. */
    float coordination_per_second;
    /* Fractions of the team-mode stock price. Zero disables a move. */
    float peach_downsmash_penalty;
    float marth_fsmash_penalty;
    float needle_support_bonus; /* Shared by the attacking team, in stocks per volley. */
    float stock_scale;
    float win_reward;
    /* Paid once, +/- by team, on the transition into a practice escape. */
    float escape_reward;
} MslRewardConfig;

enum {
    MSL_REWARD_DEATH,
    MSL_REWARD_DAMAGE,
    MSL_REWARD_HANDOFF,
    MSL_REWARD_TEAMMATE_HIT,
    MSL_REWARD_LEDGE,
    MSL_REWARD_STALLING,
    MSL_REWARD_ZELDA,
    MSL_REWARD_APPROACH,
    MSL_REWARD_COORDINATION,
    MSL_REWARD_PEACH_DOWNSMASH,
    MSL_REWARD_MARTH_FSMASH,
    MSL_REWARD_NEEDLE_SUPPORT,
    MSL_REWARD_COMPONENTS
};

typedef struct MslRewardComponents {
    float values[MSL_REWARD_COMPONENTS];
} MslRewardComponents;

/* State uses player identities, so two fighters of the same character can
 * hand off a combo. A grab seeds an empty chain without consuming a handoff. */
typedef struct MslHandoffState {
    int8_t attacker[MSL_MAX_PLAYERS];
} MslHandoffState;

/* Accepted events in the last transition. Damage fields belong to the victim;
 * teammate-hit counts belong to the helper. Overlapping help events count once. */
typedef struct MslRewardEvent {
    float handoff_damage;
    float offstage_teammate_damage;
    uint32_t offstage_teammate_hits;
    float rest_wake_damage;
    uint32_t rest_wakes;
    uint32_t teammate_help_hits;
    uint32_t needle_support;
} MslRewardEvent;

/* Accepted Rest contacts await the source hit reaction at frame completion. */
typedef struct MslRestWakeContact {
    float damage;
    uint8_t sources;
    uint8_t offstage;
} MslRestWakeContact;

/* Cumulative analytics indexed by the damaged logical player. Completed
 * punishes exclude sequences still open at the observation/timeout. */
typedef struct MslCombatStats {
    float damage;
    float friendly_fire_damage;
    float handoff_damage;
    float punish_damage;
    uint32_t punishes;
    uint32_t handoffs;
    uint32_t punish_handoffs;
    uint32_t team_punishes;
    uint32_t kill_punishes;
    uint32_t open_punishes;
} MslCombatStats;

typedef struct MslCombatState {
    MslCombatStats players[MSL_MAX_PLAYERS];
    float pending_damage[MSL_MAX_PLAYERS];
    uint32_t pending_handoffs[MSL_MAX_PLAYERS];
} MslCombatState;

MSL_API MslResult msl_batch_combat_stats(const MslBatch* batch, MslCombatStats* stats);

MSL_API void msl_handoff_reset(MslHandoffState* state);
MSL_API void msl_handoff_control(MslHandoffState* state, unsigned victim,
                               int controlled, int holder);
MSL_API float msl_handoff_hit(MslHandoffState* state, unsigned victim,
                             unsigned attacker, const uint8_t teams[],
                             int controlled, int holder, float damage);
MSL_API float msl_reward_transition(const MslRewardFrame* previous,
                                   const MslRewardFrame* next,
                                   const MslRewardConfig* config,
                                   MslRewardComponents* components);
/* Time-major inputs [steps+1, batch], outputs [steps, batch]. Optional scenario
 * IDs select a config per observation; null selects config zero. Either the
 * packed frame or optional logical reset mask suppresses the transition. Terminal
 * results are 0/1 loss/win labels, independent of stock and shaping weights.
 * Components report the original dense terms before final objective scaling. */
MSL_API MslResult msl_reward_compute_batch(
    const MslRewardFrame* frames, size_t steps, size_t batch,
    const MslRewardConfig* configs, size_t config_count,
    const uint32_t* scenario_ids, const uint8_t* resets,
    const float* results, const uint8_t* terminal,
    float* rewards, MslRewardComponents* components);

/* Compute two objectives together, reusing dense components when only stock
 * or terminal weights differ. Baseline configs have the same config_count. */
MSL_API MslResult msl_reward_compute_pair_batch(
    const MslRewardFrame* frames, size_t steps, size_t batch,
    const MslRewardConfig* configs, size_t config_count,
    const uint32_t* scenario_ids, const uint8_t* resets,
    const float* results, const uint8_t* terminal,
    float* rewards, MslRewardComponents* components,
    const MslRewardConfig* baseline_configs, float* baseline_rewards);

/* Optional additive event totals for player zero of each learner perspective.
 * One entry per move, in component order. Only the primary objective counts. */
typedef struct MslSmashStats {
    uint32_t frames;
    uint32_t entries;
    uint32_t refunds;
    float cost;
} MslSmashStats;

/* As above, optionally retaining a per-player offstage streak across rollouts.
 * streaks is caller-owned zero-initialized [batch, MSL_MAX_PLAYERS] when grace
 * is positive. Optional live weights [steps, batch] exclude scripted lead-ins.
 * Paired objectives share one clock and must use the same distance threshold. */
MSL_API MslResult msl_reward_compute_rollout(
    const MslRewardFrame* frames, size_t steps, size_t batch,
    const MslRewardConfig* configs, size_t config_count,
    const uint32_t* scenario_ids, const uint8_t* resets,
    const float* results, const uint8_t* terminal,
    float* rewards, MslRewardComponents* components,
    const MslRewardConfig* baseline_configs, float* baseline_rewards,
    uint32_t grace, uint32_t* streaks, const float* live,
    MslSmashStats* smash_stats);

/* Optional V3 extension. Keep V2 reward layouts intact for pinned evaluations.
 * One clock per learner perspective, not one per fighter in every perspective.
 * Rates are in stocks/sec, ordered like configs followed by baseline_configs.
 * component, if supplied, receives [steps, batch] primary reward contributions. */
typedef struct MslRespawnIdle {
    uint16_t* state;
    const float* rates;
    float* component;
    uint32_t occurrences;
    uint32_t frames;
    double cost;
} MslRespawnIdle;

MSL_API MslResult msl_reward_compute_rollout_with_idle(
    const MslRewardFrame* frames, size_t steps, size_t batch,
    const MslRewardConfig* configs, size_t config_count,
    const uint32_t* scenario_ids, const uint8_t* resets,
    const float* results, const uint8_t* terminal,
    float* rewards, MslRewardComponents* components,
    const MslRewardConfig* baseline_configs, float* baseline_rewards,
    uint32_t grace, uint32_t* streaks, const float* live,
    MslSmashStats* smash_stats, MslRespawnIdle* idle);

#endif
