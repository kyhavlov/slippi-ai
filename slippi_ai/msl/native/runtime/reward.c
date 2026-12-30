#include "reward.h"
#include "runtime/experiments/coordination.h"

#include "ftCommon/forward.h"

#include <math.h>
#include <string.h>

_Static_assert(sizeof(MslRewardPlayer) == 48, "reward player layout");
_Static_assert(sizeof(MslRewardFrame) == 200, "reward frame layout");
_Static_assert(sizeof(MslRewardConfig) == 72, "reward config layout");
_Static_assert(sizeof(MslRewardEvent) == 28, "reward event layout");

void msl_handoff_reset(MslHandoffState* state)
{
    memset(state->attacker, -1, sizeof(state->attacker));
}

void msl_handoff_control(MslHandoffState* state, unsigned victim,
                        int controlled, int holder)
{
    if (victim >= MSL_MAX_PLAYERS || holder >= MSL_MAX_PLAYERS) {
        return;
    }
    if (!controlled) {
        state->attacker[victim] = -1;
    } else if (state->attacker[victim] < 0 && holder >= 0) {
        state->attacker[victim] = (int8_t) holder;
    }
}

float msl_handoff_hit(MslHandoffState* state, unsigned victim,
                      unsigned attacker, const uint8_t teams[],
                      int controlled, int holder, float damage)
{
    int previous;
    float bonus = 0.0F;
    if (victim >= MSL_MAX_PLAYERS || attacker >= MSL_MAX_PLAYERS || damage <= 0) {
        return 0;
    }
    msl_handoff_control(state, victim, controlled, holder);
    previous = state->attacker[victim];
    if (teams[attacker] == teams[victim]) {
        state->attacker[victim] = -1;
        return 0;
    }
    if (controlled && previous >= 0 && previous != (int) attacker &&
        teams[previous] == teams[attacker])
    {
        bonus = damage;
    }
    state->attacker[victim] = (int8_t) attacker;
    return bonus;
}

static int alive(const MslRewardPlayer* player)
{
    return player->present && player->stocks > 0;
}

static int dying(const MslRewardPlayer* player)
{
    return player->action <= 10;
}

static int active(const MslRewardPlayer* player)
{
    return alive(player) && !dying(player);
}

static float offstage(const MslRewardPlayer* player, float edge_x)
{
    float dx = fmaxf(fabsf(player->x) - edge_x, 0);
    float dy = fmaxf(fmaxf(-player->y, player->y - 60.0F), 0);
    return sqrtf(dx * dx + dy * dy);
}

/* The revival platform starts high above the stage. Its descent is
 * involuntary and must not consume any of the offstage grace period. */
static int msl_in_stalling_zone(const MslRewardPlayer* player, float edge_x,
                                float threshold)
{
    return player->action != ftCo_MS_Rebirth &&
           player->action != ftCo_MS_RebirthWait &&
           offstage(player, edge_x) > threshold;
}

/* Charge once when the move starts. A true attack rebound refunds it
 * on the transition into ReboundStop. Ordinary interruptions, shield
 * contact and repeated hitlag frames do not earn a refund. */
static void msl_smash_reward(const MslRewardPlayer* p, const MslRewardPlayer* q,
                             const MslRewardConfig* config, float stock,
                             MslRewardComponents* parts, MslSmashStats* stats)
{
    int component, before, after;
    float penalty;
    if (q->character == FTKIND_PEACH) {
        component = MSL_REWARD_PEACH_DOWNSMASH;
        penalty = config->peach_downsmash_penalty;
        before = p->action == ftCo_MS_AttackLw4;
        after = q->action == ftCo_MS_AttackLw4;
    } else if (q->character == FTKIND_MARS) {
        component = MSL_REWARD_MARTH_FSMASH;
        penalty = config->marth_fsmash_penalty;
        before = p->action >= ftCo_MS_AttackS4Hi && p->action <= ftCo_MS_AttackS4Lw;
        after = q->action >= ftCo_MS_AttackS4Hi && q->action <= ftCo_MS_AttackS4Lw;
    } else {
        return;
    }
    if (penalty > 0) {
        int enter = !before && after;
        int refund = before && q->action == ftCo_MS_ReboundStop;
        float cost = stock * penalty * (enter - refund);
        parts->values[component] += p->team == 0 ? -cost : cost;
        if (stats != NULL) {
            MslSmashStats* move = stats + (component - MSL_REWARD_PEACH_DOWNSMASH);
            move->frames++;
            move->entries += enter;
            move->refunds += refund;
            move->cost += cost;
        }
    }
}

static float reward_transition(const MslRewardFrame* previous,
                            const MslRewardFrame* next,
                            const MslRewardConfig* config,
                            MslRewardComponents* components, unsigned grace_mask,
                            int live, MslSmashStats* smash_stats)
{
    unsigned i, j;
    unsigned count[2] = { 0, 0 };
    float total = 0;
    float scale = next->is_teams ? config->doubles_scale : config->singles_scale;
    MslRewardComponents result = { { 0 } };
    if (next->is_resetting) {
        if (components != NULL) {
            *components = result;
        }
        return 0;
    }
    for (i = 0; i < MSL_MAX_PLAYERS; ++i) {
        const MslRewardPlayer* p = &previous->players[i];
        if (p->team > 1 || next->players[i].team > 1) {
            return NAN;
        }
        if (alive(p)) {
            count[p->team]++;
        }
    }
    for (i = 0; i < MSL_MAX_PLAYERS; ++i) {
        const MslRewardPlayer* p = &previous->players[i];
        const MslRewardPlayer* q = &next->players[i];
        unsigned opponents = 0;
        int bad_ledge = 1;
        float cx = 0, cy = 0;
        float divisor, sign, damage, death;
        if (!alive(p)) {
            continue;
        }
        divisor = config->team_size_normalization ? (float) count[p->team] : 2.0F;
        sign = (p->team == 0 ? -1.0F : 1.0F) * scale / divisor;
        death = !dying(p) && dying(q) ? 1.0F : 0.0F;
        /* Team-format stocks retain their price after a teammate is eliminated. */
        result.values[MSL_REWARD_DEATH] += (p->team == 0 ? -1.0F : 1.0F) *
            scale * death / (next->is_teams ? 2.0F : 1.0F);
        damage = fmaxf(q->percent - p->percent, 0);
        result.values[MSL_REWARD_DAMAGE] += sign * config->damage_ratio * damage;
        result.values[MSL_REWARD_HANDOFF] +=
            sign * config->handoff_damage_ratio * q->handoff_damage;

        /* The KO transition belongs to the victim's original team. Later
         * death/respawn positions are not movement or stalling decisions. */
        if (!active(p) || !active(q)) {
            continue;
        }
        result.values[MSL_REWARD_STALLING] += sign *
            (config->stalling_penalty / 60.0F) *
            ((grace_mask & (1U << i)) == 0 &&
             msl_in_stalling_zone(q, next->edge_x, config->stalling_threshold));
        result.values[MSL_REWARD_ZELDA] += sign * config->zelda_penalty *
            (q->character == FTKIND_ZELDA && q->on_ground);
        if (live && next->is_teams &&
            (config->peach_downsmash_penalty > 0 || config->marth_fsmash_penalty > 0)) {
            msl_smash_reward(p, q, config, 0.5F * scale * config->stock_scale,
                             &result, i == 0 ? smash_stats : NULL);
        }
        for (j = 0; j < MSL_MAX_PLAYERS; ++j) {
            const MslRewardPlayer* opponent = &previous->players[j];
            if (opponent->team == p->team || !active(opponent)) {
                continue;
            }
            opponents++;
            cx += opponent->x;
            cy += opponent->y;
            if ((p->x < opponent->x) != (p->x < 0) || opponent->invulnerable) {
                bad_ledge = 0;
            }
        }
        if (opponents == 0) {
            continue;
        }
        /* EDGE_CATCHING is the shared Melee action ID, not a character move. */
        result.values[MSL_REWARD_LEDGE] += sign * config->ledge_grab_penalty *
            (p->action != 252 && q->action == 252 && bad_ledge);
        if (!next->is_teams && count[0] == 1 && count[1] == 1) {
            float dx = cx / opponents - p->x;
            float dy = cy / opponents - p->y;
            float distance = sqrtf(dx * dx + dy * dy) + 1e-6F;
            float approach = (q->x - p->x) * (dx / distance) +
                             (q->y - p->y) * (dy / distance);
            result.values[MSL_REWARD_APPROACH] -=
                sign * config->approaching_factor * approach;
        }
    }
    if (live && next->is_teams && config->needle_support_bonus > 0) {
        /* The first two slots are the observing team. One stock costs half in doubles. */
        result.values[MSL_REWARD_NEEDLE_SUPPORT] = scale * 0.5F * config->needle_support_bonus *
            (next->players[0].needle_support + next->players[1].needle_support);
    }
    if (live && next->is_teams && config->coordination_per_second > 0) {
        result.values[MSL_REWARD_COORDINATION] =
            scale * (config->coordination_per_second / 60.0F) * msl_coordination(next);
    }
    if (next->is_teams && alive(&previous->players[0])) {
        unsigned team = previous->players[0].team;
        float divisor = config->team_size_normalization ? (float) count[team] : 2.0F;
        /* Player zero is the helper's viewpoint. Damage keeps its normal cost;
         * one fixed credit offsets it, without rewarding the recipient. */
        result.values[MSL_REWARD_TEAMMATE_HIT] = scale * config->damage_ratio *
            config->teammate_hit_discount * next->players[0].teammate_help_hits / divisor;
    }
    for (i = 0; i < MSL_REWARD_COMPONENTS; ++i) {
        total += result.values[i];
    }
    if (components != NULL) {
        *components = result;
    }
    if (config->stock_scale != 1.0F) {
        total = config->stock_scale * result.values[MSL_REWARD_DEATH] +
                (total - result.values[MSL_REWARD_DEATH]);
    }
    return total;
}

float msl_reward_transition(const MslRewardFrame* previous,
                            const MslRewardFrame* next,
                            const MslRewardConfig* config,
                            MslRewardComponents* components)
{
    return reward_transition(previous, next, config, components, 0, 1, NULL);
}

/* Count transitions, never observations. Rollouts share their boundary frame.
 * Counters saturate at grace. A return to safety earns a fresh grace period. */
static unsigned stalling_grace_mask(const MslRewardFrame* previous,
                                    const MslRewardFrame* next, float threshold,
                                    uint32_t grace, uint32_t* streak, int live)
{
    unsigned i, mask = 0;
    for (i = 0; i < MSL_MAX_PLAYERS; ++i) {
        const MslRewardPlayer* player = &next->players[i];
        if (!live || !active(&previous->players[i]) || !active(player) ||
            !msl_in_stalling_zone(player, next->edge_x, threshold)) {
            streak[i] = 0;
        } else if (streak[i] < grace) {
            ++streak[i];
        } else {
            continue;
        }
        mask |= 1U << i;
    }
    return mask;
}

/* A full RebirthWait expires into Fall. Voluntary early drops can also
 * enter Fall, so require every platform frame. Count POSTs only once even
 * where adjacent PPO rollouts share a row. Intermediate actions disarm. */
enum {
    HALO_FRAMES = 240,
    IDLE_FALL = HALO_FRAMES + 1,
    IDLE_LANDING,
    IDLE_GRACE_END = IDLE_LANDING + 15,
    IDLE_FIRST,
    IDLE_ONGOING
};

static uint16_t respawn_idle_step(uint16_t state, const MslRewardPlayer* p)
{
    if (!alive(p)) {
        return 0;
    }
    switch (p->action) {
    case ftCo_MS_RebirthWait:
        return state < HALO_FRAMES ? state + 1 : 0;
    case ftCo_MS_Fall:
        return state == HALO_FRAMES || state == IDLE_FALL ? IDLE_FALL : 0;
    case ftCo_MS_Landing:
        return state == IDLE_FALL || state == IDLE_LANDING ? IDLE_LANDING : 0;
    case ftCo_MS_Wait:
        if (state >= IDLE_LANDING && p->on_ground) {
            return state < IDLE_ONGOING ? state + 1 : IDLE_ONGOING;
        }
    }
    return 0;
}

MslResult msl_reward_compute_rollout_with_idle(
    const MslRewardFrame* frames, size_t steps, size_t batch,
    const MslRewardConfig* configs, size_t config_count,
    const uint32_t* scenario_ids, const uint8_t* resets,
    const float* results, const uint8_t* terminal,
    float* rewards, MslRewardComponents* components,
    const MslRewardConfig* baseline_configs, float* baseline_rewards,
    uint32_t grace, uint32_t* streaks, const float* live,
    MslSmashStats* smash_stats, MslRespawnIdle* idle)
{
    size_t t, b, c, variant;
    size_t variants = baseline_configs == NULL ? 1 : 2;
    if ((grace != 0 && streaks == NULL) || frames == NULL || configs == NULL || rewards == NULL || batch == 0 ||
        config_count == 0 || (results == NULL) != (terminal == NULL) ||
        (baseline_configs == NULL) != (baseline_rewards == NULL)) {
        return MSL_INVALID_ARGUMENT;
    }
    if (idle != NULL && (idle->state == NULL || idle->rates == NULL)) {
        return MSL_INVALID_ARGUMENT;
    }
    for (variant = 0; variant < variants; ++variant) {
        for (c = 0; c < config_count; ++c) {
            const MslRewardConfig* config = variant == 0 ? &configs[c] : &baseline_configs[c];
            if (idle != NULL) {
                float rate = idle->rates[variant * config_count + c];
                if (!isfinite(rate) || rate < 0) {
                    return MSL_INVALID_ARGUMENT;
                }
            }
            if (grace && variant && config->stalling_threshold != configs[c].stalling_threshold) {
                return MSL_INVALID_ARGUMENT;
            }
            if (!isfinite(config->teammate_hit_discount) || config->teammate_hit_discount < 0 ||
                !isfinite(config->coordination_per_second) || config->coordination_per_second < 0 ||
                !isfinite(config->peach_downsmash_penalty) || config->peach_downsmash_penalty < 0 ||
                !isfinite(config->marth_fsmash_penalty) || config->marth_fsmash_penalty < 0 ||
                !isfinite(config->needle_support_bonus) || config->needle_support_bonus < 0 ||
                !isfinite(config->stock_scale) || config->stock_scale < 0 ||
                !isfinite(config->win_reward) || config->win_reward < 0 ||
                !isfinite(config->escape_reward) || config->escape_reward < 0 ||
                (config->win_reward != 0 && terminal == NULL)) {
                return MSL_INVALID_ARGUMENT;
            }
        }
    }
    for (t = 0; t < steps; ++t) {
        for (b = 0; b < batch; ++b) {
            size_t index = t * batch + b;
            size_t next = index + batch;
            size_t id = scenario_ids == NULL ? 0 : scenario_ids[next];
            MslRewardComponents shared;
            unsigned grace_mask = 0;
            int playing = live == NULL || live[index] > 0;
            uint32_t* streak = grace ? streaks + b * MSL_MAX_PLAYERS : NULL;
            if (id >= config_count) {
                return MSL_INVALID_ARGUMENT;
            }
            int reset = frames[next].is_resetting || (resets != NULL && resets[next]);
            if (idle != NULL) {
                uint16_t state = idle->state[b];
                if (frames[index].is_resetting || (resets != NULL && resets[index])) {
                    state = 0;
                }
                idle->state[b] = !playing || reset || frames[next].practice_forced ||
                    (terminal != NULL && terminal[next]) ? 0 :
                    respawn_idle_step(state, &frames[next].players[0]);
                if (idle->component != NULL) {
                    idle->component[index] = 0;
                }
            }
            if (reset) {
                if (streak != NULL) {
                    memset(streak, 0, MSL_MAX_PLAYERS * sizeof(*streak));
                }
                rewards[index] = 0;
                if (baseline_rewards != NULL) {
                    baseline_rewards[index] = 0;
                }
                if (components != NULL) {
                    memset(&components[index], 0, sizeof(components[index]));
                }
                continue;
            }
            if (streak != NULL) {
                if (frames[index].is_resetting || (resets != NULL && resets[index])) {
                    memset(streak, 0, MSL_MAX_PLAYERS * sizeof(*streak));
                }
                grace_mask = stalling_grace_mask(&frames[index], &frames[next],
                    configs[id].stalling_threshold, grace, streak, playing);
            }
            for (variant = 0; variant < variants; ++variant) {
                const MslRewardConfig* config = variant == 0 ? &configs[id] : &baseline_configs[id];
                float* output = variant == 0 ? rewards : baseline_rewards;
                /* Smash costs track the stock price. Share only if the price
                 * agrees or those costs are disabled.
                 * Sum in the original order to preserve float arithmetic. */
                if (variant != 0 &&
                    (config->stock_scale == configs[id].stock_scale ||
                     (config->peach_downsmash_penalty == 0 && config->marth_fsmash_penalty == 0)) &&
                    memcmp(config, &configs[id],
                                          offsetof(MslRewardConfig, stock_scale)) == 0) {
                    float total = 0;
                    for (c = 0; c < MSL_REWARD_COMPONENTS; ++c) {
                        total += shared.values[c];
                    }
                    if (config->stock_scale != 1.0F) {
                        total = config->stock_scale * shared.values[MSL_REWARD_DEATH] +
                                (total - shared.values[MSL_REWARD_DEATH]);
                    }
                    output[index] = total;
                } else {
                    output[index] = reward_transition(
                        &frames[index], &frames[next], config, variant == 0 ? &shared : NULL,
                        grace_mask, playing, variant == 0 ? smash_stats : NULL);
                }
                if (variant == 0 && components != NULL) {
                    components[index] = shared;
                }
                if (config->win_reward != 0 && terminal[next]) {
                    if (results[next] != 0.0F && results[next] != 0.5F && results[next] != 1.0F) {
                        return MSL_INVALID_ARGUMENT;
                    }
                    output[index] += config->win_reward * (2.0F * results[next] - 1.0F);
                }
                if (config->escape_reward != 0 && frames[next].practice_escape) {
                    if (frames[next].practice_escape > 2) { return MSL_INVALID_ARGUMENT; }
                    output[index] += frames[next].practice_escape == 1
                        ? config->escape_reward : -config->escape_reward;
                }
                if (idle != NULL && idle->state[b] >= IDLE_FIRST) {
                    float rate = idle->rates[variant * config_count + id];
                    if (rate > 0) {
                        float price = frames[next].is_teams ? 0.5F * config->doubles_scale :
                                                              config->singles_scale;
                        float cost = price * config->stock_scale * (rate / 60.0F);
                        output[index] -= cost;
                        if (variant == 0) {
                            idle->occurrences += idle->state[b] == IDLE_FIRST;
                            idle->frames++;
                            idle->cost += cost;
                            if (idle->component != NULL) {
                                idle->component[index] = -cost;
                            }
                        }
                    }
                }
                if (!isfinite(output[index])) {
                    return MSL_INVALID_STATE;
                }
            }
        }
    }
    return MSL_OK;
}

MslResult msl_reward_compute_rollout(
    const MslRewardFrame* frames, size_t steps, size_t batch,
    const MslRewardConfig* configs, size_t config_count,
    const uint32_t* scenario_ids, const uint8_t* resets,
    const float* results, const uint8_t* terminal,
    float* rewards, MslRewardComponents* components,
    const MslRewardConfig* baseline_configs, float* baseline_rewards,
    uint32_t grace, uint32_t* streaks, const float* live,
    MslSmashStats* smash_stats)
{
    return msl_reward_compute_rollout_with_idle(frames, steps, batch, configs, config_count,
        scenario_ids, resets, results, terminal, rewards, components,
        baseline_configs, baseline_rewards, grace, streaks, live, smash_stats, NULL);
}

MslResult msl_reward_compute_batch(
    const MslRewardFrame* frames, size_t steps, size_t batch,
    const MslRewardConfig* configs, size_t config_count,
    const uint32_t* scenario_ids, const uint8_t* resets,
    const float* results, const uint8_t* terminal,
    float* rewards, MslRewardComponents* components)
{
    return msl_reward_compute_rollout(frames, steps, batch, configs, config_count,
        scenario_ids, resets, results, terminal, rewards, components, NULL, NULL, 0, NULL, NULL, NULL);
}

MslResult msl_reward_compute_pair_batch(
    const MslRewardFrame* frames, size_t steps, size_t batch,
    const MslRewardConfig* configs, size_t config_count,
    const uint32_t* scenario_ids, const uint8_t* resets,
    const float* results, const uint8_t* terminal,
    float* rewards, MslRewardComponents* components,
    const MslRewardConfig* baseline_configs, float* baseline_rewards)
{
    if (baseline_configs == NULL || baseline_rewards == NULL) {
        return MSL_INVALID_ARGUMENT;
    }
    return msl_reward_compute_rollout(frames, steps, batch, configs, config_count,
        scenario_ids, resets, results, terminal, rewards, components,
        baseline_configs, baseline_rewards, 0, NULL, NULL, NULL);
}
