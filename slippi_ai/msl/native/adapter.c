#include "runtime/scalar.h"
#include "runtime/context.h"
#include "runtime/batch_internal.h"
#include "runtime/reward_events.h"
#include "runtime/experiments/ledge_setup.h"
#include "runtime/experiments/puff_setup.h"
#include "adapter.h"
#include "ft/fighter.h"
#include "ft/ftlib.h"
#include "pl/player.h"
#include "it/types.h"
#include "mp/types.h"
#include "mp/mplib.h"
#include <math.h>
#include <string.h>

_Static_assert(sizeof(MslCombatStats) == 40, "MslCombatStats layout");
_Static_assert(sizeof(MslPunishWindow) == 36, "MslPunishWindow layout");
_Static_assert(sizeof(MslScenarioConfig) == 24, "MslScenarioConfig layout");
_Static_assert(sizeof(MslScenarioStatus) == 28, "MslScenarioStatus layout");

uint32_t msl_adapter_version(void) { return 3; }

void msl_extension_damage(Fighter* attacker, Fighter* victim, float damage, MslDamageKind kind)
{
    switch (kind) {
    case MSL_DAMAGE_FIGHTER:
        msl_reward_fighter_damage(attacker, victim, damage);
        break;
    case MSL_DAMAGE_QUEUED:
        msl_reward_queued_damage(attacker, victim, damage);
        break;
    case MSL_DAMAGE_DIRECT:
        msl_reward_direct_damage(attacker, victim, damage);
        break;
    }
}

void msl_extension_item_contact(Item* item, Fighter* victim)
{
    if (item->kind == It_Kind_Seak_NeedleThrow && ftLib_80086960(item->owner)) {
        msl_reward_needle_contact(GET_FIGHTER(item->owner), victim, item->xD8C_attack_instance);
    }
}

void msl_extension_construct(MslCoreMatch* match)
{
    msl_handoff_reset(&match->extension.handoff);
    memset(match->extension.last_needle_volley, -1, sizeof(match->extension.last_needle_volley));
    memset(match->extension.reward_events, 0, sizeof(match->extension.reward_events));
    memset(match->extension.rest_wake_contacts, 0, sizeof(match->extension.rest_wake_contacts));
    memset(&match->extension.combat, 0, sizeof(match->extension.combat));
    match->extension.clock_offset = 0;
}

void msl_extension_inputs(MslCoreMatch* match, MslCoreInput* input)
{
    msl_scenario_inputs(match, input);
}

void msl_extension_begin_frame(MslCoreMatch* match) { msl_reward_begin_frame(match); }
void msl_extension_after_simulation(MslCoreMatch* match) { msl_reward_finish_frame(match); }
void msl_extension_finish_frame(MslCoreMatch* match) { msl_scenario_finish_frame(match); }

void msl_extension_observe(const MslCoreMatch* match, MslObservation* output)
{
    if (match->extension.scenario.config.kind != MSL_SCENARIO_EDGEGUARD) {
        output->stage.randall.phase_offset = 0;
    }
    if (match->extension.scenario.config.kind >= MSL_SCENARIO_COMBO ||
        match->extension.clock_offset) {
        int practice = match->extension.scenario.config.kind >= MSL_SCENARIO_COMBO;
        int limit = practice ? 8 * 60 * 60 : match->rules.max_frame;
        float elapsed =
            (float)(match->frame_id > 0 ? match->frame_id : 0) + match->extension.clock_offset;
        output->match_time = limit < 0 ? -1.0F : limit == 0 ? 1.0F : fminf(elapsed / limit, 1.0F);
    }
}

bool msl_extension_ended(const MslCoreMatch* match)
{
    return match->extension.scenario.status.end_reason != 0;
}

void msl_extension_terminal(const MslCoreMatch* match, MslTerminal* terminal)
{
    if (msl_extension_ended(match)) {
        terminal->done = 1;
        terminal->truncated =
            match->extension.scenario.status.end_reason != MSL_SCENARIO_ATTACKERS_OUT;
    }
}

void msl_extension_frozen(MslCoreMatch* match)
{
    memset(match->extension.reward_events, 0, sizeof(match->extension.reward_events));
    memset(match->extension.punish.frame_passes, 0, sizeof(match->extension.punish.frame_passes));
}

void msl_extension_before_reset(const MslCoreMatch* match, MslResetState* saved)
{
    *saved = match->extension.scenario;
}

void msl_extension_after_reset(MslCoreMatch* match, const MslResetState* saved)
{
    match->extension.scenario = *saved;
    match->extension.scenario.active = 0;
    memset(&match->extension.scenario.status, 0, sizeof(match->extension.scenario.status));
    msl_punish_enable(match, (1U << match->config.num_players) - 1, 6, 1800);
}

int msl_match_ledge_bounds(const MslCoreMatch* match, Vec2* left, Vec2* right)
{
    const MslMpLibState* map = &match->source.mp_lib;
    unsigned i;
    int found = 0;
    /* mpLib_80051BA8_Floor identifies ledge-bearing floor lines using these
     * authored flags and live collision vertices. Pass-through platforms,
     * including Randall, are not the main stage. */
    for (i = 0; i < (unsigned)map->data->line_count; ++i) {
        const CollLine* line = &map->lines[i];
        const MapLine* source = line->x0;
        unsigned j;
        uint16_t vertices[2] = {source->v0_idx, source->v1_idx};
        if (!(line->flags & CollLine_Floor) || !(line->flags & LINE_FLAG_ENABLED) ||
            (line->flags & LINE_FLAG_EMPTY) || !(source->lo_flags & LINE_FLAG_LEDGE) ||
            (source->lo_flags & LINE_FLAG_PLATFORM)) {
            continue;
        }
        for (j = 0; j < 2; ++j) {
            const Vec2* p = &map->vertices[vertices[j]].pos;
            if (!found || p->x < left->x) {
                *left = *p;
            }
            if (!found || p->x > right->x) {
                *right = *p;
            }
            found = 1;
        }
    }
    return found;
}

static MslCoreResult msl_core_batch_scenario_configure(MslCoreBatch* batch,
                                                       const MslScenarioConfig* configs,
                                                       const uint8_t* mask)
{
    uint32_t i;
    if (batch == NULL || configs == NULL) {
        return MSL_CORE_INVALID_ARGUMENT;
    }
    for (i = 0; i < batch->match_count; ++i) {
        if ((!mask || mask[i]) && !msl_scenario_validate(&configs[i])) {
            return MSL_CORE_INVALID_ARGUMENT;
        }
    }
    for (i = 0; i < batch->match_count; ++i) {
        if (!mask || mask[i]) {
            MslScenarioState* state = &batch->matches[i].extension.scenario;
            memset(state, 0, sizeof(*state));
            state->config = configs[i];
            state->random = configs[i].random_seed;
            state->status.kind = configs[i].kind;
        }
    }
    return MSL_CORE_OK;
}

static MslCoreResult msl_core_batch_scenario_prepare(MslCoreBatch* batch,
                                                     MslCoreMatchConfig* configs,
                                                     const uint8_t* mask, int force)
{
    uint32_t i;
    if (batch == NULL || configs == NULL) {
        return MSL_CORE_INVALID_ARGUMENT;
    }
    for (i = 0; i < batch->match_count; ++i) {
        if (!mask || mask[i]) {
            if (force) {
                batch->matches[i].extension.scenario.prepared = 0;
            }
            if (msl_scenario_prepare(&batch->matches[i].extension.scenario, &configs[i])) {
                return MSL_CORE_INVALID_ARGUMENT;
            }
        }
    }
    return MSL_CORE_OK;
}

MslCoreResult msl_extension_start(MslCoreBatch* batch, const uint8_t* mask)
{
    uint32_t i;
    for (i = 0; i < batch->match_count; ++i) {
        if ((!mask || mask[i]) && msl_scenario_start(&batch->matches[i])) {
            return MSL_CORE_INVALID_STATE;
        }
    }
    return MSL_CORE_OK;
}

static MslCoreResult msl_core_batch_scenario_status(const MslCoreBatch* batch,
                                                    MslScenarioStatus* status)
{
    uint32_t i;
    if (batch == NULL || status == NULL) {
        return MSL_CORE_INVALID_ARGUMENT;
    }
    for (i = 0; i < batch->match_count; ++i) {
        status[i] = batch->matches[i].extension.scenario.status;
        if (batch->matches[i].rules.truncated && !status[i].end_reason)
            status[i].end_reason = MSL_PUNISH_TIMEOUT;
    }
    return MSL_CORE_OK;
}

MslCoreResult msl_extension_prepare(MslCoreBatch* batch, MslCoreMatchConfig* configs,
                                    const uint8_t* mask)
{
    return msl_core_batch_scenario_prepare(batch, configs, mask, 0);
}

#ifdef MSL_CORE_SHARED
static MslCoreResult msl_punish_write_windows(const MslCoreBatch* batch, MslPunishWindow* windows)
{
    uint32_t i;
    if (batch == NULL || windows == NULL) {
        return MSL_CORE_INVALID_ARGUMENT;
    }
    for (i = 0; i < batch->match_count; ++i) {
        memcpy(windows + (size_t)i * MSL_MAX_PLAYERS, batch->matches[i].extension.punish.victims,
               sizeof(batch->matches[i].extension.punish.victims));
    }
    return MSL_CORE_OK;
}

static MslCoreResult msl_batch_write_combat_stats(const MslCoreBatch* batch, MslCombatStats* stats)
{
    uint32_t i, j;
    if (batch == NULL || stats == NULL) {
        return MSL_CORE_INVALID_ARGUMENT;
    }
    for (i = 0; i < batch->match_count; ++i) {
        const MslCombatState* state = &batch->matches[i].extension.combat;
        for (j = 0; j < MSL_MAX_PLAYERS; ++j) {
            *stats = state->players[j];
            stats->open_punishes = state->pending_damage[j] > 0;
            ++stats;
        }
    }
    return MSL_CORE_OK;
}

static MslCoreResult msl_combo_practice_start_batch(MslCoreBatch* batch,
                                                    const uint32_t* random_seeds,
                                                    const uint8_t* mask, float teammate_range)
{
    uint32_t i;
    if (batch == NULL || random_seeds == NULL) {
        return MSL_CORE_INVALID_ARGUMENT;
    }
    for (i = 0; i < batch->match_count; ++i) {
        if ((mask == NULL || mask[i]) &&
            (!batch->initialized[i] ||
             msl_combo_practice_start_match(&batch->matches[i], random_seeds[i], teammate_range) !=
                 0)) {
            return MSL_CORE_INVALID_STATE;
        }
    }
    return MSL_CORE_OK;
}

static MslCoreResult msl_batch_replay_percent(MslCoreBatch* batch, uint32_t lane,
                                              const uint8_t percent[4])
{
    MslCoreMatch* match = &batch->matches[lane];
    if (!batch->initialized[lane] || match->config.num_players != 4 || !match->config.is_teams) {
        return MSL_CORE_INVALID_STATE;
    }
    for (unsigned i = 0; i < 4; ++i) {
        if (percent[i] > 150 || !match->fighters[i]) {
            return MSL_CORE_INVALID_ARGUMENT;
        }
    }
    msl_core_match_bind(match);
    for (unsigned i = 0; i < 4; ++i) {
        Fighter* fp = GET_FIGHTER(match->fighters[i]);
        ftLib_800870F0(fp->gobj, percent[i]);
        Player_SetHPByIndex(fp->player_id, fp->x221F_b4, percent[i]);
    }
    ++batch->checkpoint_generations[lane];
    return MSL_CORE_OK;
}

static MslCoreResult msl_puff_setup_batch(MslCoreBatch* batch, const MslPuffSetup* starts)
{
    for (uint32_t i = 0; i < batch->match_count; ++i) {
        if (!batch->initialized[i] || msl_puff_setup(&batch->matches[i], &starts[i])) {
            return MSL_CORE_INVALID_STATE;
        }
        ++batch->checkpoint_generations[i];
    }
    return MSL_CORE_OK;
}

static MslCoreResult msl_ledge_setup_batch(MslCoreBatch* batch, const MslLedgeSetup* starts)
{
    for (uint32_t i = 0; i < batch->match_count; ++i) {
        if (!batch->initialized[i] || msl_ledge_setup(&batch->matches[i], &starts[i])) {
            return MSL_CORE_INVALID_STATE;
        }
        ++batch->checkpoint_generations[i];
    }
    return MSL_CORE_OK;
}

typedef struct {
    MslRewardEvent* events;
    uint32_t* passes;
    int8_t* holders;
    MslScenarioStatus* status;
    uint8_t* contacts;
} RolloutRows;

void msl_extension_publish(const MslCoreMatch* match, void* output, size_t row, bool step)
{
    RolloutRows* rollout = output;
    size_t offset = row * MSL_MAX_PLAYERS;
    MslRewardEvent* events = rollout->events + offset;
    uint32_t* passes = rollout->passes + offset;
    if (rollout->holders) {
        for (unsigned i = 0; i < MSL_MAX_PLAYERS; ++i)
            rollout->holders[offset + i] = match->extension.punish.victims[i].previous_holder;
    }
    if (rollout->status) {
        rollout->status[row] = match->extension.scenario.status;
        if (match->rules.truncated && !rollout->status[row].end_reason)
            rollout->status[row].end_reason = MSL_PUNISH_TIMEOUT;
    }
    if (rollout->contacts) {
        const MslCoreCompare* frame = msl_core_match_output(match);
        memcpy(rollout->contacts + 2 * offset, frame->last_hit_by, MSL_MAX_PLAYERS);
        memcpy(rollout->contacts + 2 * offset + MSL_MAX_PLAYERS,
               frame->combo_count, MSL_MAX_PLAYERS);
    }
    if (step) {
        memcpy(events, match->extension.reward_events, sizeof(match->extension.reward_events));
        memcpy(passes, match->extension.punish.frame_passes,
               sizeof(match->extension.punish.frame_passes));
    } else {
        memset(events, 0, sizeof(match->extension.reward_events));
        memset(passes, 0, sizeof(match->extension.punish.frame_passes));
    }
}

MslResult msl_batch_restore_start(MslBatch* batch, uint32_t lane, const void* data, size_t size)
{
    MSL_RUNTIME_ENTRY();
    if (!batch || lane >= batch->size)
        return MSL_INVALID_ARGUMENT;
    MslCoreMatch* match = &batch->runtime->matches[lane];
    MslScenarioState scenario = match->extension.scenario;
    MslResult result = msl_batch_restore(batch, lane, data, size);
    if (result != MSL_OK)
        return result;
    match->extension.scenario = scenario;
    memset(&match->extension.scenario.status, 0, sizeof(match->extension.scenario.status));
    match->extension.scenario.status.kind = scenario.config.kind;
    match->extension.scenario.status.start_frame = match->frame_id;
    match->extension.scenario.previous_alive = 3;
    match->extension.scenario.prepared = 0;
    match->extension.scenario.active = 1;
    return MSL_OK;
}

MslResult msl_batch_combat_stats(const MslBatch* batch, MslCombatStats* stats)
{
    MSL_RUNTIME_ENTRY();
    if (batch == NULL || stats == NULL) {
        return MSL_INVALID_ARGUMENT;
    }
    return (MslResult)(msl_batch_write_combat_stats(batch->runtime, stats));
}

MslResult msl_python_rollout(MslBatch* batch, uint32_t count, const MslInput inputs[],
                             const uint8_t mask[], MslObservation observations[],
                             MslTerminal terminals[], MslRewardEvent events[], uint32_t passes[],
                             const MslMatchConfig configs[], uint8_t fresh[])
{
    MSL_RUNTIME_ENTRY();
    if (!batch || !events || !passes || (configs == NULL) != (fresh == NULL)) {
        return MSL_INVALID_ARGUMENT;
    }
    RolloutRows rows = {.events = events, .passes = passes};
    if (count == 1 && fresh) {
        // Batch simultaneous episode starts together to reuse identical resets.
        MslResult result =
            msl_batch_step_and_reset(batch, configs, inputs, mask, observations, terminals, fresh);
        if (result != MSL_OK)
            return result;
        for (uint32_t i = 0; i < batch->size; ++i) {
            msl_extension_publish(&batch->runtime->matches[i], &rows, i,
                                  !fresh[i] && (!mask || mask[i]));
        }
        return MSL_OK;
    }
    MslWindow rollout = {.mask = mask,
                         .extension_output = &rows,
                         .owner = batch,
                         .configs = configs,
                         .fresh = fresh};
    return (MslResult)(msl_core_batch_step_window(batch->runtime, count, inputs,
                                                  batch->viewpoint_players, observations, terminals,
                                                  &rollout));
}

MslResult msl_python_window(MslBatch* batch, uint32_t count, const MslInput inputs[],
                                    const uint8_t mask[], MslObservation observations[],
                                    MslTerminal terminals[], MslRewardEvent events[],
                                    uint32_t passes[], int8_t holders[], MslScenarioStatus status[],
                                    uint8_t contacts[], const uint8_t lanes[],
                                    const MslMatchConfig configs[], uint8_t fresh[])
{
    MSL_RUNTIME_ENTRY();
    if (!batch || !events || !passes || (configs == NULL) != (fresh == NULL))
        return MSL_INVALID_ARGUMENT;
    RolloutRows rows = {events, passes, holders, status, contacts};
    MslWindow rollout = {.mask = mask, .owner = batch, .extension_output = &rows,
                         .lanes = lanes, .configs = configs, .fresh = fresh};
    return (MslResult)msl_core_batch_step_window(batch->runtime, count, inputs,
                                                 batch->viewpoint_players, observations, terminals,
                                                 &rollout);
}

MslResult msl_python_replay_percent(MslBatch* batch, uint32_t lane, const uint8_t percent[4])
{
    MSL_RUNTIME_ENTRY();
    if (batch == NULL || percent == NULL || lane >= batch->size) {
        return MSL_INVALID_ARGUMENT;
    }
    return (MslResult)(msl_batch_replay_percent(batch->runtime, lane, percent));
}

MslResult msl_python_puff_opening(MslBatch* batch, const struct MslPuffSetup* starts,
                                  uint32_t count)
{
    MSL_RUNTIME_ENTRY();
    if (batch == NULL || starts == NULL || count != batch->size) {
        return MSL_INVALID_ARGUMENT;
    }
    return (MslResult)(msl_puff_setup_batch(batch->runtime, starts));
}

MslResult msl_python_ledge_setup(MslBatch* batch, const struct MslLedgeSetup* starts,
                                 uint32_t count)
{
    MSL_RUNTIME_ENTRY();
    if (batch == NULL || starts == NULL || count != batch->size) {
        return MSL_INVALID_ARGUMENT;
    }
    return (MslResult)(msl_ledge_setup_batch(batch->runtime, starts));
}

MslResult msl_batch_combo_practice_start(MslBatch* batch, const uint32_t random_seeds[],
                                         const uint8_t reset_mask[], float teammate_range,
                                         MslObservation observations[])
{
    MSL_RUNTIME_ENTRY();
    MslCoreResult result;
    if (batch == NULL || observations == NULL) {
        return MSL_INVALID_ARGUMENT;
    }
    result =
        msl_combo_practice_start_batch(batch->runtime, random_seeds, reset_mask, teammate_range);
    if (result != MSL_CORE_OK) {
        return (MslResult)(result);
    }
    return (MslResult)(msl_core_batch_write_observation(
        batch->runtime, batch->viewpoint_players, sizeof(batch->viewpoint_players[0]), observations,
        sizeof(observations[0]), reset_mask, sizeof(reset_mask[0])));
}

MslResult msl_batch_punish_windows(const MslBatch* batch, MslPunishWindow windows[])
{
    MSL_RUNTIME_ENTRY();
    return batch == NULL ? MSL_INVALID_ARGUMENT
                         : (MslResult)(msl_punish_write_windows(batch->runtime, windows));
}

MslResult msl_batch_scenario_configure(MslBatch* batch, const MslScenarioConfig configs[],
                                       const uint8_t mask[])
{
    MSL_RUNTIME_ENTRY();
    return batch == NULL
               ? MSL_INVALID_ARGUMENT
               : (MslResult)(msl_core_batch_scenario_configure(batch->runtime, configs, mask));
}

MslResult msl_batch_scenario_prepare(MslBatch* batch, MslMatchConfig configs[],
                                     const uint8_t mask[])
{
    MSL_RUNTIME_ENTRY();
    uint32_t i, p;
    MslCoreResult result;
    if (batch == NULL || configs == NULL) {
        return MSL_INVALID_ARGUMENT;
    }
    for (i = 0; i < batch->size; ++i) {
        if ((!mask || mask[i]) && msl_translate_config(&configs[i], &batch->configs[i])) {
            return MSL_INVALID_ARGUMENT;
        }
    }
    result = msl_core_batch_scenario_prepare(batch->runtime, batch->configs, mask, 1);
    if (result != MSL_CORE_OK) {
        return (MslResult)(result);
    }
    for (i = 0; i < batch->size; ++i) {
        if (!mask || mask[i]) {
            for (p = 0; p < configs[i].num_players; ++p) {
                configs[i].players[p].character = batch->configs[i].players[p].char_id;
                configs[i].players[p].start_percent = batch->configs[i].players[p].start_percent;
            }
        }
    }
    return MSL_OK;
}

MslResult msl_batch_scenario_status(const MslBatch* batch, MslScenarioStatus status[])
{
    MSL_RUNTIME_ENTRY();
    return batch == NULL ? MSL_INVALID_ARGUMENT
                         : (MslResult)(msl_core_batch_scenario_status(batch->runtime, status));
}

#endif
