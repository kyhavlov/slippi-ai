#ifndef SLIPPI_MSL_EXTENSION_H
#define SLIPPI_MSL_EXTENSION_H

#include "runtime/punish.h"
#include "runtime/scenario.h"
#include "reward.h"
#include <dolphin/mtx.h>

typedef struct MslExtensionState {
    MslHandoffState handoff;
    MslRewardEvent reward_events[MSL_MAX_PLAYERS];
    int32_t last_needle_volley[MSL_MAX_PLAYERS];
    MslRestWakeContact rest_wake_contacts[MSL_MAX_PLAYERS];
    MslCombatState combat;
    MslPunishState punish;
    MslScenarioState scenario;
    int32_t clock_offset;
} MslExtensionState;

typedef MslScenarioState MslResetState;

int msl_match_ledge_bounds(const MslCoreMatch* match, Vec2* left, Vec2* right);
int msl_combo_practice_start_match(MslCoreMatch* match, uint32_t random_seed, float teammate_range);

#endif
