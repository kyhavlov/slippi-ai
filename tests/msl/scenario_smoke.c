#include "runtime/scenario.h"
#include "runtime/punish.h"
#include "runtime/scalar.h"
#include "runtime/context.h"
#include "runtime/observation.h"
#include "runtime/match.h"
#include "ft/fighter.h"
#include "ft/types.h"
#include "ftCommon/forward.h"
#include "ftCommon/ftCo_Fall.h"
#include "mp/mpcoll.h"
#include <baselib/jobj.h>
#include "ftFox/forward.h"
#include "ftPeach/forward.h"
#include "ftSeak/forward.h"
#include "pl/player.h"

#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "scenario check failed at %d: %s\n", __LINE__, #condition); \
    return 1; } } while (0)

static int match_progress(MslCoreMatch* match)
{
    Fighter* fp = GET_FIGHTER(match->fighters[0]);
    int previous_motion = fp->motion_id;
    MslCoreObservation observation;
    int i;
    fp->motion_id = ftCo_MS_CliffCatch;
    for (i = 0; i < 10; ++i) { msl_core_advance_match_frame(); }
    CHECK(match->rules.ledge_grabs[0] == 1);
    fp->motion_id = ftCo_MS_CliffWait;
    msl_core_advance_match_frame();
    CHECK(match->rules.ledge_grabs[0] == 1);
    fp->motion_id = ftCo_MS_CliffCatch;
    msl_core_advance_match_frame();
    CHECK(match->rules.ledge_grabs[0] == 2);
    match->source.player.slots[match->source_slots[0]].stocks = 0;
    CHECK(msl_core_match_write_observation(match, 1, &observation) == 0);
    for (i = 0; i < 4; ++i) {
        if (observation.slots[i].source_player == 0) {
            CHECK(observation.slots[i].ledge_grabs == 2);
        }
    }
    CHECK(observation.match_time == -1.0F);
    match->rules.max_frame = 28800;
    match->extension.clock_offset = 14400;
    CHECK(msl_core_match_write_observation(match, 0, &observation) == 0);
    CHECK(observation.match_time == .5F);
    fp->motion_id = previous_motion;
    match->extension.clock_offset = 0;
    match->rules.max_frame = -1;
    return 0;
}

static int stock_sharing(MslCoreMatch* match)
{
    MslCoreInput input;
    MslScenarioState* state = &match->extension.scenario;
    unsigned i;
    state->active = state->config.stock_stealing = 1;
    for (i = 0; i < 4; ++i) {
        match->source.player.slots[match->source_slots[i]].stocks = 2;
    }
    match->source.player.slots[match->source_slots[0]].stocks = 0;
    match->source.player.slots[match->source_slots[1]].stocks = 0;
    match->source.player.slots[match->source_slots[2]].stocks = 1;
    for (i = 0; i < 119; ++i) {
        memset(&input, 0, sizeof(input));
        msl_scenario_inputs(match, &input);
        CHECK(!input.p[0].buttons && !input.p[1].buttons);
    }
    memset(&input, 0, sizeof(input));
    msl_scenario_inputs(match, &input);
    CHECK(input.p[0].buttons == 0x1000 && !input.p[1].buttons);
    memset(&input, 0, sizeof(input));
    msl_scenario_inputs(match, &input);
    CHECK(!input.p[0].buttons);
    match->source.player.slots[match->source_slots[2]].stocks = 2;
    memset(&input, 0, sizeof(input));
    msl_scenario_inputs(match, &input);
    CHECK(input.p[0].buttons == 0x1000 && input.p[1].buttons == 0x1000);
    match->source.player.slots[match->source_slots[1]].stocks = 1;
    memset(&input, 0, sizeof(input));
    msl_scenario_inputs(match, &input);
    CHECK(!input.p[1].buttons && !state->dead_frames[1]);
    return 0;
}

static int capture(MslCoreMatch* match)
{
    MslScenarioState* state = &match->extension.scenario;
    unsigned i;
    for (i = 0; i < 4; ++i) {
        match->source.player.slots[match->source_slots[i]].stocks = 1;
    }
    state->previous_alive = 4;
    match->source.player.slots[match->source_slots[3]].stocks = 0;
    msl_scenario_finish_frame(match);
    CHECK(state->status.capture_ready);
    CHECK(state->status.sources[0] == 0 && state->status.sources[1] == 1 &&
          state->status.sources[2] == 2 && state->status.sources[3] == 3);
    msl_scenario_finish_frame(match);
    CHECK(!state->status.capture_ready);
    state->previous_alive = 4;
    match->source.player.slots[match->source_slots[0]].stocks = 2;
    msl_scenario_finish_frame(match);
    CHECK(!state->status.capture_ready); /* The missing teammate can borrow. */
    return 0;
}

static int combo_edgeguard_boundary(MslCoreMatch* match)
{
    MslScenarioState* state = &match->extension.scenario;
    Fighter* defender = GET_FIGHTER(match->fighters[0]);
    unsigned enabled, i;
    for (enabled = 0; enabled < 2; ++enabled) {
        memset(state, 0, sizeof(*state));
        state->active = 1;
        state->config.kind = MSL_SCENARIO_COMBO;
        state->config.allow_edgeguard = enabled;
        state->initial_stocks = 1;
        match->rules.ended = 0;
        match->rules.max_frame = -1;
        match->source.player.slots[defender->player_id].stocks = 1;
        defender->victim_gobj = NULL;
        defender->x221C_b6 = 0;
        defender->dmg.x195c_hitlag_frames = 0;
        defender->motion_id = ftCo_MS_Fall;
        defender->ground_or_air = GA_Air;
        defender->cur_pos.x = -100;
        defender->cur_pos.y = 10;
        msl_punish_enable(match, 1, 6, 1800);
        match->extension.punish.victims[0].active = 1;
        match->extension.punish.victims[0].stocks = 1;
        match->extension.punish.victims[0].start_frame = match->frame_id;
        for (i = 0; i < 6; ++i) {
            msl_punish_begin_frame(match);
            msl_punish_finish_frame(match);
            msl_scenario_finish_frame(match);
        }
        CHECK(match->extension.punish.victims[0].end_reason == MSL_PUNISH_AIR_ESCAPE);
        CHECK(state->status.end_reason == (enabled ? 0 : MSL_PUNISH_AIR_ESCAPE));
        if (enabled) {
            defender->motion_id = ftCo_MS_CliffCatch;
            msl_scenario_finish_frame(match);
            CHECK(state->status.end_reason == MSL_PUNISH_LEDGE_ESCAPE);
        }
    }
    return 0;
}

static int edgeguard_boundaries(MslCoreMatch* match, int combo)
{
    MslScenarioState* state = &match->extension.scenario;
    Fighter* defender = GET_FIGHTER(match->fighters[0]);
    MslCoreTerminal terminal;
    unsigned i;
    memset(state, 0, sizeof(*state));
    state->config.kind = combo ? MSL_SCENARIO_COMBO : MSL_SCENARIO_EDGEGUARD;
    state->config.allow_edgeguard = combo;
    state->active = 1;
    state->initial_stocks = 4;
    match->source.player.slots[defender->player_id].stocks = 4;
    defender->victim_gobj = NULL;
    defender->x221C_b6 = 0;
    defender->dmg.x195c_hitlag_frames = 0;
    defender->motion_id = ftCo_MS_Fall;
    defender->ground_or_air = GA_Air;
    defender->cur_pos.x = -100;
    defender->cur_pos.y = 10;
    for (i = 0; i < 30; ++i) { msl_scenario_finish_frame(match); }
    CHECK(!state->status.end_reason); /* Free while offstage is still recovering. */
    GET_FIGHTER(match->fighters[1])->motion_id = ftCo_MS_DeadDown;
    match->source.player.slots[match->source_slots[1]].stocks = 3;
    msl_scenario_finish_frame(match);
    CHECK(!state->status.end_reason); /* An attacker death does not reset. */
    defender->cur_pos.x = 0;
    defender->cur_pos.y = -10;
    for (i = 0; i < 6; ++i) { msl_scenario_finish_frame(match); }
    CHECK(!state->status.end_reason); /* Below-stage freedom is still recovery. */
    CHECK(!state->free_air_frames);
    defender->motion_id = ftCo_MS_AttackAirN;
    for (i = 0; i < 6; ++i) { msl_scenario_finish_frame(match); }
    CHECK(!state->status.end_reason && !state->free_air_frames);
    defender->cur_pos.y = 10;
    defender->motion_id = ftCo_MS_FallSpecial;
    msl_scenario_finish_frame(match);
    CHECK(!state->status.end_reason);
    defender->motion_id = ftCo_MS_Fall;
    defender->x221C_b6 = 1;
    msl_scenario_finish_frame(match);
    CHECK(!state->status.end_reason);
    defender->x221C_b6 = 0;
    for (i = 0; i < 5; ++i) {
        msl_scenario_finish_frame(match);
        CHECK(!state->status.end_reason);
    }
    defender->x221C_b6 = 1;
    msl_scenario_finish_frame(match);
    CHECK(!state->free_air_frames);
    defender->x221C_b6 = 0;
    for (i = 0; i < 5; ++i) {
        msl_scenario_finish_frame(match);
        CHECK(!state->status.end_reason);
    }
    msl_scenario_finish_frame(match);
    CHECK(state->status.end_reason == MSL_PUNISH_AIR_ESCAPE);
    msl_core_match_write_terminal(match, -1, &terminal);
    CHECK(terminal.done && terminal.truncated && !terminal.match_ended);
    state->status.end_reason = 0;
    defender->ground_or_air = GA_Ground;
    defender->motion_id = ftCo_MS_Wait;
    for (i = 0; i < 3; ++i) { msl_scenario_finish_frame(match); }
    CHECK(!state->status.end_reason);
    defender->motion_id = ftCo_MS_DownStandU;
    msl_scenario_finish_frame(match);
    CHECK(!state->status.free_ground_frames);
    defender->motion_id = ftCo_MS_Wait;
    for (i = 0; i < 4; ++i) { msl_scenario_finish_frame(match); }
    CHECK(state->status.end_reason == MSL_PUNISH_GROUND_ESCAPE);
    state->status.end_reason = 0;
    defender->motion_id = ftCo_MS_CliffCatch;
    msl_scenario_finish_frame(match);
    CHECK(state->status.end_reason == MSL_PUNISH_LEDGE_ESCAPE);
    state->status.end_reason = 0;
    defender->motion_id = ftCo_MS_DeadDown;
    msl_scenario_finish_frame(match);
    CHECK(state->status.end_reason == MSL_PUNISH_KO);
    CHECK(match->source.player.slots[defender->player_id].stocks == 4);
    state->status.end_reason = 0;
    state->status.elapsed = 1799;
    defender->ground_or_air = GA_Air;
    defender->motion_id = ftCo_MS_FallSpecial;
    msl_scenario_finish_frame(match);
    CHECK(state->status.end_reason == MSL_PUNISH_TIMEOUT);
    return 0;
}

static int edgeguard_special_recovery(MslCoreMatch* match)
{
    const int recoveries[][3] = {
        { FTKIND_SEAK, ftSk_MS_SpecialHiStart_0, ftSk_MS_SpecialAirHi },
        { FTKIND_FOX, ftFx_MS_SpecialSStart, ftFx_MS_SpecialHiBound },
        { FTKIND_FALCO, ftFx_MS_SpecialSStart, ftFx_MS_SpecialHiBound },
    };
    MslScenarioState* state = &match->extension.scenario;
    Fighter* fp = GET_FIGHTER(match->fighters[0]);
    int kind = fp->kind, motion, air;
    unsigned frame, i;
    fp->cur_pos.x = 0;
    for (i = 0; i < sizeof(recoveries) / sizeof(*recoveries); ++i) {
        fp->kind = recoveries[i][0];
        for (motion = recoveries[i][1]; motion <= recoveries[i][2]; ++motion) {
            for (air = GA_Ground; air <= GA_Air; ++air) {
                state->status.end_reason = 0;
                state->status.free_ground_frames = 3;
                state->free_air_frames = 5;
                fp->motion_id = motion;
                fp->ground_or_air = air;
                for (frame = 0; frame < 8; ++frame) { msl_scenario_finish_frame(match); }
                CHECK(!state->status.end_reason);
                CHECK(!state->status.free_ground_frames && !state->free_air_frames);
            }
        }
    }
    fp->ground_or_air = GA_Ground;
    fp->motion_id = ftCo_MS_Wait;
    for (frame = 0; frame < 3; ++frame) {
        msl_scenario_finish_frame(match);
        CHECK(!state->status.end_reason);
    }
    msl_scenario_finish_frame(match);
    CHECK(state->status.end_reason == MSL_PUNISH_GROUND_ESCAPE);
    state->status.end_reason = 0;
    fp->motion_id = ftFx_MS_SpecialNStart;
    msl_scenario_finish_frame(match);
    CHECK(state->status.end_reason == MSL_PUNISH_GROUND_ESCAPE);
    /* Character-specific motion numbers overlap: this Marth move is not
     * Fox's recovery just because the motion ID matches. */
    state->status.end_reason = state->status.free_ground_frames = 0;
    fp->kind = FTKIND_MARS;
    fp->motion_id = ftFx_MS_SpecialHi;
    msl_scenario_finish_frame(match);
    CHECK(state->status.end_reason == MSL_PUNISH_GROUND_ESCAPE);
    fp->kind = kind;
    return 0;
}

static int edgeguard_actions(MslCoreMatch* match)
{
    const int actions[] = {
        ftCo_MS_Attack11, ftCo_MS_AttackLw4, ftCo_MS_AttackAirN,
        ftCo_MS_GuardOn, ftCo_MS_Guard, ftCo_MS_GuardOff,
        ftCo_MS_GuardSetOff, ftCo_MS_GuardReflect,
        ftCo_MS_EscapeF, ftCo_MS_EscapeN, ftCo_MS_Catch,
        ftFx_MS_SpecialNStart, ftPe_MS_SpecialLw,
    };
    const int forced[] = {
        ftCo_MS_DownBoundU, ftCo_MS_DownStandU, ftCo_MS_DownAttackU,
        ftCo_MS_Passive, ftCo_MS_ShieldBreakFly, ftCo_MS_Furafura,
        ftCo_MS_CaptureWaitHi, ftCo_MS_CaptureCut, ftCo_MS_ThrownLw,
        ftCo_MS_Landing, ftCo_MS_LandingFallSpecial, ftCo_MS_LandingAirN,
    };
    MslScenarioStatus* status = &match->extension.scenario.status;
    Fighter* fp = GET_FIGHTER(match->fighters[0]);
    unsigned i, j;
    match->extension.punish.victims[0].hit_this_frame = 0;
    fp->ground_or_air = GA_Ground;
    fp->cur_pos.x = 0;
    for (i = 0; i < sizeof(actions) / sizeof(*actions); ++i) {
        memset(status, 0, sizeof(*status));
        fp->kind = actions[i] == ftPe_MS_SpecialLw ? FTKIND_PEACH : FTKIND_FOX;
        fp->motion_id = actions[i];
        fp->allow_interrupt = 0;
        msl_scenario_finish_frame(match);
        CHECK(status->end_reason == MSL_PUNISH_GROUND_ESCAPE);
    }
    fp->kind = FTKIND_FOX;
    for (i = 0; i < sizeof(forced) / sizeof(*forced); ++i) {
        memset(status, 0, sizeof(*status));
        fp->motion_id = forced[i];
        for (j = 0; j < 8; ++j) { msl_scenario_finish_frame(match); }
        CHECK(!status->end_reason && !status->free_ground_frames);
    }
    memset(status, 0, sizeof(*status));
    fp->motion_id = ftCo_MS_GuardOn;
    fp->dmg.x195c_hitlag_frames = 1;
    msl_scenario_finish_frame(match);
    CHECK(!status->end_reason);
    fp->dmg.x195c_hitlag_frames = 0;
    msl_scenario_finish_frame(match);
    CHECK(status->end_reason == MSL_PUNISH_GROUND_ESCAPE);
    memset(status, 0, sizeof(*status));
    fp->ground_or_air = GA_Air;
    fp->motion_id = ftCo_MS_AttackAirN;
    fp->cur_pos.x = 100;
    fp->cur_pos.y = 10;
    msl_scenario_finish_frame(match);
    CHECK(!status->end_reason); /* Aerials offstage are still recovery. */
    fp->cur_pos.x = 70; /* Over FD, outside the central half. */
    fp->cur_pos.y = -10;
    msl_scenario_finish_frame(match);
    CHECK(!status->end_reason); /* Below the stage is still recovery. */
    fp->cur_pos.y = 10;
    for (i = ftCo_MS_AttackAirN; i <= ftCo_MS_AttackAirLw; ++i) {
        memset(status, 0, sizeof(*status));
        fp->motion_id = i;
        msl_scenario_finish_frame(match);
        CHECK(status->end_reason == MSL_PUNISH_AIR_ESCAPE);
    }
    return 0;
}

static int edgeguard_last_stocks(MslCoreGameData* data)
{
    MslCoreMatch match;
    MslCoreMatchConfig config = { 0 };
    MslScenarioState scenario = { 0 };
    MslCoreInput input = { 0 };
    unsigned i;
    config.stage_id = 32;
    config.frame_id = -123;
    config.frame_pre_random_seed = config.initial_random_seed = 1;
    config.match_damage_ratio = 1;
    config.num_players = 3;
    config.stock_count = 4;
    config.is_teams = 1;
    for (i = 0; i < 3; ++i) {
        config.players[i].char_id = 1;
        config.players[i].team_id = i > 0;
    }
    scenario.config.kind = MSL_SCENARIO_EDGEGUARD;
    scenario.config.start = MSL_START_FALL;
    scenario.random = 73;
    CHECK(msl_scenario_prepare(&scenario, &config) == 0);
    CHECK(config.stock_count == 1);
    CHECK(msl_core_match_init(&match, data, &config, &input) == 0);
    match.extension.scenario = scenario;
    CHECK(msl_scenario_start(&match) == 0);
    for (i = 0; i < 3; ++i) { CHECK(Player_GetStocks(match.source_slots[i]) == 1); }
    CHECK(match.extension.scenario.initial_stocks == 1);
    msl_core_bind_match_rules(&match.rules);
    Player_SetStocks(match.source_slots[1], 0);
    msl_core_advance_match_frame();
    msl_scenario_finish_frame(&match);
    CHECK(!match.rules.ended && !match.extension.scenario.status.end_reason);
    Player_SetStocks(match.source_slots[2], 0);
    msl_core_advance_match_frame();
    msl_scenario_finish_frame(&match);
    CHECK(match.rules.ended && match.extension.scenario.status.end_reason == MSL_SCENARIO_ATTACKERS_OUT);
    msl_core_match_destroy(&match);
    return 0;
}

static int armada_shine_wall_tech(MslCoreGameData* data)
{
    MslCoreMatch match;
    MslCoreMatchConfig config = { 0 };
    MslScenarioState scenario = { 0 };
    MslCoreInput input = { 0 };
    MslCoreStageEvents events = { 0 };
    Fighter* defender;
    Vec2 left, right, ledge;
    unsigned i;
    int side;

    config.stage_id = MSL_STAGE_YOSHIS_STORY;
    config.frame_id = -123;
    config.frame_pre_random_seed = config.initial_random_seed = 1;
    config.match_damage_ratio = 1;
    config.num_players = 2;
    config.stock_count = 1;
    config.players[0].char_id = config.players[1].char_id = MSL_CHARACTER_FOX;
    config.players[1].team_id = 1;
    scenario.config.kind = MSL_SCENARIO_ARMADA_SHINE;
    scenario.random = 73;
    CHECK(msl_scenario_prepare(&scenario, &config) == 0);
    CHECK(msl_core_match_init(&match, data, &config, &input) == 0);
    match.extension.scenario = scenario;
    CHECK(msl_scenario_start(&match) == 0);
    defender = GET_FIGHTER(match.fighters[0]);
    side = match.extension.scenario.status.side;
    CHECK(msl_match_ledge_bounds(&match, &left, &right));
    ledge = side > 0 ? right : left;

    /* Put Fox on the outside of the charging defender near a stage wall. */
    for (i = 0; i < 2; ++i) {
        Fighter* fp = GET_FIGHTER(match.fighters[i]);
        fp->cur_pos.x = ledge.x + side * (5 + i * 6);
        fp->cur_pos.y = ledge.y - 10;
        fp->prev_pos = fp->cur_pos;
        mpColl_80043680(&fp->coll_data, &fp->cur_pos);
        HSD_JObjSetTranslate(fp->gobj->hsd_obj, &fp->cur_pos);
        ftCo_Fall_Enter(fp->gobj);
        fp->self_vel.x = fp->self_vel.y = 0;
    }
    match.extension.scenario.armada_recovery_frame = 0;
    CHECK(msl_core_match_step(&match, &input, match.random_seed, &events) == 0);
    CHECK(defender->motion_id == ftFx_MS_SpecialHiHoldAir);
    input.p[1].buttons = 0x0200;
    input.p[1].main_y = -80;
    CHECK(msl_core_match_step(&match, &input, match.random_seed, &events) == 0);
    CHECK(match.extension.scenario.status.shine_hit);
    memset(&input, 0, sizeof(input));
    for (i = 0; i < 28 && !match.extension.scenario.status.wall_tech; ++i) {
        CHECK(msl_core_match_step(&match, &input, match.random_seed, &events) == 0);
    }
    CHECK(match.extension.scenario.status.wall_tech);
    CHECK(!match.extension.scenario.armada_last_hit && !match.extension.scenario.status.shine_ko);
    msl_core_match_destroy(&match);
    return 0;
}

int main(int argc, char** argv)
{
    MslCoreGameData data;
    MslCoreMatch match;
    MslCoreMatchConfig config = { 0 };
    MslCoreInput input = { 0 };
    unsigned i;
    if (argc != 2) { return 2; }
    config.stage_id = 32;
    config.frame_id = -123;
    config.frame_pre_random_seed = config.initial_random_seed = 1;
    config.match_damage_ratio = 1;
    config.num_players = 4;
    config.stock_count = 4;
    config.is_teams = 1;
    for (i = 0; i < 4; ++i) {
        config.players[i].char_id = 1;
        config.players[i].team_id = i == 1 || i == 2;
    }
    CHECK(msl_core_game_data_init(&data, argv[1]) == 0);
    CHECK(msl_core_match_init(&match, &data, &config, &input) == 0);
    CHECK(match_progress(&match) == 0);
    CHECK(stock_sharing(&match) == 0);
    CHECK(capture(&match) == 0);
    CHECK(edgeguard_boundaries(&match, 0) == 0);
    CHECK(edgeguard_boundaries(&match, 1) == 0);
    CHECK(edgeguard_actions(&match) == 0);
    CHECK(edgeguard_special_recovery(&match) == 0);
    CHECK(combo_edgeguard_boundary(&match) == 0);
    msl_core_match_destroy(&match);
    CHECK(edgeguard_last_stocks(&data) == 0);
    CHECK(armada_shine_wall_tech(&data) == 0);
    msl_core_game_data_deinit(&data);
    puts("scenario stock sharing, capture eligibility and edgeguard boundaries passed");
    return 0;
}
