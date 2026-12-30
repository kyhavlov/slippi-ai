#include "runtime/scenario.h"
#include "runtime/scalar.h"
#include "ft/fighter.h"
#include "ft/ftcommon.h"
#include "ft/ftlib.h"
#include "ftCommon/forward.h"
#include "ftFox/forward.h"
#include <math.h>

enum {
    MSL_ARMADA_DEFENDER = 0,
    MSL_ARMADA_FOX = 1,
    MSL_ARMADA_SHINE_KO_FRAMES = 90,
    MSL_ARMADA_TIMEOUT = 240,
};

int msl_armada_shine_prepare(MslScenarioState* state, MslCoreMatchConfig* config)
{
    if (config->num_players != 2 || config->is_teams) { return -1; }
    config->stock_count = 1;
    if (state->prepared) { return 0; }
    state->next_seed = msl_scenario_random(state);
    config->players[0].char_id = msl_scenario_choice(state, 2)
        ? MSL_CHARACTER_FOX : MSL_CHARACTER_FALCO;
    config->players[1].char_id = MSL_CHARACTER_FOX;
    config->players[0].start_percent = msl_scenario_choice(state, 101);
    config->players[1].start_percent = msl_scenario_choice(state, 81);
    state->prepared = 1;
    return 0;
}

int msl_armada_shine_start(MslCoreMatch* match)
{
    static const MslCoreInput neutral = { 0 };
    static const MslCoreStageEvents no_events = { 0 };
    MslScenarioState* state = &match->extension.scenario;
    Fighter* defender = GET_FIGHTER(match->fighters[MSL_ARMADA_DEFENDER]);
    Vec2 left, right, ledge;
    float outside, height, approach;
    int side, low;
    msl_core_match_bind(match);
    if (!msl_match_ledge_bounds(match, &left, &right)) { return -1; }
    side = msl_scenario_choice(state, 2) ? 1 : -1;
    ledge = side > 0 ? right : left;
    low = msl_scenario_choice(state, 3) != 0;
    outside = 12 + (low ? 29 : 16) * msl_scenario_uniform(state);
    height = low ? -54 + 38 * msl_scenario_uniform(state)
                 : -16 + 27 * msl_scenario_uniform(state);
    approach = 1 + 17 * msl_scenario_uniform(state);
    if (msl_scenario_place_ground(match, MSL_ARMADA_DEFENDER, ledge.x - side * 20, -side) ||
        msl_scenario_place_ground(match, MSL_ARMADA_FOX, ledge.x - side * approach, side)) { return -1; }
    ftLib_800868A4();
    match->random.value = state->status.random_seed;
    match->random_seed = state->status.random_seed;
    match->frame_id = -2;
    if (msl_core_match_step(match, &neutral, match->random_seed, &no_events)) { return -1; }
    /* Start after an offstage fall. Use ordinary gravity and up-B entry from
     * the B press; all collision, damage and techs remain native. */
    {
        float vx = side * (.5F - msl_scenario_uniform(state));
        float vy = -.15F - .55F * msl_scenario_uniform(state);
        msl_scenario_place_air(defender, ledge.x + side * outside, ledge.y + height, vx, vy);
    }
    defender->x1968_jumpsUsed = 2;
    state->status.side = side;
    state->status.start = MSL_START_FALL;
    state->armada_ledge_x = ledge.x;
    state->armada_ledge_y = ledge.y;
    state->armada_recovery_frame = 1 + msl_scenario_choice(state, 9);
    state->armada_aim_inside = 5 + msl_scenario_choice(state, 16);
    state->armada_aim_above = 8 + msl_scenario_choice(state, 18);
    state->armada_hit_frame = 0;
    state->armada_upb = 0;
    state->armada_last_hit = 0;
    state->armada_tech_pressed = 0;
    state->armada_charge = 0;
    if (state->config.input_delay <= 24 && (low || msl_scenario_choice(state, 4) == 0)) {
        Fighter* fox = GET_FIGHTER(match->fighters[MSL_ARMADA_FOX]);
        float drop = 0;
        unsigned f;
        /* Start after a jump out toward the defender. Account for the
         * initial uncontrollable frames using Fox's own fall acceleration. */
        for (f = 1; f <= state->config.input_delay + 1U; ++f) {
            drop += fminf(fox->co_attrs.grav * f, fox->co_attrs.terminal_vel);
        }
        msl_scenario_place_air(fox, ledge.x + side * (outside - 10 + 20 * msl_scenario_uniform(state)),
                            ledge.y + height + drop - 8 + 14 * msl_scenario_uniform(state), 0, 0);
        fox->x1968_jumpsUsed = 1;
    }
    return msl_core_match_step(match, &neutral, match->random_seed, &no_events);
}

void msl_armada_shine_inputs(MslCoreMatch* match, MslCoreInput* input)
{
    MslScenarioState* state = &match->extension.scenario;
    const Fighter* defender = GET_FIGHTER(match->fighters[MSL_ARMADA_DEFENDER]);
    MslCoreInputPlayer* pad = &input->p[MSL_ARMADA_DEFENDER];
    unsigned elapsed = state->status.elapsed;
    int side = state->status.side;
    int motion = defender->motion_id;
    int can_recover = (motion >= ftCo_MS_Fall && motion <= ftCo_MS_FallAerialB) ||
        motion == ftCo_MS_DamageFall ||
        (motion >= ftCo_MS_DamageFlyHi && motion <= ftCo_MS_DamageFlyRoll);
    *pad = (MslCoreInputPlayer) { 0 };
    state->status.scripted |= 1U << MSL_ARMADA_DEFENDER;
    if (state->armada_last_hit && !state->armada_tech_pressed &&
        defender->dmg.x195c_hitlag_frames <= 1.0F) {
        /* Press at hitlag exit: a trigger edge during frozen input history
         * can be seen twice and lock out the subsequent wall tech. */
        pad->buttons = 0x0040;
        state->armada_tech_pressed = 1;
        return;
    }
    if (state->armada_charge && !defender->x221C_b6 &&
        defender->motion_id != ftFx_MS_SpecialHiHoldAir &&
        defender->motion_id != ftFx_MS_SpecialAirHi) {
        pad->main_x = -side * 80;
    }
    if (!state->armada_upb && elapsed >= state->armada_recovery_frame &&
        can_recover && !defender->x221C_b6 && defender->dmg.x195c_hitlag_frames == 0) {
        pad->main_x = 0;
        pad->main_y = 80;
        pad->buttons = 0x0200;
        state->armada_upb = 1;
    } else if (defender->motion_id == ftFx_MS_SpecialHiHoldAir) {
        float x = state->armada_ledge_x - side * state->armada_aim_inside - defender->cur_pos.x;
        float y = state->armada_ledge_y + state->armada_aim_above - defender->cur_pos.y;
        float scale = 80 / fmaxf(fabsf(x), fmaxf(fabsf(y), 1));
        pad->main_x = (int8_t) (x * scale);
        pad->main_y = (int8_t) (y * scale);
        state->armada_charge = 1;
    }
}

void msl_armada_shine_damage(MslCoreMatch* match, const Fighter* attacker,
                             const Fighter* victim, int fighter_hit)
{
    MslScenarioState* state = &match->extension.scenario;
    if (victim->gobj != match->fighters[MSL_ARMADA_DEFENDER]) { return; }
    state->armada_upb = 0;
    state->armada_last_hit = fighter_hit &&
        attacker->gobj == match->fighters[MSL_ARMADA_FOX] &&
        (attacker->motion_id == ftFx_MS_SpecialLwStart ||
         attacker->motion_id == ftFx_MS_SpecialAirLwStart) &&
        victim->motion_id == ftFx_MS_SpecialHiHoldAir &&
        state->status.side * (victim->cur_pos.x - state->armada_ledge_x) > 0;
    if (state->armada_last_hit) {
        state->armada_hit_frame = state->status.elapsed;
        state->armada_tech_pressed = 0;
        state->status.shine_hit = 1;
    }
}

void msl_armada_shine_finish_frame(MslCoreMatch* match)
{
    MslScenarioState* state = &match->extension.scenario;
    const Fighter* defender = GET_FIGHTER(match->fighters[MSL_ARMADA_DEFENDER]);
    if (defender->motion_id == ftCo_MS_PassiveWall || defender->motion_id == ftCo_MS_PassiveWallJump) {
        state->status.wall_tech = 1;
        state->armada_last_hit = 0;
        state->armada_upb = 0;
    }
    msl_edgeguard_finish_frame(match);
    if (state->status.elapsed >= MSL_ARMADA_TIMEOUT && !state->status.end_reason) {
        state->status.end_reason = MSL_PUNISH_TIMEOUT;
    }
    if (state->status.end_reason == MSL_PUNISH_KO) {
        state->status.shine_ko = state->armada_last_hit &&
            state->status.elapsed - state->armada_hit_frame <= MSL_ARMADA_SHINE_KO_FRAMES;
    }
}
