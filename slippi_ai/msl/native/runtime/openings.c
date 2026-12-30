#include "runtime/scenario.h"
#include "runtime/scalar.h"
#include "ft/fighter.h"
#include "ft/ftcommon.h"
#include "ft/ftlib.h"
#include "ftCommon/forward.h"
#include "ftCommon/ftCo_Throw.h"
#include "ftPurin/forward.h"
#include "mp/forward.h"
#include <math.h>

/* P1 has just missed Rest or been down-thrown. P2 is the singles attacker.
 * In doubles P4 is Puff's teammate and P2/P3 are the opposing team. */
static int sleeping(const Fighter* fp)
{
    return fp->kind == FTKIND_PURIN &&
           fp->motion_id >= ftPr_MS_SpecialLwL && fp->motion_id <= ftPr_MS_SpecialAirLwR;
}

static int step_setup(MslCoreMatch* match, const MslCoreInput* pad)
{
    static const MslCoreStageEvents no_events = { 0 };
    return msl_core_match_step(match, pad, match->random_seed, &no_events);
}

int msl_opening_prepare(MslScenarioState* state, MslCoreMatchConfig* config)
{
    const MslScenarioConfig* spec = &state->config;
    unsigned i;
    int chase = spec->kind == MSL_SCENARIO_TECH_CHASE;
    int wake = spec->kind == MSL_SCENARIO_REST_WAKE;
    if (config->num_players != (wake ? 4 : 2) || !!config->is_teams != wake ||
        (wake && (!config->friendly_fire || config->players[0].team_id != config->players[3].team_id ||
         config->players[1].team_id != config->players[2].team_id ||
         config->players[0].team_id == config->players[1].team_id))) { return -1; }
    if (state->prepared) { return 0; }
    state->next_seed = msl_scenario_random(state);
    if (chase) {
        config->players[0].char_id = msl_scenario_choice(state, 2) ?
            MSL_CHARACTER_FOX : MSL_CHARACTER_FALCO;
        config->players[0].start_percent = msl_scenario_choice(state, 26);
        config->players[1].char_id = MSL_CHARACTER_SHEIK;
        config->players[1].start_percent = msl_scenario_choice(state, 81);
    } else {
        config->players[0].char_id = MSL_CHARACTER_JIGGLYPUFF;
        config->players[0].start_percent = wake ? msl_scenario_choice(state, 81) :
            20 + msl_scenario_choice(state, 81);
        for (i = 1; i < config->num_players; ++i) {
            if (spec->attackers) { config->players[i].char_id = msl_scenario_character(state, spec->attackers); }
            config->players[i].start_percent = msl_scenario_choice(state, 101);
        }
    }
    state->prepared = 1;
    return 0;
}

int msl_opening_start(MslCoreMatch* match)
{
    MslScenarioState* state = &match->extension.scenario;
    int chase = state->config.kind == MSL_SCENARIO_TECH_CHASE;
    int wake = state->config.kind == MSL_SCENARIO_REST_WAKE;
    Vec2 left, right;
    float x, span;
    int side = msl_scenario_choice(state, 2) ? 1 : -1;
    MslCoreInput pad = { 0 };
    Fighter* target;
    unsigned i;

    msl_core_match_bind(match);
    if (!msl_match_ledge_bounds(match, &left, &right)) { return -1; }
    target = GET_FIGHTER(match->fighters[0]);
    span = fminf(-left.x, right.x);
    x = (msl_scenario_uniform(state) - .5F) * span * (chase ? .28F : .60F);
    state->status.side = side;
    if (msl_scenario_place_ground(match, 0, x, -side)) { return -1; }
    if (chase) {
        if (msl_scenario_place_ground(match, 1, x - 6 * side, side)) { return -1; }
    } else {
        float near = 12 + (.92F * span - side * x - 12) * msl_scenario_uniform(state);
        if (wake) {
            float far = .92F * span + side * x;
            float enemy = 16 + (far - 28) * msl_scenario_uniform(state);
            if (msl_scenario_place_ground(match, 3, x + side * near, -side) ||
                msl_scenario_place_ground(match, 1, x - side * enemy, side) ||
                msl_scenario_place_ground(match, 2, x - side * far, side)) { return -1; }
        } else if (msl_scenario_place_ground(match, 1, x + side * near, -side)) {
            return -1;
        }
    }
    ftLib_800868A4();
    match->random.value = match->random_seed = state->status.random_seed;
    match->frame_id = -2;
    if (step_setup(match, &pad)) { return -1; }
    if (chase) {
        /* Use the accepted grab and actual Sheik down throw. End setup on
         * release, before the tech choice or any follow-up is visible. */
        state->status.start = MSL_START_THROW;
        msl_scenario_grab(match, 1);
        if (step_setup(match, &pad)) { return -1; }
        ftCo_800DD4B0(match->fighters[1], ftCo_MS_ThrowLw);
        for (i = 0; i < 60; ++i) {
            if (step_setup(match, &pad)) { return -1; }
            if (!target->victim_gobj && target->x221C_b6) { break; }
        }
        if (i == 60) { return -1; }
        state->tech_choice = msl_scenario_choice(state, 4);
        state->tech_pressed = 0;
    } else {
        /* Real down-B. The first observation is already past the hitbox.
         * Vary elapsed sleep, leaving room for the observation delay. */
        unsigned age = 12 + msl_scenario_choice(state, 91);
        state->status.start = MSL_START_REST;
        pad.p[0].buttons = 0x0200;
        pad.p[0].main_y = -80;
        if (step_setup(match, &pad)) { return -1; }
        pad = (MslCoreInput) { 0 };
        for (i = 1; i < age; ++i) {
            if (step_setup(match, &pad)) { return -1; }
        }
        if (!sleeping(target)) { return -1; }
        state->wake_frame = 0;
        state->wake_safe = 0;
    }
    state->opening_damage = match->extension.combat.players[0].damage;
    return 0;
}

void msl_tech_chase_inputs(MslCoreMatch* match, MslCoreInput* input)
{
    MslScenarioState* state = &match->extension.scenario;
    const Fighter* fp = GET_FIGHTER(match->fighters[0]);
    MslCoreInputPlayer* pad = &input->p[0];
    if (state->status.start != MSL_START_THROW) { return; }
    state->status.scripted |= 1;
    *pad = (MslCoreInputPlayer) { 0 };
    if (state->tech_choice && (state->tech_pressed ||
        (fp->dmg.x195c_hitlag_frames <= 0 && fp->self_vel.y + fp->x8c_kb_vel.y < 0 &&
         fp->cur_pos.y < 20))) {
        if (!state->tech_pressed) { pad->buttons = 0x0040; }
        state->tech_pressed = 1;
        if (state->tech_choice >= 2) {
            pad->main_x = state->tech_choice == 2 ? 80 : -80;
        }
    }
}

static void tech_chase(MslCoreMatch* match, const Fighter* target, int held)
{
    MslScenarioState* state = &match->extension.scenario;
    MslScenarioStatus* status = &state->status;
    int motion = target->motion_id;
    if (status->start == MSL_START_THROW) {
        /* Record what actually happened, never the script's intention. */
        if (motion == ftCo_MS_Passive) { status->start = MSL_START_TECH_IN_PLACE; }
        if (motion == ftCo_MS_PassiveStandF) { status->start = MSL_START_TECH_FORWARD; }
        if (motion == ftCo_MS_PassiveStandB) { status->start = MSL_START_TECH_BACK; }
        if (motion == ftCo_MS_DownBoundU || motion == ftCo_MS_DownBoundD) {
            status->start = MSL_START_MISSED_TECH;
        }
        if (status->start == MSL_START_THROW &&
            (status->elapsed >= 60 || held || match->extension.combat.players[0].damage > state->opening_damage)) {
            status->end_reason = MSL_PUNISH_TIMEOUT;
        }
        return;
    }
    /* Waiting out an idle opponent's automatic getup is not a chase. The
     * landing is 20-30 frames after release and a tech roll lasts 40. */
    if (status->elapsed > 90) {
        status->end_reason = MSL_SCENARIO_MISS;
    } else if (held || (target->x221C_b6 && match->extension.combat.players[0].damage > state->opening_damage)) {
        status->followup = held ? MSL_FOLLOWUP_GRAB : MSL_FOLLOWUP_HIT;
        status->end_reason = MSL_SCENARIO_CONVERSION;
    } else if (motion == ftCo_MS_DownAttackU || motion == ftCo_MS_DownAttackD ||
               msl_punish_is_free(target, 0)) {
        status->end_reason = MSL_PUNISH_GROUND_ESCAPE;
    }
}

static void rest_wake(MslCoreMatch* match, const Fighter* target, int held)
{
    MslScenarioState* state = &match->extension.scenario;
    MslScenarioStatus* status = &state->status;
    if (target->motion_id <= ftCo_MS_Sleep) {
        status->end_reason = MSL_PUNISH_KO;
    } else if (!state->wake_frame) {
        /* Only an unambiguous teammate interrupt counts. A timeout,
         * simultaneous enemy contact or a natural wake cannot score. */
        if (match->extension.reward_events[3].rest_wakes) {
            status->followup = MSL_FOLLOWUP_WAKE;
            state->wake_frame = status->elapsed;
        } else if (!sleeping(target)) {
            status->end_reason = MSL_SCENARIO_MISS;
        }
    } else {
        if (!state->wake_safe) {
            if (held || match->extension.combat.players[0].damage > state->opening_damage) {
                status->end_reason = MSL_SCENARIO_MISS;
                return;
            }
            state->wake_safe = target->ground_or_air == GA_Ground &&
                msl_punish_is_free(target, 0);
        }
        if (state->wake_safe && status->elapsed - state->wake_frame >= 90) {
            status->end_reason = MSL_SCENARIO_CONVERSION;
        } else if (status->elapsed - state->wake_frame >= 120) {
            status->end_reason = MSL_SCENARIO_MISS;
        }
    }
}

void msl_opening_finish_frame(MslCoreMatch* match)
{
    MslScenarioState* state = &match->extension.scenario;
    MslScenarioStatus* status = &state->status;
    const Fighter* target = GET_FIGHTER(match->fighters[0]);
    int held = target->victim_gobj && !target->x221B_b5;

    if (state->config.kind == MSL_SCENARIO_REST_WAKE) {
        rest_wake(match, target, held);
    } else if (GET_FIGHTER(match->fighters[1])->motion_id <= ftCo_MS_Sleep) {
        status->end_reason = MSL_SCENARIO_ATTACKERS_OUT;
    } else if (state->config.kind == MSL_SCENARIO_TECH_CHASE) {
        tech_chase(match, target, held);
    } else {
        if (!status->followup && held) { status->followup = MSL_FOLLOWUP_GRAB; }
        if (!status->followup && match->extension.combat.players[0].damage > state->opening_damage &&
            !sleeping(target) && target->x221C_b6) { status->followup = MSL_FOLLOWUP_HIT; }
        if (status->followup) {
            msl_edgeguard_finish_frame(match);
        } else if (!sleeping(target)) {
            status->end_reason = MSL_SCENARIO_MISS;
        }
    }
    if (!status->end_reason && (status->elapsed >= 360 || match->rules.ended ||
        (match->rules.max_frame >= 0 && match->frame_id >= match->rules.max_frame))) {
        status->end_reason = MSL_PUNISH_TIMEOUT;
    }
}
