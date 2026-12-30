#include "runtime/scenario.h"
#include "runtime/scalar.h"
#include "ft/fighter.h"
#include "ft/ftcommon.h"
#include "ft/ftlib.h"
#include "ftCommon/forward.h"
#include "ftCommon/ftCo_Damage.h"
#include "ftCommon/ftCo_Fall.h"
#include "ftCommon/ftCo_Throw.h"
#include "ftFox/forward.h"
#include "ftSeak/forward.h"
#include "gr/ground.h"
#include "mp/mpcoll.h"
#include <baselib/aobj.h>
#include <baselib/jobj.h>
#include <math.h>

/* These are curriculum distributions, not replacement gameplay physics.
 * Source state-entry callbacks own damage, fall, capture and throw behavior. */
typedef struct MslEdgeguardLaunch {
    Vec2 position;
    Vec2 target;
} MslEdgeguardLaunch;

static void msl_edgeguard_sample_randall(MslCoreMatch* match)
{
    if (match->config.stage_id != MSL_STAGE_YOSHIS_STORY) {
        return;
    }
    for (unsigned i = 0; i < MSL_CORE_STAGE_GROUND_CAPACITY; ++i) {
        Ground* ground = &match->stage_ground[i];
        if (!match->stage_ground_used[i] || ground->map_id != 2 ||
            ground->u.randall.jobj == NULL) {
            continue;
        }
        HSD_JObj* joint = ground->u.randall.jobj;
        HSD_AObj* animation = joint->aobj;
        if (animation != NULL && animation->end_frame > animation->rewind_frame) {
            unsigned period = (unsigned) (animation->end_frame - animation->rewind_frame);
            float phase = animation->rewind_frame + msl_scenario_choice(&match->extension.scenario, period);
            HSD_JObjReqAnimAll(joint, phase);
            HSD_JObjAnimAll(joint);
            /* Publish the sought animation through the same collision transform
             * used by Randall's ordinary stage callback. */
            Ground_801C2FE0(ground->gobj);
        }
        return;
    }
}

static int msl_edgeguard_seed(MslCoreMatch* match, MslEdgeguardLaunch* launch, int corrected)
{
    static const MslCoreInput neutral = { 0 };
    static const MslCoreStageEvents no_events = { 0 };
    MslScenarioState* state = &match->extension.scenario;
    MslScenarioStatus* status = &state->status;
    Fighter* defender;
    Vec2 left, right;
    float edge, width, primary_x, helper_x, side;
    unsigned i, age;
    int grabber;
    if (match->config.num_players < 2 || match->config.num_players > 3 ||
        match->config.stock_count < 1 ||
        match->config.players[0].team_id == match->config.players[1].team_id ||
        (match->config.num_players == 3 &&
         match->config.players[2].team_id != match->config.players[1].team_id)) { return -1; }
    msl_core_match_bind(match);
    msl_edgeguard_sample_randall(match);
    if (!msl_match_ledge_bounds(match, &left, &right)) { return -1; }
    status->start = state->next_start;
    status->startup_stick_x = 0;
    status->side = msl_scenario_choice(state, 2) ? 1 : -1;
    side = status->side;
    edge = side > 0 ? right.x : left.x;
    width = right.x - left.x;
    grabber = 1 + msl_scenario_choice(state, match->config.num_players - 1);
    status->grabber = grabber;
    primary_x = edge - side * (1 + msl_scenario_uniform(state) *
                               (status->start == MSL_START_THROW ? 14 : 24));
    helper_x = fminf(right.x - 1, fmaxf(left.x + 1,
        primary_x - side * msl_scenario_uniform(state) * .75F * width));
    for (i = 0; i < match->config.num_players; ++i) {
        float x = i == 0 ? primary_x - side * 6 : i == (unsigned) grabber ? primary_x : helper_x;
        if (msl_scenario_place_ground(match, i, x,
            status->start == MSL_START_THROW && i == (unsigned) grabber ? -side : side)) { return -1; }
    }
    ftLib_800868A4();
    match->random.value = status->random_seed;
    match->random_seed = status->random_seed;
    match->frame_id = -2;
    if (msl_core_match_step(match, &neutral, match->random_seed, &no_events)) { return -1; }
    defender = GET_FIGHTER(match->fighters[0]);
    state->throw_started = 0;
    if (status->start == MSL_START_THROW) {
        msl_scenario_grab(match, grabber);
        if (msl_core_match_step(match, &neutral, match->random_seed, &no_events)) { return -1; }
        /* Keep the native grab during the cold policy-input queue. The forced
         * throw starts once the defender can supply DI, including at delay 0. */
        if (!state->config.input_delay) { msl_edgeguard_before_step(match); }
    } else {
        MslCoreInput startup = { 0 };
        float velocity = .2F + (fminf(2, defender->co_attrs.terminal_vel) - .2F) * msl_scenario_uniform(state);
        int floaty = defender->kind == FTKIND_PURIN || defender->kind == FTKIND_PEACH;
        float offset = -65 + 65 * msl_scenario_uniform(state);
        float y = 5 + (8 + .4F * (offset + 65) - 5) * msl_scenario_uniform(state);
        float drift = 0;
        if (status->start == MSL_START_FALL) {
            float drop = 0;
            float target_x = 40 + (state->no_jump ? 8 : floaty ? 25 : 35) * msl_scenario_uniform(state);
            float low = state->no_jump ? 0 : floaty ? -25 : -20;
            float high = floaty ? 0 : 10 + .5F * (target_x - 40);
            int direction = (int) msl_scenario_choice(state,
                target_x > 50 || state->no_jump ? 2 : 3) - 1;
            /* Stay above the source controller's 22-unit axis deadzone. */
            status->startup_stick_x = side * direction * (24 + msl_scenario_choice(state, 57));
            startup.p[0].main_x = status->startup_stick_x;
            drift = (status->startup_stick_x / 80.F) * defender->co_attrs.air_drift_max;
            /* At the stick's target speed the source air-drift callback adds
             * no acceleration. Back out all startup displacement, including
             * the unpublished first fall frame. */
            offset = target_x -
                     side * drift * (state->config.input_delay + 1);
            /* Choose the height at first control, then use the character's
             * ordinary gravity/terminal speed to provide cold-delay headroom. */
            for (i = 0; i < state->config.input_delay + 1U; ++i) {
                drop += fminf(velocity + defender->co_attrs.grav * (i + 1),
                              defender->co_attrs.terminal_vel);
            }
            y = low + (high - low) * msl_scenario_uniform(state) + drop;
        }
        if (status->start == MSL_START_LAUNCH) {
            float min_x = state->no_jump ? 15 : floaty ? 25 : 18;
            float max_x = state->no_jump ? 25 : floaty ? 60 : 65;
            float min_y = state->no_jump ? -22 : -25;
            float max_y;
            launch->target.x = min_x + (max_x - min_x) * msl_scenario_uniform(state);
            max_y = state->no_jump ? -10 : floaty ? 0 : fminf(30, 8 + .4F * launch->target.x);
            launch->target.y = min_y + (max_y - min_y) * msl_scenario_uniform(state);
            if (corrected) {
                offset = launch->position.x;
                y = launch->position.y;
            }
            launch->position.x = offset;
            launch->position.y = y;
        }
        if (offset <= 0 && y <= 0) { return -1; }
        defender->cur_pos.x = edge + side * offset;
        defender->cur_pos.y = (side > 0 ? right.y : left.y) + y;
        defender->prev_pos = defender->cur_pos;
        mpColl_80043680(&defender->coll_data, &defender->cur_pos);
        HSD_JObjSetTranslate(defender->gobj->hsd_obj, &defender->cur_pos);
        defender->facing_dir = -side;
        ftCo_Fall_Enter(defender->gobj);
        if (status->start == MSL_START_LAUNCH) {
            float rotation, magnitude, kb_x, kb_y, speed;
            defender->dmg.kb_applied = state->no_jump
                ? 75 + 20 * msl_scenario_uniform(state)
                : 70 + .4F * defender->dmg.x1830_percent +
                       20 * msl_scenario_uniform(state) - 10;
            defender->dmg.x1848_kb_angle = msl_scenario_choice(state, 46);
            defender->dmg.facing_dir_1 = -side;
            defender->dmg.x184c_damaged_hurtbox = 1;
            defender->dmg.x1860_element = 0;
            defender->dmg.x1838_percentTemp = 0;
            defender->dmg.x1868_source = match->fighters[grabber];
            defender->dmg.x18c4_source_ply = match->source_slots[grabber];
            /* Same entry used by accepted collision/throw damage: coherent
             * knockback, hitstun, animation, callbacks and damage state. */
            ftCo_8008DCE0(defender->gobj, -1, 0);
            /* Source DI rotates by the squared perpendicular stick component,
             * up to 18 degrees. Apply it once without inventing hitlag/ASDI. */
            rotation = side * (36 * msl_scenario_uniform(state) - 18);
            magnitude = copysignf(sqrtf(fabsf(rotation) / 18), rotation);
            kb_x = defender->x8c_kb_vel.x;
            kb_y = defender->x8c_kb_vel.y;
            speed = hypotf(kb_x, kb_y);
            defender->input.lstick.x = -kb_y / speed * magnitude;
            defender->input.lstick.y = kb_x / speed * magnitude;
            ftCo_8008E5A4(defender);
            defender->input.lstick.x = defender->input.lstick.y = 0;
            age = 1 + msl_scenario_choice(state, 3);
        } else {
            defender->self_vel.y = -velocity;
            defender->self_vel.x = drift;
            age = 1;
        }
        defender->x1968_jumpsUsed = state->no_jump ? defender->co_attrs.max_jumps : 1;
        if (defender->kind == FTKIND_PURIN) {
            defender->x1968_jumpsUsed = 1 + msl_scenario_choice(state, 4);
        }
        for (i = 0; i < age; ++i) {
            if (msl_core_match_step(match, &startup, match->random_seed, &no_events)) { return -1; }
        }
        if (defender->ground_or_air != GA_Air || defender->motion_id <= ftCo_MS_Sleep ||
            (status->start == MSL_START_LAUNCH && !defender->x221C_b6)) { return -1; }
    }
    match->frame_id = 0;
    return 0;
}

int msl_edgeguard_start(MslCoreMatch* match)
{
    static const MslCoreInput neutral = { 0 };
    static const MslCoreStageEvents no_events = { 0 };
    MslCoreMatchConfig config = match->config;
    MslPunishState punish = match->extension.punish;
    int max_frame = match->rules.max_frame;
    unsigned attempt;
    MslEdgeguardLaunch launch = { 0 };
    if (match->extension.scenario.next_start == MSL_START_THROW) {
        return msl_edgeguard_seed(match, &launch, 0);
    }
    /* Sample a recovery endpoint, measure source flight, then translate its
     * origin to that target. Re-simulate to reject stage collisions or an
     * unhelpful first-control position. Reconstruct the accepted seed so the
     * onstage approach remains live. Resets reuse reserved match storage. */
    for (attempt = 0; attempt < 128; ++attempt) {
        unsigned pass;
        for (pass = 0; pass < 2; ++pass) {
            MslScenarioState before = match->extension.scenario;
            MslScenarioState after;
            int valid = msl_edgeguard_seed(match, &launch, pass != 0) == 0;
            int correct = 0;
            if (valid) {
                MslCoreInput startup = { 0 };
                Fighter* defender = GET_FIGHTER(match->fighters[0]);
                Vec2 left, right;
                float edge, control_x = 0, control_y = 0;
                unsigned frame = 0, free_frames = 0;
                int control_stun = 0;
                int is_launch = match->extension.scenario.next_start == MSL_START_LAUNCH;
                int floaty = defender->kind == FTKIND_PURIN || defender->kind == FTKIND_PEACH;
                msl_match_ledge_bounds(match, &left, &right);
                edge = match->extension.scenario.status.side > 0 ? right.x : left.x;
                startup.p[0].main_x = match->extension.scenario.status.startup_stick_x;
                for (;;) {
                    float outside = match->extension.scenario.status.side * (defender->cur_pos.x - edge);
                    float height = defender->cur_pos.y - (match->extension.scenario.status.side > 0 ? right.y : left.y);
                    if (defender->ground_or_air != GA_Air || defender->motion_id <= ftCo_MS_Sleep ||
                        defender->motion_id == ftCo_MS_CliffCatch || defender->motion_id == ftCo_MS_CliffWait) {
                        valid = 0;
                        break;
                    }
                    if (frame == before.config.input_delay) {
                        control_x = outside;
                        control_y = height;
                        control_stun = defender->mv.co.damage.x0;
                        if (is_launch && (!defender->x221C_b6 || defender->mv.co.damage.x0 < 4)) {
                            valid = 0;
                            break;
                        }
                    }
                    if (!is_launch && frame >= before.config.input_delay) {
                        valid = outside >= 40;
                        break;
                    }
                    if (is_launch && !defender->x221C_b6) {
                        if (!pass && frame >= before.config.input_delay) {
                            launch.position.x += launch.target.x - outside;
                            launch.position.y += launch.target.y - height;
                            correct = 1;
                            valid = 0;
                            break;
                        }
                        if (!free_frames) {
                            valid = frame >= before.config.input_delay && outside > 0 &&
                                fabsf(outside - launch.target.x) < .1F &&
                                fabsf(height - launch.target.y) < .1F &&
                                (control_stun > 8 || control_y <= (floaty ? 10 : 10 + .4F * fmaxf(0, control_x)));
                            if (!valid) { break; }
                        }
                        /* Keep a small actionable margin: neither an automatic
                         * ledge catch nor death should immediately follow stun. */
                        if (++free_frames >= 7) { break; }
                    }
                    if (frame++ >= before.config.input_delay + 180U ||
                        msl_core_match_step(match, &startup, match->random_seed, &no_events)) {
                        valid = 0;
                        break;
                    }
                }
            }
            after = match->extension.scenario;
            if (msl_core_match_reset(match, match->game_data, &config, &neutral)) { return -1; }
            match->extension.scenario = valid || correct ? before : after;
            match->rules.max_frame = max_frame;
            msl_punish_enable(match, punish.victim_mask, punish.air_grace_frames, punish.max_frames);
            if (msl_core_match_step(match, &neutral, match->random_seed, &no_events)) { return -1; }
            if (valid) { return msl_edgeguard_seed(match, &launch, pass != 0); }
            if (!correct) { break; }
        }
    }
    return -1;
}

void msl_edgeguard_before_step(MslCoreMatch* match)
{
    MslScenarioState* state = &match->extension.scenario;
    Fighter* holder;
    if (state->status.start != MSL_START_THROW || state->throw_started ||
        state->status.elapsed < state->config.input_delay) { return; }
    msl_core_match_bind(match);
    holder = GET_FIGHTER(match->fighters[state->status.grabber]);
    if (holder->victim_gobj == match->fighters[0]) {
        ftCo_800DD4B0(holder->gobj, holder->kind == FTKIND_MARS
            ? ftCo_MS_ThrowLw : ftCo_MS_ThrowB);
    }
    state->throw_started = 1;
}

static int msl_edgeguard_recovering(const Fighter* fp)
{
    int motion = fp->motion_id;
    /* Vanish changes between air/ground states during startup and travel.
     * Ground contact is not a new action; reappearance lag is recovery too. */
    if (fp->kind == FTKIND_SEAK && motion >= ftSk_MS_SpecialHiStart_0 &&
        motion <= ftSk_MS_SpecialAirHi) { return 1; }
    /* ftFx_SpecialS/Hi remain recovery through travel and their ground/air
     * ending states. Fox and Falco share these motion tables and callbacks. */
    if ((fp->kind == FTKIND_FOX || fp->kind == FTKIND_FALCO) &&
        motion >= ftFx_MS_SpecialSStart && motion <= ftFx_MS_SpecialHiBound) { return 1; }
    return (motion >= ftCo_MS_FallSpecial && motion <= ftCo_MS_FallSpecialB) ||
        motion == ftCo_MS_Landing || motion == ftCo_MS_LandingFallSpecial ||
        (motion >= ftCo_MS_LandingAirN && motion <= ftCo_MS_LandingAirLw);
}

void msl_edgeguard_finish_frame(MslCoreMatch* match)
{
    MslScenarioState* state = &match->extension.scenario;
    MslScenarioStatus* status = &state->status;
    const Fighter* fp = GET_FIGHTER(match->fighters[0]);
    Vec2 left, right;
    if (status->end_reason) { return; }
    if (fp->motion_id <= ftCo_MS_Sleep ||
        match->source.player.slots[fp->player_id].stocks < state->initial_stocks) {
        status->end_reason = MSL_PUNISH_KO;
    } else if (fp->motion_id == ftCo_MS_CliffCatch || fp->motion_id == ftCo_MS_CliffWait) {
        status->end_reason = MSL_PUNISH_LEDGE_ESCAPE;
    } else if (!match->extension.punish.victims[0].hit_this_frame &&
               !msl_edgeguard_recovering(fp) &&
               msl_punish_is_free(fp, fp->victim_gobj != NULL && !fp->x221B_b5)) {
        if (fp->ground_or_air == GA_Ground) {
            state->free_air_frames = 0;
            if (msl_punish_ground_escape(fp, &status->free_ground_frames)) {
                status->end_reason = MSL_PUNISH_GROUND_ESCAPE;
            }
        } else {
            status->free_ground_frames = 0;
            /* An aerial over the stage proves control without requiring the
             * movement grace or central-stage margin. Offstage aerials can
             * still be part of recovery. */
            if (fp->motion_id >= ftCo_MS_AttackAirN && fp->motion_id <= ftCo_MS_AttackAirLw &&
                msl_match_ledge_bounds(match, &left, &right) &&
                fp->cur_pos.x >= left.x && fp->cur_pos.x <= right.x &&
                fp->cur_pos.y >= fminf(left.y, right.y)) {
                status->end_reason = MSL_PUNISH_AIR_ESCAPE;
                state->free_air_frames = 0;
            }
            /* Offstage actions still belong to recovery; airborne freedom
             * matters only after reaching deep stage coverage above the ledges. */
            else if (msl_match_ledge_bounds(match, &left, &right) &&
                fp->cur_pos.x >= left.x + .25F * (right.x - left.x) &&
                fp->cur_pos.x <= right.x - .25F * (right.x - left.x) &&
                fp->cur_pos.y >= fminf(left.y, right.y)) {
                if (++state->free_air_frames >= 6) { status->end_reason = MSL_PUNISH_AIR_ESCAPE; }
            } else { state->free_air_frames = 0; }
        }
    } else { status->free_ground_frames = state->free_air_frames = 0; }
    if (!status->end_reason && match->rules.ended) { status->end_reason = MSL_SCENARIO_ATTACKERS_OUT; }
    if (!status->end_reason && (status->elapsed >= 1800 ||
        (match->rules.max_frame >= 0 && match->frame_id >= match->rules.max_frame))) {
        status->end_reason = MSL_PUNISH_TIMEOUT;
    }
}
