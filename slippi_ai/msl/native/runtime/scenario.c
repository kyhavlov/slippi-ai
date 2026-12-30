#include "runtime/scenario.h"
#include "runtime/experiments/balanced_combo.h"
#include "runtime/scalar.h"
#include "runtime/context.h"
#include "ft/fighter.h"
#include "ft/ft_0892.h"
#include "ft/ftcoll.h"
#include "ft/ftcommon.h"
#include "ft/ftlib.h"
#include "ftCommon/forward.h"
#include "ftCommon/ftCo_Fall.h"
#include "ftCommon/ftCo_Attack100.h"
#include "gr/stage.h"
#include "mp/mpcoll.h"
#include "mp/mplib.h"
#include "mp/types.h"
#include "pl/player.h"
#include <baselib/jobj.h>
#include <baselib/random.h>
#include <math.h>
#include <string.h>

void msl_scenario_place_air(Fighter* fp, float x, float y, float vx, float vy)
{
    fp->cur_pos.x = x;
    fp->cur_pos.y = y;
    fp->prev_pos = fp->cur_pos;
    mpColl_80043680(&fp->coll_data, &fp->cur_pos);
    HSD_JObjSetTranslate(fp->gobj->hsd_obj, &fp->cur_pos);
    ftCo_Fall_Enter(fp->gobj);
    fp->self_vel.x = vx;
    fp->self_vel.y = vy;
}

static bool msl_combo_practice_floor(Fighter_GObj* gobj, int line)
{
    (void) gobj;
    return !(mpLineGetFlags(line) & LINE_FLAG_PLATFORM);
}

int msl_scenario_place_floor(MslCoreMatch* match, unsigned player, float x,
                             float facing, int platform)
{
    Fighter_GObj* gobj = match->fighters[player];
    Fighter* fp = GET_FIGHTER(gobj);
    Vec3 position, normal;
    uint32_t flags;
    int floor;
    float top = Stage_GetBlastZoneTopOffset();
    float bottom = Stage_GetBlastZoneBottomOffset();
    if (platform >= 0) {
        Vec3 a, b;
        float y;
        mpLineGetV0Pos(platform, &a);
        mpLineGetV1Pos(platform, &b);
        y = a.y + (x - a.x) * (b.y - a.y) / (b.x - a.x);
        top = y + .5F;
        bottom = y - .5F;
    }
    /* Entry saved the original model scale before its versus animation. */
    if (!mpCheckFloor(x, top, x, bottom, 0,
                      &position, &floor, &flags, &normal, -1, -1, -1,
                      platform < 0 ? msl_combo_practice_floor : NULL, gobj) ||
        (platform >= 0 && floor != platform)) { return -1; }
    HSD_JObjSetScale(gobj->hsd_obj, &fp->mv.co.entry.x8);
    fp->cur_pos = fp->prev_pos = position;
    fp->coll_data.floor.index = floor;
    fp->coll_data.floor.flags = flags;
    fp->coll_data.floor.normal = normal;
    mpColl_80043680(&fp->coll_data, &position);
    fp->facing_dir = facing;
    ft_8008A2BC(gobj);
    HSD_JObjSetTranslate(gobj->hsd_obj, &fp->cur_pos);
    return 0;
}

int msl_scenario_place_ground(MslCoreMatch* match, unsigned player, float x, float facing)
{
    return msl_scenario_place_floor(match, player, x, facing, -1);
}

void msl_scenario_grab(MslCoreMatch* match, unsigned grabber)
{
    Fighter* holder;
    holder = GET_FIGHTER(match->fighters[grabber]);
    ftCo_800D8C54(holder->gobj, ftCo_MS_Catch);
    /* Yoshi's accepted-grab callback maps the active Catch animation frame to
     * CatchPull through ftYoshiAttributes::x12C. Frame zero is outside that
     * source window; use its first valid frame, not an invented pull timing.
     * refs/melee/.../ftCommon/ftCo_CatchPull.c::fn_800D9CE8 */
    if (holder->kind == FTKIND_YOSHI) {
        holder->cur_anim_frame = ((ftYoshiAttributes*) holder->dat_attrs)->x124;
    }
    /* Fighter_UnkProcessGrab_8006CA5C uses this same accepted-grab sequence.
     * Its callbacks initialize both capture links, timers and hand attachment. */
    holder->x1A5C = holder->victim_gobj = match->fighters[0];
    holder->x221B_b5 = true;
    ftColl_80078754(holder->gobj, holder->victim_gobj, 0);
    holder->grab_cb(holder->gobj);
    holder->grabbed_cb(holder->victim_gobj, holder->gobj);
}

int msl_combo_practice_start_match(MslCoreMatch* match, uint32_t random_seed,
                                  float teammate_range)
{
    static const MslCoreInput neutral = { 0 };
    static const MslCoreStageEvents no_events = { 0 };
    Vec2 left, right;
    float width, margin, grab_x, helper_x, lo, hi, facing;
    unsigned grabber, helper, i;
    int platform = -1;
    Fighter* holder;

    if (match == NULL ||
        match->config.num_players != 3 || !match->config.is_teams ||
        match->frame_id != match->config.frame_id + 1 ||
        match->config.players[0].team_id != 0 ||
        match->config.players[1].team_id != 1 || match->config.players[2].team_id != 1 ||
        !isfinite(teammate_range) || teammate_range <= 0 || teammate_range > 1)
    {
        return -1;
    }
    msl_core_match_bind(match);
    if (!msl_match_ledge_bounds(match, &left, &right)) {
        return -1;
    }
    match->random.value = random_seed;
    grabber = (match->extension.scenario.config.combo_flags & MSL_COMBO_BALANCED)
        ? msl_balanced_combo_grabber(random_seed)
        : 1 + (unsigned) HSD_Randi(2);
    helper = 3 - grabber;
    width = right.x - left.x;
    /* Task placement margin keeps the held fighter inside the stage too. */
    margin = .08F * width;
    grab_x = left.x + margin + HSD_Randf() * (width - 2 * margin);
    facing = HSD_Randi(2) ? 1.0F : -1.0F;
    if (match->extension.scenario.config.combo_flags) {
        platform = msl_balanced_combo_platform(match, fmaxf(left.y, right.y), facing, &grab_x);
    }
    lo = fmaxf(left.x + margin, grab_x - teammate_range * width);
    hi = fminf(right.x - margin, grab_x + teammate_range * width);
    helper_x = lo + HSD_Randf() * (hi - lo);
    for (i = 0; i < 3; ++i) {
        float x = i == grabber ? grab_x :
                  i == helper ? helper_x : grab_x + facing * 6.0F;
        float direction = i == grabber ? facing :
                          i == helper ? (grab_x < helper_x ? -1.0F : 1.0F) : -facing;
        if (msl_scenario_place_floor(match, i, x, direction,
                                     i == helper ? -1 : platform)) { return -1; }
    }
    /* The fresh task bypasses the VS countdown. Use its source completion
     * callback to unlock fighter input, just as the ordinary -40 frame does. */
    ftLib_800868A4();
    match->frame_id = -2;
    match->random_seed = match->random.value;
    if (msl_core_match_step(match, &neutral, match->random_seed, &no_events)) {
        return -1;
    }
    msl_scenario_grab(match, grabber);
    holder = GET_FIGHTER(match->fighters[grabber]);
    msl_punish_enable(match, 1, 6, 1800);
    if (msl_core_match_step(match, &neutral, match->random_seed, &no_events)) {
        return -1;
    }
    return match->extension.punish.victims[0].active &&
           GET_FIGHTER(match->fighters[0])->victim_gobj == holder->gobj ? 0 : -1;
}

/* Scenario randomness is separate from HSD gameplay randomness. The additive
 * mixer accepts every seed, including zero, and is stable across batch splits. */
uint32_t msl_scenario_random(MslScenarioState* state)
{
    uint32_t x = (state->random += UINT32_C(0x9e3779b9));
    x = (x ^ (x >> 16)) * UINT32_C(0x21f0aaad);
    x = (x ^ (x >> 15)) * UINT32_C(0x735a2d97);
    return x ^ (x >> 15);
}

unsigned msl_scenario_choice(MslScenarioState* state, unsigned count)
{
    uint32_t x, threshold = (uint32_t) (-count) % count;
    do { x = msl_scenario_random(state); } while (x < threshold);
    return x % count;
}

float msl_scenario_uniform(MslScenarioState* state)
{
    return (msl_scenario_random(state) >> 8) * (1.0F / 16777216.0F);
}

uint8_t msl_scenario_character(MslScenarioState* state, uint32_t mask)
{
    unsigned index = msl_scenario_choice(state, __builtin_popcount(mask));
    while (index--) { mask &= mask - 1; }
    return (uint8_t) __builtin_ctz(mask);
}

int msl_scenario_validate(const MslScenarioConfig* config)
{
    const uint32_t practice = (1U << 1) | (1U << 22) | (1U << 7) |
        (1U << 18) | (1U << 2) | (1U << 9) | (1U << 15) | (1U << 14);
    return config != NULL && config->kind <= MSL_SCENARIO_REST_WAKE &&
        (config->kind <= MSL_SCENARIO_EDGEGUARD || config->kind >= MSL_SCENARIO_ARMADA_SHINE) &&
        config->start <= MSL_START_THROW && config->input_delay <= 120 &&
        config->stock_stealing <= 1 &&
        (config->kind == MSL_SCENARIO_COMBO
             ? !(config->combo_flags & ~(MSL_COMBO_BALANCED | MSL_COMBO_PLATFORMS))
             : !config->combo_flags) &&
        config->attacker_max_percent <= 150 &&
        isfinite(config->high_percent_probability) &&
        config->high_percent_probability >= 0 &&
        config->high_percent_probability <= 1 &&
        !(config->defenders & ~practice) && !(config->attackers & ~practice) &&
        (config->kind == MSL_SCENARIO_EDGEGUARD || !config->start);
}

int msl_scenario_prepare(MslScenarioState* state, MslCoreMatchConfig* config)
{
    unsigned i;
    const MslScenarioConfig* spec = &state->config;
    if (spec->kind == MSL_SCENARIO_MATCH) { return 0; }
    if ((spec->kind == MSL_SCENARIO_ENDGAME || spec->kind == MSL_SCENARIO_COMBO) &&
        config->num_players != 3) { return -1; }
    if (spec->kind == MSL_SCENARIO_EDGEGUARD &&
        (config->num_players < 2 || config->num_players > 3)) { return -1; }
    if (spec->kind == MSL_SCENARIO_EDGEGUARD && config->num_players == 3) {
        config->stock_count = 1;
    }
    switch (spec->kind) {
    case MSL_SCENARIO_ARMADA_SHINE:
        return msl_armada_shine_prepare(state, config);
    case MSL_SCENARIO_TECH_CHASE:
    case MSL_SCENARIO_REST_PUNISH:
    case MSL_SCENARIO_REST_WAKE:
        return msl_opening_prepare(state, config);
    }
    if (state->prepared) { return 0; }
    state->next_seed = msl_scenario_random(state);
    if (spec->kind == MSL_SCENARIO_ENDGAME) {
        for (i = 0; i < 3; ++i) {
            config->players[i].start_percent = msl_scenario_choice(state, 101);
        }
    } else {
        if (spec->defenders) {
            config->players[0].char_id = msl_scenario_character(state, spec->defenders);
        }
        for (i = 1; i < config->num_players; ++i) {
            if (spec->attackers) {
                config->players[i].char_id = (spec->combo_flags & MSL_COMBO_BALANCED)
                    ? msl_balanced_combo_attacker(state, i)
                    : msl_scenario_character(state, spec->attackers);
            }
            config->players[i].start_percent = msl_scenario_choice(state, spec->attacker_max_percent + 1);
        }
        if (spec->kind == MSL_SCENARIO_EDGEGUARD) {
            unsigned roll = msl_scenario_choice(state, 10);
            state->next_start = spec->start ? spec->start :
                roll < 6 ? MSL_START_LAUNCH : roll < 9 ? MSL_START_FALL : MSL_START_THROW;
            state->no_jump = state->next_start != MSL_START_THROW &&
                config->players[0].char_id != 15 && config->players[0].char_id != 14 &&
                msl_scenario_choice(state, 4) == 0;
            config->players[0].start_percent = state->next_start == MSL_START_THROW
                ? (msl_scenario_choice(state, 4) == 0 ? 0 : 1 + msl_scenario_choice(state, 30))
                : msl_scenario_choice(state, 101);
        }
        if (spec->combo_flags & MSL_COMBO_BALANCED) {
            config->players[0].start_percent = msl_balanced_combo_percent(state);
        } else if (spec->kind == MSL_SCENARIO_COMBO) {
            config->players[0].start_percent =
                spec->high_percent_probability > 0 &&
                msl_scenario_uniform(state) < spec->high_percent_probability
                ? 101 + msl_scenario_choice(state, 50)
                : msl_scenario_uniform(state) < .2F ? 0 : 1 + msl_scenario_choice(state, 100);
        }
    }
    state->prepared = 1;
    return 0;
}

int msl_scenario_start(MslCoreMatch* match)
{
    MslScenarioState* state = &match->extension.scenario;
    unsigned i;
    memset(&state->status, 0, sizeof(state->status));
    state->status.kind = state->config.kind;
    state->status.random_seed = state->next_seed;
    state->status.grabber = -1;
    if (state->config.kind == MSL_SCENARIO_COMBO) {
        if (msl_combo_practice_start_match(match, state->status.random_seed, .6F)) { return -1; }
        state->status.grabber = match->extension.punish.victims[0].last_attacker;
    }
    if (state->config.kind == MSL_SCENARIO_EDGEGUARD) {
        if (msl_edgeguard_start(match)) { return -1; }
        for (i = 0; i < match->config.num_players; ++i) {
            Player_SetStocks(match->source_slots[i], match->config.num_players == 3
                ? 1 : 1 + msl_scenario_choice(state, match->config.stock_count));
        }
    }
    if (state->config.kind == MSL_SCENARIO_ARMADA_SHINE && msl_armada_shine_start(match)) { return -1; }
    if (state->config.kind >= MSL_SCENARIO_TECH_CHASE && msl_opening_start(match)) { return -1; }
    if (state->config.kind >= MSL_SCENARIO_COMBO) {
        /* Synthetic drills represent the middle of an eight-minute match.
         * Keep gameplay/stage time intact; only the observed match clock moves. */
        match->extension.clock_offset = 60 * 60 + msl_scenario_choice(state, 180 * 60 + 1);
        memset(match->rules.ledge_grabs, 0, sizeof(match->rules.ledge_grabs));
        memset(match->rules.was_ledge_catching, 0, sizeof(match->rules.was_ledge_catching));
    }
    state->status.start_frame = match->frame_id;
    state->status.elapsed = 0;
    state->status.end_reason = 0;
    state->status.capture_ready = 0;
    state->free_air_frames = 0;
    memset(state->dead_frames, 0, sizeof(state->dead_frames));
    state->steal_pressed = 0;
    state->previous_alive = match->config.num_players;
    state->initial_stocks = match->source.player.slots[match->source_slots[0]].stocks;
    state->prepared = 0;
    state->active = 1;
    return 0;
}

void msl_scenario_finish_frame(MslCoreMatch* match)
{
    MslScenarioState* state = &match->extension.scenario;
    MslScenarioStatus* status = &state->status;
    unsigned i, alive = 0;
    if (!state->active) { return; }
    ++status->elapsed;
    if (state->config.kind >= MSL_SCENARIO_TECH_CHASE) {
        msl_opening_finish_frame(match);
        return;
    }
    if (state->config.kind == MSL_SCENARIO_ARMADA_SHINE) {
        msl_armada_shine_finish_frame(match);
        return;
    }
    status->capture_ready = 0;
    if (state->config.kind == MSL_SCENARIO_COMBO && !state->config.allow_edgeguard) {
        status->end_reason = match->extension.punish.victims[0].end_reason;
        if (!status->end_reason && match->rules.ended) { status->end_reason = MSL_SCENARIO_ATTACKERS_OUT; }
        if (!status->end_reason && match->rules.max_frame >= 0 &&
            match->frame_id >= match->rules.max_frame) { status->end_reason = MSL_PUNISH_TIMEOUT; }
    }
    if (state->config.kind == MSL_SCENARIO_EDGEGUARD ||
        (state->config.kind == MSL_SCENARIO_COMBO && state->config.allow_edgeguard)) {
        msl_edgeguard_finish_frame(match);
    }
    if (match->config.num_players != 4 || !match->config.is_teams) { return; }
    for (i = 0; i < 4; ++i) {
        alive += match->source.player.slots[match->source_slots[i]].stocks > 0;
    }
    if (state->previous_alive == 4 && alive == 3 && !match->rules.ended) {
        for (i = 0; i < 4; ++i) {
            unsigned j, teammates = 0, enemies = 0, dead = 0;
            if (match->source.player.slots[match->source_slots[i]].stocks != 1) { continue; }
            status->sources[0] = i;
            for (j = 0; j < 4; ++j) {
                if (!match->source.player.slots[match->source_slots[j]].stocks) { dead = j; }
                else if (match->config.players[j].team_id == match->config.players[i].team_id) { ++teammates; }
                else { status->sources[1 + enemies++] = j; }
            }
            if (teammates == 1 && enemies == 2) {
                status->sources[3] = dead;
                status->capture_ready = 1;
                break;
            }
        }
    }
    state->previous_alive = alive;
}

void msl_scenario_inputs(MslCoreMatch* match, MslCoreInput* input)
{
    MslScenarioState* state = &match->extension.scenario;
    unsigned i;
    if (!state->active) { return; }
    state->status.scripted = 0;
    if (state->config.kind == MSL_SCENARIO_EDGEGUARD) { msl_edgeguard_before_step(match); }
    if (state->config.kind >= MSL_SCENARIO_COMBO &&
        state->status.elapsed < state->config.input_delay)
    {
        memset(input, 0, sizeof(*input));
        input->p[0].main_x = state->status.startup_stick_x;
        state->status.scripted = (uint8_t) ((1U << match->config.num_players) - 1);
    }
    if (state->config.kind == MSL_SCENARIO_ARMADA_SHINE) { msl_armada_shine_inputs(match, input); }
    if (state->config.kind == MSL_SCENARIO_TECH_CHASE) { msl_tech_chase_inputs(match, input); }
    if (!state->config.stock_stealing || !match->config.is_teams) { return; }
    for (i = 0; i < match->config.num_players; ++i) {
        unsigned j;
        int donor = 0, pressed;
        if (match->source.player.slots[match->source_slots[i]].stocks > 0) {
            state->dead_frames[i] = 0;
        } else if (state->dead_frames[i] < 120) { ++state->dead_frames[i]; }
        for (j = 0; j < match->config.num_players; ++j) {
            donor |= match->config.players[i].team_id == match->config.players[j].team_id &&
                match->source.player.slots[match->source_slots[j]].stocks > 1;
        }
        /* Same two-second wait and alternating Start pulses as the host's
         * Dolphin watcher. Retail Player owns the actual stock transfer. */
        pressed = state->dead_frames[i] >= 120 && donor && !(state->steal_pressed & (1U << i));
        state->steal_pressed = (state->steal_pressed & ~(1U << i)) | (pressed << i);
        if (pressed) { input->p[i].buttons |= 0x1000; }
    }
}
