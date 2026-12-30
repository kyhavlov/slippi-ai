#include "runtime/punish.h"
#include "runtime/scalar.h"
#include "runtime/context.h"
#include "runtime/reward_events.h"
#include "runtime/savestate.h"
#include "ft/fighter.h"
#include "ft/inlines.h"
#include "ft/types.h"
#include "ftCommon/forward.h"
#include "ftFox/forward.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "punish check failed at %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static Fighter* prepare(MslCoreMatch* match)
{
    unsigned i;
    Fighter* victim;
    msl_core_bind_match(match);
    msl_punish_enable(match, 1, 4, 600);
    match->frame_id = 0;
    for (i = 0; i < 4; ++i) {
        Fighter* fp = GET_FIGHTER(match->fighters[i]);
        fp->motion_id = ftCo_MS_Wait;
        fp->victim_gobj = NULL;
        fp->x221B_b5 = 0;
        fp->x221C_b6 = 0;
        fp->x221F_b4 = 0;
        fp->x2226_b3 = fp->x2226_b4 = 0;
        fp->dmg.x195c_hitlag_frames = 0;
        match->source.player.slots[fp->player_id].stocks = 4;
    }
    victim = GET_FIGHTER(match->fighters[0]);
    victim->ground_or_air = GA_Air;
    victim->cur_pos.x = 0;
    victim->cur_pos.y = 50;
    victim->motion_id = ftCo_MS_Fall;
    return victim;
}

static void frame(MslCoreMatch* match, int attacker, float damage)
{
    msl_reward_begin_frame(match);
    if (attacker >= 0) {
        msl_reward_direct_damage(GET_FIGHTER(match->fighters[attacker]),
                                 GET_FIGHTER(match->fighters[0]), damage);
    }
    ++match->frame_id;
    msl_reward_finish_frame(match);
}

static int freedom(MslCoreMatch* match)
{
    Fighter* fp = prepare(match);
    const int protected[] = {
        ftCo_MS_DeadDown, ftCo_MS_DeadUp, ftCo_MS_Sleep, ftCo_MS_Rebirth,
        ftCo_MS_RebirthWait,
        ftCo_MS_DownBoundU, ftCo_MS_DownWaitU, ftCo_MS_DownStandU, ftCo_MS_DownAttackU,
        ftCo_MS_DownBoundD, ftCo_MS_DownBackD, ftCo_MS_Passive, ftCo_MS_PassiveStandF,
        ftCo_MS_PassiveWall, ftCo_MS_PassiveWallJump, ftCo_MS_PassiveCeil,
        ftCo_MS_CaptureCut, ftCo_MS_CaptureWaitHi, ftCo_MS_ThrownHi,
        ftCo_MS_ShieldBreakFall, ftCo_MS_Furafura, ftCo_MS_YoshiEgg,
        ftCo_MS_BuryWait, ftCo_MS_DamageSongWait, ftCo_MS_DamageIce,
    };
    unsigned i;
    for (i = 0; i < sizeof(protected) / sizeof(*protected); ++i) {
        fp->motion_id = protected[i];
        CHECK(!msl_punish_is_free(fp, 0));
    }
    fp->motion_id = ftCo_MS_CaptureJump;
    fp->mv.co.buryjump.x0 = p_ftCommonData->x3B8 - 1;
    CHECK(!msl_punish_is_free(fp, 0));
    fp->mv.co.buryjump.x0 += 1;
    CHECK(msl_punish_is_free(fp, 0));
    fp->motion_id = ftCo_MS_DamageFlyN;
    fp->x221C_b6 = 1;
    fp->mv.co.damage.x0 = 1;
    CHECK(!msl_punish_is_free(fp, 0));
    fp->dmg.x195c_hitlag_frames = 1;
    CHECK(!msl_punish_is_free(fp, 0));
    fp->x221C_b6 = 0;
    CHECK(!msl_punish_is_free(fp, 0));
    fp->dmg.x195c_hitlag_frames = 0;
    CHECK(msl_punish_is_free(fp, 0));
    CHECK(!msl_punish_is_free(fp, 1));
    fp->motion_id = ftCo_MS_Landing;
    fp->mv.co.landing.allow_interrupt = 1;
    fp->cur_anim_frame = fp->co_attrs.normal_landing_lag - 1;
    CHECK(msl_punish_is_free(fp, 0));
    fp->cur_anim_frame += 1;
    CHECK(msl_punish_is_free(fp, 0));
    fp->mv.co.landing.allow_interrupt = 0;
    CHECK(msl_punish_is_free(fp, 0));
    fp->motion_id = ftCo_MS_AttackAirN;
    fp->allow_interrupt = 0;
    CHECK(msl_punish_is_free(fp, 0));
    fp->allow_interrupt = 1;
    CHECK(msl_punish_is_free(fp, 0));
    return 0;
}

static int voluntary_actions(MslCoreMatch* match)
{
    const int actions[] = {
        ftCo_MS_Attack11, ftCo_MS_AttackS3S, ftCo_MS_AttackHi4, ftCo_MS_AttackLw4,
        ftCo_MS_AttackAirN, ftCo_MS_AttackAirLw,
        ftFx_MS_SpecialNStart, ftFx_MS_SpecialHiHoldAir,
        ftCo_MS_EscapeAir, ftCo_MS_EscapeF, ftCo_MS_GuardOn, ftCo_MS_GuardOff,
        ftCo_MS_GuardSetOff, ftCo_MS_GuardReflect,
        ftCo_MS_Catch, ftCo_MS_ThrowHi, ftCo_MS_AppealSR,
        ftCo_MS_FallSpecial, ftCo_MS_LandingAirN, ftCo_MS_LandingFallSpecial,
    };
    unsigned i, j;
    MslPunishWindow* w = &match->extension.punish.victims[0];
    for (i = 0; i < sizeof(actions) / sizeof(*actions); ++i) {
        Fighter* fp = prepare(match);
        msl_punish_enable(match, 1, 6, 600);
        frame(match, 1, 10);
        frame(match, -1, 0);
        frame(match, -1, 0);
        CHECK(w->free_air_frames == 2);
        fp->motion_id = actions[i];
        fp->allow_interrupt = 0;
        for (j = 3; j <= 5; ++j) {
            frame(match, -1, 0);
            CHECK(w->active && w->free_air_frames == j);
        }
        frame(match, -1, 0);
        CHECK(!w->active && w->end_reason == MSL_PUNISH_AIR_ESCAPE);

        fp = prepare(match);
        frame(match, 1, 10);
        fp->ground_or_air = GA_Ground;
        fp->motion_id = actions[i];
        fp->allow_interrupt = 0;
        if (actions[i] == ftCo_MS_FallSpecial || actions[i] == ftCo_MS_LandingAirN ||
            actions[i] == ftCo_MS_LandingFallSpecial) {
            for (j = 1; j <= 3; ++j) {
                frame(match, -1, 0);
                CHECK(w->active && w->free_ground_frames == j);
            }
        }
        frame(match, -1, 0);
        CHECK(!w->active && w->end_reason == MSL_PUNISH_GROUND_ESCAPE);
    }

    /* Hitlag remains protected even when the victim caused it by attacking. */
    Fighter* fp = prepare(match);
    msl_punish_enable(match, 1, 6, 600);
    frame(match, 1, 10);
    fp->motion_id = ftCo_MS_AttackAirN;
    fp->allow_interrupt = 0;
    frame(match, -1, 0);
    frame(match, -1, 0);
    CHECK(w->free_air_frames == 2);
    fp->dmg.x195c_hitlag_frames = 3;
    for (j = 0; j < 3; ++j) {
        frame(match, -1, 0);
        CHECK(w->active && !w->free_air_frames);
    }
    fp->dmg.x195c_hitlag_frames = 0;
    for (j = 0; j < 6; ++j) {
        frame(match, -1, 0);
    }
    CHECK(!w->active && w->end_reason == MSL_PUNISH_AIR_ESCAPE);

    /* A direct hitstun-to-aerial transition need not pass through Fall. */
    fp = prepare(match);
    msl_punish_enable(match, 1, 6, 600);
    fp->motion_id = ftCo_MS_DamageFlyN;
    fp->x221C_b6 = 1;
    frame(match, 1, 10);
    for (j = 0; j < 8; ++j) {
        frame(match, -1, 0);
        CHECK(w->active && !w->free_air_frames);
    }
    fp->x221C_b6 = 0;
    fp->motion_id = ftCo_MS_AttackAirN;
    fp->allow_interrupt = 0;
    for (j = 0; j < 5; ++j) {
        frame(match, -1, 0);
        CHECK(w->active);
    }
    frame(match, 2, 12);
    CHECK(w->active && !w->free_air_frames);
    for (j = 0; j < 6; ++j) {
        frame(match, -1, 0);
    }
    CHECK(!w->active && w->end_reason == MSL_PUNISH_AIR_ESCAPE);
    return 0;
}

static int boundaries(MslCoreMatch* match)
{
    Fighter* fp = prepare(match);
    MslPunishWindow* w = &match->extension.punish.victims[0];
    frame(match, 1, 10);
    CHECK(w->active && w->start_frame == 1 && w->starter_damage == 10);
    frame(match, -1, 0);
    frame(match, -1, 0);
    frame(match, -1, 0);
    CHECK(w->active && w->free_air_frames == 3);
    frame(match, 2, 12);
    CHECK(w->active && w->passes == 1 && w->start_frame == 1 && !w->free_air_frames);
    CHECK(match->extension.punish.frame_passes[0] == 1);
    frame(match, -1, 0);
    frame(match, -1, 0);
    fp->motion_id = ftCo_MS_Passive;
    fp->ground_or_air = GA_Ground;
    frame(match, -1, 0);
    CHECK(w->active && !w->free_air_frames);
    CHECK(match->extension.punish.frame_passes[0] == 0);
    fp->ground_or_air = GA_Air;
    fp->motion_id = ftCo_MS_Fall;
    frame(match, -1, 0);
    frame(match, -1, 0);
    frame(match, -1, 0);
    CHECK(w->active);
    frame(match, -1, 0);
    CHECK(!w->active && w->end_reason == MSL_PUNISH_AIR_ESCAPE && w->damage == 22);

    /* A configured six-frame grace survives five frames and resets on re-hit. */
    fp = prepare(match);
    msl_punish_enable(match, 1, 6, 600);
    frame(match, 1, 10);
    for (int i = 0; i < 5; ++i) {
        frame(match, -1, 0);
        CHECK(w->active);
    }
    frame(match, 2, 12);
    CHECK(w->active && !w->free_air_frames && w->passes == 1);
    for (int i = 0; i < 5; ++i) {
        frame(match, -1, 0);
        CHECK(w->active);
    }
    frame(match, -1, 0);
    CHECK(!w->active && w->end_reason == MSL_PUNISH_AIR_ESCAPE);

    fp = prepare(match);
    frame(match, 1, 10);
    fp->ground_or_air = GA_Ground;
    fp->motion_id = ftCo_MS_DownBoundU;
    frame(match, -1, 0);
    CHECK(w->active);
    fp->motion_id = ftCo_MS_Wait;
    for (int i = 0; i < 4; ++i) {
        frame(match, -1, 0);
    }
    CHECK(w->end_reason == MSL_PUNISH_GROUND_ESCAPE);

    fp = prepare(match);
    fp->victim_gobj = match->fighters[1];
    frame(match, -1, 0);
    CHECK(w->active && w->hits == 0 && w->last_attacker == 1);
    frame(match, 1, 3);
    CHECK(w->passes == 0 && w->damage == 3);
    frame(match, 2, 12);
    CHECK(w->passes == 1 && w->last_attacker == 2);
    frame(match, -1, 0);
    CHECK(w->passes == 1); /* The unchanged grabber must not invent a pass. */
    frame(match, 3, 9);
    CHECK(w->passes == 1 && w->damage == 15); /* Friendly fire is not a contribution. */
    return 0;
}

static int grounded_grace(MslCoreMatch* match)
{
    Fighter* fp = prepare(match);
    MslPunishWindow* w = &match->extension.punish.victims[0];
    size_t size = msl_core_match_save_size(match), written;
    void* saved = malloc(size);
    unsigned i;
    CHECK(saved != NULL);
    msl_punish_enable(match, 1, 6, 600);
    frame(match, 1, 10);
    fp->ground_or_air = GA_Ground;
    fp->motion_id = ftCo_MS_CaptureCut;
    for (i = 0; i < 8; ++i) {
        frame(match, -1, 0);
        CHECK(w->active && !w->free_ground_frames);
    }
    fp->motion_id = ftCo_MS_Landing;
    for (i = 1; i <= 3; ++i) {
        frame(match, -1, 0);
        CHECK(w->active && w->free_ground_frames == i && !w->free_air_frames);
    }
    /* A hit on the would-be fourth frame restarts the entire grace period. */
    frame(match, 2, 18);
    CHECK(w->active && !w->free_ground_frames && w->damage == 28);
    fp->dmg.x195c_hitlag_frames = 2;
    frame(match, -1, 0);
    CHECK(w->active && !w->free_ground_frames);
    fp->dmg.x195c_hitlag_frames = 0;
    frame(match, -1, 0);
    frame(match, -1, 0);
    CHECK(w->free_ground_frames == 2);
    CHECK(msl_core_match_save(match, saved, size, &written) == 0);
    frame(match, -1, 0);
    frame(match, -1, 0);
    CHECK(!w->active && w->end_reason == MSL_PUNISH_GROUND_ESCAPE);
    CHECK(msl_core_match_restore(match, saved, written) == 0);
    free(saved);
    CHECK(w->active && w->free_ground_frames == 2);
    frame(match, -1, 0);
    CHECK(w->active && w->free_ground_frames == 3);
    frame(match, -1, 0);
    CHECK(!w->active && w->free_ground_frames == 4);

    /* Landing does not borrow earlier air frames; leaving ground resets it. */
    fp = prepare(match);
    msl_punish_enable(match, 1, 6, 600);
    frame(match, 1, 10);
    for (i = 0; i < 5; ++i) {
        frame(match, -1, 0);
    }
    fp->ground_or_air = GA_Ground;
    fp->motion_id = ftCo_MS_Landing;
    for (i = 1; i <= 3; ++i) {
        frame(match, -1, 0);
        CHECK(w->active && w->free_ground_frames == i && !w->free_air_frames);
    }
    fp->ground_or_air = GA_Air;
    fp->motion_id = ftCo_MS_Fall;
    for (i = 1; i <= 5; ++i) {
        frame(match, -1, 0);
        CHECK(w->active && w->free_air_frames == i && !w->free_ground_frames);
    }
    frame(match, -1, 0);
    CHECK(!w->active && w->end_reason == MSL_PUNISH_AIR_ESCAPE);
    return 0;
}

static int recoveries(MslCoreMatch* match)
{
    Fighter* fp = prepare(match);
    MslPunishWindow* w = &match->extension.punish.victims[0];
    unsigned i;
    for (i = 0; i < 4; ++i) {
        frame(match, i % 2 + 1, 10);
    }
    CHECK(w->active && w->passes == 3);
    fp->cur_pos.x = 150;
    for (i = 0; i < 3; ++i) {
        frame(match, -1, 0);
        CHECK(w->active);
    }
    frame(match, -1, 0);
    CHECK(!w->active && w->end_reason == MSL_PUNISH_AIR_ESCAPE);

    /* Starting a recovery below the lip consumes grace like any other move. */
    fp = prepare(match);
    fp->cur_pos.y = -30;
    fp->motion_id = ftFx_MS_SpecialHiHoldAir;
    frame(match, 1, 10);
    for (i = 0; i < 3; ++i) {
        frame(match, -1, 0);
        CHECK(w->active && w->free_air_frames == i + 1);
    }
    frame(match, -1, 0);
    CHECK(w->end_reason == MSL_PUNISH_AIR_ESCAPE);

    fp = prepare(match);
    match->extension.punish.max_frames = 5;
    fp->motion_id = ftCo_MS_DownWaitU;
    frame(match, 1, 10);
    for (i = 0; i < 5; ++i) {
        frame(match, -1, 0);
    }
    CHECK(w->end_reason == MSL_PUNISH_TIMEOUT);
    return 0;
}

static int ledge_escape(MslCoreMatch* match)
{
    const int ledges[] = { ftCo_MS_CliffCatch, ftCo_MS_CliffWait };
    unsigned i;
    for (i = 0; i < sizeof(ledges) / sizeof(*ledges); ++i) {
        Fighter* fp = prepare(match);
        MslPunishWindow* w = &match->extension.punish.victims[0];
        int32_t end_frame;
        frame(match, 1, 10);
        fp->cur_pos.x = 150;
        fp->motion_id = ftFx_MS_SpecialHiHoldAir;
        frame(match, 2, 20);
        CHECK(w->active && w->passes == 1);
        fp->motion_id = ledges[i];
        frame(match, -1, 0);
        CHECK(!w->active && w->end_reason == MSL_PUNISH_LEDGE_ESCAPE);
        end_frame = w->end_frame;
        fp->motion_id = ftCo_MS_DeadDown;
        frame(match, -1, 0);
        CHECK(w->end_reason == MSL_PUNISH_LEDGE_ESCAPE && w->end_frame == end_frame);
        CHECK(w->damage - w->starter_damage == 20);
        fp->motion_id = ftCo_MS_Fall;
        frame(match, 2, 5);
        CHECK(w->active && w->start_frame > end_frame && w->passes == 0);
    }
    return 0;
}

int main(int argc, char** argv)
{
    MslCoreGameData data;
    MslCoreMatch match;
    MslCoreMatchConfig config = { 0 };
    MslCoreInput input = { 0 };
    unsigned i;
    if (argc != 2) {
        return 2;
    }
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
    CHECK(freedom(&match) == 0);
    CHECK(voluntary_actions(&match) == 0);
    CHECK(boundaries(&match) == 0);
    CHECK(grounded_grace(&match) == 0);
    CHECK(recoveries(&match) == 0);
    CHECK(ledge_escape(&match) == 0);
    msl_core_match_destroy(&match);
    msl_core_game_data_deinit(&data);
    puts("punish boundaries, voluntary actions, grounded grace, and recoveries passed");
    return 0;
}
