#include "runtime/scalar.h"
#include "runtime/observation.h"
#include "ft/fighter.h"
#include "runtime/wire.h"
#include "runtime/context.h"
#include "runtime/match.h"
#include "runtime/reward_events.h"
#include "runtime/savestate.h"
#include "ft/inlines.h"
#include "ft/types.h"
#include "ftCommon/forward.h"
#include "ftPurin/forward.h"
#include "ftPurin/ftPr_SpecialLw.h"
#include "gm/gm_1601.h"
#include "pl/player.h"
#include "platform/memory.h"

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int check_handoff_recovery(MslCoreMatch* match)
{
    Fighter* victim = GET_FIGHTER(match->fighters[0]);
    Fighter saved_victim = *victim;
    MslHandoffState saved_handoff = match->extension.handoff;
    MslCombatState saved_combat = match->extension.combat;
    const struct {
        const char* name;
        int motion;
        float timer;
        int hitstun;
        int controlled;
    } cases[] = {
        { "ground release", ftCo_MS_CaptureCut, 0, 0, 1 },
        { "air release start", ftCo_MS_CaptureJump, 0, 0, 1 },
        { "air release lag", ftCo_MS_CaptureJump, p_ftCommonData->x3B8 - 1, 0, 1 },
        { "air release actionable", ftCo_MS_CaptureJump, p_ftCommonData->x3B8, 0, 0 },
        { "air release after lag", ftCo_MS_CaptureJump, p_ftCommonData->x3B8 + 1, 0, 0 },
        { "ground recovery ended", ftCo_MS_Wait, 0, 0, 0 },
        { "air recovery ended", ftCo_MS_Fall, 0, 0, 0 },
        { "throw hitstun", ftCo_MS_DamageFlyN, 8, 1, 1 },
        { "hitstun ended", ftCo_MS_DamageFlyN, 0, 1, 0 },
    };
    unsigned i;
    int result = 0;

    victim->victim_gobj = NULL;
    victim->x221F_b4 = 0;
    victim->x2226_b3 = victim->x2226_b4 = 0;
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        victim->motion_id = cases[i].motion;
        victim->x221C_b6 = cases[i].hitstun;
        /* Hitstun and CaptureJump both own the first motion-var float. */
        victim->mv.co.buryjump.x0 = cases[i].timer;
        msl_handoff_reset(&match->extension.handoff);
        msl_reward_begin_frame(match);
        match->extension.handoff.attacker[0] = 1;
        msl_reward_finish_frame(match);
        if (match->extension.handoff.attacker[0] != (cases[i].controlled ? 1 : -1)) {
            fprintf(stderr, "handoff frame continuity failed: %s\n", cases[i].name);
            result = 1;
        }
        /* Damage hooks must also reject an expired chain within a frame. */
        match->extension.handoff.attacker[0] = 1;
        msl_reward_direct_damage(GET_FIGHTER(match->fighters[2]), victim, 8);
        if (match->extension.reward_events[0].handoff_damage != (cases[i].controlled ? 8 : 0)) {
            fprintf(stderr, "handoff damage failed: %s\n", cases[i].name);
            result = 1;
        }
    }
    *victim = saved_victim;
    match->extension.handoff = saved_handoff;
    match->extension.combat = saved_combat;
    return result;
}

static int check_combat_stats(MslCoreMatch* match)
{
    Fighter* victim = GET_FIGHTER(match->fighters[0]);
    Fighter saved_victim = *victim;
    MslHandoffState saved_handoff = match->extension.handoff;
    MslCombatState saved_combat = match->extension.combat;
    MslCombatStats* stats = &match->extension.combat.players[0];
    int result = 0;

    memset(&match->extension.combat, 0, sizeof(match->extension.combat));
    msl_handoff_reset(&match->extension.handoff);
    victim->victim_gobj = NULL;
    victim->x221F_b4 = 0;
    victim->x2226_b3 = victim->x2226_b4 = 0;
    victim->x221C_b6 = 0;
    victim->motion_id = ftCo_MS_Wait;
    msl_reward_direct_damage(GET_FIGHTER(match->fighters[1]), victim, 8);
    victim->motion_id = ftCo_MS_DamageFlyN;
    victim->x221C_b6 = 1;
    victim->mv.co.damage.x0 = 8;
    msl_reward_finish_frame(match);
    msl_reward_direct_damage(GET_FIGHTER(match->fighters[2]), victim, 6);
    if (stats->punishes != 0 || stats->handoffs != 1 || stats->handoff_damage != 6) {
        fprintf(stderr, "combat stats failed during an open team punish\n");
        result = 1;
    }
    victim->x221C_b6 = 0;
    victim->motion_id = ftCo_MS_CaptureJump;
    victim->mv.co.buryjump.x0 = p_ftCommonData->x3B8;
    msl_reward_finish_frame(match);
    if (stats->punishes != 1 || stats->punish_damage != 14 ||
        stats->team_punishes != 1 || stats->punish_handoffs != 1) {
        fprintf(stderr, "combat stats failed at punish completion\n");
        result = 1;
    }
    msl_reward_direct_damage(GET_FIGHTER(match->fighters[1]), victim, 5);
    victim->motion_id = ftCo_MS_DeadDown;
    msl_reward_finish_frame(match);
    msl_reward_finish_frame(match);
    victim->motion_id = ftCo_MS_Wait;
    msl_reward_direct_damage(GET_FIGHTER(match->fighters[1]), victim, 3);
    victim->motion_id = ftCo_MS_DamageFlyN;
    victim->x221C_b6 = 1;
    victim->mv.co.damage.x0 = 8;
    msl_reward_direct_damage(GET_FIGHTER(match->fighters[3]), victim, 4);
    if (stats->punishes != 3 || stats->punish_damage != 22 ||
        stats->damage != 22 || stats->kill_punishes != 1 ||
        stats->friendly_fire_damage != 4 || match->extension.combat.pending_damage[0] != 0) {
        fprintf(stderr, "combat stats failed on KO or friendly-fire interruption\n");
        result = 1;
    }
    *victim = saved_victim;
    match->extension.handoff = saved_handoff;
    match->extension.combat = saved_combat;
    return result;
}

#define CHECK_REWARD(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "reward event check failed at %d: %s\n", __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static int check_offstage_teammate_hits(MslCoreMatch* match,
                                      const MslCoreGameData* data,
                                      MslCoreMatchConfig* config,
                                      const MslCoreInput* input)
{
    const uint32_t stages[] = { 2, 3, 8, 28, 31, 32 };
    unsigned stage, side;
    for (stage = 0; stage < sizeof(stages) / sizeof(*stages); ++stage) {
        Fighter* victim;
        Fighter* teammate;
        MslRewardEvent* event;
        MslRewardEvent* helper;
        Vec2 left, right;
        size_t size, written;
        void* saved;
        config->stage_id = stages[stage];
        CHECK_REWARD(msl_core_match_reset(match, data, config, input) == 0);
        msl_core_bind_match(match);
        victim = GET_FIGHTER(match->fighters[0]);
        teammate = GET_FIGHTER(match->fighters[3]);
        event = &match->extension.reward_events[0];
        helper = &match->extension.reward_events[3];
        victim->motion_id = ftCo_MS_Fall;
        victim->victim_gobj = NULL;
        victim->x221F_b4 = 0;
        victim->x2226_b3 = victim->x2226_b4 = 0;
        victim->dmg.x1830_percent = victim->dmg.x1838_percentTemp = 0;
        victim->ground_or_air = GA_Air;
        CHECK_REWARD(msl_match_ledge_bounds(match, &left, &right));
        CHECK_REWARD(left.x < 0 && right.x > 0);
        for (side = 0; side < 2; ++side) {
            float edge = side ? right.x : left.x;
            float direction = side ? 1 : -1;
            msl_reward_begin_frame(match);
            victim->cur_pos.x = edge;
            victim->cur_pos.y = -100;
            msl_reward_direct_damage(teammate, victim, 2);
            CHECK_REWARD(helper->offstage_teammate_hits == 0);
            victim->cur_pos.x = edge + direction * .01F;
            msl_reward_direct_damage(teammate, victim, 2.25F);
            msl_reward_direct_damage(teammate, victim, 1.5F);
            CHECK_REWARD(helper->offstage_teammate_hits == 2);
            CHECK_REWARD(helper->teammate_help_hits == 2);
            CHECK_REWARD(event->teammate_help_hits == 0);
            CHECK_REWARD(event->offstage_teammate_damage == 3.75F);
            CHECK_REWARD(event->handoff_damage == 0);
            msl_reward_begin_frame(match);
            victim->cur_pos.x = edge + direction * 300;
            victim->cur_pos.y = 150;
            msl_reward_direct_damage(teammate, victim, 4);
            CHECK_REWARD(helper->offstage_teammate_hits == 1);
            CHECK_REWARD(event->offstage_teammate_damage == 4);
        }
        msl_reward_begin_frame(match);
        victim->cur_pos.x = 0;
        victim->cur_pos.y = -100;
        msl_reward_direct_damage(teammate, victim, 5);
        CHECK_REWARD(helper->offstage_teammate_hits == 0);
        victim->cur_pos.x = right.x + 1;
        victim->ground_or_air = GA_Ground;
        msl_reward_direct_damage(teammate, victim, 5);
        CHECK_REWARD(helper->offstage_teammate_hits == 0);
        victim->ground_or_air = GA_Air;
        msl_reward_direct_damage(GET_FIGHTER(match->fighters[1]), victim, 5);
        msl_reward_direct_damage(victim, victim, 5);
        CHECK_REWARD(helper->offstage_teammate_hits == 0);
        victim->motion_id = ftCo_MS_DeadDown;
        msl_reward_direct_damage(teammate, victim, 5);
        victim->motion_id = ftCo_MS_Fall;
        match->source.player.slots[victim->player_id].stocks = 0;
        msl_reward_direct_damage(teammate, victim, 5);
        match->source.player.slots[victim->player_id].stocks = 4;
        CHECK_REWARD(helper->offstage_teammate_hits == 0);
        msl_reward_direct_damage(teammate, victim, 0);
        victim->dmg.x1830_percent = 999;
        msl_reward_direct_damage(teammate, victim, 5);
        CHECK_REWARD(helper->offstage_teammate_hits == 0);
        victim->dmg.x1830_percent = 998.5F;
        msl_reward_direct_damage(teammate, victim, 5);
        CHECK_REWARD(helper->offstage_teammate_hits == 1);
        CHECK_REWARD(event->offstage_teammate_damage == .5F);
        msl_reward_begin_frame(match);
        victim->dmg.x1830_percent = 998;
        victim->dmg.x1838_percentTemp = 5;
        msl_reward_queued_damage(teammate, victim, 5);
        victim->dmg.x1838_percentTemp = 7;
        msl_reward_queued_damage(teammate, victim, 2);
        CHECK_REWARD(helper->offstage_teammate_hits == 1);
        CHECK_REWARD(event->offstage_teammate_damage == 1);
        size = msl_core_match_save_size(match);
        saved = malloc(size);
        CHECK_REWARD(saved != NULL);
        CHECK_REWARD(msl_core_match_save(match, saved, size, &written) == 0);
        msl_reward_begin_frame(match);
        CHECK_REWARD(helper->offstage_teammate_hits == 0);
        CHECK_REWARD(event->offstage_teammate_damage == 0);
        CHECK_REWARD(msl_core_match_restore(match, saved, written) == 0);
        free(saved);
        CHECK_REWARD(match->extension.reward_events[3].offstage_teammate_hits == 1);
        CHECK_REWARD(match->extension.reward_events[0].offstage_teammate_damage == 1);
    }
    return 0;
}

static void prepare_rest_hit(MslCoreMatch* match, int motion)
{
    Fighter* victim = GET_FIGHTER(match->fighters[0]);
    msl_reward_begin_frame(match);
    match->config.is_teams = 1;
    victim->kind = FTKIND_PURIN;
    victim->motion_id = motion;
    victim->victim_gobj = NULL;
    victim->x221F_b4 = 0;
    victim->x2226_b3 = victim->x2226_b4 = victim->x221C_b6 = 0;
    victim->mv.co.damage.x0 = 0;
    victim->dmg.x1830_percent = victim->dmg.x1838_percentTemp = 0;
    victim->ground_or_air = GA_Ground;
    victim->cur_pos.x = victim->cur_pos.y = 0;
    match->source.player.slots[victim->player_id].stocks = 4;
}

static void rest_hit_reaction(Fighter* victim)
{
    victim->motion_id = ftCo_MS_DamageN1;
    victim->x221C_b6 = 1;
    victim->mv.co.damage.x0 = 10;
}

static int check_rest_wakes(MslCoreMatch* match, const MslCoreGameData* data,
                           MslCoreMatchConfig* config, const MslCoreInput* input)
{
    const int motions[] = { ftPr_MS_SpecialLwL, ftPr_MS_SpecialLwR,
                            ftPr_MS_SpecialAirLwL, ftPr_MS_SpecialAirLwR };
    const float damages[] = { 0, 2, 5, 9.5F, 10, 15 };
    Fighter *victim, *teammate, *enemy;
    unsigned i;
    size_t size, written;
    void* saved;
    config->stage_id = 32;
    config->players[0].char_id = 15;
    config->players[3].char_id = 1;
    CHECK_REWARD(msl_core_match_reset(match, data, config, input) == 0);
    msl_core_bind_match(match);
    victim = GET_FIGHTER(match->fighters[0]);
    teammate = GET_FIGHTER(match->fighters[3]);
    enemy = GET_FIGHTER(match->fighters[1]);
    for (i = 0; i < sizeof(motions) / sizeof(*motions); ++i) {
        prepare_rest_hit(match, motions[i]);
        msl_reward_direct_damage(teammate, victim, 2);
        CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 0);
        rest_hit_reaction(victim);
        msl_reward_finish_frame(match);
        CHECK_REWARD(match->extension.reward_events[0].rest_wake_damage == 2);
        CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 1);
        CHECK_REWARD(match->extension.reward_events[3].teammate_help_hits == 1);
        CHECK_REWARD(match->extension.reward_events[0].rest_wakes == 0);
        msl_reward_finish_frame(match);
        CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 1);
        msl_reward_begin_frame(match);
        CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 0);
    }
    for (i = 0; i < sizeof(damages) / sizeof(*damages); ++i) {
        int eligible = damages[i] > 0;
        prepare_rest_hit(match, motions[0]);
        msl_reward_direct_damage(teammate, victim, damages[i]);
        rest_hit_reaction(victim);
        msl_reward_finish_frame(match);
        CHECK_REWARD(match->extension.reward_events[3].rest_wakes == (unsigned) eligible);
        CHECK_REWARD(match->extension.reward_events[3].teammate_help_hits == (unsigned) eligible);
    }
    prepare_rest_hit(match, motions[0]);
    msl_reward_direct_damage(teammate, victim, 2);
    msl_reward_finish_frame(match);  /* Non-flinching damage leaves Rest intact. */
    CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 0);
    victim->motion_id = ftCo_MS_Wait;
    msl_reward_finish_frame(match);  /* Natural completion is not a wake hit. */
    CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 0);
    for (i = 0; i < 5; ++i) {
        prepare_rest_hit(match, i == 0 ? ftCo_MS_DamageSongWait : motions[0]);
        if (i == 1) victim->kind = FTKIND_FOX;
        if (i == 2) match->config.is_teams = 0;
        msl_reward_direct_damage(i == 3 ? enemy : i == 4 ? victim : teammate, victim, 2);
        rest_hit_reaction(victim);
        msl_reward_finish_frame(match);
        CHECK_REWARD(match->extension.reward_events[0].rest_wake_damage == 0);
        CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 0);
        CHECK_REWARD(match->extension.reward_events[1].rest_wakes == 0);
    }
    prepare_rest_hit(match, motions[0]);
    msl_reward_direct_damage(teammate, victim, 2);
    msl_reward_direct_damage(enemy, victim, 2);
    rest_hit_reaction(victim);
    msl_reward_finish_frame(match);
    CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 0);
    prepare_rest_hit(match, motions[0]);
    victim->dmg.x1830_percent = 998.5F;
    msl_reward_direct_damage(teammate, victim, 15);
    rest_hit_reaction(victim);
    msl_reward_finish_frame(match);
    CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 1);
    CHECK_REWARD(match->extension.reward_events[3].teammate_help_hits == 1);
    prepare_rest_hit(match, motions[0]);
    victim->ground_or_air = GA_Air;
    victim->cur_pos.x = 150;
    msl_reward_direct_damage(teammate, victim, 2);
    size = msl_core_match_save_size(match);
    saved = malloc(size);
    CHECK_REWARD(saved != NULL);
    CHECK_REWARD(msl_core_match_save(match, saved, size, &written) == 0);
    msl_reward_begin_frame(match);
    CHECK_REWARD(msl_core_match_restore(match, saved, written) == 0);
    free(saved);
    rest_hit_reaction(victim);
    msl_reward_finish_frame(match);
    CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 1);
    CHECK_REWARD(match->extension.reward_events[0].rest_wake_damage == 2);
    CHECK_REWARD(match->extension.reward_events[3].offstage_teammate_hits == 1);
    CHECK_REWARD(match->extension.reward_events[3].teammate_help_hits == 1);
    CHECK_REWARD(msl_core_match_reset(match, data, config, input) == 0);
    CHECK_REWARD(match->extension.reward_events[3].rest_wakes == 0);
    CHECK_REWARD(match->extension.rest_wake_contacts[0].sources == 0);
    return 0;
}

static int check_live_rest_hits(MslCoreMatch* match, const MslCoreGameData* data,
                               MslCoreMatchConfig* config)
{
    unsigned trial;
    config->friendly_fire = 1;
    for (trial = 0; trial < 3; ++trial) {
        MslCoreInput input = { 0 };
        Fighter *puff, *fox;
        unsigned frame, wakes = 0;
        float credit = 0, wake_damage = 0;
        int still_resting;
        /* Friendly jab, enemy jab, and friendly non-flinching Fox laser. */
        config->players[3].team_id = trial == 1 ? 1 : 0;
        CHECK_REWARD(msl_core_match_reset(match, data, config, &input) == 0);
        for (frame = 0; frame < 150; ++frame) {
            CHECK_REWARD(msl_core_match_step(match, &input, match->random_seed,
                                            &(MslCoreStageEvents) { 0 }) == 0);
        }
        puff = GET_FIGHTER(match->fighters[0]);
        fox = GET_FIGHTER(match->fighters[3]);
        puff->cur_pos.x = -20;
        ftPr_SpecialLw_Enter(match->fighters[0]);
        for (frame = 0; frame < 45; ++frame) {
            CHECK_REWARD(msl_core_match_step(match, &input, match->random_seed,
                                            &(MslCoreStageEvents) { 0 }) == 0);
        }
        CHECK_REWARD(puff->motion_id == ftPr_MS_SpecialLwL ||
                      puff->motion_id == ftPr_MS_SpecialLwR);
        fox->cur_pos.x = puff->cur_pos.x - (trial == 2 ? 20 : 7);
        fox->facing_dir = 1;
        for (frame = 0; frame < 40; ++frame) {
            msl_core_put_le16(&input.p[3].buttons,
                frame == 0 ? (trial == 2 ? MSL_BUTTON_B : MSL_BUTTON_A) : 0);
            CHECK_REWARD(msl_core_match_step(match, &input, match->random_seed,
                                            &(MslCoreStageEvents) { 0 }) == 0);
            wakes += match->extension.reward_events[3].rest_wakes;
            credit += match->extension.reward_events[3].teammate_help_hits;
            wake_damage += match->extension.reward_events[0].rest_wake_damage;
        }
        still_resting = puff->motion_id == ftPr_MS_SpecialLwL ||
                        puff->motion_id == ftPr_MS_SpecialLwR;
        printf("live Rest hit: trial=%u damage=%.2f resting=%d wakes=%u credit=%.2f\n",
               trial, puff->dmg.x1830_percent, still_resting, wakes, credit);
        CHECK_REWARD(puff->dmg.x1830_percent > 0 && puff->dmg.x1830_percent < 10);
        CHECK_REWARD(wakes == (trial == 0 ? 1U : 0U));
        CHECK_REWARD(still_resting == (trial == 2));
        CHECK_REWARD(fabsf(wake_damage -
            (trial == 0 ? puff->dmg.x1830_percent : 0)) < 1e-6F);
        CHECK_REWARD(fabsf(credit -
            (trial == 0 ? 1 : 0)) < 1e-6F);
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
    if (msl_core_game_data_init(&data, argv[1]) ||
        msl_core_match_init(&match, &data, &config, &input)) return 1;
    msl_core_bind_match(&match);
    msl_core_bind_match_rules(&match.rules);
    if (check_handoff_recovery(&match) || check_combat_stats(&match) ||
        check_offstage_teammate_hits(&match, &data, &config, &input) ||
        check_rest_wakes(&match, &data, &config, &input) ||
        check_live_rest_hits(&match, &data, &config)) return 1;
    msl_core_match_destroy(&match);
    msl_core_game_data_deinit(&data);
    return 0;
}
