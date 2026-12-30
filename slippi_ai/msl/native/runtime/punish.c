#include "runtime/punish.h"

#include "ft/fighter.h"
#include "ft/types.h"
#include "ftCommon/forward.h"
#include "mp/forward.h"
#include "mp/types.h"
#include "runtime/scalar.h"

#include <string.h>

static int alive(const MslCoreMatch* match, unsigned player)
{
    const Fighter* fp = GET_FIGHTER(match->fighters[player]);
    return match->source.player.slots[fp->player_id].stocks > 0 &&
           fp->motion_id > ftCo_MS_Sleep;
}

static int holder(const MslCoreMatch* match, const Fighter* victim)
{
    unsigned i;
    /* Same source capture relation as ftColl_800765F0, not an animation guess. */
    if (victim->victim_gobj == NULL || victim->x221B_b5) {
        return -1;
    }
    for (i = 0; i < match->config.num_players; ++i) {
        if (match->fighters[i] == victim->victim_gobj ||
            match->follower_fighters[i] == victim->victim_gobj)
        {
            return (int) i;
        }
    }
    return -1;
}

int msl_punish_is_free(const Fighter* fp, int held)
{
    int motion = fp->motion_id;
    /* Escape is the default outside forced states. Animation interruptibility
     * is irrelevant: committing to an attack, dodge or special is control.
     * ftCo_Damage[_Fly]_IASA uses x221C_b6 to release hitstun. */
    if (held || fp->x221C_b6 || fp->dmg.x195c_hitlag_frames > 0 ||
        motion <= ftCo_MS_RebirthWait)
    {
        return 0;
    }
    if (motion == ftCo_MS_CaptureJump) {
        /* ftCo_CaptureJump uses the shared release input threshold. */
        return fp->mv.co.buryjump.x0 >= p_ftCommonData->x3B8;
    }
    /* Opponent-imposed capture, knockdown, tech and status recovery retain
     * the window. Voluntary move/landing/recovery lag does not. */
    if ((motion >= ftCo_MS_DownBoundU && motion <= ftCo_MS_PassiveCeil) ||
        (motion >= ftCo_MS_ShieldBreakFly && motion <= ftCo_MS_Furafura) ||
        (motion >= ftCo_MS_CapturePulledHi && motion <= ftCo_MS_CaptureFoot) ||
        (motion >= ftCo_MS_ThrownF && motion <= ftCo_MS_ThrownlwWomen) ||
        (motion >= ftCo_MS_ShoulderedWait && motion <= ftCo_MS_ThrownKirby) ||
        (motion >= ftCo_MS_Bury && motion <= ftCo_MS_DamageBind) ||
        motion == ftCo_MS_DamageIce || motion == ftCo_MS_DamageIceJump ||
        motion == ftCo_MS_KirbyYoshiEgg || motion == ftCo_MS_DownReflect)
    {
        return 0;
    }
    return 1;
}

int msl_punish_ground_escape(const Fighter* fp, uint8_t* free_frames)
{
    int motion = fp->motion_id;
    if (++*free_frames >= 4) { return 1; }
    /* Attacking, shielding, dodging, grabbing, item use and character-specific
     * moves prove that control returned. Do not wait through their animations.
     * Landing and post-hitstun damage poses still use the movement grace. */
    return motion >= ftCo_MS_Attack11 &&
        !(motion >= ftCo_MS_LandingAirN && motion <= ftCo_MS_DamageFlyRoll);
}

void msl_punish_enable(MslCoreMatch* match, uint8_t victims,
                        uint32_t air_grace, uint32_t max_frames)
{
    unsigned i;
    memset(&match->extension.punish, 0, sizeof(match->extension.punish));
    match->extension.punish.victim_mask = victims;
    match->extension.punish.air_grace_frames = (uint8_t) air_grace;
    match->extension.punish.max_frames = max_frames;
    for (i = 0; i < MSL_MAX_PLAYERS; ++i) {
        match->extension.punish.victims[i].previous_holder = -1;
        match->extension.punish.victims[i].last_attacker = -1;
    }
}

void msl_punish_begin_frame(MslCoreMatch* match)
{
    unsigned i;
    for (i = 0; i < MSL_MAX_PLAYERS; ++i) {
        match->extension.punish.victims[i].hit_this_frame = 0;
        match->extension.punish.frame_passes[i] = 0;
    }
}

static void contact(MslCoreMatch* match, unsigned source, unsigned target,
                      float damage, int32_t frame)
{
    MslPunishWindow* window = &match->extension.punish.victims[target];
    uint8_t team = match->config.players[source].team_id;
    if (!(match->extension.punish.victim_mask & (1U << target)) || !alive(match, target)) {
        return;
    }
    window->hit_this_frame = 1;
    window->free_air_frames = 0;
    window->free_ground_frames = 0;
    if (team == match->config.players[target].team_id) {
        return;
    }
    if (!window->active) {
        unsigned i, attackers = 0;
        int previous_holder = window->previous_holder;
        for (i = 0; i < match->config.num_players; ++i) {
            attackers += match->config.players[i].team_id == team && alive(match, i);
        }
        if (attackers < 2) {
            return;
        }
        memset(window, 0, sizeof(*window));
        window->active = 1;
        window->hit_this_frame = 1;
        window->start_frame = frame;
        window->attacker_team = team;
        window->stocks = match->source.player.slots[match->source_slots[target]].stocks;
        window->last_attacker = -1;
        window->previous_holder = (int8_t) previous_holder;
    }
    if (team != window->attacker_team) {
        return;
    }
    if (window->last_attacker >= 0 && window->last_attacker != (int) source) {
        ++window->passes;
        ++match->extension.punish.frame_passes[target];
    }
    window->last_attacker = (int8_t) source;
    window->attackers |= (uint8_t) (1U << source);
    window->hits += damage > 0;
    window->damage += damage;
    if (frame == window->start_frame) {
        window->starter_damage += damage;
    }
}

void msl_punish_hit(MslCoreMatch* match, unsigned source, unsigned target,
                     float damage)
{
    contact(match, source, target, damage, match->frame_id + 1);
}

void msl_punish_finish_frame(MslCoreMatch* match)
{
    unsigned i;
    for (i = 0; i < match->config.num_players; ++i) {
        MslPunishWindow* window = &match->extension.punish.victims[i];
        const Fighter* fp;
        int grabber;
        uint8_t reason = MSL_PUNISH_OPEN;
        if (!(match->extension.punish.victim_mask & (1U << i))) {
            continue;
        }
        fp = GET_FIGHTER(match->fighters[i]);
        grabber = holder(match, fp);
        if (grabber >= 0 && grabber != window->previous_holder) {
            contact(match, (unsigned) grabber, i, 0, match->frame_id);
        }
        window->previous_holder = (int8_t) grabber;
        if (!window->active) {
            continue;
        }
        if (!alive(match, i) ||
            match->source.player.slots[fp->player_id].stocks < window->stocks)
        {
            reason = MSL_PUNISH_KO;
        } else if (fp->motion_id == ftCo_MS_CliffCatch ||
                   fp->motion_id == ftCo_MS_CliffWait)
        {
            /* ftCo_800A3200 identifies these as holding the ledge. */
            reason = MSL_PUNISH_LEDGE_ESCAPE;
        } else if (!window->hit_this_frame && msl_punish_is_free(fp, grabber >= 0)) {
            if (fp->ground_or_air == GA_Ground) {
                window->free_air_frames = 0;
                if (msl_punish_ground_escape(fp, &window->free_ground_frames)) {
                    reason = MSL_PUNISH_GROUND_ESCAPE;
                }
            } else {
                window->free_ground_frames = 0;
                if (++window->free_air_frames >= match->extension.punish.air_grace_frames) {
                    reason = MSL_PUNISH_AIR_ESCAPE;
                }
            }
        } else {
            window->free_air_frames = 0;
            window->free_ground_frames = 0;
        }
        if (!reason && match->frame_id - window->start_frame >=
                           (int32_t) match->extension.punish.max_frames)
        {
            reason = MSL_PUNISH_TIMEOUT;
        }
        if (reason) {
            window->active = 0;
            window->end_reason = reason;
            window->end_frame = match->frame_id;
        }
    }
}
