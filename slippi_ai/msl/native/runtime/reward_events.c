#include "runtime/reward_events.h"

#include "ft/fighter.h"
#include "ft/inlines.h"
#include "ft/types.h"
#include "ftCommon/forward.h"
#include "ftPeach/forward.h"
#include "ftPurin/forward.h"
#include "runtime/scalar.h"

#include <math.h>
#include <string.h>

static int player_index(const MslCoreMatch* match, const Fighter* fighter)
{
    unsigned i;
    for (i = 0; i < match->config.num_players; ++i) {
        if (match->source_slots[i] == fighter->player_id) {
            return (int) i;
        }
    }
    return -1;
}

/* The thrown needles inherit the release's attack instance. Check each
 * accepted body or shield contact until one qualifies, even across rollouts. */
void msl_reward_needle_contact(Fighter* owner, Fighter* victim, uint16_t volley)
{
    MslCoreMatch* match = msl_core_try_active_match();
    int source, target;
    unsigned i, team;
    if (!match || !match->config.is_teams || owner->kind != FTKIND_SEAK) {
        return;
    }
    source = player_index(match, owner);
    target = player_index(match, victim);
    if (source < 0 || target < 0 || match->extension.last_needle_volley[source] == volley) {
        return;
    }
    team = match->config.players[source].team_id;
    if (team == match->config.players[target].team_id) {
        return;
    }
    for (i = 0; i < match->config.num_players; ++i) {
        const Fighter* peach = GET_FIGHTER(match->fighters[i]);
        float dx, dy;
        if (match->config.players[i].team_id != team || peach->kind != FTKIND_PEACH ||
            !(peach->motion_id == ftPe_MS_Float ||
              (peach->motion_id >= ftPe_MS_FloatAttackAirN &&
               peach->motion_id <= ftPe_MS_FloatAttackAirLw))) {
            continue;
        }
        dx = peach->cur_pos.x - victim->cur_pos.x;
        dy = peach->cur_pos.y - victim->cur_pos.y;
        if (dx * dx + dy * dy <= 60.0F * 60.0F) {
            match->extension.last_needle_volley[source] = volley;
            match->extension.reward_events[source].needle_support++;
            return;
        }
    }
}

static int holder_index(const MslCoreMatch* match, const Fighter* victim)
{
    /* ftColl_800765F0 distinguishes the held fighter from its grabber with
     * victim_gobj plus !x221B_b5. This includes throw/capture callbacks. */
    if (victim->victim_gobj != NULL && !victim->x221B_b5) {
        return player_index(match, GET_FIGHTER(victim->victim_gobj));
    }
    return -1;
}

static int controlled(const Fighter* victim, int holder)
{
    /* CaptureCut has no IASA; CaptureJump permits inputs at x3B8, even if
     * its animation continues. See their callbacks in ftCo_CaptureCut.c
     * and ftCo_Attack100.c. Keep the existing attacker only until then. */
    return holder >= 0 || (victim->x221C_b6 && victim->mv.co.damage.x0 > 0) ||
           victim->motion_id == ftCo_MS_CaptureCut ||
           (victim->motion_id == ftCo_MS_CaptureJump &&
            victim->mv.co.buryjump.x0 < p_ftCommonData->x3B8);
}

static int resting(const Fighter* fighter)
{
    /* All four source Rest callbacks have no IASA until their animation ends.
     * ftPr_SpecialLw.c preserves this state across ground/air transitions. */
    return fighter->kind == FTKIND_PURIN &&
           (fighter->motion_id == ftPr_MS_SpecialLwL ||
            fighter->motion_id == ftPr_MS_SpecialLwR ||
            fighter->motion_id == ftPr_MS_SpecialAirLwL ||
            fighter->motion_id == ftPr_MS_SpecialAirLwR);
}

static void finish_rest_wake(MslCoreMatch* match, unsigned target,
                             const Fighter* victim)
{
    const MslRestWakeContact* contact = &match->extension.rest_wake_contacts[target];
    unsigned source;
    if (!match->config.is_teams || contact->sources == 0 ||
        (contact->sources & (contact->sources - 1)) != 0 ||
        contact->damage <= 0 || resting(victim) || victim->motion_id <= 10 ||
        !victim->x221C_b6 || victim->mv.co.damage.x0 <= 0 ||
        match->source.player.slots[victim->player_id].stocks <= 0)
    {
        return;
    }
    for (source = 0; source < match->config.num_players; ++source) {
        if (contact->sources != (1U << source)) {
            continue;
        }
        if (source != target && match->config.players[source].team_id ==
                                match->config.players[target].team_id)
        {
            match->extension.reward_events[target].rest_wake_damage += contact->damage;
            match->extension.reward_events[source].rest_wakes++;
            if (!contact->offstage) {
                match->extension.reward_events[source].teammate_help_hits++;
            }
        }
        break;
    }
}

static void finish_punish(MslCombatState* state, unsigned victim, int killed)
{
    MslCombatStats* stats = &state->players[victim];
    if (state->pending_damage[victim] > 0) {
        stats->punishes++;
        stats->punish_damage += state->pending_damage[victim];
        stats->punish_handoffs += state->pending_handoffs[victim];
        stats->team_punishes += state->pending_handoffs[victim] > 0;
        stats->kill_punishes += killed != 0;
        state->pending_damage[victim] = 0;
        state->pending_handoffs[victim] = 0;
    }
}

void msl_reward_begin_frame(MslCoreMatch* match)
{
    memset(match->extension.reward_events, 0, sizeof(match->extension.reward_events));
    memset(match->extension.rest_wake_contacts, 0, sizeof(match->extension.rest_wake_contacts));
    if (match->extension.punish.victim_mask) {
        msl_punish_begin_frame(match);
    }
}

void msl_reward_finish_frame(MslCoreMatch* match)
{
    unsigned i;
    for (i = 0; i < match->config.num_players; ++i) {
        const Fighter* victim = GET_FIGHTER(match->fighters[i]);
        int holder = holder_index(match, victim);
        int alive = match->source.player.slots[victim->player_id].stocks > 0 &&
                    victim->motion_id > 10;
        finish_rest_wake(match, i, victim);
        if (holder >= 0 && match->config.players[holder].team_id ==
                           match->config.players[i].team_id) {
            holder = -1;
        }
        msl_handoff_control(&match->extension.handoff, i,
                            alive && controlled(victim, holder), holder);
        if (!alive || !controlled(victim, holder)) {
            finish_punish(&match->extension.combat, i, !alive);
        }
    }
    memset(match->extension.rest_wake_contacts, 0, sizeof(match->extension.rest_wake_contacts));
    if (match->extension.punish.victim_mask) {
        msl_punish_finish_frame(match);
    }
}

static void record_damage(Fighter* attacker, Fighter* victim, float damage,
                          float percent_before, int fighter_hit)
{
    MslCoreMatch* match = msl_core_try_active_match();
    int source, target, holder, in_control;
    int offstage_teammate = 0;
    float bonus;
    uint8_t teams[MSL_MAX_PLAYERS];
    unsigned i;
    if (match == NULL || attacker == NULL || victim->x221F_b4 ||
        (!victim->x2226_b3 && victim->x2226_b4)) {
        return;
    }
    source = player_index(match, attacker);
    target = player_index(match, victim);
    if (source < 0 || target < 0 ||
        match->source.player.slots[victim->player_id].stocks <= 0 ||
        victim->motion_id <= 10) {
        return;
    }
    for (i = 0; i < match->config.num_players; ++i) {
        teams[i] = match->config.is_teams ? match->config.players[i].team_id : (uint8_t) i;
    }
    holder = holder_index(match, victim);
    if (holder >= 0 && teams[holder] == teams[target]) {
        holder = -1;
    }
    /* Fighter_TakeDamage_8006CC7C caps percent at 999. Credit only the accepted
     * increase, including when several hits share the pending-damage sum. */
    damage = fmaxf(0, fminf(damage, 999.0F - percent_before));
    in_control = controlled(victim, holder);
    bonus = msl_handoff_hit(&match->extension.handoff, (unsigned) target, (unsigned) source,
                            teams, in_control, holder, damage);
    match->extension.reward_events[target].handoff_damage += bonus;
    if (damage <= 0) {
        return;
    }
    if (match->extension.scenario.active && match->extension.scenario.config.kind == MSL_SCENARIO_ARMADA_SHINE) {
        msl_armada_shine_damage(match, attacker, victim, fighter_hit);
    }
    if (match->extension.punish.victim_mask) {
        msl_punish_hit(match, (unsigned) source, (unsigned) target, damage);
    }
    if (!in_control || teams[source] == teams[target]) {
        finish_punish(&match->extension.combat, target, 0);
    }
    if (teams[source] == teams[target]) {
        Vec2 left, right;
        match->extension.combat.players[target].friendly_fire_damage += damage;
        /* Inspect the recipient at accepted contact, before hit reaction can
         * send an onstage teammate off the ledge. Projectile hooks supply
         * their fighter owner through the same path as ordinary attacks. */
        if (source != target && victim->ground_or_air == GA_Air &&
            msl_match_ledge_bounds(match, &left, &right) &&
            (victim->cur_pos.x < left.x || victim->cur_pos.x > right.x))
        {
            offstage_teammate = 1;
            match->extension.reward_events[target].offstage_teammate_damage += damage;
            match->extension.reward_events[source].offstage_teammate_hits++;
            match->extension.reward_events[source].teammate_help_hits++;
        }
    } else {
        match->extension.combat.players[target].damage += damage;
        match->extension.combat.players[target].handoff_damage += bonus;
        match->extension.combat.players[target].handoffs += bonus > 0;
        match->extension.combat.pending_damage[target] += damage;
        match->extension.combat.pending_handoffs[target] += bonus > 0;
    }
    if (resting(victim) || match->extension.rest_wake_contacts[target].sources != 0) {
        MslRestWakeContact* contact = &match->extension.rest_wake_contacts[target];
        /* Count all accepted contacts in this frame, including enemy hits.
         * Ambiguous multiple-attacker wakes receive no inferred attribution. */
        contact->sources |= (uint8_t) (1U << source);
        contact->damage += damage;
        contact->offstage |= offstage_teammate;
    }
}

void msl_reward_fighter_damage(Fighter* attacker, Fighter* victim, float damage)
{
    record_damage(attacker, victim, damage,
                   victim->dmg.x1830_percent + victim->dmg.x1838_percentTemp - damage, 1);
}

void msl_reward_queued_damage(Fighter* attacker, Fighter* victim, float damage)
{
    record_damage(attacker, victim, damage,
                   victim->dmg.x1830_percent + victim->dmg.x1838_percentTemp - damage, 0);
}

void msl_reward_direct_damage(Fighter* attacker, Fighter* victim, float damage)
{
    record_damage(attacker, victim, damage, victim->dmg.x1830_percent, 0);
}
