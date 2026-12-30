/* Offline opening generation only. Placement uses the same floor query as
 * combo starts. From the first frame onward all moves are real pad inputs. */
#ifdef MSL_CORE_SHARED
#include "runtime/experiments/puff_setup.h"
#include "runtime/scalar.h"
#include "ft/ftlib.h"
#include "ft/fighter.h"
#include "ftCommon/ftCo_Damage.h"
#include "mp/mplib.h"
#include "mp/types.h"
#include <math.h>

static int msl_wake_floor(const MslCoreMatch* match, float x, int level)
{
    const MslMpLibState* map = &match->source.mp_lib;
    if (level == 0) { return -1; }
    for (int i = 0; i < map->data->line_count; ++i) {
        const CollLine* line = &map->lines[i];
        Vec3 a, b;
        if (!(line->flags & CollLine_Floor) || !(line->flags & LINE_FLAG_ENABLED) ||
            (line->flags & LINE_FLAG_EMPTY) || !(line->x0->lo_flags & LINE_FLAG_PLATFORM)) {
            continue;
        }
        mpLineGetV0Pos(i, &a);
        mpLineGetV1Pos(i, &b);
        /* Five frozen tournament stages. Exclude Randall and the main floor. */
        if (x < fminf(a.x, b.x) || x > fmaxf(a.x, b.x) || fminf(a.y, b.y) < 8) {
            continue;
        }
        if (level == (fminf(a.y, b.y) >= 40 ? 2 : 1)) { return i; }
    }
    return -2;
}

int msl_puff_setup(MslCoreMatch* match, const MslPuffSetup* setup)
{
    static const MslCoreInput neutral = { 0 };
    static const MslCoreStageEvents events = { 0 };
    const MslCoreMatchConfig* config = &match->config;
    if (!(setup->victim_height > 0 && setup->victim_height < 40) ||
        !(setup->outside >= 0 && setup->outside < 90) ||
        !(setup->fall_frames >= 0 && setup->fall_frames <= 50) ||
        config->num_players != 4 || !config->is_teams || !config->friendly_fire ||
        config->players[2].char_id != MSL_CHARACTER_JIGGLYPUFF ||
        config->players[0].team_id != config->players[3].team_id ||
        config->players[1].team_id != config->players[2].team_id ||
        config->players[0].team_id == config->players[1].team_id ||
        match->frame_id != config->frame_id + 1) { return -1; }
    msl_core_match_bind(match);
    if (match->config.stage_id == MSL_STAGE_YOSHIS_STORY) {
        while (match->frame_id < -3) {
            if (msl_core_match_step(match, &neutral, match->random_seed, &events)) { return -1; }
        }
    }
    for (unsigned i = 0; i < 4; ++i) {
        int floor;
        float x = setup->x[i];
        if (!isfinite(x) || (setup->facing[i] != 1 && setup->facing[i] != -1)) {
            return -1;
        }
        floor = msl_wake_floor(match, x, setup->level[i]);
        if (floor == -2 || msl_scenario_place_floor(match, i, x, setup->facing[i], floor)) {
            return -1;
        }
    }
    ftLib_800868A4();
    /* The victim enters the visible sequence in the last part of a
     * downward launch. Use the edgeguard drill's damage entry so normal
     * hitstun, knockback and collision callbacks govern the fall. */
    match->frame_id = -3;
    if (msl_core_match_step(match, &neutral, match->random_seed, &events)) { return -1; }
    Fighter* target = GET_FIGHTER(match->fighters[0]);
    Fighter* puff = GET_FIGHTER(match->fighters[2]);
    msl_scenario_place_air(target, setup->x[0],
        puff->cur_pos.y + setup->victim_height, 0, 0);
    target->dmg.kb_applied = 46;
    target->dmg.x1848_kb_angle = 270;
    target->dmg.facing_dir_1 = setup->facing[0];
    target->dmg.x184c_damaged_hurtbox = 1;
    target->dmg.x1860_element = 0;
    target->dmg.x1838_percentTemp = 0;
    target->dmg.x1868_source = match->fighters[1];
    target->dmg.x18c4_source_ply = match->source_slots[1];
    ftCo_8008DCE0(target->gobj, -1, 0);
    target->x1968_jumpsUsed = 1;
    if (setup->outside > 0) {
        Vec2 left, right;
        Fighter* other = GET_FIGHTER(match->fighters[3]);
        int inward = setup->facing[3];
        if (!msl_match_ledge_bounds(match, &left, &right)) { return -1; }
        Vec2 lip = inward > 0 ? left : right;
        /* Spawn a chosen number of falling frames above the lip. Leave
         * the double jump and recovery specials available. */
        msl_scenario_place_air(other, lip.x - inward * setup->outside,
            lip.y + setup->fall_frames * other->co_attrs.terminal_vel,
            inward * .45F * other->co_attrs.air_drift_max, -other->co_attrs.terminal_vel);
        other->facing_dir = inward;
        other->x1968_jumpsUsed = 1;
    }
    return msl_core_match_step(match, &neutral, match->random_seed, &events);
}
#endif
