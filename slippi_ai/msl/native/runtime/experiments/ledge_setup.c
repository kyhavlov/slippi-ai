/* Initial poses only. All jumps, ledge refreshes, attacks and recoveries run through
 * ordinary controller inputs and gameplay callbacks. */
#ifdef MSL_CORE_SHARED
#include "runtime/experiments/ledge_setup.h"
#include "runtime/scalar.h"
#include "ft/fighter.h"
#include "ft/ftcommon.h"
#include "ft/ftlib.h"
#include "ftCommon/ftCo_Fall.h"
#include "mp/mpcoll.h"
#include "pl/player.h"
#include <baselib/jobj.h>

static void msl_ledge_place_falling(Fighter* fp, Vec2 lip, int side, float outside, float height)
{
    fp->cur_pos.x = lip.x + side * outside;
    fp->cur_pos.y = lip.y + height;
    fp->prev_pos = fp->cur_pos;
    mpColl_80043680(&fp->coll_data, &fp->cur_pos);
    HSD_JObjSetTranslate(fp->gobj->hsd_obj, &fp->cur_pos);
    fp->facing_dir = -side;
    ftCo_Fall_Enter(fp->gobj);
    fp->x1968_jumpsUsed = 1;
}

int msl_ledge_setup(MslCoreMatch* match, const MslLedgeSetup* p)
{
    static const MslCoreInput neutral = { 0 };
    static const MslCoreStageEvents events = { 0 };
    Vec2 left, right, lip;
    Fighter* ally;
    int side = p->side;
    if (match->config.num_players != 3 || !match->config.is_teams ||
        match->frame_id != match->config.frame_id + 1 ||
        (p->guard_inside != 0 && match->config.players[0].char_id != MSL_CHARACTER_FOX) ||
        match->config.players[0].team_id == match->config.players[1].team_id ||
        match->config.players[1].team_id != match->config.players[2].team_id ||
        match->config.stock_count != 1 || (side != 1 && side != -1) ||
        (p->guard_stocks != 1 && p->guard_stocks != 2) ||
        !(p->guard_inside >= 0 && p->guard_inside < 40) ||
        !(p->ally_outside > 0 && p->ally_outside < 100) ||
        !(p->ally_height > -50 && p->ally_height < 120) ||
        !(p->saver_inside > 0 && p->saver_inside < 110)) { return -1; }
    msl_core_match_bind(match);
    /* On Yoshi's, skipping straight to frame zero would put Randall below
     * the left recovery while the policy sees him near center. Let the stage
     * run through the ordinary countdown before placing the three fighters. */
    if (p->guard_inside == 0 && match->config.stage_id == MSL_STAGE_YOSHIS_STORY) {
        while (match->frame_id < -2) {
            if (msl_core_match_step(match, &neutral, match->random_seed, &events)) {
                return -1;
            }
        }
    }
    if (!msl_match_ledge_bounds(match, &left, &right)) { return -1; }
    lip = side > 0 ? right : left;
    if (msl_scenario_place_ground(match, 0, lip.x - side * (p->guard_inside ? p->guard_inside : 1), side) ||
        msl_scenario_place_ground(match, 1, lip.x - side * 30, -side) ||
        msl_scenario_place_ground(match, 2, lip.x - side * p->saver_inside, side)) {
        return -1;
    }
    ftLib_800868A4();
    Player_SetStocks(match->source_slots[0], p->guard_stocks);
    match->frame_id = -2;
    if (msl_core_match_step(match, &neutral, match->random_seed, &events)) { return -1; }
    ally = GET_FIGHTER(match->fighters[1]);
    if (p->guard_inside == 0) {
        /* Let normal collision and CliffCatch initialize ledge ownership,
         * intangibility and the regrab timer before the visible opening. */
        Fighter* guard = GET_FIGHTER(match->fighters[0]);
        msl_ledge_place_falling(guard, lip, side, 4, -4);
        guard->self_vel.y = -1;
    }
    msl_ledge_place_falling(ally, lip, side, p->ally_outside, p->ally_height);
    /* The ally spent their stall before this fall, but still has the
     * double jump. Use the same flags as ftPe_8011BB6C and
     * ftMs_SpecialAirS_Enter. Do not change subsequent move behavior. */
    if (ally->kind == FTKIND_PEACH) {
        ally->fv.pe.has_float = false;
    } else if (ally->kind == FTKIND_MARS) {
        ally->fv.ms.x222C = 1;
    }
    ally->self_vel.x = -side * .4F * ally->co_attrs.air_drift_max;
    ally->self_vel.y = -ally->co_attrs.terminal_vel;
    return msl_core_match_step(match, &neutral, match->random_seed, &events);
}
#endif
