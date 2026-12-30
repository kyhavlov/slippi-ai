#include "runtime/experiments/balanced_combo.h"
#include "runtime/scalar.h"
#include "mp/mpcoll.h"
#include "mp/mplib.h"
#include "mp/types.h"
#include <baselib/random.h>
#include <math.h>

/* Balanced starts need the same role assignment before loading the roster
 * and when placing the scripted grab. */
unsigned msl_balanced_combo_grabber(uint32_t random_seed)
{
    return 1 + (random_seed & 1U);
}

uint8_t msl_balanced_combo_attacker(MslScenarioState* state, unsigned i)
{
    const MslScenarioConfig* spec = &state->config;
    const uint32_t puff = 1U << MSL_CHARACTER_JIGGLYPUFF;
    uint8_t character = msl_scenario_character(state, spec->attackers);
    if (character == MSL_CHARACTER_JIGGLYPUFF &&
        i != msl_balanced_combo_grabber(state->next_seed) &&
        (spec->attackers & ~puff) && msl_scenario_choice(state, 2) == 0) {
        character = msl_scenario_character(state, spec->attackers & ~puff);
    }
    return character;
}

uint8_t msl_balanced_combo_percent(MslScenarioState* state)
{
    static const uint8_t low[] = { 26, 26, 51, 76, 101 };
    static const uint8_t span[] = { 25, 25, 25, 25, 50 };
    unsigned bucket = msl_scenario_choice(state, 2 + sizeof(low));
    if (bucket < 2) {
        /* Reserve 5% of all starts for exactly zero, within the 0-25 band. */
        return msl_scenario_choice(state, 40) < 7 ? 0 : 1 + msl_scenario_choice(state, 25);
    }
    return low[bucket - 2] + msl_scenario_choice(state, span[bucket - 2]);
}

static int msl_combo_platform(const MslCoreMatch* match, float floor_y, int level,
                              float* left, float* right)
{
    const MslMpLibState* map = &match->source.mp_lib;
    int platform = -1;
    unsigned count = 0;
    for (int i = 0; i < map->data->line_count; ++i) {
        const CollLine* line = &map->lines[i];
        Vec3 a, b;
        if (!(line->flags & CollLine_Floor) || !(line->flags & LINE_FLAG_ENABLED) ||
            (line->flags & LINE_FLAG_EMPTY) || !(line->x0->lo_flags & LINE_FLAG_PLATFORM)) {
            continue;
        }
        mpLineGetV0Pos(i, &a);
        mpLineGetV1Pos(i, &b);
        /* Both fighters need room for the scripted six-unit grab spacing. */
        if (fabsf(b.x - a.x) < 18 || fminf(a.y, b.y) < floor_y + 5) {
            continue;
        }
        /* Same platform levels as the wake drill on the tournament stages. */
        if (level && level != (fminf(a.y, b.y) >= 40 ? 2 : 1)) {
            continue;
        }
        if (HSD_Randi(++count) == 0) {
            platform = i;
            *left = fminf(a.x, b.x);
            *right = fmaxf(a.x, b.x);
        }
    }
    return platform;
}

int msl_balanced_combo_platform(const MslCoreMatch* match, float floor_y, float facing,
                                float* grab_x)
{
    float left, right;
    unsigned roll = HSD_Randi(10);
    int level = 0;
    if (match->extension.scenario.config.combo_flags & MSL_COMBO_PLATFORMS) {
        /* Draw the level first. A missing level falls back to the stage. */
        if (roll >= 3) { return -1; }
        level = roll < 2 ? 1 : 2;
    } else if (roll != 0) {
        return -1;
    }
    int platform = msl_combo_platform(match, floor_y, level, &left, &right);
    if (platform >= 0) {
        float lo = left + 3 + (facing < 0 ? 6 : 0);
        float hi = right - 3 - (facing > 0 ? 6 : 0);
        *grab_x = lo + HSD_Randf() * (hi - lo);
    }
    return platform;
}
