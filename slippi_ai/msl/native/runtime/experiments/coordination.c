#include "runtime/experiments/coordination.h"
#include "ftCommon/forward.h"

#include <math.h>

static float msl_distance_squared(const MslRewardPlayer* a, const MslRewardPlayer* b)
{
    float x = a->x - b->x;
    float y = a->y - b->y;
    return x * x + y * y;
}

/* Full credit within 20 units, falling linearly to zero at 200. */
static float msl_proximity(float distance_squared)
{
    return fminf(1.0F, fmaxf(0.0F, (200.0F - sqrtf(distance_squared)) / 180.0F));
}

static float msl_pair_score(const MslRewardPlayer* const pair[2],
                            const MslRewardPlayer* const opponents[2])
{
    float common = 200.0F * 200.0F;
    unsigned i;
    /* Both teammates must be near the same opponent. */
    for (i = 0; i < 2; ++i) {
        float a = msl_distance_squared(pair[0], opponents[i]);
        float b = msl_distance_squared(pair[1], opponents[i]);
        common = fminf(common, fmaxf(a, b));
    }
    return 0.75F * msl_proximity(msl_distance_squared(pair[0], pair[1])) +
           0.25F * msl_proximity(common);
}

float msl_coordination(const MslRewardFrame* frame)
{
    const MslRewardPlayer* teams[2][2] = { { NULL } };
    unsigned roster[2] = { 0, 0 };
    unsigned i;
    for (i = 0; i < MSL_MAX_PLAYERS; ++i) {
        const MslRewardPlayer* p = &frame->players[i];
        unsigned team = p->team;
        /* This is a shared difference. Suppress the entire term while
         * anyone is dying, asleep, returning or on a revival platform. */
        if (!p->present || !p->stocks || p->action <= ftCo_MS_RebirthWait ||
            team > 1 || roster[team] >= 2) {
            return 0;
        }
        teams[team][roster[team]++] = p;
    }
    return msl_pair_score(teams[0], teams[1]) - msl_pair_score(teams[1], teams[0]);
}
