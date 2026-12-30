#ifndef MSL_RUNTIME_EXPERIMENTS_COORDINATION_H
#define MSL_RUNTIME_EXPERIMENTS_COORDINATION_H

#include "reward.h"

/* Difference in team proximity scores before reward scaling. */
float msl_coordination(const MslRewardFrame* frame);

#endif
