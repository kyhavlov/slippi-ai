#ifndef MSL_RUNTIME_EXPERIMENTS_BALANCED_COMBO_H
#define MSL_RUNTIME_EXPERIMENTS_BALANCED_COMBO_H

#include "runtime/scenario.h"

unsigned msl_balanced_combo_grabber(uint32_t random_seed);
uint8_t msl_balanced_combo_attacker(MslScenarioState* state, unsigned i);
uint8_t msl_balanced_combo_percent(MslScenarioState* state);
int msl_balanced_combo_platform(const MslCoreMatch* match, float floor_y, float facing,
                                float* grab_x);

#endif
