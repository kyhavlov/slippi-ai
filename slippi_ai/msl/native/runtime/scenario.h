#ifndef MSL_RUNTIME_SCENARIO_H
#define MSL_RUNTIME_SCENARIO_H

#include "../scenario.h"
#include "runtime/wire.h"

typedef struct MslCoreMatch MslCoreMatch;
struct Fighter;

typedef struct MslScenarioState {
    MslScenarioConfig config;
    MslScenarioStatus status;
    uint32_t random;
    uint32_t next_seed;
    uint8_t prepared;
    uint8_t active;
    uint8_t previous_alive;
    uint8_t initial_stocks;
    uint8_t next_start;
    uint8_t dead_frames[4];
    uint8_t steal_pressed;
    uint8_t throw_started;
    uint8_t no_jump;
    uint8_t free_air_frames;
    uint16_t armada_hit_frame;
    uint8_t armada_recovery_frame;
    uint8_t armada_upb;
    uint8_t armada_last_hit;
    uint8_t armada_tech_pressed;
    uint8_t armada_aim_inside;
    uint8_t armada_aim_above;
    uint8_t armada_charge;
    float armada_ledge_x;
    float armada_ledge_y;
    float opening_damage;
    uint16_t wake_frame;
    uint8_t wake_safe;
    uint8_t tech_choice;
    uint8_t tech_pressed;
} MslScenarioState;

uint32_t msl_scenario_random(MslScenarioState* state);
uint8_t msl_scenario_character(MslScenarioState* state, uint32_t mask);
unsigned msl_scenario_choice(MslScenarioState* state, unsigned count);
float msl_scenario_uniform(MslScenarioState* state);
void msl_scenario_place_air(struct Fighter* fp, float x, float y, float vx, float vy);
int msl_scenario_place_floor(MslCoreMatch* match, unsigned player, float x, float facing,
                             int platform);
int msl_scenario_place_ground(MslCoreMatch* match, unsigned player, float x, float facing);
void msl_scenario_grab(MslCoreMatch* match, unsigned grabber);
int msl_edgeguard_start(MslCoreMatch* match);
void msl_edgeguard_before_step(MslCoreMatch* match);
void msl_edgeguard_finish_frame(MslCoreMatch* match);

int msl_opening_prepare(MslScenarioState* state, MslCoreMatchConfig* config);
int msl_opening_start(MslCoreMatch* match);
void msl_tech_chase_inputs(MslCoreMatch* match, MslCoreInput* input);
void msl_opening_finish_frame(MslCoreMatch* match);

int msl_armada_shine_prepare(MslScenarioState* state, MslCoreMatchConfig* config);
int msl_armada_shine_start(MslCoreMatch* match);
void msl_armada_shine_inputs(MslCoreMatch* match, MslCoreInput* input);
void msl_armada_shine_finish_frame(MslCoreMatch* match);
void msl_armada_shine_damage(MslCoreMatch* match, const struct Fighter* attacker,
                             const struct Fighter* victim, int fighter_hit);

int msl_scenario_validate(const MslScenarioConfig* config);
int msl_scenario_prepare(MslScenarioState* scenario, MslCoreMatchConfig* config);
int msl_scenario_start(MslCoreMatch* match);
void msl_scenario_inputs(MslCoreMatch* match, MslCoreInput* input);
void msl_scenario_finish_frame(MslCoreMatch* match);

#endif
