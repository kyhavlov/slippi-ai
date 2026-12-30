#ifndef MSL_SCENARIO_H
#define MSL_SCENARIO_H

#include <stdint.h>

enum {
    MSL_SCENARIO_MATCH,
    MSL_SCENARIO_ENDGAME,
    MSL_SCENARIO_COMBO,
    MSL_SCENARIO_EDGEGUARD,
    MSL_SCENARIO_ARMADA_SHINE = 5, /* Leave the retired wire ID 4 unused. */
    MSL_SCENARIO_TECH_CHASE,
    MSL_SCENARIO_REST_PUNISH,
    MSL_SCENARIO_REST_WAKE,
};

enum { MSL_SCENARIO_ATTACKERS_OUT = 6, MSL_SCENARIO_CONVERSION, MSL_SCENARIO_MISS };
enum { MSL_FOLLOWUP_NONE, MSL_FOLLOWUP_HIT, MSL_FOLLOWUP_GRAB, MSL_FOLLOWUP_WAKE };

enum {
    MSL_START_MIXED,
    MSL_START_LAUNCH,
    MSL_START_FALL,
    MSL_START_THROW,
    MSL_START_REST,
    MSL_START_TECH_IN_PLACE,
    MSL_START_TECH_FORWARD,
    MSL_START_TECH_BACK,
    MSL_START_MISSED_TECH,
};

enum { MSL_COMBO_BALANCED = 1, MSL_COMBO_PLATFORMS = 2 };

/* Zero character masks preserve the caller's roster. Seeds are per match,
 * independent of batch position and of gameplay's random stream. */
typedef struct MslScenarioConfig {
    uint32_t random_seed;
    uint32_t defenders;
    uint32_t attackers;
    float high_percent_probability;
    uint16_t input_delay;
    uint8_t attacker_max_percent;
    uint8_t kind;
    uint8_t start;
    uint8_t stock_stealing;
    uint8_t allow_edgeguard;
    uint8_t combo_flags;
} MslScenarioConfig;

/* End reasons share MslPunishEndReason. Drill cuts are truncations except
 * ATTACKERS_OUT, which retains natural match termination. The final
 * observation and its incoming reward remain available. */
typedef struct MslScenarioStatus {
    uint32_t random_seed;
    int32_t start_frame;
    uint32_t elapsed;
    uint8_t kind;
    uint8_t start;
    uint8_t end_reason;
    int8_t side;
    int8_t grabber;
    uint8_t free_ground_frames;
    uint8_t capture_ready;
    uint8_t sources[4];
    int8_t startup_stick_x;
    /* Players whose inputs the scenario replaced in the last step (bitmask):
     * everyone during the input delay, then any scripted participants. */
    uint8_t scripted;
    union {
        uint8_t shine_hit; /* Armada shine */
        uint8_t followup;  /* MSL_FOLLOWUP_* for tech chase and Rest */
    };
    uint8_t shine_ko;
    uint8_t wall_tech;
} MslScenarioStatus;

#endif
