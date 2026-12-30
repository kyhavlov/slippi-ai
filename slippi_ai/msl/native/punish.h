#ifndef MSL_PUNISH_H
#define MSL_PUNISH_H

#include <stdint.h>

typedef enum MslPunishEnd {
    MSL_PUNISH_OPEN = 0,
    MSL_PUNISH_KO = 1,
    MSL_PUNISH_GROUND_ESCAPE = 2,
    MSL_PUNISH_AIR_ESCAPE = 3,
    MSL_PUNISH_TIMEOUT = 4,
    MSL_PUNISH_LEDGE_ESCAPE = 5,
} MslPunishEnd;

typedef struct MslPunishWindow {
    int32_t start_frame;
    int32_t end_frame;
    float damage;
    float starter_damage;
    uint32_t hits;
    uint32_t passes;
    uint8_t active;
    uint8_t end_reason;
    uint8_t stocks;
    uint8_t attacker_team;
    uint8_t attackers;
    int8_t last_attacker;
    int8_t previous_holder;
    uint8_t free_air_frames;
    uint8_t hit_this_frame;
    uint8_t free_ground_frames;
    uint8_t _reserved[2];
} MslPunishWindow;

#endif
