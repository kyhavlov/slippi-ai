#ifndef MSL_RUNTIME_PUNISH_H
#define MSL_RUNTIME_PUNISH_H

#include "api.h"
#include "../punish.h"

typedef struct MslCoreMatch MslCoreMatch;
typedef struct Fighter Fighter;

typedef struct MslPunishState {
    MslPunishWindow victims[MSL_MAX_PLAYERS];
    uint32_t frame_passes[MSL_MAX_PLAYERS];
    uint32_t max_frames;
    uint8_t victim_mask;
    uint8_t air_grace_frames;
    uint8_t _reserved[2];
} MslPunishState;

void msl_punish_enable(MslCoreMatch* match, uint8_t victims,
                        uint32_t air_grace, uint32_t max_frames);
void msl_punish_begin_frame(MslCoreMatch* match);
void msl_punish_hit(MslCoreMatch* match, unsigned source, unsigned target,
                     float damage);
void msl_punish_finish_frame(MslCoreMatch* match);
int msl_punish_is_free(const Fighter* fighter, int held);
/* Call after is_free: committed grounded actions escape immediately; ordinary
 * movement and landing retain the short ground grace. */
int msl_punish_ground_escape(const Fighter* fighter, uint8_t* free_frames);

#endif
