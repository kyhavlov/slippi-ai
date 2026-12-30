#ifndef MSL_EXPERIMENTS_PUFF_SETUP_H
#define MSL_EXPERIMENTS_PUFF_SETUP_H

struct MslCoreMatch;

typedef struct MslPuffSetup {
    float x[4];
    int level[4];
    int facing[4];
    float victim_height; /* From Puff's floor, before the falling launch. */
    float outside;       /* Zero keeps the other opponent onstage. */
    float fall_frames;   /* Height in frames at terminal speed. */
} MslPuffSetup;

int msl_puff_setup(struct MslCoreMatch*, const MslPuffSetup*);

#endif
