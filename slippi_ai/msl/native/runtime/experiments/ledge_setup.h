#ifndef MSL_EXPERIMENTS_LEDGE_SETUP_H
#define MSL_EXPERIMENTS_LEDGE_SETUP_H

struct MslCoreMatch;

/* Distances from the selected lip in stage units, before the input prefix. */
typedef struct MslLedgeSetup {
    float guard_inside; /* Zero starts the guard at the lip for a natural ledge catch. */
    float ally_outside;
    float ally_height;
    float saver_inside;
    int side;
    int guard_stocks;
} MslLedgeSetup;

int msl_ledge_setup(struct MslCoreMatch*, const MslLedgeSetup*);

#endif
