// The column order is the depth-first traversal of types.Game and GameBatch.
// Python validates the schema, dtype, size and contiguity before binding.
#include "reward.h"
#include <string.h>

typedef struct {
    float *main_x, *main_y, *c_x, *c_y, *shoulder;
    uint8_t* buttons[8];
} Controls;

typedef struct {
    uint16_t* percent;
    uint8_t* facing;
    float *x, *y;
    uint16_t* action;
    uint8_t *invulnerable, *character, *jumps;
    float* shield;
    uint8_t* ground;
} Body;

typedef struct {
    uint8_t *available, *charge, *spent, *wall_jumps, *character_byte;
    uint32_t* bits;
    float *air_x, *ground_x, *self_y, *attack_x, *attack_y;
    float* animation;
    uint16_t *hitlag, *hitstun;
    uint8_t* timing;
    uint32_t* flags;
    uint8_t* flags5;
    uint16_t* ground_id;
    uint8_t *hurtbox, *port;
} State;

typedef struct {
    Body body;
    uint8_t *dead, *stocks;
    Controls controls;
    uint8_t* follower;
    Body nana;
    State nana_state;
    float* remaining;
    uint8_t* exceeded;
    State state;
} Player;

typedef struct {
    uint8_t* exists;
    uint16_t* type;
    uint8_t* state;
    float *x, *y, *vx, *vy;
    uint32_t* spawn;
    uint8_t *owner, *face;
} ItemColumns;

typedef struct {
    Player players[4];
    uint8_t* stage;
    float *phase, *x, *y;
    ItemColumns items[MSL_MAX_ITEMS];
    uint8_t* teams;
    float *left, *right, *clock;
    uint8_t* reset;
} Columns;

_Static_assert(sizeof(Columns) == 471 * sizeof(void*), "GameBatch column layout");
_Static_assert(sizeof(Controls) == 13 * sizeof(void*), "Controller layout");

static void fighter(const Body* body, const State* state, size_t row,
                    const MslObservationPlayer* src, int leader)
{
    const MslObservationPlayer empty = {0};
    if (!src || !src->present)
        src = &empty;
    int absent = leader && !src->present;
    float percent = src->percent;
    body->percent[row] = percent >= 65535 ? 65535 : percent > 0 ? (uint16_t)percent : 0;
    body->facing[row] = absent || src->facing;
    body->x[row] = src->pos_x;
    body->y[row] = src->pos_y;
    body->action[row] = src->action_id;
    body->invulnerable[row] = !!src->invulnerable;
    body->character[row] = src->char_id;
    body->jumps[row] = src->jumps_left - (!src->on_ground && src->jumps_left > 1);
    body->shield[row] = absent ? 60 : src->shield_hp;
    body->ground[row] = absent || src->on_ground;
    state->available[row] = !!src->present;
    state->charge[row] = src->stored.charge;
    state->spent[row] = src->stored.spent;
    state->wall_jumps[row] = src->stored.wall_jumps;
    state->character_byte[row] = src->stored.character_byte;
    memcpy(state->bits + row, &src->stored.character_value, 4);
    state->air_x[row] = src->speed_air_x_self;
    state->ground_x[row] = src->speed_ground_x_self;
    state->self_y[row] = src->speed_y_self;
    state->attack_x[row] = src->speed_x_attack;
    state->attack_y[row] = src->speed_y_attack;
    state->animation[row] = src->action_frame;
    state->hitlag[row] = src->hitlag;
    state->hitstun[row] = src->hitstun;
    state->timing[row] = !!src->present;
    memcpy(state->flags + row, src->state_flags, 4);
    state->flags5[row] = src->state_flags[4];
    state->ground_id[row] = src->ground_id;
    state->hurtbox[row] = src->hurtbox_state;
    state->port[row] = src->present ? src->source_player + 1 : 0;
}

static void player(const Player* dst, size_t row, const MslObservationPlayer* src,
                   const MslObservationPlayer* nana, const Controls* pad, size_t i)
{
    fighter(&dst->body, &dst->state, row, src, 1);
    dst->follower[row] = nana && nana->present;
    fighter(&dst->nana, &dst->nana_state, row, nana, 0);
    dst->dead[row] = !src || !src->present || !src->stocks;
    dst->stocks[row] = src && src->present ? src->stocks : 0;
    uint32_t grabs = src ? src->ledge_grabs : 60;
    dst->remaining[row] = grabs < 60 ? (60 - grabs) / 60.f : 0;
    dst->exceeded[row] = grabs > 60;
    if (!src || !src->present || !pad || !pad->main_x)
        pad = NULL;
    dst->controls.main_x[row] = pad ? pad->main_x[i] : .5f;
    dst->controls.main_y[row] = pad ? pad->main_y[i] : .5f;
    dst->controls.c_x[row] = pad ? pad->c_x[i] : .5f;
    dst->controls.c_y[row] = pad ? pad->c_y[i] : .5f;
    dst->controls.shoulder[row] = pad ? pad->shoulder[i] : 0;
    for (int b = 0; b < 8; b++)
        dst->controls.buttons[b][row] = pad && pad->buttons[b][i];
}

// Existing items first, descending type. Preserve storage order on ties.
static void item_order(const MslItem* items, int* order)
{
    for (int i = 0; i < MSL_MAX_ITEMS; ++i) {
        int j = i;
        while (j) {
            const MslItem* prev = &items[order[j - 1]];
            if (prev->exists > items[i].exists ||
                (prev->exists == items[i].exists && prev->type >= items[i].type))
                break;
            order[j] = order[j - 1];
            --j;
        }
        order[j] = i;
    }
}

static void item(const ItemColumns* dst, size_t row, const MslItem* src)
{
    dst->exists[row] = !!src->exists;
    dst->type[row] = src->type;
    dst->state[row] = src->state;
    dst->x[row] = src->pos_x;
    dst->y[row] = src->pos_y;
    dst->vx[row] = src->vel_x;
    dst->vy[row] = src->vel_y;
    dst->spawn[row] = src->spawn_id;
    dst->owner[row] = src->exists && (unsigned)src->owner < 4 ? src->owner + 1 : 0;
    dst->face[row] = src->type == 99 ? src->misc1 : 0;
}

static int sources(const MslObservation* frame, int slots[4], int count)
{
    for (int p = 0; p < 4; ++p)
        slots[p] = -1;
    for (int k = 0; k < 4; ++k) {
        unsigned source = frame->slots[k].source_player;
        if (source == 255)
            continue;
        // Recorded arrays may zero-pad unused ports. Never let padding
        // shadow a real source zero or suppress a restored fourth player.
        static const MslObservationPlayer empty = {0};
        if (k >= count && !source && !memcmp(frame->slots + k, &empty, sizeof(empty)))
            continue;
        if (source >= 4 || slots[source] >= 0)
            return 0;
        slots[source] = k;
    }
    for (int p = 0; p < count; ++p)
        if (slots[p] < 0)
            return 0;
    return 1;
}

MSL_API int msl_pack_observations(const MslObservation* frames, const uint8_t* reset,
                                  const Controls* pads, const Columns* out, size_t n, size_t start,
                                  size_t stride, int players, int views, const int8_t* order,
                                  const uint8_t* stages, const float* randall)
{
    for (size_t i = 0; i < n; ++i) {
        const MslObservation* f = frames + i;
        int slots[4], items[MSL_MAX_ITEMS];
        if (!sources(f, slots, players))
            return MSL_INVALID_ARGUMENT;
        item_order(f->items, items);
        int phase = ((int64_t)f->frame_id + f->stage.randall.phase_offset) % 1200;
        if (phase < 0)
            phase += 1200;
        int yoshi = f->stage_id == MSL_STAGE_YOSHIS_STORY;
        for (int v = 0; v < views; ++v) {
            size_t row = start + v * stride + i;
            for (int k = 0; k < 4; ++k) {
                int src = order[4 * v + k];
                if (src < 0)
                    continue;
                int slot = slots[src];
                MslObservationPlayer absent = {0};
                player(&out->players[k], row, slot < 0 ? &absent : f->slots + slot,
                       slot < 0 ? NULL : f->followers + slot, pads + src, i);
            }
            out->stage[row] = f->stage_id < 256 ? stages[f->stage_id] : 0;
            out->phase[row] = phase;
            out->x[row] = yoshi ? randall[2 * phase] : 0;
            out->y[row] = yoshi ? randall[2 * phase + 1] : 0;
            out->teams[row] = !!f->is_teams;
            out->left[row] = f->stage.fod_platforms.left;
            out->right[row] = f->stage.fod_platforms.right;
            out->clock[row] = f->match_time;
            out->reset[row] = !!reset[i];
            for (int k = 0; k < MSL_MAX_ITEMS; ++k)
                item(out->items + k, row, f->items + items[k]);
        }
    }
    return MSL_OK;
}

// Startup visibility belongs to the observation stream. A worker owns its
// history across rollouts and publishes a filtered POST exactly once.
static void mask_action(uint16_t* action, uint8_t* timing, int active, int reset,
                        const uint16_t* targets, const uint16_t* phases,
                        uint32_t* history, unsigned duration)
{
    uint16_t target = targets[*action];
    if (!active || !target) {
        *history = 0;
        return;
    }
    // A two-phase ledge jump has one startup period. Preserve the original
    // action once that period ends, including the second phase.
    unsigned phase = phases[*action];
    unsigned age = !reset && (*history >> 16) == phase ? (*history & 65535u) : 0;
    if (age < duration) {
        *action = target;
        *timing = 0;
        ++age;
    }
    *history = (phase << 16) | age;
}

MSL_API int msl_filter_observations(const Columns* out, size_t n, size_t start, size_t stride,
                                    unsigned views, const uint16_t* targets, const uint16_t* phases,
                                    uint32_t* history, unsigned duration, int check_timing, int check_status)
{
    if (!out || !targets || !phases || !history || views < 2 || views > 4 ||
        start > stride || n > stride - start || duration > 65535)
        return MSL_INVALID_ARGUMENT;
    for (unsigned v = 0; v < views; ++v) {
        size_t first = v * stride + start;
        for (unsigned k = 0; k < 4; ++k) {
            const Player* p = &out->players[k];
            for (size_t i = 0; i < n; ++i) {
                size_t row = first + i;
                int active = !p->dead[row] && p->stocks[row];
                if (check_timing && active &&
                    (!p->state.timing[row] || (check_status && !p->state.port[row])))
                    return MSL_INVALID_ARGUMENT;
                if (!k)
                    continue;
                mask_action(p->body.action + row, p->state.timing + row, active, out->reset[row],
                            targets, phases, history, duration);
                mask_action(p->nana.action + row, p->nana_state.timing + row, p->follower[row],
                            out->reset[row], targets, phases, history + 1, duration);
                history += 2;
            }
        }
    }
    return MSL_OK;
}

_Static_assert(offsetof(MslRewardPlayer, action) - offsetof(MslRewardPlayer, handoff_damage) ==
                   sizeof(MslRewardEvent),
               "reward event fields");

MSL_API int msl_pack_rewards(const MslObservation* frames, const MslRewardEvent* events,
                             const uint8_t* reset, MslRewardFrame* out, size_t n, size_t stride,
                             int players, const int8_t* order, const float* edges)
{
    for (size_t i = 0; i < n; ++i) {
        const MslObservation* f = frames + i;
        int slots[4];
        if (!sources(f, slots, players))
            return MSL_INVALID_ARGUMENT;
        for (int p = 0; p < players; ++p) {
            MslRewardFrame* dst = out + p * stride + i;
            memset(dst, 0, sizeof(*dst));
            dst->is_teams = f->is_teams;
            dst->is_resetting = reset[i];
            dst->edge_x = f->stage_id < 256 ? edges[f->stage_id] : 0;
            for (int j = 0; j < 4; ++j) {
                int src = order[p * 4 + j];
                if (src < 0)
                    continue;
                MslRewardPlayer* d = dst->players + j;
                d->team = j / 2;
                memcpy(&d->handoff_damage, &events[4 * i + src], sizeof(MslRewardEvent));
                if (slots[src] < 0) {
                    d->on_ground = 1;
                    continue;
                }
                const MslObservationPlayer* s = f->slots + slots[src];
                d->percent = s->percent;
                d->x = s->pos_x;
                d->y = s->pos_y;
                d->action = s->action_id;
                d->stocks = s->stocks;
                d->invulnerable = s->invulnerable;
                d->on_ground = s->on_ground;
                d->character = s->char_id;
                d->present = s->present;
            }
        }
    }
    return MSL_OK;
}

// Packed NumPy outcome rows contain a float followed by three booleans.
// Timeout adjudication is shared with the evaluation scorer and only runs
// on actual timeouts. A simultaneous natural elimination takes precedence.
MSL_API int msl_pack_outcomes(const MslObservation* frames, const MslTerminal* terminals,
                              const uint8_t* reset, uint8_t* out, size_t n, size_t stride,
                              int players, const uint8_t* teams, const int32_t* winners)
{
    for (size_t i = 0; i < n; ++i) {
        int slots[4], alive[2] = {0};
        if (!sources(frames + i, slots, players))
            return MSL_INVALID_ARGUMENT;
        for (int p = 0; p < players; ++p) {
            alive[teams[p]] |= frames[i].slots[slots[p]].stocks > 0;
        }
        int result = terminals[i].match_ended && !(alive[0] && alive[1]) && !reset[i];
        int draw = result && !alive[0] && !alive[1];
        int clock = winners && terminals[i].max_frame_reached && !reset[i] && !result;
        for (int p = 0; p < players; ++p) {
            uint8_t* row = out + 7 * (p * stride + i);
            float value = draw ? .5f : clock ? winners[i] == teams[p] : alive[teams[p]];
            memcpy(row, &value, sizeof(value));
            row[4] = result || clock;
            row[5] = terminals[i].done && !row[4] && !reset[i];
            row[6] = 0;
        }
    }
    return MSL_OK;
}
