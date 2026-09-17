#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Packed to match the NumPy snapshot dtype, including its unaligned fields. */
#pragma pack(push, 1)
typedef struct {
    int64_t tick;
    uint64_t rng;
    float requested[13], target[13], output[13];
    float queue[3][12];
    uint8_t pending[3][8];
    int64_t due[8];
    int16_t error[2];
    int64_t error_tick;
    int8_t zone;
    int64_t entries[9];
    int8_t tilt[2];
    int64_t armed[2], activated[2];
    int16_t raw_history[2][2];
    int8_t blocked_zone;
    int64_t axis_entries[4];
    uint8_t axis_ready[4];
} State;
#pragma pack(pop)

typedef struct {
    double shared, independent;
    int placement, correlation, repeat;
} Config;

static const int64_t NEVER = -1000000000;
static const uint64_t GAMMA = UINT64_C(0x9E3779B97F4A7C15);
static const uint8_t CHANNEL[12] = {0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 2, 2};

static double random_at(uint64_t base, unsigned draw) {
    uint64_t z = base + GAMMA * (draw + 1);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    z ^= z >> 31;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

static void processed(const int16_t raw[2], int xy[2]) {
    double radius = sqrt((double)raw[0]*raw[0] + (double)raw[1]*raw[1]);
    double scale = radius > 80.0 ? 80.0 / radius : 1.0;
    for (int a = 0; a < 2; ++a) {
        int value = (int)(raw[a] * scale);
        xy[a] = abs(value) <= 22 ? 0 : value;
    }
}

static int zone_of(const int xy[2]) {
    int x = xy[0], y = xy[1];
    if (abs(x) >= 56 && y == 0) return x > 0 ? 1 : 2;
    if (abs(y) >= 56 && x == 0) return y > 0 ? 3 : 4;
    if (abs(x) >= 23 && abs(y) >= 23 && x*x + y*y >= 3136)
        return 5 + 2*(x < 0) + (y < 0);
    return 0;
}

static int sign_of(int value) { return (value > 0) - (value < 0); }

static int guard(State *s, int16_t raw[2], int64_t tick, int repeat) {
    /* An identical executed input cannot rearm a tilt or re-enter a zone.
       A still-blocked target differs from the preceding attenuated input. */
    if (raw[0] == s->raw_history[1][0] && raw[1] == s->raw_history[1][1]) {
        memcpy(s->raw_history[0], s->raw_history[1], sizeof(s->raw_history[0]));
        s->blocked_zone = 0;
        return 0;
    }
    int xy[2], tilt[2], recent_tilt = 0, ucf_tilt = 0;
    processed(raw, xy);
    int candidate = zone_of(xy);
    int64_t distance = 0;
    for (int a = 0; a < 2; ++a) {
        tilt[a] = sign_of(xy[a]);
        int activate = tilt[a] && tilt[a] != s->tilt[a];
        recent_tilt |= activate || (tilt[a] && tick - s->armed[a] < 4);
        ucf_tilt |= activate || (tilt[a] && tick - s->activated[a] < 2);
        int64_t delta = (int64_t)raw[a] - s->raw_history[0][a];
        distance += delta * delta;
    }
    int ucf = ucf_tilt && s->zone == 0 && distance > 62*62;
    int entry = candidate && (recent_tilt || ucf || candidate == s->blocked_zone);
    if (s->zone >= 5 && candidate < 5 &&
        (candidate == ((s->zone-5)/2 == 0 ? 1 : 2) ||
         candidate == ((s->zone-5)%2 == 0 ? 3 : 4))) entry = 0;
    int recent = tick - s->entries[candidate] < repeat;
    int strong[4];
    for (int a = 0; a < 4; ++a) {
        int value = a < 2 ? xy[a] : -xy[a-2];
        strong[a] = value >= 56 && s->axis_ready[a];
        recent |= strong[a] && tick - s->axis_entries[a] < repeat;
    }
    int blocked = entry && recent;
    int accepted = entry && !blocked;
    if (accepted) s->entries[candidate] = tick;
    for (int a = 0; a < 4; ++a) {
        if (strong[a] && accepted) s->axis_entries[a] = tick;
        if (strong[a] && !blocked) s->axis_ready[a] = 0;
    }
    s->blocked_zone = blocked ? candidate : 0;
    if (blocked) {
        double radius = sqrt((double)raw[0]*raw[0] + (double)raw[1]*raw[1]);
        double scale = 55.0 / radius;
        raw[0] = (int16_t)(raw[0] * scale);
        raw[1] = (int16_t)(raw[1] * scale);
        candidate = 0;
        processed(raw, xy);
    }
    for (int a = 0; a < 4; ++a) {
        int value = a < 2 ? xy[a] : -xy[a-2];
        if (value <= 24) s->axis_ready[a] = 1;
    }
    s->zone = candidate;
    for (int a = 0; a < 2; ++a) {
        tilt[a] = sign_of(xy[a]);
        if (tilt[a] && tilt[a] != s->tilt[a])
            s->armed[a] = s->activated[a] = tick;
        if (accepted || !tilt[a]) s->armed[a] = NEVER;
        if (!tilt[a]) s->activated[a] = NEVER;
        s->tilt[a] = tilt[a];
        s->raw_history[0][a] = s->raw_history[1][a];
        s->raw_history[1][a] = raw[a];
    }
    return blocked;
}

static void advance(State *s, const float requested[13], const Config *cfg) {
    int slot = (int)(s->tick % 3);
    uint64_t pending;
    memcpy(&pending, s->pending[slot], sizeof(pending));
    if (!pending && memcmp(requested, s->requested, sizeof(s->requested)) == 0 &&
        memcmp(s->output, s->target, sizeof(s->output)) == 0) {
        if (cfg->repeat) {
            memcpy(s->raw_history[0], s->raw_history[1], sizeof(s->raw_history[0]));
            s->blocked_zone = 0;
        }
        s->rng += GAMMA * 11;
        ++s->tick;
        return;
    }
    uint8_t changed[8] = {0};
    for (int f = 0; f < 12; ++f)
        changed[CHANNEL[f]] |= requested[f] != s->requested[f];
    uint64_t base = s->rng;
    /* Preserve all eleven draws' counter positions even when their values
       are unnecessary for a held channel. */
    s->rng += GAMMA * 11;
    float event[13];
    memcpy(event, requested, sizeof(event));
    if (changed[0]) {
        if (s->tick - s->error_tick >= cfg->correlation) {
            for (int a = 0; a < 2; ++a) {
                double r = random_at(base, 9+a);
                s->error[a] = ((r >= .75) - (r < .25)) * cfg->placement;
            }
            s->error_tick = s->tick;
        }
        for (int a = 0; a < 2; ++a) {
            float raw = floorf(160.0f * requested[a] + .5f) - 80.0f;
            raw = fmaxf(-80.0f, fminf(80.0f, raw));
            if (raw != 0 && fabsf(raw) != 80.0f) raw += s->error[a];
            raw = fmaxf(-80.0f, fminf(80.0f, raw));
            event[a] = (raw + 80.0f) / 160.0f;
        }
    }
    int shared = random_at(base, 0) < cfg->shared;
    for (int c = 0; c < 8; ++c) {
        if (!changed[c]) continue;
        int delay = shared + (random_at(base, c+1) < cfg->independent);
        int64_t due = s->tick + delay;
        if (due < s->due[c]) due = s->due[c];
        int slot = (int)(due % 3);
        for (int f = 0; f < 12; ++f)
            if (CHANNEL[f] == c) s->queue[slot][f] = event[f];
        s->pending[slot][c] = 1;
        s->due[c] = due;
    }
    for (int f = 0; f < 12; ++f)
        if (s->pending[slot][CHANNEL[f]]) s->target[f] = s->queue[slot][f];
    memset(s->pending[slot], 0, sizeof(s->pending[slot]));
    s->target[12] = requested[12];
    memcpy(s->requested, requested, sizeof(s->requested));
    memcpy(s->output, s->target, sizeof(s->output));
    if (cfg->repeat) {
        int16_t raw[2];
        for (int a = 0; a < 2; ++a)
            raw[a] = (int16_t)rintf(160.0f * s->output[a] - 80.0f);
        guard(s, raw, s->tick, cfg->repeat);
        for (int a = 0; a < 2; ++a) s->output[a] = (float)((raw[a] + 80.0) / 160.0);
    }
    ++s->tick;
}

static int buffer(PyObject *object, Py_buffer *view, int writable) {
    return PyObject_GetBuffer(object, view, PyBUF_FORMAT | PyBUF_STRIDES |
                             (writable ? PyBUF_WRITABLE : 0)) == 0;
}

static int states_buffer(PyObject *object, Py_buffer *view) {
    if (!buffer(object, view, 1)) return 0;
    if (view->ndim == 1 && view->itemsize == sizeof(State) &&
        PyBuffer_IsContiguous(view, 'C')) return 1;
    PyErr_SetString(PyExc_ValueError, "Invalid controller-nerf state buffer");
    return 0;
}

static int active_buffer(PyObject *object, Py_buffer *view, Py_ssize_t n) {
    if (object == Py_None) return 1;
    if (!buffer(object, view, 0)) return 0;
    if (view->ndim == 1 && view->shape[0] == n && view->itemsize == 1 &&
        strcmp(view->format, "?") == 0 && PyBuffer_IsContiguous(view, 'C')) return 1;
    PyErr_SetString(PyExc_ValueError, "Active mask must be a contiguous boolean vector");
    return 0;
}

static void release(Py_buffer *view) { if (view->obj) PyBuffer_Release(view); }

static PyObject *step(PyObject *self, PyObject *args) {
    PyObject *state_object, *request_object, *active_object;
    Py_buffer state = {0}, request = {0}, active = {0};
    Config cfg;
    if (!PyArg_ParseTuple(args, "OOOddiii", &state_object, &request_object, &active_object,
                          &cfg.shared, &cfg.independent, &cfg.placement, &cfg.correlation, &cfg.repeat)) return NULL;
    if (!states_buffer(state_object, &state) || !buffer(request_object, &request, 0)) goto fail;
    Py_ssize_t n = state.shape[0];
    if (request.ndim != 2 || request.shape[0] != n || request.shape[1] != 13 ||
        strcmp(request.format, "f") || !PyBuffer_IsContiguous(&request, 'C')) {
        PyErr_SetString(PyExc_ValueError, "Requested controls must be contiguous float32 [players, 13]");
        goto fail;
    }
    if (!active_buffer(active_object, &active, n)) goto fail;
    State *s = state.buf;
    const float *r = request.buf;
    const uint8_t *a = active.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; ++i)
        if (!a || a[i]) advance(&s[i], r + 13*i, &cfg);
    Py_END_ALLOW_THREADS
    release(&state); release(&request); release(&active);
    Py_RETURN_NONE;
fail:
    release(&state); release(&request); release(&active);
    return NULL;
}

typedef struct {
    Py_buffer view;
    Py_ssize_t stride;
    float scalar;
    char kind;
} Field;

static int field_buffer(PyObject *object, Field *field, Py_ssize_t n, int writable) {
    if (!PyObject_CheckBuffer(object)) {
        if (writable) { PyErr_SetString(PyExc_ValueError, "Output fields must be writable arrays"); return 0; }
        field->scalar = (float)PyFloat_AsDouble(object);
        return !PyErr_Occurred();
    }
    if (!buffer(object, &field->view, writable)) return 0;
    Py_buffer *v = &field->view;
    if (v->ndim > 1 || (v->ndim == 1 && v->shape[0] != n && (writable || v->shape[0] != 1)) ||
        strlen(v->format) != 1 || !strchr("fd?", v->format[0])) {
        PyErr_SetString(PyExc_ValueError, "Controller fields must be float32, float64 or boolean scalars/vectors");
        return 0;
    }
    field->kind = v->format[0];
    field->stride = v->ndim && v->shape[0] != 1 ? v->strides[0] : 0;
    return 1;
}

static float field_read(const Field *f, Py_ssize_t i) {
    if (!f->view.obj) return f->scalar;
    const char *ptr = (const char *)f->view.buf + i*f->stride;
    if (f->kind == 'f') { float v; memcpy(&v, ptr, sizeof(v)); return v; }
    if (f->kind == 'd') { double v; memcpy(&v, ptr, sizeof(v)); return (float)v; }
    return *(const uint8_t *)ptr != 0;
}

static int controller_fields(PyObject *c, Field fields[13], int n, int writable);

static PyObject *step_controllers(PyObject *self, PyObject *args) {
    PyObject *state_object, *controllers, *output_object, *buttons_object, *active_object;
    Py_buffer state = {0}, output = {0}, buttons = {0}, active = {0};
    Field fields[4][13] = {0};
    int num_envs;
    Config cfg;
    if (!PyArg_ParseTuple(args, "OOOOOiddiii", &state_object, &controllers, &output_object, &buttons_object,
                          &active_object, &num_envs, &cfg.shared, &cfg.independent,
                          &cfg.placement, &cfg.correlation, &cfg.repeat)) return NULL;
    if (!PyTuple_Check(controllers) || PyTuple_GET_SIZE(controllers) > 4 || num_envs < 1) {
        PyErr_SetString(PyExc_ValueError, "Expected up to four controller ports and positive environment count");
        goto fail;
    }
    Py_ssize_t ports = PyTuple_GET_SIZE(controllers), n = ports*num_envs;
    if (!states_buffer(state_object, &state) || !buffer(output_object, &output, 1) ||
        !buffer(buttons_object, &buttons, 1) ||
        !active_buffer(active_object, &active, num_envs)) goto fail;
    if (state.shape[0] != n || output.ndim != 2 || output.shape[0] != 5 || output.shape[1] != n ||
        strcmp(output.format, "f") || !PyBuffer_IsContiguous(&output, 'C') ||
        buttons.ndim != 2 || buttons.shape[0] != 8 || buttons.shape[1] != n ||
        strcmp(buttons.format, "?") || !PyBuffer_IsContiguous(&buttons, 'C')) {
        PyErr_SetString(PyExc_ValueError, "Controller state/output batch dimensions disagree");
        goto fail;
    }
    for (Py_ssize_t p = 0; p < ports; ++p)
        if (!controller_fields(PyTuple_GET_ITEM(controllers, p), fields[p], num_envs, 0)) goto fail;
    State *s = state.buf;
    float *o = output.buf;
    uint8_t *b = buttons.buf;
    const uint8_t *a = active.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t p = 0; p < ports; ++p) {
        for (int i = 0; i < num_envs; ++i) {
            Py_ssize_t row = p*num_envs + i;
            if (!a || a[i]) {
                float requested[13];
                for (int f = 0; f < 13; ++f) requested[f] = field_read(&fields[p][f], i);
                advance(&s[row], requested, &cfg);
            }
            for (int f = 0; f < 5; ++f) o[f*n+row] = s[row].output[f];
            for (int f = 0; f < 8; ++f) b[f*n+row] = s[row].output[5+f] != 0;
        }
    }
    Py_END_ALLOW_THREADS
    for (int p = 0; p < 4; ++p) for (int f = 0; f < 13; ++f) release(&fields[p][f].view);
    release(&state); release(&output); release(&buttons); release(&active);
    Py_RETURN_NONE;
fail:
    for (int p = 0; p < 4; ++p) for (int f = 0; f < 13; ++f) release(&fields[p][f].view);
    release(&state); release(&output); release(&buttons); release(&active);
    return NULL;
}

/* MSL's existing input record: buttons first, then five float32 analogs. */
typedef struct {
    uint8_t buttons[8];
    float analog[5];
} NativeController;

typedef struct {
    int ports, num_envs;
    Field outputs[4][13];
    Py_buffer states[4];
    State *port_states[4];
    Config configs[4];
} Writer;

static void writer_free(Writer *w) {
    for (int p = 0; p < 4; ++p) {
        release(&w->states[p]);
        for (int f = 0; f < 13; ++f) release(&w->outputs[p][f].view);
    }
    PyMem_Free(w);
}

static void writer_destroy(PyObject *capsule) {
    Writer *w = PyCapsule_GetPointer(capsule, "controller_nerfs.Writer");
    if (w) writer_free(w);
}

static int controller_fields(PyObject *c, Field fields[13], int n, int writable) {
    if (!PyTuple_Check(c) || PyTuple_GET_SIZE(c) != 4) goto fail;
    PyObject *main = PyTuple_GET_ITEM(c, 0), *cs = PyTuple_GET_ITEM(c, 1), *bs = PyTuple_GET_ITEM(c, 3);
    if (!PyTuple_Check(main) || PyTuple_GET_SIZE(main) != 2 ||
        !PyTuple_Check(cs) || PyTuple_GET_SIZE(cs) != 2 ||
        !PyTuple_Check(bs) || PyTuple_GET_SIZE(bs) != 8) goto fail;
    for (int f = 0; f < 13; ++f) {
        PyObject *value = f < 2 ? PyTuple_GET_ITEM(main, f) :
            f < 4 ? PyTuple_GET_ITEM(cs, f-2) :
            f == 4 ? PyTuple_GET_ITEM(c, 2) : PyTuple_GET_ITEM(bs, f-5);
        if (!field_buffer(value, &fields[f], n, writable)) return 0;
    }
    return 1;
fail:
    PyErr_SetString(PyExc_ValueError, "Expected Controller(main_stick, c_stick, shoulder, buttons)");
    return 0;
}

static PyObject *make_writer(PyObject *self, PyObject *args) {
    PyObject *outputs, *groups;
    int num_envs;
    if (!PyArg_ParseTuple(args, "OOi", &outputs, &groups, &num_envs)) return NULL;
    if (!PyTuple_Check(outputs) || !PyTuple_Check(groups) || PyTuple_GET_SIZE(outputs) > 4 ||
        PyTuple_GET_SIZE(groups) > 4 || num_envs < 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid native controller writer dimensions");
        return NULL;
    }
    Writer *w = PyMem_Calloc(1, sizeof(Writer));
    if (!w) return PyErr_NoMemory();
    w->ports = (int)PyTuple_GET_SIZE(outputs);
    w->num_envs = num_envs;
    for (int p = 0; p < w->ports; ++p)
        if (!controller_fields(PyTuple_GET_ITEM(outputs, p), w->outputs[p], num_envs, 1)) goto fail;
    for (Py_ssize_t g = 0; g < PyTuple_GET_SIZE(groups); ++g) {
        PyObject *state, *config, *ports;
        Config cfg;
        if (!PyArg_ParseTuple(PyTuple_GET_ITEM(groups, g), "OOO", &state, &config, &ports) ||
            !PyArg_ParseTuple(config, "ddiii", &cfg.shared, &cfg.independent,
                              &cfg.placement, &cfg.correlation, &cfg.repeat) ||
            !states_buffer(state, &w->states[g])) goto fail;
        if (!PyTuple_Check(ports) || w->states[g].shape[0] != PyTuple_GET_SIZE(ports)*num_envs) {
            PyErr_SetString(PyExc_ValueError, "Writer state and port dimensions disagree");
            goto fail;
        }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ports); ++i) {
            long p = PyLong_AsLong(PyTuple_GET_ITEM(ports, i));
            if (PyErr_Occurred()) goto fail;
            if (p < 0 || p >= w->ports || w->port_states[p]) {
                PyErr_SetString(PyExc_ValueError, "Invalid or duplicate writer port");
                goto fail;
            }
            w->port_states[p] = (State *)w->states[g].buf + i*num_envs;
            w->configs[p] = cfg;
        }
    }
    PyObject *capsule = PyCapsule_New(w, "controller_nerfs.Writer", writer_destroy);
    if (!capsule) writer_free(w);
    return capsule;
fail:
    writer_free(w);
    return NULL;
}

static void write_action(NativeController *c, const float values[13]) {
    memcpy(c->analog, values, sizeof(c->analog));
    for (int f = 0; f < 8; ++f) c->buttons[f] = values[f+5] != 0;
}

static int action_buffer(PyObject *object, Py_buffer *view, int n) {
    if (!buffer(object, view, 1)) return 0;
    if (view->ndim == 1 && view->shape[0] == n && view->itemsize == 4*sizeof(NativeController) &&
        PyBuffer_IsContiguous(view, 'C')) return 1;
    PyErr_SetString(PyExc_ValueError, "Invalid native controller input buffer");
    return 0;
}

static PyObject *write_native(PyObject *self, PyObject *args) {
    PyObject *capsule, *action_object, *controllers, *active_object, *requested_object;
    if (!PyArg_ParseTuple(args, "OOOOO", &capsule, &action_object, &controllers,
                          &active_object, &requested_object)) return NULL;
    Writer *w = PyCapsule_GetPointer(capsule, "controller_nerfs.Writer");
    if (!w) return NULL;
    Py_buffer action = {0}, active = {0}, requested_action = {0};
    Field inputs[4][13] = {0};
    if (!PyTuple_Check(controllers) || PyTuple_GET_SIZE(controllers) != w->ports) {
        PyErr_SetString(PyExc_ValueError, "Writer controller ports disagree");
        goto fail;
    }
    if (!action_buffer(action_object, &action, w->num_envs) ||
        !active_buffer(active_object, &active, w->num_envs)) goto fail;
    if (requested_object != Py_None && !action_buffer(requested_object, &requested_action, w->num_envs)) goto fail;
    for (int p = 0; p < w->ports; ++p)
        if (!controller_fields(PyTuple_GET_ITEM(controllers, p), inputs[p], w->num_envs, 0)) goto fail;
    NativeController *out = action.buf, *intents = requested_action.buf;
    const uint8_t *a = active.buf;
    Py_BEGIN_ALLOW_THREADS
    for (int p = 0; p < w->ports; ++p) {
        for (int i = 0; i < w->num_envs; ++i) {
            float request[13];
            for (int f = 0; f < 13; ++f) request[f] = field_read(&inputs[p][f], i);
            if (intents) write_action(&intents[4*i+p], request);
            const float *values = request;
            if (w->port_states[p]) {
                State *s = &w->port_states[p][i];
                if (!a || a[i]) advance(s, request, &w->configs[p]);
                values = s->output;
            }
            write_action(&out[4*i+p], values);
            for (int f = 0; f < 13; ++f) {
                Field *field = &w->outputs[p][f];
                char *ptr = (char *)field->view.buf + i*field->stride;
                if (field->kind == 'f') memcpy(ptr, &values[f], sizeof(float));
                else if (field->kind == 'd') { double v = values[f]; memcpy(ptr, &v, sizeof(v)); }
                else *(uint8_t *)ptr = values[f] != 0;
            }
        }
    }
    Py_END_ALLOW_THREADS
    for (int p = 0; p < 4; ++p) for (int f = 0; f < 13; ++f) release(&inputs[p][f].view);
    release(&action); release(&active); release(&requested_action);
    Py_RETURN_NONE;
fail:
    for (int p = 0; p < 4; ++p) for (int f = 0; f < 13; ++f) release(&inputs[p][f].view);
    release(&action); release(&active); release(&requested_action);
    return NULL;
}

static PyObject *step_guard(PyObject *self, PyObject *args) {
    PyObject *state_object, *raw_object, *tick_object, *active_object, *blocked_object;
    Py_buffer state = {0}, raw = {0}, tick = {0}, active = {0}, blocked = {0};
    int repeat;
    if (!PyArg_ParseTuple(args, "OOOOOi", &state_object, &raw_object, &tick_object, &active_object,
                          &blocked_object, &repeat)) return NULL;
    if (!states_buffer(state_object, &state) || !buffer(raw_object, &raw, 1) ||
        !buffer(tick_object, &tick, 0) || !buffer(blocked_object, &blocked, 1)) goto fail;
    Py_ssize_t n = state.shape[0];
    if (!active_buffer(active_object, &active, n)) goto fail;
    if (raw.ndim != 2 || raw.shape[0] != n || raw.shape[1] != 2 ||
        (strcmp(raw.format, "b") && strcmp(raw.format, "h")) ||
        tick.ndim != 1 || tick.shape[0] != n || tick.itemsize != 8 ||
        (strcmp(tick.format, "l") && strcmp(tick.format, "q")) ||
        blocked.ndim != 1 || blocked.shape[0] != n || strcmp(blocked.format, "?") ||
        !PyBuffer_IsContiguous(&blocked, 'C')) {
        PyErr_SetString(PyExc_ValueError, "Invalid SDI guard buffers");
        goto fail;
    }
    State *s = state.buf;
    const uint8_t *a = active.buf;
    uint8_t *b = blocked.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; ++i) {
        b[i] = 0;
        if (a && !a[i]) continue;
        int16_t value[2];
        for (int j = 0; j < 2; ++j) {
            const char *ptr = (const char *)raw.buf + i*raw.strides[0] + j*raw.strides[1];
            if (raw.itemsize == 1) value[j] = *(const int8_t *)ptr;
            else memcpy(&value[j], ptr, sizeof(int16_t));
        }
        int64_t t;
        memcpy(&t, (const char *)tick.buf + i*tick.strides[0], sizeof(t));
        b[i] = guard(&s[i], value, t, repeat);
        for (int j = 0; j < 2; ++j) {
            char *ptr = (char *)raw.buf + i*raw.strides[0] + j*raw.strides[1];
            if (raw.itemsize == 1) *(int8_t *)ptr = (int8_t)value[j];
            else memcpy(ptr, &value[j], sizeof(int16_t));
        }
    }
    Py_END_ALLOW_THREADS
    release(&state); release(&raw); release(&tick); release(&active); release(&blocked);
    Py_RETURN_NONE;
fail:
    release(&state); release(&raw); release(&tick); release(&active); release(&blocked);
    return NULL;
}

static PyMethodDef methods[] = {
    {"make_writer", make_writer, METH_VARARGS, "Bind native controller output and executor buffers."},
    {"write_native", write_native, METH_VARARGS, "Encode native inputs and history through the shared kernel."},
    {"step", step, METH_VARARGS, "Advance packed controller requests in place."},
    {"step_controllers", step_controllers, METH_VARARGS, "Read controller fields and advance the same kernel."},
    {"step_guard", step_guard, METH_VARARGS, "Apply the shared SDI guard to raw inputs."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_controller_nerfs", NULL, -1, methods};

PyMODINIT_FUNC PyInit__controller_nerfs(void) {
    PyObject *m = PyModule_Create(&module);
    if (!m) return NULL;
    PyModule_AddIntConstant(m, "STATE_SIZE", sizeof(State));
    const size_t offsets[] = {
        offsetof(State, tick), offsetof(State, rng), offsetof(State, requested),
        offsetof(State, target), offsetof(State, output), offsetof(State, queue),
        offsetof(State, pending), offsetof(State, due), offsetof(State, error),
        offsetof(State, error_tick), offsetof(State, zone), offsetof(State, entries),
        offsetof(State, tilt), offsetof(State, armed), offsetof(State, activated),
        offsetof(State, raw_history), offsetof(State, blocked_zone),
        offsetof(State, axis_entries), offsetof(State, axis_ready)
    };
    PyObject *layout = PyTuple_New(sizeof(offsets) / sizeof(offsets[0]));
    if (!layout) { Py_DECREF(m); return NULL; }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(layout); ++i)
        PyTuple_SET_ITEM(layout, i, PyLong_FromSize_t(offsets[i]));
    if (PyModule_AddObject(m, "STATE_OFFSETS", layout) < 0) {
        Py_DECREF(layout); Py_DECREF(m); return NULL;
    }
    return m;
}
