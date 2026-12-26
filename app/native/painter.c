/* The fast painter on the phone: the same sums as engine/cloak/painter.py, written out in C.
 *
 * One photo goes through one small network once, and the noise it draws is added to the photo.
 * Nothing here talks to anybody: a photo comes in, the same photo comes out changed a little.
 * Pictures and feature maps are kept pixel by pixel (all channels of a pixel side by side).
 */
#include "painter.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define CANVAS 1024      /* the photo's longer side while the noise is drawn */
#define UNIT 32          /* the network wants sides that are multiples of this */
#define LOW 3.0f         /* the allowance on a smooth place, in steps of 255 */
#define HIGH 16.0f       /* and on the busiest */
#define CHROMA 0.25f     /* share of the noise's colour that is kept */
#define LANE 16          /* output channels worked on together */
#define SPAN 16          /* pixels of a row worked on together */
#define MOST_THREADS 8
#define LEVELS 4
#define MARGIN 2         /* empty pixels round every map, so that looking over its edge finds zeros */

typedef float f4 __attribute__((vector_size(16), aligned(4), may_alias));

static inline f4 splat(float v) { return (f4){v, v, v, v}; }

/* ---- the network's numbers ---- */

typedef struct { int in, out, side; float *w, *b; } conv;           /* w: for every 16 outputs, all inputs times 16 */
typedef struct { int c; float *around, *around_b, *gain, *say; conv up, down; } block;
struct painter {
    int width, tile, skin, kinds, depth[LEVELS], size[LEVELS]; /* kinds: so many textures, each with its own wall and over */
    int level, mix, silent;               /* level: what is the same in so many cells round every cell is taken out of the network's answer (1: in all of them);
                                             mix: the network says how much of each of so many textures a cell gets; silent: it says nothing, the pattern is all */
    float *bank;                          /* those textures: skin x skin pixels of mix x 48 numbers */
    conv enter, leave, shrink[LEVELS - 1], grow[LEVELS - 1];
    block *down[LEVELS], *up[LEVELS - 1];
    float *wall, *gain, *over;            /* over: the pattern laid over the answer, kinds x skin x skin pixels of 48 numbers (or none) */
    float *store, *free_from, *store_end; /* one piece of memory holds them all */
};

typedef struct { const uint8_t *at, *end; int broken; } reader;

static float half(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exponent = (h >> 10) & 31, rest = h & 1023;
    union { uint32_t u; float f; } v;
    if (exponent == 0) {
        v.f = (float)rest * (1.0f / 16777216.0f); /* zero, or a very small number */
        v.u |= sign;
    } else {
        v.u = sign | (exponent == 31 ? 0x7f800000u : (exponent + 112) << 23) | rest << 13;
    }
    return v.f;
}

static float next(reader *r) {
    if (r->end - r->at < 2) { r->broken = 1; return 0; }
    uint16_t h = (uint16_t)(r->at[0] | r->at[1] << 8);
    r->at += 2;
    if (((h >> 10) & 31) == 31) r->broken = 1; /* no number at all: the file is damaged */
    return half(h);
}

static float *room_for(painter *p, size_t count) {
    float *here = p->free_from;
    count = (count + 15) & ~(size_t)15;
    if ((size_t)(p->store_end - here) < count) return NULL;
    p->free_from += count;
    return here;
}

static float *list(painter *p, reader *r, int count) {
    float *v = room_for(p, (size_t)count);
    if (!v) { r->broken = 1; return NULL; }
    for (int i = 0; i < count; i++) v[i] = next(r);
    return v;
}

/* Weights lie in the file as out x in x side x side. */
static void read_conv(painter *p, reader *r, conv *c, int in, int out, int side) {
    int all = in * side * side;
    c->in = in; c->out = out; c->side = side;
    c->w = room_for(p, (size_t)all * out);
    if (!c->w || out % LANE) { r->broken = 1; return; }
    for (int o = 0; o < out; o++) {
        float *panel = c->w + (size_t)(o / LANE) * LANE * all + o % LANE;
        for (int i = 0; i < in; i++)
            for (int k = 0; k < side * side; k++) panel[(size_t)(k * in + i) * LANE] = next(r);
    }
    c->b = list(p, r, out);
}

static void read_block(painter *p, reader *r, block *b, int c) {
    b->c = c;
    b->around = room_for(p, (size_t)25 * c);
    if (!b->around) { r->broken = 1; return; }
    for (int i = 0; i < c; i++)
        for (int k = 0; k < 25; k++) b->around[k * c + i] = next(r);
    b->around_b = list(p, r, c);
    b->gain = list(p, r, c);
    read_conv(p, r, &b->up, c, 2 * c, 1);
    read_conv(p, r, &b->down, 2 * c, c, 1);
    b->say = list(p, r, c);
}

void painter_close(painter *p) {
    if (!p) return;
    for (int i = 0; i < LEVELS; i++) free(p->down[i]);
    for (int i = 0; i < LEVELS - 1; i++) free(p->up[i]);
    free(p->store);
    free(p);
}

/* A repeated pattern lies in the file as kinds x channels x side x side; here the channels of a pixel lie side by side. */
static float *read_tiles(painter *p, reader *r, int side, int channels) {
    size_t n = (size_t)side * side;
    float *v = room_for(p, n * channels * p->kinds);
    if (!v) { r->broken = 1; return NULL; }
    for (int k = 0; k < p->kinds; k++)
        for (int c = 0; c < channels; c++)
            for (size_t i = 0; i < n; i++) v[(k * n + i) * channels + c] = next(r);
    return v;
}

painter *painter_open(const uint8_t *data, size_t size) {
    int32_t head[11];
    if (size < sizeof head) return NULL;
    memcpy(head, data, sizeof head);
    if (memcmp(data, "CLK5", 4) || head[9] < 0 || head[9] > 512 || head[10] < 0 || head[10] > 64 || head[10] % LANE || (head[10] && !head[7]) || head[1] < LANE || head[1] > 256 || head[1] % LANE || head[2] < 1 || head[2] > 512 || head[7] < 0 || head[7] > 256 || head[8] < 1 || head[8] > 16) return NULL;
    painter *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    reader r = {data + sizeof head, data + size, 0};
    int wide[LEVELS] = {1, 2, 4, 6};
    p->width = head[1]; p->tile = head[2]; p->skin = head[7]; p->kinds = head[8]; p->level = head[9]; p->mix = head[10];
    /* every number of the file once, and up to 16 more for each list to start on a round address */
    p->store = NULL;
    if (posix_memalign((void **)&p->store, 64, (size / 2 + 16 * 4096) * sizeof(float))) { p->store = NULL; painter_close(p); return NULL; }
    p->free_from = p->store; p->store_end = p->store + size / 2 + 16 * 4096;
    for (int i = 0; i < LEVELS; i++) {
        p->size[i] = p->width * wide[i];
        p->depth[i] = head[3 + i];
        if (p->depth[i] < 1 || p->depth[i] > 64) { painter_close(p); return NULL; }
        p->down[i] = calloc((size_t)p->depth[i], sizeof(block));
        if (i < LEVELS - 1) p->up[i] = calloc((size_t)p->depth[i], sizeof(block));
        if (!p->down[i] || (i < LEVELS - 1 && !p->up[i])) { painter_close(p); return NULL; }
    }
    read_conv(p, &r, &p->enter, 64, p->width, 3);
    p->wall = read_tiles(p, &r, p->tile, p->width);
    for (int i = 0; i < LEVELS && !r.broken; i++)
        for (int j = 0; j < p->depth[i]; j++) read_block(p, &r, &p->down[i][j], p->size[i]);
    for (int i = 0; i < LEVELS - 1 && !r.broken; i++) read_conv(p, &r, &p->shrink[i], p->size[i], p->size[i + 1], 2);
    for (int i = 0; i < LEVELS - 1 && !r.broken; i++) read_conv(p, &r, &p->grow[i], p->size[i + 1], p->size[i], 1);
    for (int i = 0; i < LEVELS - 1 && !r.broken; i++)
        for (int j = 0; j < p->depth[i]; j++) read_block(p, &r, &p->up[i][j], p->size[i]);
    if (!r.broken) p->gain = list(p, &r, p->width);
    int says = p->mix ? p->mix : 48;
    if (!r.broken) read_conv(p, &r, &p->leave, p->width, says, 3);
    p->silent = !r.broken;
    for (int i = 0; p->silent && i < says * 9 * p->width; i++) p->silent = p->leave.w[i] == 0;
    for (int i = 0; p->silent && i < says; i++) p->silent = p->leave.b[i] == 0;
    if (!r.broken && p->skin) p->over = read_tiles(p, &r, p->skin, 48);
    if (!r.broken && p->mix) {
        size_t n = (size_t)p->skin * p->skin;
        p->bank = room_for(p, n * p->mix * 48);
        if (!p->bank) r.broken = 1;
        for (int k = 0; p->bank && k < p->mix; k++)
            for (int c = 0; c < 48; c++)
                for (size_t i = 0; i < n; i++) p->bank[(i * p->mix + k) * 48 + c] = next(&r);
    }
    if (r.broken || r.at != r.end) { painter_close(p); return NULL; }
    return p;
}

/* ---- many hands ---- */

typedef void (*work)(void *what, int unit, float *own);
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t go, over;
    int hands, turn, busy, stop, units;
    atomic_int next;
    work fn;
    void *what;
    float *own[MOST_THREADS]; /* a scratch pad for each hand */
} team;
typedef struct { team *t; int number; } hand;

static void take_units(team *t, int number) {
    int u;
    while ((u = atomic_fetch_add(&t->next, 1)) < t->units) t->fn(t->what, u, t->own[number]);
}

static void *stand_by(void *arg) {
    hand me = *(hand *)arg;
    team *t = me.t;
    int seen = 0;
    pthread_mutex_lock(&t->lock);
    for (;;) {
        while (t->turn == seen && !t->stop) pthread_cond_wait(&t->go, &t->lock);
        if (t->stop) break;
        seen = t->turn;
        pthread_mutex_unlock(&t->lock);
        take_units(t, me.number);
        pthread_mutex_lock(&t->lock);
        if (--t->busy == 0) pthread_cond_signal(&t->over);
    }
    pthread_mutex_unlock(&t->lock);
    return NULL;
}

/* fn(what, 0), fn(what, 1), ... fn(what, units - 1), shared out among all hands; returns when all are done */
static void each(team *t, work fn, void *what, int units) {
    pthread_mutex_lock(&t->lock);
    t->fn = fn; t->what = what; t->units = units;
    atomic_store(&t->next, 0);
    t->busy = t->hands - 1;
    t->turn++;
    pthread_cond_broadcast(&t->go);
    pthread_mutex_unlock(&t->lock);
    take_units(t, 0);
    pthread_mutex_lock(&t->lock);
    while (t->busy > 0) pthread_cond_wait(&t->over, &t->lock);
    pthread_mutex_unlock(&t->lock);
}

/* ---- fake patches: exactly the layout of engine/cloak/patches.py, which says what they are for ---- */

#define SMALL 32         /* the patches' usual size: 32 to 64 cells of 4 x 4 pixels */
#define SPREAD 33
#define FINE 16          /* distances are taken in 16ths of a cell */
#define LOOSE 12         /* the bends of the borders: one chance push every 12 cells */
#define SHIFTS 64

typedef struct { int kind, down, over; int64_t y, x; } patch; /* its texture, how far that is shifted, its middle */
typedef struct { int rows, across, count, bends, push; patch *all; int *bend[2]; uint16_t *which; } layout;

static int below(uint64_t *state, int n) {
    *state = *state * 6364136223846793005u + 1442695040888963407u;
    return (int)((*state >> 33) % (uint64_t)n);
}

/* which patch every cell of a row belongs to: the one with the nearest middle, after the bends */
static void lay_unit(void *what, int y, float *own) {
    layout *l = what;
    int gy = y / LOOSE, fy = y % LOOSE;
    (void)own;
    for (int x = 0; x < l->across; x++) {
        int gx = x / LOOSE, fx = x % LOOSE;
        int64_t at[2], best = 0;
        for (int i = 0; i < 2; i++) {
            const int *v = l->bend[i] + (size_t)gy * l->bends + gx, *w = v + l->bends;
            at[i] = ((int64_t)(v[0] * (LOOSE - fx) + v[1] * fx) * (LOOSE - fy) + (int64_t)(w[0] * (LOOSE - fx) + w[1] * fx) * fy) / (LOOSE * LOOSE) - l->push / 2;
        }
        at[0] += FINE * y; at[1] += FINE * x;
        int mine = 0;
        for (int n = 0; n < l->count; n++) {
            int64_t a = at[0] - l->all[n].y, b = at[1] - l->all[n].x, far = a * a + b * b;
            if (!n || far < best) { best = far; mine = n; }
        }
        l->which[(size_t)y * l->across + x] = (uint16_t)mine;
    }
}

static void drop_layout(layout *l) { free(l->all); free(l->bend[0]); free(l->bend[1]); free(l->which); *l = (layout){0}; }

/* rows x across: the photo in cells of 4 x 4 pixels; returns 0 when the memory was not enough */
static int lay(team *t, layout *l, int rows, int across, int kinds, uint64_t seed) {
    int pitch = SMALL + below(&seed, SPREAD), ny = rows / pitch + 3, nx = across / pitch + 3, edge = pitch / 10, lines = rows / LOOSE + 2;
    *l = (layout){.rows = rows, .across = across, .count = ny * nx, .bends = across / LOOSE + 2, .push = FINE * pitch * 3 / 10};
    l->all = calloc((size_t)l->count, sizeof(patch));
    l->which = malloc(sizeof(uint16_t) * (size_t)rows * across);
    for (int i = 0; i < 2; i++) l->bend[i] = malloc(sizeof(int) * (size_t)lines * l->bends);
    if (!l->all || !l->which || !l->bend[0] || !l->bend[1]) { drop_layout(l); return 0; }
    for (int i = 0; i < ny; i++)
        for (int j = 0; j < nx; j++) {
            patch *me = l->all + i * nx + j;
            me->y = FINE * ((i - 1) * pitch + edge + below(&seed, pitch - 2 * edge));
            me->x = FINE * ((j - 1) * pitch + edge + below(&seed, pitch - 2 * edge));
            int k = below(&seed, kinds);
            for (int again = 0; again < kinds; again++, k = (k + 1) % kinds) /* another texture than its neighbours, if there is one */
                if (!((i && j && me[-nx - 1].kind == k) || (i && me[-nx].kind == k) || (i && j + 1 < nx && me[-nx + 1].kind == k) || (j && me[-1].kind == k))) break;
            me->kind = k;
            me->down = below(&seed, SHIFTS);
            me->over = below(&seed, SHIFTS);
        }
    for (int i = 0; i < 2; i++)
        for (int n = 0; n < lines * l->bends; n++) l->bend[i][n] = below(&seed, l->push);
    each(t, lay_unit, l, rows);
    return 1;
}

/* where in a repeated pattern (kinds x side x side pixels) the pixel (y, x) lies */
static inline size_t place(const layout *l, int y, int x, int side) {
    const patch *p = l->all + l->which[(size_t)y * l->across + x];
    return ((size_t)p->kind * side + (y + p->down) % side) * side + (x + p->over) % side;
}

/* ---- maps ---- */

typedef struct { int h, w, c; float *v; } map;

static map new_map(int h, int w, int c) {
    map m = {h, w, c, calloc((size_t)(h + 2 * MARGIN) * (w + 2 * MARGIN) * c, sizeof(float))};
    return m;
}
static inline float *at(const map *m, int y, int x) {
    return m->v + ((size_t)(y + MARGIN) * (m->w + 2 * MARGIN) + x + MARGIN) * m->c;
}
static int parts(int w) { return (w + SPAN - 1) / SPAN; }

/* out[pixel][o] = b[o] + sum over i of in[pixel][i] * w[i][o]: four pixels and sixteen outputs at a time */
static void weigh(const float *in, int count, const conv *c, float *out) {
    int ci = c->in * c->side * c->side, co = c->out;
    for (int q = 0; q < co / LANE; q++) {
        const float *panel = c->w + (size_t)q * LANE * ci;
        const f4 *bias = (const f4 *)(c->b + q * LANE);
        int n = 0;
        for (; n + 4 <= count; n += 4) {
            const float *a = in + (size_t)n * ci, *b = a + ci, *d = b + ci, *e = d + ci, *w = panel;
            f4 a0 = bias[0], a1 = bias[1], a2 = bias[2], a3 = bias[3], b0 = a0, b1 = a1, b2 = a2, b3 = a3;
            f4 d0 = a0, d1 = a1, d2 = a2, d3 = a3, e0 = a0, e1 = a1, e2 = a2, e3 = a3;
            for (int i = 0; i < ci; i++, w += LANE) {
                const f4 *v = (const f4 *)w;
                f4 w0 = v[0], w1 = v[1], w2 = v[2], w3 = v[3], s = splat(a[i]);
                a0 += s * w0; a1 += s * w1; a2 += s * w2; a3 += s * w3;
                s = splat(b[i]);
                b0 += s * w0; b1 += s * w1; b2 += s * w2; b3 += s * w3;
                s = splat(d[i]);
                d0 += s * w0; d1 += s * w1; d2 += s * w2; d3 += s * w3;
                s = splat(e[i]);
                e0 += s * w0; e1 += s * w1; e2 += s * w2; e3 += s * w3;
            }
            f4 *o = (f4 *)(out + (size_t)n * co + q * LANE);
            o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
            o = (f4 *)(out + (size_t)(n + 1) * co + q * LANE);
            o[0] = b0; o[1] = b1; o[2] = b2; o[3] = b3;
            o = (f4 *)(out + (size_t)(n + 2) * co + q * LANE);
            o[0] = d0; o[1] = d1; o[2] = d2; o[3] = d3;
            o = (f4 *)(out + (size_t)(n + 3) * co + q * LANE);
            o[0] = e0; o[1] = e1; o[2] = e2; o[3] = e3;
        }
        for (; n < count; n++) {
            const float *a = in + (size_t)n * ci, *w = panel;
            f4 a0 = bias[0], a1 = bias[1], a2 = bias[2], a3 = bias[3];
            for (int i = 0; i < ci; i++, w += LANE) {
                const f4 *v = (const f4 *)w;
                f4 s = splat(a[i]);
                a0 += s * v[0]; a1 += s * v[1]; a2 += s * v[2]; a3 += s * v[3];
            }
            f4 *o = (f4 *)(out + (size_t)n * co + q * LANE);
            o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
        }
    }
}

/* brings the channels of one pixel to the same overall size */
static void even(float *v, const float *gain, int c) {
    float sum = 0;
    for (int i = 0; i < c; i++) sum += v[i] * v[i];
    float k = 1.0f / sqrtf(sum / (float)c + 1e-6f);
    for (int i = 0; i < c; i++) v[i] *= gain[i] * k;
}

typedef struct { const map *in; map *out; const conv *c; const block *b; const painter *p; const layout *l; int step; const float *photo, *room; int h, w; float *noise; const map *said; } task;

/* one stretch of a row of a convolution with a small window; step 2 halves the size */
static void conv_unit(void *what, int unit, float *own) {
    const task *t = what;
    int per = parts(t->out->w), y = unit / per, x0 = unit % per * SPAN, n = t->out->w - x0 < SPAN ? t->out->w - x0 : SPAN;
    int side = t->c->side, ci = t->c->in, back = side == 3 ? 1 : 0;
    for (int x = 0; x < n; x++)
        for (int ky = 0; ky < side; ky++)
            memcpy(own + (size_t)(x * side + ky) * side * ci, at(t->in, y * t->step + ky - back, (x0 + x) * t->step - back), sizeof(float) * (size_t)(side * ci));
    weigh(own, n, t->c, at(t->out, y, x0));
}

static void block_unit(void *what, int unit, float *own) {
    const task *t = what;
    const block *b = t->b;
    int c = b->c, per = parts(t->in->w), y = unit / per, x0 = unit % per * SPAN, n = t->in->w - x0 < SPAN ? t->in->w - x0 : SPAN;
    float *mine = own, *wide = own + (size_t)SPAN * c;
    size_t row = (size_t)(t->in->w + 2 * MARGIN) * c;
    for (int x = 0; x < n; x++) {
        const float *from = at(t->in, y, x0 + x) - 2 * row - 2 * c;
        float *to = mine + (size_t)x * c;
        for (int i = 0; i < c; i += LANE) {
            const f4 *bias = (const f4 *)(b->around_b + i);
            f4 a0 = bias[0], a1 = bias[1], a2 = bias[2], a3 = bias[3];
            const float *w = b->around + i;
            for (int ky = 0; ky < 5; ky++)
                for (int kx = 0; kx < 5; kx++, w += c) {
                    const f4 *v = (const f4 *)(from + ky * row + kx * c + i), *k = (const f4 *)w;
                    a0 += v[0] * k[0]; a1 += v[1] * k[1]; a2 += v[2] * k[2]; a3 += v[3] * k[3];
                }
            f4 *o = (f4 *)(to + i);
            o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
        }
        even(to, b->gain, c);
    }
    weigh(mine, n, &b->up, wide);
    for (int i = 0; i < n * 2 * c; i++) wide[i] = wide[i] > 0 ? wide[i] : 0;
    weigh(wide, n, &b->down, mine);
    const float *was = at(t->in, y, x0);
    float *now = at(t->out, y, x0);
    for (int x = 0; x < n; x++)
        for (int i = 0; i < c; i++) now[x * c + i] = was[x * c + i] + b->say[i] * mine[x * c + i];
}

static void run_blocks(team *t, const block *b, int count, map *x) {
    map other = new_map(x->h, x->w, x->c);
    for (int i = 0; i < count && other.v && x->v; i++) {
        task j = {.in = x, .out = &other, .b = &b[i]};
        each(t, block_unit, &j, x->h * parts(x->w));
        map swap = *x; *x = other; other = swap;
    }
    if (!other.v) { free(x->v); x->v = NULL; }
    free(other.v);
}

/* the photo and its allowance, 4 x 4 pixels side by side in the channels of one */
static void fold_unit(void *what, int y, float *own) {
    const task *t = what;
    (void)own;
    for (int x = 0; x < t->out->w; x++) {
        float *to = at(t->out, y, x);
        for (int dy = 0; dy < 4; dy++)
            for (int dx = 0; dx < 4; dx++) {
                int py = y * 4 + dy < t->h ? y * 4 + dy : t->h - 1, px = x * 4 + dx < t->w ? x * 4 + dx : t->w - 1, k = dy * 4 + dx;
                const float *rgb = t->photo + ((size_t)py * t->w + px) * 3;
                to[k] = rgb[0] * 2 - 1; to[16 + k] = rgb[1] * 2 - 1; to[32 + k] = rgb[2] * 2 - 1;
                to[48 + k] = t->room[(size_t)py * t->w + px] * (255.0f / 16.0f);
            }
    }
}

/* x = kept + the coarser map, made to fit and twice as large */
static void join_unit(void *what, int y, float *own) {
    const task *t = what;
    map *out = t->out;
    int c = out->c, half_w = t->in->w;
    for (int x0 = 0; x0 < half_w; x0 += SPAN) {
        int n = half_w - x0 < SPAN ? half_w - x0 : SPAN;
        weigh(at(t->in, y, x0), n, t->c, own);
        for (int k = 0; k < 4; k++) {
            float *to = at(out, 2 * y + k / 2, 2 * x0);
            for (int x = 0; x < n; x++)
                for (int i = 0; i < c; i++) to[(2 * x + k % 2) * c + i] += own[x * c + i];
        }
    }
}

static void wall_unit(void *what, int y, float *own) {
    const task *t = what;
    int c = t->out->c;
    (void)own;
    for (int x = 0; x < t->out->w; x++) {
        float *to = at(t->out, y, x);
        const float *from = t->p->wall + place(t->l, y, x, t->p->tile) * c;
        for (int i = 0; i < c; i++) to[i] += from[i];
    }
}

static void even_unit(void *what, int y, float *own) {
    const task *t = what;
    (void)own;
    for (int x = 0; x < t->out->w; x++) even(at(t->out, y, x), t->p->gain, t->out->c);
}

/* takes out of every number what it is on average in the cells round it (up to `level` / 2 away; level 1: in all of them) */
static int unlevel(map *m, int level) {
    int h = m->h, w = m->w, c = m->c, n = level / 2, least = (h < w ? h : w) - 1;
    if (level == 1) n = h > w ? h : w;
    else if (n > least) n = least;
    size_t row = (size_t)w * c;
    float *across = malloc(sizeof(float) * row * h); /* the sum over the cells to both sides */
    double *sum = calloc(row, sizeof(double));       /* and of those over the rows above and below */
    if (!across || !sum) { free(across); free(sum); return 0; }
    for (int y = 0; y < h; y++)
        for (int i = 0; i < c; i++) {
            const float *v = at(m, y, 0) + i;
            float *to = across + (size_t)y * row + i;
            double run = 0;
            for (int x = 0; x <= n && x < w; x++) run += v[(size_t)x * c];
            for (int x = 0; x < w; x++) {
                to[(size_t)x * c] = (float)run;
                if (x + n + 1 < w) run += v[(size_t)(x + n + 1) * c];
                if (x - n >= 0) run -= v[(size_t)(x - n) * c];
            }
        }
    for (int y = 0; y <= n && y < h; y++)
        for (size_t i = 0; i < row; i++) sum[i] += across[(size_t)y * row + i];
    for (int y = 0; y < h; y++) {
        int rows = (y + n < h ? y + n : h - 1) - (y > n ? y - n : 0) + 1;
        float *v = at(m, y, 0);
        for (int x = 0; x < w; x++) {
            int cells = rows * ((x + n < w ? x + n : w - 1) - (x > n ? x - n : 0) + 1);
            for (int i = 0; i < c; i++) v[(size_t)x * c + i] -= (float)(sum[(size_t)x * c + i] / cells);
        }
        if (y + n + 1 < h) for (size_t i = 0; i < row; i++) sum[i] += across[(size_t)(y + n + 1) * row + i];
        if (y - n >= 0) for (size_t i = 0; i < row; i++) sum[i] -= across[(size_t)(y - n) * row + i];
    }
    free(across); free(sum);
    return 1;
}

/* the last layer: every pixel here holds the noise of 4 x 4 pixels of the photo, within its allowance.
   What the network says is either there already (said) or worked out here. */
static void leave_unit(void *what, int unit, float *own) {
    const task *t = what;
    int per = parts(t->in->w), y = unit / per, x0 = unit % per * SPAN, n = t->in->w - x0 < SPAN ? t->in->w - x0 : SPAN, ci = t->c->in;
    float *out = own + (size_t)SPAN * 9 * ci, mixture[SPAN * 48];
    if (t->said) memcpy(out, at(t->said, y, x0), sizeof(float) * (size_t)n * t->c->out);
    else {
        for (int x = 0; x < n; x++)
            for (int ky = 0; ky < 3; ky++) memcpy(own + (size_t)(x * 3 + ky) * 3 * ci, at(t->in, y + ky - 1, x0 + x - 1), sizeof(float) * (size_t)(3 * ci));
        weigh(own, n, t->c, out);
    }
    if (t->p->mix) {
        memset(mixture, 0, sizeof(float) * (size_t)n * 48);
        for (int x = 0; x < n; x++) {
            const patch *p = t->l->all + t->l->which[(size_t)y * t->l->across + x0 + x];
            const float *from = t->p->bank + ((size_t)((y + p->down) % t->p->skin) * t->p->skin + (x0 + x + p->over) % t->p->skin) * t->p->mix * 48;
            for (int k = 0; k < t->p->mix; k++, from += 48)
                for (int i = 0; i < 48; i++) mixture[x * 48 + i] += out[x * t->p->mix + k] * from[i];
        }
        out = mixture;
    }
    if (t->p->skin)
        for (int x = 0; x < n; x++) {
            const float *from = t->p->over + place(t->l, y, x0 + x, t->p->skin) * 48;
            for (int i = 0; i < 48; i++) out[x * 48 + i] += from[i];
        }
    for (int x = 0; x < n; x++)
        for (int k = 0; k < 16; k++) {
            int py = y * 4 + k / 4, px = (x0 + x) * 4 + k % 4;
            if (py >= t->h || px >= t->w) continue;
            float r = tanhf(out[x * 48 + k]), g = tanhf(out[x * 48 + 16 + k]), b = tanhf(out[x * 48 + 32 + k]);
            float grey = (1 - CHROMA) * (0.299f * r + 0.587f * g + 0.114f * b), top = t->room[(size_t)py * t->w + px];
            float *to = t->noise + ((size_t)py * t->w + px) * 3;
            to[0] = (grey + CHROMA * r) * top; to[1] = (grey + CHROMA * g) * top; to[2] = (grey + CHROMA * b) * top;
        }
}

/* photo and room are h x w; returns 0 when the memory was not enough */
static int draw(team *t, const painter *p, const float *photo, const float *room, int h, int w, uint64_t seed, float *noise) {
    int H = (h + UNIT - 1) / UNIT * UNIT / 4, W = (w + UNIT - 1) / UNIT * UNIT / 4, fine = 0;
    layout plan = {0};
    map in = new_map(H, W, 64), x = new_map(H, W, p->width), kept[LEVELS] = {{0}}, said = {0};
    task j;
    if (!in.v || !x.v || !lay(t, &plan, H, W, p->kinds, seed)) goto out;
    if (p->silent) goto pattern;
    j = (task){.out = &in, .photo = photo, .room = room, .h = h, .w = w};
    each(t, fold_unit, &j, H);
    j = (task){.in = &in, .out = &x, .c = &p->enter, .step = 1};
    each(t, conv_unit, &j, H * parts(W));
    free(in.v); in.v = NULL;
    for (int i = 0; i < LEVELS; i++) {
        if (i) {
            kept[i - 1] = x;
            x = new_map(H >> i, W >> i, p->size[i]);
            if (!x.v) goto out;
            j = (task){.in = &kept[i - 1], .out = &x, .c = &p->shrink[i - 1], .step = 2};
            each(t, conv_unit, &j, x.h * parts(x.w));
        }
        run_blocks(t, p->down[i], p->depth[i], &x);
        if (!x.v) goto out;
    }
    for (int i = LEVELS - 2; i >= 0; i--) {
        j = (task){.in = &x, .out = &kept[i], .c = &p->grow[i]};
        each(t, join_unit, &j, x.h);
        free(x.v);
        x = kept[i]; kept[i].v = NULL;
        if (i == 0) {
            j = (task){.out = &x, .p = p, .l = &plan};
            each(t, wall_unit, &j, x.h);
        }
        run_blocks(t, p->up[i], p->depth[i], &x);
        if (!x.v) goto out;
    }
    j = (task){.out = &x, .p = p};
    each(t, even_unit, &j, x.h);
    if (p->level) {
        said = new_map(H, W, p->leave.out);
        if (!said.v) goto out;
        j = (task){.in = &x, .out = &said, .c = &p->leave, .step = 1};
        each(t, conv_unit, &j, H * parts(W));
        if (!unlevel(&said, p->level)) goto out;
    }
pattern:
    j = (task){.in = &x, .c = &p->leave, .p = p, .l = &plan, .room = room, .noise = noise, .h = h, .w = w, .said = said.v ? &said : NULL};
    each(t, leave_unit, &j, H * parts(W));
    fine = 1;
out:
    free(in.v); free(x.v); free(said.v);
    for (int i = 0; i < LEVELS; i++) free(kept[i].v);
    drop_layout(&plan);
    return fine;
}

/* ---- making pictures smaller and larger ---- */

typedef struct { int most, *from, *count; float *w; } taps; /* for every new pixel: which old ones, and how much of each */

static double cubic(double x) {
    x = fabs(x);
    return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0;
}
static double straight(double x) { x = fabs(x); return x < 1 ? 1 - x : 0; }

static int make_taps(taps *t, int old, int now, int soft) {
    double scale = (double)old / now, wide = soft && scale > 1 ? scale : 1, reach = (soft ? 2 : 1) * wide;
    t->most = (int)ceil(reach) * 2 + 1;
    t->from = malloc(sizeof(int) * (size_t)now); t->count = malloc(sizeof(int) * (size_t)now); t->w = malloc(sizeof(float) * (size_t)now * t->most);
    if (!t->from || !t->count || !t->w) return 0;
    for (int i = 0; i < now; i++) {
        double centre = (i + 0.5) * scale, sum = 0, v[t->most];
        int a = (int)(centre - reach + 0.5), b = (int)(centre + reach + 0.5);
        if (centre - reach + 0.5 < 0) a = 0;
        if (b > old) b = old;
        if (b - a > t->most) b = a + t->most;
        for (int k = a; k < b; k++) sum += v[k - a] = soft ? cubic((k + 0.5 - centre) / wide) : straight((k + 0.5 - centre) / wide);
        for (int k = a; k < b; k++) t->w[(size_t)i * t->most + k - a] = (float)(v[k - a] / sum);
        t->from[i] = a; t->count[i] = b - a;
    }
    return 1;
}
static void drop_taps(taps *t) { free(t->from); free(t->count); free(t->w); }

typedef struct { uint8_t *rgba; size_t stride; int H, W, h, w, c; taps across, down, across1, down1; float *half, *photo, *room, *noise, more; } picture;

static float squeezed(float v) { v = floorf(v + 0.5f); return v < 0 ? 0 : v > 255 ? 255 : v; }

static void narrow_unit(void *what, int y, float *own) {
    picture *p = what;
    const uint8_t *row = p->rgba + p->stride * (size_t)y;
    float *to = p->half + (size_t)y * p->w * 3;
    (void)own;
    for (int x = 0; x < p->w; x++) {
        float r = 0, g = 0, b = 0;
        const float *w = p->across.w + (size_t)x * p->across.most;
        const uint8_t *px = row + (size_t)p->across.from[x] * 4;
        for (int k = 0; k < p->across.count[x]; k++, px += 4) { r += w[k] * px[0]; g += w[k] * px[1]; b += w[k] * px[2]; }
        to[x * 3] = squeezed(r); to[x * 3 + 1] = squeezed(g); to[x * 3 + 2] = squeezed(b);
    }
}

static void lower_unit(void *what, int y, float *own) {
    picture *p = what;
    float *to = p->photo + (size_t)y * p->w * 3;
    int n = p->w * 3;
    (void)own;
    memset(to, 0, sizeof(float) * (size_t)n);
    for (int k = 0; k < p->down.count[y]; k++) {
        const float *from = p->half + (size_t)(p->down.from[y] + k) * n;
        float w = p->down.w[(size_t)y * p->down.most + k];
        for (int i = 0; i < n; i++) to[i] += w * from[i];
    }
    for (int i = 0; i < n; i++) to[i] = squeezed(to[i]) * (1.0f / 255.0f);
}

/* ---- how far each pixel may move ---- */

static inline int mirrored(int i, int n) { i = i < 0 ? -i : i; return i >= n ? 2 * n - 2 - i : i; }

typedef struct { const float *in; float *out, *mid; int h, w, reach; const float *k; } smooth;

static void across_unit(void *what, int y, float *own) {
    const smooth *s = what;
    const float *in = s->in + (size_t)y * s->w;
    float *out = s->mid + (size_t)y * s->w;
    (void)own;
    for (int x = 0; x < s->w; x++) {
        float v = 0;
        if (x >= s->reach && x + s->reach < s->w) for (int k = -s->reach; k <= s->reach; k++) v += s->k[k + s->reach] * in[x + k];
        else for (int k = -s->reach; k <= s->reach; k++) v += s->k[k + s->reach] * in[mirrored(x + k, s->w)];
        out[x] = v;
    }
}
static void along_unit(void *what, int y, float *own) {
    const smooth *s = what;
    float *out = s->out + (size_t)y * s->w;
    (void)own;
    memset(out, 0, sizeof(float) * (size_t)s->w);
    for (int k = -s->reach; k <= s->reach; k++) {
        const float *in = s->mid + (size_t)mirrored(y + k, s->h) * s->w;
        float f = s->k[k + s->reach];
        for (int x = 0; x < s->w; x++) out[x] += f * in[x];
    }
}
static void blur(team *t, const float *in, float *mid, float *out, int h, int w, const float *k, int reach) {
    smooth s = {in, out, mid, h, w, reach, k};
    each(t, across_unit, &s, h);
    each(t, along_unit, &s, h);
}

/* small where the photo is smooth, larger where its own detail hides a change */
static int allow(team *t, picture *p) {
    size_t n = (size_t)p->h * p->w;
    float *grey = malloc(n * 4 * sizeof(float)), flat[9], bell[17], sum = 0;
    if (!grey) return 0;
    float *square = grey + n, *mean = square + n, *mid = mean + n;
    for (int i = 0; i < 9; i++) flat[i] = 1.0f / 9.0f;
    for (int i = -8; i <= 8; i++) sum += bell[i + 8] = expf(-(float)(i * i) / 32.0f);
    for (int i = 0; i < 17; i++) bell[i] /= sum;
    for (size_t i = 0; i < n; i++) {
        grey[i] = 0.299f * p->photo[i * 3] + 0.587f * p->photo[i * 3 + 1] + 0.114f * p->photo[i * 3 + 2];
        square[i] = grey[i] * grey[i];
    }
    blur(t, grey, mid, mean, p->h, p->w, flat, 4);
    blur(t, square, mid, square, p->h, p->w, flat, 4);
    for (size_t i = 0; i < n; i++) {
        float spread = square[i] - mean[i] * mean[i], busy = spread > 0 ? sqrtf(spread) / 0.08f : 0;
        grey[i] = busy < 1 ? busy : 1;
    }
    blur(t, grey, mid, p->room, p->h, p->w, bell, 8);
    for (size_t i = 0; i < n; i++) {
        float busy = p->room[i] < 0 ? 0 : p->room[i] > 1 ? 1 : p->room[i];
        p->room[i] = (LOW / 255.0f + (HIGH - LOW) / 255.0f * busy) * p->more;
    }
    free(grey);
    return 1;
}

/* one row of the big photo: the noise and its allowance are enlarged, and the noise is added */
static void add_unit(void *what, int y, float *own) {
    picture *p = what;
    float *n = own, *r = own + (size_t)p->w * 3;
    memset(own, 0, sizeof(float) * (size_t)p->w * 4);
    for (int k = 0; k < p->down.count[y]; k++) {
        const float *from = p->noise + (size_t)(p->down.from[y] + k) * p->w * 3;
        float w = p->down.w[(size_t)y * p->down.most + k];
        for (int i = 0; i < p->w * 3; i++) n[i] += w * from[i];
    }
    for (int k = 0; k < p->down1.count[y]; k++) {
        const float *from = p->room + (size_t)(p->down1.from[y] + k) * p->w;
        float w = p->down1.w[(size_t)y * p->down1.most + k];
        for (int i = 0; i < p->w; i++) r[i] += w * from[i];
    }
    uint8_t *row = p->rgba + p->stride * (size_t)y;
    for (int x = 0; x < p->W; x++) {
        float v[3] = {0, 0, 0}, top = 0;
        const float *w = p->across.w + (size_t)x * p->across.most, *from = n + (size_t)p->across.from[x] * 3;
        for (int k = 0; k < p->across.count[x]; k++, from += 3) { v[0] += w[k] * from[0]; v[1] += w[k] * from[1]; v[2] += w[k] * from[2]; }
        w = p->across1.w + (size_t)x * p->across1.most;
        for (int k = 0; k < p->across1.count[x]; k++) top += w[k] * r[p->across1.from[x] + k];
        for (int c = 0; c < 3; c++) {
            float a = v[c] > top ? top : v[c] < -top ? -top : v[c], s = rintf((float)row[x * 4 + c] + a * 255.0f);
            row[x * 4 + c] = (uint8_t)(s < 0 ? 0 : s > 255 ? 255 : s);
        }
    }
}

/* ---- the whole way ---- */

int painter_paint(const painter *p, uint8_t *rgba, int width, int height, size_t stride, float more, uint64_t seed, int threads) {
    if (!p || !rgba || width < 1 || height < 1 || stride < (size_t)width * 4 || !(more > 0) || more > 4) return PAINTER_BAD_PHOTO;
    double scale = (double)CANVAS / (width > height ? width : height);
    picture d = {.rgba = rgba, .stride = stride, .H = height, .W = width, .more = more};
    d.w = (int)lrint(width * scale); d.h = (int)lrint(height * scale);
    if (d.w < 9 || d.h < 9) return PAINTER_BAD_PHOTO; /* a thread, not a photo */
    int hands = threads < 1 ? 1 : threads > MOST_THREADS ? MOST_THREADS : threads, answer = PAINTER_NO_MEMORY, started = 1;
    team t = {.hands = 1};
    hand who[MOST_THREADS];
    pthread_t id[MOST_THREADS];
    pthread_mutex_init(&t.lock, NULL); pthread_cond_init(&t.go, NULL); pthread_cond_init(&t.over, NULL);
    size_t own = (size_t)SPAN * p->size[LEVELS - 1] * 4, most = (size_t)SPAN * 9 * 64 + SPAN * 64, line = (size_t)d.w * 4;
    if (own < most) own = most;
    if (own < (size_t)SPAN * 9 * p->width + SPAN * 64) own = (size_t)SPAN * 9 * p->width + SPAN * 64;
    if (own < line) own = line;
    for (int i = 0; i < hands; i++) if (posix_memalign((void **)&t.own[i], 64, own * sizeof(float))) { t.own[i] = NULL; hands = i; }
    if (hands < 1) goto out;
    t.hands = hands;
    for (; started < hands; started++) {
        who[started] = (hand){&t, started};
        if (pthread_create(&id[started], NULL, stand_by, &who[started])) break;
    }
    pthread_mutex_lock(&t.lock); t.hands = started; pthread_mutex_unlock(&t.lock);
    size_t n = (size_t)d.h * d.w;
    d.half = malloc((size_t)height * d.w * 3 * sizeof(float));
    d.photo = malloc(n * 3 * sizeof(float)); d.room = malloc(n * sizeof(float)); d.noise = malloc(n * 3 * sizeof(float));
    if (d.half && d.photo && d.room && d.noise && make_taps(&d.across, width, d.w, 1) && make_taps(&d.down, height, d.h, 1)) {
        each(&t, narrow_unit, &d, height);
        each(&t, lower_unit, &d, d.h);
        free(d.half); d.half = NULL;
        drop_taps(&d.across); drop_taps(&d.down);
        d.across = d.down = (taps){0};
        if (allow(&t, &d) && draw(&t, p, d.photo, d.room, d.h, d.w, seed, d.noise)
            && make_taps(&d.across, d.w, width, 1) && make_taps(&d.down, d.h, height, 1) && make_taps(&d.across1, d.w, width, 0) && make_taps(&d.down1, d.h, height, 0)) {
            each(&t, add_unit, &d, height);
            answer = PAINTER_FINE;
        }
    }
    free(d.half); free(d.photo); free(d.room); free(d.noise);
    drop_taps(&d.across); drop_taps(&d.down); drop_taps(&d.across1); drop_taps(&d.down1);
out:
    pthread_mutex_lock(&t.lock); t.stop = 1; pthread_cond_broadcast(&t.go); pthread_mutex_unlock(&t.lock);
    for (int i = 1; i < started; i++) pthread_join(id[i], NULL);
    for (int i = 0; i < MOST_THREADS; i++) free(t.own[i]);
    pthread_mutex_destroy(&t.lock); pthread_cond_destroy(&t.go); pthread_cond_destroy(&t.over);
    return answer;
}
