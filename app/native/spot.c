/* Works out the protective noise for one photo, on the phone itself.
 *
 * A few small AIs that cut people out of photos look at it again and again. Every look says which way each pixel
 * would have to go for that AI to lose the thread, and the noise goes a step that way, never further than the photo
 * itself hides. In between, the photo is treated as apps treat photos (cropped, made smaller, saved as a JPEG), so that
 * the noise still works afterwards. The looks are .onnx files made by engine/tests/spot_export.py, and ONNX Runtime does
 * their sums. Nothing here talks to anybody: a photo comes in, the same photo comes out changed a little.
 *
 * Pictures are kept colour by colour (all of the red, all of the green, all of the blue), in 0..1, as those AIs want them.
 */
#include "spot.h"

#include <math.h>
#include <onnxruntime_c_api.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CANVAS 1024      /* the photo's longer side while the noise is worked out */
#define LOW 3.0f         /* the allowance on a smooth place, in steps of 255 */
#define HIGH 16.0f       /* and on the busiest */
#define CHROMA 0.25f     /* share of the noise's colour that is kept */
#define FAR 1.5f         /* beyond this the noise is as good as at its limit: numbers past it are called back */
#define OPEN 0.5f        /* at the limit this much of a pull that leads away from it still arrives */
#define UNITS 32         /* a piece begins at every 32nd of the photo and is 16 of them wide: these AIs work in such tiles */
#define MOST_THREADS 8
#define MOST_EYES 12
#define MOST_BLUR 8      /* pixels */
#define CELLS 128        /* the answers of these AIs are so many cells wide and high */
#define PLACES (CELLS * CELLS)
#define CLICKS 16        /* what an AI is asked: three times five clicks on the person, and one tap, */
#define BOXES 2          /* and two boxes round them */
#define GRID 32          /* the map of the people as long as nobody is found: everywhere alike */
#define MOVED (CANVAS * 8 / 5 + 8) /* a framed picture is at most this long: up to 3 tenths of a side come on at each end */
#define SCRATCH (3 * (size_t)MOVED * MOVED * 3 / 2) /* what bringing a picture to another size needs at most: an app may enlarge it by half */

/* ---- many hands ---- */

typedef void (*work)(void *what, int unit);
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t go, over;
    int hands, turn, busy, stop, units;
    atomic_int next;
    work fn;
    void *what;
    pthread_t id[MOST_THREADS];
} team;

static void take_units(team *t) {
    int u;
    while ((u = atomic_fetch_add(&t->next, 1)) < t->units) t->fn(t->what, u);
}

static void *stand_by(void *arg) {
    team *t = arg;
    int seen = 0;
    pthread_mutex_lock(&t->lock);
    for (;;) {
        while (t->turn == seen && !t->stop) pthread_cond_wait(&t->go, &t->lock);
        if (t->stop) break;
        seen = t->turn;
        pthread_mutex_unlock(&t->lock);
        take_units(t);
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
    take_units(t);
    pthread_mutex_lock(&t->lock);
    while (t->busy > 0) pthread_cond_wait(&t->over, &t->lock);
    pthread_mutex_unlock(&t->lock);
}

static void gather(team *t, int hands) {
    *t = (team){.hands = 1};
    pthread_mutex_init(&t->lock, NULL); pthread_cond_init(&t->go, NULL); pthread_cond_init(&t->over, NULL);
    pthread_mutex_lock(&t->lock);
    for (; t->hands < hands && !pthread_create(&t->id[t->hands], NULL, stand_by, t); t->hands++) {}
    pthread_mutex_unlock(&t->lock);
}

static void send_home(team *t) {
    pthread_mutex_lock(&t->lock); t->stop = 1; pthread_cond_broadcast(&t->go); pthread_mutex_unlock(&t->lock);
    for (int i = 1; i < t->hands; i++) pthread_join(t->id[i], NULL);
    pthread_mutex_destroy(&t->lock); pthread_cond_destroy(&t->go); pthread_cond_destroy(&t->over);
}

/* ---- chance ---- */

static int below(uint64_t *state, int n) {
    *state = *state * 6364136223846793005u + 1442695040888963407u;
    return (int)((*state >> 33) % (uint64_t)n);
}
static float chance(uint64_t *state) { return (float)below(state, 1 << 24) / (float)(1 << 24); }

static int at_least(int v, int low) { return v < low ? low : v; }
static int at_most(int v, int high) { return v > high ? high : v; }
static float within(float v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

/* ---- making pictures smaller and larger, and the way back through that ---- */

typedef struct { int most, old, now, *from, *count; float *w; } taps; /* for every new pixel: which old ones, and how much of each */

static double cubic(double x) {
    x = fabs(x);
    return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0;
}
static double straight(double x) { x = fabs(x); return x < 1 ? 1 - x : 0; }

/* soft 1: a smooth curve (cubic) that also smooths what gets lost when a picture shrinks; soft 2: the same with straight
 * lines, as the AIs' own code makes their pictures; 0: plain straight lines. mirrored: the last comes first */
static int make_taps(taps *t, int old, int now, int soft, int mirrored) {
    double scale = (double)old / now, wide = soft && scale > 1 ? scale : 1, reach = (soft == 1 ? 2 : 1) * wide;
    *t = (taps){.most = (int)ceil(reach) * 2 + 1, .old = old, .now = now};
    t->from = malloc(sizeof(int) * (size_t)now); t->count = malloc(sizeof(int) * (size_t)now); t->w = malloc(sizeof(float) * (size_t)now * t->most);
    if (!t->from || !t->count || !t->w) return 0;
    for (int i = 0; i < now; i++) {
        double centre = (i + 0.5) * scale, sum = 0, v[t->most];
        int a = centre - reach + 0.5 < 0 ? 0 : (int)(centre - reach + 0.5), b = at_most((int)(centre + reach + 0.5), old), to = mirrored ? now - 1 - i : i;
        b = at_most(b, a + t->most);
        for (int k = a; k < b; k++) sum += v[k - a] = soft == 1 ? cubic((k + 0.5 - centre) / wide) : straight((k + 0.5 - centre) / wide);
        for (int k = a; k < b; k++) t->w[(size_t)to * t->most + k - a] = (float)(v[k - a] / sum);
        t->from[to] = a; t->count[to] = b - a;
    }
    return 1;
}
static void drop_taps(taps *t) { free(t->from); free(t->count); free(t->w); *t = (taps){0}; }

typedef struct { const taps *down, *across; const float *in; float *out, *mid; } scaling; /* three colours; mid: 3 x old rows x new columns */

static void scale_unit(void *what, int c) {
    const scaling *s = what;
    const taps *d = s->down, *a = s->across;
    size_t oh = (size_t)d->old, ow = (size_t)a->old, nh = (size_t)d->now, nw = (size_t)a->now;
    const float *in = s->in + c * oh * ow;
    float *mid = s->mid + c * oh * nw, *out = s->out + c * nh * nw;
    for (size_t y = 0; y < oh; y++, in += ow)
        for (size_t x = 0; x < nw; x++) {
            const float *w = a->w + x * a->most, *v = in + a->from[x];
            float sum = 0;
            for (int k = 0; k < a->count[x]; k++) sum += w[k] * v[k];
            mid[y * nw + x] = sum;
        }
    for (size_t y = 0; y < nh; y++) {
        float *to = out + y * nw;
        memset(to, 0, sizeof(float) * nw);
        for (int k = 0; k < d->count[y]; k++) {
            const float *v = mid + (size_t)(d->from[y] + k) * nw, w = d->w[y * d->most + k];
            for (size_t x = 0; x < nw; x++) to[x] += w * v[x];
        }
    }
}

/* the way back: what every new pixel is told goes to the old ones it was made of */
static void unscale_unit(void *what, int c) {
    const scaling *s = what;
    const taps *d = s->down, *a = s->across;
    size_t oh = (size_t)d->old, ow = (size_t)a->old, nh = (size_t)d->now, nw = (size_t)a->now;
    const float *in = s->in + c * nh * nw;
    float *mid = s->mid + c * oh * nw, *out = s->out + c * oh * ow;
    memset(mid, 0, sizeof(float) * oh * nw);
    memset(out, 0, sizeof(float) * oh * ow);
    for (size_t y = 0; y < nh; y++)
        for (int k = 0; k < d->count[y]; k++) {
            float *to = mid + (size_t)(d->from[y] + k) * nw, w = d->w[y * d->most + k];
            const float *v = in + y * nw;
            for (size_t x = 0; x < nw; x++) to[x] += w * v[x];
        }
    for (size_t y = 0; y < oh; y++)
        for (size_t x = 0; x < nw; x++) {
            const float *w = a->w + x * a->most, v = mid[y * nw + x];
            float *to = out + y * ow + a->from[x];
            for (int k = 0; k < a->count[x]; k++) to[k] += w[k] * v;
        }
}

/* ---- what saving as a JPEG does ---- */

static const uint8_t LUMA_STEPS[64] = {
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};
static const uint8_t COLOUR_STEPS[64] = {
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};

typedef struct {
    float *rgb;                /* 3 x h x w */
    int h, w, dy, dx, H, W;    /* the picture lies dy, dx into H x W, which is so many whole blocks */
    float quality, *y, *cb, *cr, *half; /* H x W each; half: twice H/2 x W/2 */
} jpeg;

/* one plane in blocks of 8 x 8: to waves, their heights rounded, and back */
static void code_plane(float *v, int H, int W, const uint8_t *base, float quality) {
    float wave[8][8], step[64], scale = quality < 50 ? 5000.0f / quality : 200.0f - 2.0f * quality;
    for (int k = 0; k < 8; k++)
        for (int i = 0; i < 8; i++) wave[k][i] = (float)((k ? 0.5 : sqrt(0.125)) * cos(M_PI * (2 * i + 1) * k / 16));
    for (int i = 0; i < 64; i++) {
        float s = floorf(((float)base[i] * scale + 50.0f) / 100.0f);
        step[i] = s < 1 ? 1 : s > 255 ? 255 : s;
    }
    for (int by = 0; by < H; by += 8)
        for (int bx = 0; bx < W; bx += 8) {
            float a[8][8], b[8][8];
            float *at = v + (size_t)by * W + bx;
            for (int y = 0; y < 8; y++) /* across: b = block x wave' */
                for (int k = 0; k < 8; k++) {
                    float s = 0;
                    for (int i = 0; i < 8; i++) s += (at[(size_t)y * W + i] - 128.0f) * wave[k][i];
                    b[y][k] = s;
                }
            memset(a, 0, sizeof a);
            for (int k = 0; k < 8; k++) /* down: a = wave x b */
                for (int y = 0; y < 8; y++)
                    for (int i = 0; i < 8; i++) a[k][i] += wave[k][y] * b[y][i];
            for (int k = 0; k < 8; k++)
                for (int i = 0; i < 8; i++) a[k][i] = rintf(a[k][i] / step[k * 8 + i]) * step[k * 8 + i];
            memset(b, 0, sizeof b);
            for (int k = 0; k < 8; k++)
                for (int y = 0; y < 8; y++)
                    for (int i = 0; i < 8; i++) b[y][i] += wave[k][y] * a[k][i];
            for (int y = 0; y < 8; y++) {
                float row[8] = {0};
                for (int k = 0; k < 8; k++)
                    for (int i = 0; i < 8; i++) row[i] += b[y][k] * wave[k][i];
                for (int i = 0; i < 8; i++) at[(size_t)y * W + i] = row[i] + 128.0f;
            }
        }
}

/* a plane at half the size, enlarged again: every pixel three quarters of its own cell and a quarter of the next, both ways */
static inline void next_cells(int i, int n, int *near, int *far) {
    *near = i / 2;
    *far = i % 2 ? at_most(*near + 1, n - 1) : at_least(*near - 1, 0);
}

static void colours_apart(void *what, int y) {
    jpeg *j = what;
    int from = at_most(at_least(y - j->dy, 0), j->h - 1); /* the edge is repeated outwards */
    size_t n = (size_t)j->h * j->w;
    const float *r = j->rgb + (size_t)from * j->w, *g = r + n, *b = g + n;
    float *to = j->y + (size_t)y * j->W, *cb = j->cb + (size_t)y * j->W, *cr = j->cr + (size_t)y * j->W;
    for (int x = 0; x < j->W; x++) {
        int i = at_most(at_least(x - j->dx, 0), j->w - 1);
        float R = r[i] * 255.0f, G = g[i] * 255.0f, B = b[i] * 255.0f;
        to[x] = 0.299f * R + 0.587f * G + 0.114f * B;
        cb[x] = -0.168736f * R - 0.331264f * G + 0.5f * B + 128.0f;
        cr[x] = 0.5f * R - 0.418688f * G - 0.081312f * B + 128.0f;
    }
}

static void code_unit(void *what, int c) {
    jpeg *j = what;
    if (!c) { code_plane(j->y, j->H, j->W, LUMA_STEPS, j->quality); return; }
    int H = j->H / 2, W = j->W / 2;
    const float *full = c == 1 ? j->cb : j->cr;
    float *half = j->half + (size_t)(c - 1) * H * W;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const float *v = full + (size_t)(2 * y) * j->W + 2 * x;
            half[(size_t)y * W + x] = 0.25f * (v[0] + v[1] + v[j->W] + v[j->W + 1]);
        }
    code_plane(half, H, W, COLOUR_STEPS, j->quality);
}

static void colours_together(void *what, int y) {
    jpeg *j = what;
    int H = j->H / 2, W = j->W / 2, a, b;
    size_t n = (size_t)j->h * j->w;
    const float *luma = j->y + (size_t)(y + j->dy) * j->W + j->dx;
    float *r = j->rgb + (size_t)y * j->w, *g = r + n, *blue = g + n;
    next_cells(y + j->dy, H, &a, &b);
    const float *near = j->half + (size_t)a * W, *far = j->half + (size_t)b * W;
    size_t other = (size_t)H * W;
    for (int x = 0; x < j->w; x++) {
        int p, q;
        next_cells(x + j->dx, W, &p, &q);
        float cb = 0.75f * (0.75f * near[p] + 0.25f * near[q]) + 0.25f * (0.75f * far[p] + 0.25f * far[q]) - 128.0f;
        float cr = 0.75f * (0.75f * near[other + p] + 0.25f * near[other + q]) + 0.25f * (0.75f * far[other + p] + 0.25f * far[other + q]) - 128.0f;
        r[x] = within((luma[x] + 1.402f * cr) / 255.0f);
        g[x] = within((luma[x] - 0.344136f * cb - 0.714136f * cr) / 255.0f);
        blue[x] = within((luma[x] + 1.772f * cb) / 255.0f);
    }
}

/* The way back through it: the rounding is passed over, as if every height had stayed as it was; but colour lies in cells of 2 x 2. */
static void un_jpeg(jpeg *j) {
    int H = j->H / 2, W = j->W / 2;
    size_t n = (size_t)j->h * j->w, other = (size_t)H * W;
    memset(j->half, 0, sizeof(float) * 2 * other);
    for (int y = 0; y < j->h; y++) {
        int a, b;
        next_cells(y + j->dy, H, &a, &b);
        float *near = j->half + (size_t)a * W, *far = j->half + (size_t)b * W;
        const float *r = j->rgb + (size_t)y * j->w, *g = r + n, *blue = g + n;
        for (int x = 0; x < j->w; x++) {
            int p, q;
            next_cells(x + j->dx, W, &p, &q);
            float cb = -0.344136f * g[x] + 1.772f * blue[x], cr = 1.402f * r[x] - 0.714136f * g[x];
            near[p] += 0.5625f * cb; near[q] += 0.1875f * cb; far[p] += 0.1875f * cb; far[q] += 0.0625f * cb;
            near[other + p] += 0.5625f * cr; near[other + q] += 0.1875f * cr; far[other + p] += 0.1875f * cr; far[other + q] += 0.0625f * cr;
        }
    }
    for (int y = 0; y < j->h; y++) {
        float *r = j->rgb + (size_t)y * j->w, *g = r + n, *blue = g + n;
        const float *cell = j->half + (size_t)((y + j->dy) / 2) * W;
        for (int x = 0; x < j->w; x++) {
            int p = (x + j->dx) / 2;
            float luma = r[x] + g[x] + blue[x], cb = 0.25f * cell[p], cr = 0.25f * cell[other + p];
            r[x] = 0.299f * luma - 0.168736f * cb + 0.5f * cr;
            g[x] = 0.587f * luma - 0.331264f * cb - 0.418688f * cr;
            blue[x] = 0.114f * luma + 0.5f * cb - 0.081312f * cr;
        }
    }
}

/* ---- the AIs ---- */

enum { WHOLE, PIECE, STRETCHED }; /* it reads the whole photo; a piece in its own proportions; a piece of the photo pulled to a square */

/* clean: it wants the picture without noise too; places: where the piece lies; asked: where to click; outline: where the
 * person is; finds: it also says where it saw people; paints: it says which way the noise should go */
typedef struct { OrtSession *net; int side, kind, clean, places, asked, outline, finds, paints; } eye;

struct spot {
    const OrtApi *ort;
    OrtEnv *env;
    OrtMemoryInfo *info;
    OrtAllocator *store;
    eye eyes[MOST_EYES];
    int count, threads;
    char why[256];
};

static int bad(spot *s, OrtStatus *status) {
    if (!status) return 0;
    snprintf(s->why, sizeof s->why, "%s", s->ort->GetErrorMessage(status));
    s->ort->ReleaseStatus(status);
    return 1;
}

const char *spot_why(const spot *s) { return s ? s->why : ""; }
int spot_short_of_memory(const spot *s) { return s && (strstr(s->why, "Failed to allocate") || strstr(s->why, "bad_alloc")); }

void spot_close(spot *s) {
    if (!s) return;
    for (int i = 0; i < s->count; i++) s->ort->ReleaseSession(s->eyes[i].net);
    if (s->info) s->ort->ReleaseMemoryInfo(s->info);
    if (s->env) s->ort->ReleaseEnv(s->env);
    free(s);
}

spot *spot_open(int threads) {
    spot *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    s->threads = at_least(at_most(threads, MOST_THREADS), 1);
    OrtThreadingOptions *hands = NULL;
    int fine = s->ort && !bad(s, s->ort->CreateThreadingOptions(&hands)) && !bad(s, s->ort->SetGlobalIntraOpNumThreads(hands, s->threads))
        && !bad(s, s->ort->SetGlobalInterOpNumThreads(hands, 1)) && !bad(s, s->ort->SetGlobalSpinControl(hands, 0)) /* no hand waits by running in circles: that only heats the phone */
        && !bad(s, s->ort->CreateEnvWithGlobalThreadPools(ORT_LOGGING_LEVEL_ERROR, "spot", hands, &s->env))
        && !bad(s, s->ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &s->info)) && !bad(s, s->ort->GetAllocatorWithDefaultOptions(&s->store));
    if (hands) s->ort->ReleaseThreadingOptions(hands);
    if (!fine) { spot_close(s); return NULL; }
    return s;
}

int spot_add(spot *s, const void *data, size_t size) {
    const OrtApi *ort = s->ort;
    if (s->count == MOST_EYES) return 0;
    eye e = {0};
    OrtSessionOptions *how = NULL;
    OrtModelMetadata *about = NULL;
    char *look = NULL, kind[16] = "";
    int fine = !bad(s, ort->CreateSessionOptions(&how)) && !bad(s, ort->DisablePerSessionThreads(how)) && !bad(s, ort->SetSessionGraphOptimizationLevel(how, ORT_ENABLE_ALL))
        && !bad(s, ort->AddSessionConfigEntry(how, "session.dynamic_block_base", "4")) /* a phone's hands are not equally quick: small shares */
        && !bad(s, ort->DisableCpuMemArena(how)) /* its pool would keep everything an AI ever needed: several times as much */
        && !bad(s, ort->DisableMemPattern(how)) /* and it would plan one big block for each AI: more again, and no quicker */
#ifndef SPOT_FOLD /* (tried both ways in the check run) */
        && !bad(s, ort->AddSessionConfigEntry(how, "optimization.disable_specified_optimizers", "ConstantFolding")) /* folded, every half-size weight is held twice as large as in the file */
#endif
        && !bad(s, ort->CreateSessionFromArray(s->env, data, size, how, &e.net))
        && !bad(s, ort->SessionGetModelMetadata(e.net, &about)) && !bad(s, ort->ModelMetadataLookupCustomMetadataMap(about, s->store, "look", &look));
    if (fine && (!look || sscanf(look, "%15s %d", kind, &e.side) != 2 || e.side < 64 || e.side > 1024)) { snprintf(s->why, sizeof s->why, "this file is no look"); fine = 0; }
    if (fine) {
        e.kind = !strcmp(kind, "whole") ? WHOLE : !strcmp(kind, "piece") ? PIECE : STRETCHED;
        for (int out = 0; out < 2 && fine; out++) {
            size_t n = 0;
            fine = !bad(s, out ? ort->SessionGetOutputCount(e.net, &n) : ort->SessionGetInputCount(e.net, &n));
            for (size_t i = 0; fine && i < n; i++) {
                char *name = NULL;
                fine = !bad(s, out ? ort->SessionGetOutputName(e.net, i, s->store, &name) : ort->SessionGetInputName(e.net, i, s->store, &name));
                if (!fine) break;
                if (!strcmp(name, "clean")) e.clean = 1;
                if (!strcmp(name, "at")) e.places = 1;
                if (!strcmp(name, "clicks")) e.asked = 1;
                if (!strcmp(name, "who")) e.outline = 1;
                if (!strcmp(name, "found")) e.finds = 1;
                if (!strcmp(name, "way")) e.paints = 1;
                fine = !bad(s, ort->AllocatorFree(s->store, name));
            }
        }
    }
    if (look) (void)bad(s, ort->AllocatorFree(s->store, look));
    if (about) ort->ReleaseModelMetadata(about);
    if (how) ort->ReleaseSessionOptions(how);
    if (fine) s->eyes[s->count++] = e;
    else if (e.net) ort->ReleaseSession(e.net);
    return fine;
}

int spot_read(const char *words, spot_recipe *how) {
    *how = (spot_recipe){.looks = 96, .together = 1, .rate = 0.4f, .slow = 0.3f, .keep = 0.8f, .plain = 0.2f, .blur = 1.0f, .wide = 0.0f, .guide = 0, .fit = 0, .moves = 1, .rare = 1};
    while (*words) {
        char name[16];
        float v;
        int n = 0;
        if (!strncmp(words, "small=", 6)) { words += strcspn(words, ";"); words += *words == ';'; continue; } /* (names, not a number) */
        if (sscanf(words, "%15[a-z]=%f%n", name, &v, &n) != 2 || (words[n] && words[n] != ';')) return 0;
        if (!strcmp(name, "looks")) how->looks = at_least((int)v, 1);
        else if (!strcmp(name, "together")) how->together = at_least((int)v, 1);
        else if (!strcmp(name, "rate")) how->rate = v;
        else if (!strcmp(name, "slow")) how->slow = v;
        else if (!strcmp(name, "keep")) how->keep = v;
        else if (!strcmp(name, "plain")) how->plain = v;
        else if (!strcmp(name, "blur")) how->blur = v;
        else if (!strcmp(name, "wide")) how->wide = v;
        else if (!strcmp(name, "guide")) how->guide = v > 0;
        else if (!strcmp(name, "fit")) how->fit = v > 0;
        else if (!strcmp(name, "moves")) how->moves = v > 0;
        else if (!strcmp(name, "rare")) how->rare = at_least(at_most((int)v, 8), 1);
        else if (strcmp(name, "asked") && strcmp(name, "scraps") && strcmp(name, "drown")) return 0;
        words += n + (words[n] == ';');
    }
    return 1;
}

/* ---- one look ---- */

typedef struct { int top, left, h, w; } part;
typedef struct {
    part from;                    /* this part of the photo */
    int h, w, mirrored;           /* comes so large into the AI's square, at the top left */
    int sent, sh, sw, dy, dx;     /* on its way an app has brought it to sh x sw and saved it, the JPEG's blocks shifted so far */
    float quality;
    int64_t at[2];                /* where the piece begins, in 32nds of the photo */
    int moved;                    /* turned a little, or framed, as photo apps and screenshots do: then `from` is the crop that is */
    float angle, corner;          /* turned so far (what comes in at the corners black, 0, or white, 1) */
    int pad[4];                   /* and framed (left, right, top, bottom) in this colour, */
    float frame[3];
    part piece;                   /* and `piece` is what is looked at of that framed picture */
} view;

typedef struct {
    int h, w;                     /* the photo while the noise is worked out */
    float *photo, *room;          /* 3 x h x w and h x w: the photo, and how far each pixel may move */
    float *raw, *m, *v;           /* the noise before its limits, and what Adam keeps of the last steps: 3 x h x w each */
    float *pull;                  /* which way every pixel should go, from the looks since the last step; 3 x h x w */
    float *votes;                 /* how many of them saw a pixel; h x w */
    int gh, gw, all;              /* where the people are: a map of gh x gw, so many places of it */
    uint8_t *who;
    float *sure;                  /* and how sure that is (above 0: somebody) */
    float *asked;                 /* scratch: the person and the photo in cells of the AI's square, then the clicks and the boxes */
    float *now, *was, *mid;       /* scratch: a part of the photo with noise and without; and for the scaling */
    float *moved;                 /* scratch of a moved view: its piece with noise and without */
    size_t room_moved;
    uint8_t *touched;             /* and which pixels of the crop it was made of; h x w */
    float *seen, *before;         /* what the AI is shown, side x side: with noise and without */
    float *sent;                  /* the picture as an app would send it, and four more planes for its JPEG */
    size_t room_sent;
} canvas;

/* how many places with people lie in this part of the photo */
static int people_in(const canvas *c, part p) {
    int n = 0;
    for (int y = 0; y < c->gh; y++)
        for (int x = 0; x < c->gw; x++) {
            int py = (int)((y + 0.5f) * c->h / c->gh), px = (int)((x + 0.5f) * c->w / c->gw);
            n += c->who[y * c->gw + x] && py >= p.top && py < p.top + p.h && px >= p.left && px < p.left + p.w;
        }
    return n;
}

/* one of these places by chance, in pixels from the corner of the part */
static int somebody_in(const canvas *c, part p, uint64_t *seed, int *at_y, int *at_x) {
    int n = people_in(c, p), k = n ? below(seed, n) : -1;
    for (int y = 0; y < c->gh && k >= 0; y++)
        for (int x = 0; x < c->gw && k >= 0; x++) {
            int py = (int)((y + 0.5f) * c->h / c->gh), px = (int)((x + 0.5f) * c->w / c->gw);
            if (c->who[y * c->gw + x] && py >= p.top && py < p.top + p.h && px >= p.left && px < p.left + p.w && !k--) { *at_y = py - p.top; *at_x = px - p.left; }
        }
    return n;
}

/* a crop that keeps at least a third of the people; three in ten are tight ones round them */
static part cropped(const canvas *c, uint64_t *seed) {
    part whole = {0, 0, c->h, c->w};
    for (int again = 0; again < 4; again++) {
        part p;
        if (chance(seed) < 0.3f) {
            int top = c->h, left = c->w, bottom = 0, right = 0;
            for (int y = 0; y < c->gh; y++)
                for (int x = 0; x < c->gw; x++)
                    if (c->who[y * c->gw + x]) {
                        top = at_most(top, y * c->h / c->gh); bottom = at_least(bottom, (y + 1) * c->h / c->gh);
                        left = at_most(left, x * c->w / c->gw); right = at_least(right, (x + 1) * c->w / c->gw);
                    }
            float th = 0.25f * (float)(bottom - top), tw = 0.25f * (float)(right - left);
            p.top = at_least(top - (int)(chance(seed) * th), 0); p.left = at_least(left - (int)(chance(seed) * tw), 0);
            p.h = at_most(bottom + (int)(chance(seed) * th), c->h) - p.top; p.w = at_most(right + (int)(chance(seed) * tw), c->w) - p.left;
        } else {
            p.h = (int)lrintf((float)c->h * (0.55f + 0.45f * chance(seed))); p.w = (int)lrintf((float)c->w * (0.55f + 0.45f * chance(seed)));
            p.top = below(seed, c->h - p.h + 1); p.left = below(seed, c->w - p.w + 1);
        }
        if (p.h >= 64 && p.w >= 64 && 100 * people_in(c, p) >= 35 * c->all) return p;
    }
    return whole;
}

/* where a piece of `n` pixels' width begins that has pixel p in it, in units */
static float larger_than_a_piece(const canvas *c) {
    int top = c->gh, bottom = -1, left = c->gw, right = -1;
    for (int y = 0; y < c->gh; y++)
        for (int x = 0; x < c->gw; x++)
            if (c->who[y * c->gw + x]) { top = at_most(top, y); bottom = at_least(bottom, y); left = at_most(left, x); right = at_least(right, x); }
    if (bottom < 0) return 1;
    float high = (float)(bottom - top + 1) * (float)c->h / (float)c->gh, wide = (float)(right - left + 1) * (float)c->w / (float)c->gw;
    float size = (high > wide ? high : wide) / (float)at_least(c->h, c->w);
    return within((size - 0.5f) / 0.2f);
}

static int beginning(int n, int p, double unit, int side, uint64_t *seed) {
    int low = at_least((int)ceil((p - side + 1) / unit), 0), last = (int)floor((n - side) / unit + 1e-6), high = at_most(last, (int)floor(p / unit));
    return high >= low ? low + below(seed, high - low + 1) : at_least(at_most(low, last), 0);
}

/* ---- turned a little, or framed ---- */

/* as the edits the noise was first taught with (engine/cloak/finder_pass.py): 1 in 5 turned by up to 10 degrees, the
 * corners black or white, and 1 in 4 framed, black, white or in any colour */
static void turned_or_framed(view *v, uint64_t *seed) {
    if (chance(seed) < 0.2f) {
        v->angle = (2 * chance(seed) - 1) * 10.0f * 3.14159265f / 180;
        v->corner = chance(seed) < 0.5f;
    }
    if (chance(seed) < 0.25f) {
        for (int i = 0; i < 4; i++) v->pad[i] = (int)(chance(seed) * 0.3f * (float)(i < 2 ? v->from.w : v->from.h));
        float kind = chance(seed);
        for (int k = 0; k < 3; k++) v->frame[k] = kind < 0.4f ? 0.004f : kind < 0.7f ? 1.0f : chance(seed);
    }
    v->moved = v->angle != 0 || v->pad[0] || v->pad[1] || v->pad[2] || v->pad[3];
}

/* where a place of the crop (in pixels) lands in the turned, framed picture */
static void carried(const view *v, float y, float x, float *to_y, float *to_x) {
    float h = (float)v->from.h, w = (float)v->from.w, cs = cosf(v->angle), sn = sinf(v->angle);
    float dy = y - h / 2, dx = (v->mirrored ? w - x : x) - w / 2;
    *to_x = cs * dx + sn * dy + w / 2 + (float)v->pad[0];
    *to_y = -sn * dx + cs * dy + h / 2 + (float)v->pad[2];
}

/* and back: which place of the crop is seen at this place of the picture; 0: none (the frame, or a corner) */
static int carried_back(const view *v, float Y, float X, float *y, float *x) {
    float h = (float)v->from.h, w = (float)v->from.w, cs = cosf(v->angle), sn = sinf(v->angle);
    float cy = Y - (float)v->pad[2], cx = X - (float)v->pad[0];
    if (cy < 0 || cy >= h || cx < 0 || cx >= w) return 0;
    float dy = cy - h / 2, dx = cx - w / 2;
    *x = cs * dx - sn * dy + w / 2;
    *y = sn * dx + cs * dy + h / 2;
    if (*x < 0 || *x >= w || *y < 0 || *y >= h) return 0;
    if (v->mirrored) *x = w - *x;
    return 1;
}

typedef struct { const view *v; const float *in; float *out; } moving;

/* one row of the piece: every pixel from the four of the crop round where it comes from, or the colour of the frame or corner */
static void move_unit(void *what, int y) {
    const moving *m = what;
    const view *v = m->v;
    int h = v->from.h, w = v->from.w, ph = v->piece.h, pw = v->piece.w;
    size_t src = (size_t)h * w, planes = (size_t)ph * pw;
    float cs = cosf(v->angle), sn = sinf(v->angle);
    int cy = v->piece.top + y - v->pad[2];
    for (int x = 0; x < pw; x++) {
        int cx = v->piece.left + x - v->pad[0];
        float *to = m->out + (size_t)y * pw + x;
        if (cy < 0 || cy >= h || cx < 0 || cx >= w) {
            for (int k = 0; k < 3; k++) to[k * planes] = v->frame[k];
            continue;
        }
        float dy = (float)cy + 0.5f - (float)h / 2, dx = (float)cx + 0.5f - (float)w / 2;
        float sx = cs * dx - sn * dy + (float)w / 2 - 0.5f, sy = sn * dx + cs * dy + (float)h / 2 - 0.5f;
        if (v->mirrored) sx = (float)(w - 1) - sx;
        int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
        float fx = sx - (float)x0, fy = sy - (float)y0;
        for (int k = 0; k < 3; k++) {
            const float *in = m->in + k * src;
            float sum = 0;
            for (int i = 0; i < 4; i++) {
                int yy = y0 + i / 2, xx = x0 + i % 2;
                float share = (i / 2 ? fy : 1 - fy) * (i % 2 ? fx : 1 - fx);
                sum += share * (yy >= 0 && yy < h && xx >= 0 && xx < w ? in[(size_t)yy * w + xx] : v->corner);
            }
            to[k * planes] = sum;
        }
    }
}

/* the way back: what every pixel of the piece is told goes to the pixels of the crop it was made of, by the same shares */
static void move_back(const view *v, const float *way, float *out, uint8_t *touched) {
    int h = v->from.h, w = v->from.w, ph = v->piece.h, pw = v->piece.w;
    size_t src = (size_t)h * w, planes = (size_t)ph * pw;
    float cs = cosf(v->angle), sn = sinf(v->angle);
    memset(out, 0, sizeof(float) * 3 * src);
    memset(touched, 0, src);
    for (int y = 0; y < ph; y++) {
        int cy = v->piece.top + y - v->pad[2];
        if (cy < 0 || cy >= h) continue;
        for (int x = 0; x < pw; x++) {
            int cx = v->piece.left + x - v->pad[0];
            if (cx < 0 || cx >= w) continue;
            float dy = (float)cy + 0.5f - (float)h / 2, dx = (float)cx + 0.5f - (float)w / 2;
            float sx = cs * dx - sn * dy + (float)w / 2 - 0.5f, sy = sn * dx + cs * dy + (float)h / 2 - 0.5f;
            if (v->mirrored) sx = (float)(w - 1) - sx;
            int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
            float fx = sx - (float)x0, fy = sy - (float)y0;
            const float *from = way + (size_t)y * pw + x;
            for (int i = 0; i < 4; i++) {
                int yy = y0 + i / 2, xx = x0 + i % 2;
                float share = (i / 2 ? fy : 1 - fy) * (i % 2 ? fx : 1 - fx);
                if (share <= 0 || yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
                size_t at = (size_t)yy * w + xx;
                for (int k = 0; k < 3; k++) out[k * src + at] += share * from[k * planes];
                touched[at] = 1;
            }
        }
    }
}

static view another_view(const canvas *c, const eye *e, float plain, float wide, int moves, uint64_t *seed) {
    view v = {.from = {0, 0, c->h, c->w}, .quality = 95};
    if (chance(seed) >= plain) {
        if (chance(seed) < 0.35f) v.sent = 1; /* only sent through an app */
        else {
            if (chance(seed) < 0.8f) v.from = cropped(c, seed);
            v.mirrored = chance(seed) < 0.25f;
            if (moves) turned_or_framed(&v, seed);
            v.sent = chance(seed) < 0.6f;
        }
    }
    part all = v.from; /* the picture the pieces are taken from */
    if (v.moved) v.piece = all = (part){0, 0, v.from.h + v.pad[2] + v.pad[3], v.from.w + v.pad[0] + v.pad[1]};
    v.h = v.w = e->side;
    if (e->kind != WHOLE && wide > 0 && chance(seed) < wide) {
        double most = at_least(all.h, all.w);
        if (e->kind == PIECE) { v.h = at_least((int)lrint(all.h * e->side / most), 1); v.w = at_least((int)lrint(all.w * e->side / most), 1); }
        v.at[0] = below(seed, UNITS / 2 + 1); v.at[1] = below(seed, UNITS / 2 + 1);
    } else if (e->kind != WHOLE) {
        part p = all;
        double most = p.h > p.w ? p.h : p.w, uy = (e->kind == STRETCHED ? p.h : most) / UNITS, ux = (e->kind == STRETCHED ? p.w : most) / UNITS;
        int y = p.h / 2, x = p.w / 2, h = at_most((int)lrint(uy * UNITS / 2), p.h), w = at_most((int)lrint(ux * UNITS / 2), p.w);
        if (v.moved) {
            int in_y = v.from.h / 2, in_x = v.from.w / 2;
            float to_y, to_x;
            somebody_in(c, v.from, seed, &in_y, &in_x);
            carried(&v, (float)in_y + 0.5f, (float)in_x + 0.5f, &to_y, &to_x);
            y = at_most(at_least((int)to_y, 0), p.h - 1); x = at_most(at_least((int)to_x, 0), p.w - 1);
        } else somebody_in(c, p, seed, &y, &x);
        int ky = beginning(p.h, y, uy, h, seed), kx = beginning(p.w, x, ux, w, seed);
        part cut = {p.top + at_most((int)lrint(ky * uy), p.h - h), p.left + at_most((int)lrint(kx * ux), p.w - w), h, w};
        if (v.moved) v.piece = cut; else v.from = cut;
        if (e->kind == PIECE) { v.h = at_most((int)lrint(h * e->side / (uy * UNITS / 2)), e->side); v.w = at_most((int)lrint(w * e->side / (ux * UNITS / 2)), e->side); }
        v.at[0] = ky;
        v.at[1] = v.mirrored && !v.moved ? at_least((int)lrint((p.w - w - (cut.left - p.left)) / ux), 0) : kx; /* (a moved picture is mirrored already) */
    }
    if (v.sent) {
        float scale = 0.5f * powf(3.0f, chance(seed)); /* half to one and a half times the size */
        part looked = v.moved ? v.piece : v.from;
        v.sh = at_least((int)lrintf((float)looked.h * scale), 16); v.sw = at_least((int)lrintf((float)looked.w * scale), 16);
        v.quality = 40.0f + 55.0f * chance(seed);
        v.dy = below(seed, 8); v.dx = below(seed, 8);
    }
    return v;
}

typedef struct { taps down, across, down2, across2; } ways; /* to the app's size and on, or straight to the AI's */

static int make_ways(ways *t, const view *v) {
    *t = (ways){0};
    part looked = v->moved ? v->piece : v->from;
    int h = v->sent ? v->sh : looked.h, w = v->sent ? v->sw : looked.w;
    if (v->sent && !(make_taps(&t->down, looked.h, h, 1, 0) && make_taps(&t->across, looked.w, w, 1, 0))) return 0;
    return make_taps(&t->down2, h, v->h, 2, 0) && make_taps(&t->across2, w, v->w, 2, v->mirrored && !v->moved);
}
static void drop_ways(ways *t) { drop_taps(&t->down); drop_taps(&t->across); drop_taps(&t->down2); drop_taps(&t->across2); }

static jpeg jpeg_of(const canvas *c, const view *v) {
    jpeg j = {.rgb = c->sent, .h = v->sh, .w = v->sw, .dy = v->dy, .dx = v->dx, .quality = v->quality};
    j.H = (v->sh + v->dy + 15) / 16 * 16; j.W = (v->sw + v->dx + 15) / 16 * 16;
    size_t n = (size_t)j.H * j.W;
    j.y = c->sent + 3 * (size_t)j.h * j.w; j.cb = j.y + n; j.cr = j.cb + n; j.half = j.cr + n;
    return j;
}
static size_t room_for_sent(const view *v) {
    size_t H = (size_t)(v->sh + v->dy + 15) / 16 * 16, W = (size_t)(v->sw + v->dx + 15) / 16 * 16;
    return 3 * (size_t)v->sh * v->sw + 3 * H * W + H * W / 2;
}

typedef struct { float *v; size_t n; } stretch;
static void hold_unit(void *what, int c) {
    stretch *s = what;
    float *v = s->v + (size_t)c * s->n;
    for (size_t i = 0; i < s->n; i++) v[i] = within(v[i]);
}
static void hold(team *t, float *v, size_t n) { stretch s = {v, n}; each(t, hold_unit, &s, 3); }

/* the part `in` (3 x from) as the AI gets it: in the top left corner of its square, the rest in the colour that means nothing to it */
static void show(team *t, const canvas *c, const view *v, const ways *by, const float *in, int side, float *out) {
    static const float nothing[3] = {0.485f, 0.456f, 0.406f};
    float *small = c->mid + SCRATCH; /* (behind what the scaling itself needs) */
    if (v->sent) {
        scaling s = {&by->down, &by->across, in, c->sent, c->mid};
        each(t, scale_unit, &s, 3);
        hold(t, c->sent, (size_t)v->sh * v->sw);
        jpeg j = jpeg_of(c, v);
        each(t, colours_apart, &j, j.H);
        each(t, code_unit, &j, 3);
        each(t, colours_together, &j, j.h);
        in = c->sent;
    }
    scaling s = {&by->down2, &by->across2, in, small, c->mid};
    each(t, scale_unit, &s, 3);
    hold(t, small, (size_t)v->h * v->w);
    for (int k = 0; k < 3; k++)
        for (int y = 0; y < side; y++) {
            float *to = out + ((size_t)k * side + y) * side;
            int n = y < v->h ? v->w : 0;
            if (n) memcpy(to, small + ((size_t)k * v->h + y) * v->w, sizeof(float) * (size_t)n);
            for (int x = n; x < side; x++) to[x] = nothing[k];
        }
}

/* the way back: what the AI says about every pixel of its square, for the pixels of the part it was made of */
static void trace_back(team *t, const canvas *c, const view *v, const ways *by, const float *way, int side, float *out) {
    float *small = c->mid + SCRATCH;
    for (int k = 0; k < 3; k++)
        for (int y = 0; y < v->h; y++) memcpy(small + ((size_t)k * v->h + y) * v->w, way + ((size_t)k * side + y) * side, sizeof(float) * (size_t)v->w);
    scaling s = {&by->down2, &by->across2, small, v->sent ? c->sent : out, c->mid};
    each(t, unscale_unit, &s, 3);
    if (v->sent) {
        jpeg j = jpeg_of(c, v);
        un_jpeg(&j);
        s = (scaling){&by->down, &by->across, c->sent, out, c->mid};
        each(t, unscale_unit, &s, 3);
    }
}

/* ---- what an AI is asked ---- */

/* how sure it is that somebody is at this pixel of the photo */
static float surely(const canvas *c, float y, float x) {
    float gy = y * (float)c->gh / (float)c->h - 0.5f, gx = x * (float)c->gw / (float)c->w - 0.5f;
    gy = gy < 0 ? 0 : gy; gx = gx < 0 ? 0 : gx;
    int a = at_most((int)gy, c->gh - 1), b = at_most(a + 1, c->gh - 1), l = at_most((int)gx, c->gw - 1), r = at_most(l + 1, c->gw - 1);
    float fy = gy - (float)a, fx = gx - (float)l;
    const float *up = c->sure + a * c->gw, *low = c->sure + b * c->gw;
    fy = fy > 1 ? 1 : fy; fx = fx > 1 ? 1 : fx;
    return (1 - fy) * ((1 - fx) * up[l] + fx * up[r]) + fy * ((1 - fx) * low[l] + fx * low[r]);
}

/* the person and the photo in the AI's square, cell by cell; returns in how many cells somebody is */
static int outline(const canvas *c, const view *v, int side, float *you, float *photo) {
    int n = 0;
    for (int i = 0; i < PLACES; i++) {
        float y = ((float)(i / CELLS) + 0.5f) * (float)side / CELLS, x = ((float)(i % CELLS) + 0.5f) * (float)side / CELLS;
        int in = y < (float)v->h && x < (float)v->w, here;
        float across = x / (float)v->w, at_y, at_x;
        if (!v->moved) here = in && surely(c, (float)v->from.top + y / (float)v->h * (float)v->from.h, (float)v->from.left + (v->mirrored ? 1 - across : across) * (float)v->from.w) > 0;
        else here = in && carried_back(v, (float)v->piece.top + y / (float)v->h * (float)v->piece.h, (float)v->piece.left + across * (float)v->piece.w, &at_y, &at_x)
                 && surely(c, (float)v->from.top + at_y, (float)v->from.left + at_x) > 0;
        photo[i] = (float)in; you[i] = (float)here;
        n += here;
    }
    return n;
}

/* the cell that lies deepest among the marked ones, where a careful finger goes; -1: none is marked */
static int deepest(const uint8_t *in, float *depth) {
    int best = -1;
    for (int turn = 0; turn < 2; turn++)
        for (int k = 0; k < PLACES; k++) {
            int i = turn ? PLACES - 1 - k : k, y = i / CELLS, x = i % CELLS, d = turn ? 1 : -1; /* there, and back again */
            if (!in[i]) { depth[i] = 0; continue; }
            int rows = y + d >= 0 && y + d < CELLS, before = x + d >= 0 && x + d < CELLS, after = x - d >= 0 && x - d < CELLS;
            float v = turn ? depth[i] : 4 * CELLS, w;
            w = before ? depth[i + d] + 1 : 1; v = w < v ? w : v;
            w = rows ? depth[i + d * CELLS] + 1 : 1; v = w < v ? w : v;
            w = rows && before ? depth[i + d * CELLS + d] + 1.4f : 1.4f; v = w < v ? w : v;
            w = rows && after ? depth[i + d * CELLS - d] + 1.4f : 1.4f; v = w < v ? w : v;
            depth[i] = v;
            if (turn && (best < 0 || v > depth[best])) best = i;
        }
    return best;
}

/* the marked cells that touch `start`, corners too, go into `found`; returns how many */
static int piece_of(const uint8_t *in, uint8_t *found, int *stack, int start) {
    int n = 0, top = 0;
    stack[top++] = start; found[start] = 1;
    while (top) {
        int i = stack[--top], y = i / CELLS, x = i % CELLS;
        n++;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                int v = y + dy, u = x + dx;
                if (v >= 0 && v < CELLS && u >= 0 && u < CELLS && in[v * CELLS + u] && !found[v * CELLS + u]) {
                    found[v * CELLS + u] = 1;
                    stack[top++] = v * CELLS + u;
                }
            }
    }
    return n;
}

/* the biggest person alone (the largest piece of the marked cells), which a careful finger goes for */
static void biggest(const uint8_t *in, uint8_t *found, int *stack) {
    int best = -1, most = 0;
    memset(found, 0, PLACES);
    for (int i = 0; i < PLACES; i++)
        if (in[i] && !found[i]) {
            int n = piece_of(in, found, stack, i);
            if (n > most) most = n, best = i;
        }
    memset(found, 0, PLACES);
    if (best >= 0) piece_of(in, found, stack, best);
}

/* the clicks (x, y) and the boxes (left, top, right, bottom), in shares of the AI's square; 0: not enough memory */
static int questions(const float *you, int people, uint64_t *seed, float *clicks, float *boxes) {
    int *spots = malloc(sizeof(int) * 2 * PLACES), middle[5], found = 0, n = 0, low[2] = {CELLS, CELLS}, high[2] = {0, 0};
    uint8_t *in = malloc(3 * PLACES), *part = in + PLACES, *main_one = part + PLACES;
    float *depth = malloc(sizeof(float) * PLACES), cx = 0, cy = 0;
    if (!spots || !in || !depth) { free(spots); free(in); free(depth); return 0; }
    for (int i = 0; i < PLACES; i++) {
        in[i] = you[i] > 0 || !people; /* (nobody here: anywhere) */
        if (!in[i]) continue;
        int x = i % CELLS, y = i / CELLS;
        spots[n++] = i;
        low[0] = at_most(low[0], x); low[1] = at_most(low[1], y); high[0] = at_least(high[0], x + 1); high[1] = at_least(high[1], y + 1);
    }
    biggest(in, main_one, spots + PLACES);
    int main_size = 0;
    for (int i = 0; i < PLACES; i++)
        if (main_one[i]) cx += (float)(i % CELLS), cy += (float)(i / CELLS), main_size++;
    cx /= (float)main_size; cy /= (float)main_size;
    middle[found++] = deepest(main_one, depth); /* the middle of the biggest person, and of each quarter of them */
    for (int q = 0; q < 4; q++) {
        int size = 0;
        for (int i = 0; i < PLACES; i++) size += part[i] = main_one[i] && ((float)(i % CELLS) >= cx) == (q & 1) && ((float)(i / CELLS) >= cy) == (q >> 1);
        if (size > 2) middle[found++] = deepest(part, depth);
    }
    for (int k = 0; k < CLICKS; k++) {
        int i = spots[below(seed, n)]; /* (anywhere on anybody) */
        if (found >= 3 && k >= 10 && k < 10 + found) {
            int m = middle[k - 10], y = m / CELLS + below(seed, 5) - 2, x = m % CELLS + below(seed, 5) - 2; /* (nobody points that exactly) */
            i = y >= 0 && y < CELLS && x >= 0 && x < CELLS && main_one[y * CELLS + x] ? y * CELLS + x : m;
        }
        clicks[2 * k] = ((float)(i % CELLS) + chance(seed)) / CELLS;
        clicks[2 * k + 1] = ((float)(i / CELLS) + chance(seed)) / CELLS;
    }
    for (int b = 0; b < BOXES; b++)
        for (int side = 0; side < 4; side++) {
            int d = side & 1;
            float off = (float)(high[d] - low[d]) * (b ? 0.08f : 0.02f) * (2 * chance(seed) - 1);
            boxes[4 * b + side] = within(((float)(side < 2 ? low[d] : high[d]) + off) / CELLS);
        }
    free(spots); free(in); free(depth);
    return 1;
}

typedef struct { const canvas *c; const view *v; float *out; const float *in; float size; } region;

static inline float grey_of(float r, float g, float b) { return (1 - CHROMA) * (0.299f * r + 0.587f * g + 0.114f * b); }

static void now_unit(void *what, int y) {
    const region *p = what;
    const canvas *c = p->c;
    part f = p->v->from;
    size_t n = (size_t)c->h * c->w, m = (size_t)f.h * f.w, at = (size_t)(f.top + y) * c->w + f.left, to = (size_t)y * f.w;
    for (int x = 0; x < f.w; x++, at++, to++) {
        float r = tanhf(c->raw[at]), g = tanhf(c->raw[n + at]), b = tanhf(c->raw[2 * n + at]), grey = grey_of(r, g, b), top = c->room[at];
        c->was[to] = c->photo[at]; c->was[m + to] = c->photo[n + at]; c->was[2 * m + to] = c->photo[2 * n + at];
        c->now[to] = within(c->photo[at] + (grey + CHROMA * r) * top);
        c->now[m + to] = within(c->photo[n + at] + (grey + CHROMA * g) * top);
        c->now[2 * m + to] = within(c->photo[2 * n + at] + (grey + CHROMA * b) * top);
    }
}

static void add_way_unit(void *what, int y) {
    const region *p = what;
    const canvas *c = p->c;
    part f = p->v->from;
    size_t n = (size_t)c->h * c->w, m = (size_t)f.h * f.w, at = (size_t)(f.top + y) * c->w + f.left, from = (size_t)y * f.w;
    for (int k = 0; k < 3; k++) {
        float *to = c->pull + k * n + at;
        const float *v = p->in + k * m + from;
        for (int x = 0; x < f.w; x++) to[x] += v[x] * p->size;
    }
    float *votes = c->votes + at;
    if (p->v->moved) for (int x = 0; x < f.w; x++) votes[x] += c->touched[from + x];
    else for (int x = 0; x < f.w; x++) votes[x] += 1;
}

/* numbers of ours as an AI wants them */
static int hand(spot *s, OrtValue **to, void *v, size_t size, int whole, const int64_t *shape, size_t sides) {
    size_t n = size;
    for (size_t i = 0; i < sides; i++) n *= (size_t)shape[i];
    return !bad(s, s->ort->CreateTensorWithDataAsOrtValue(s->info, v, n, shape, sides, whole ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, to));
}

/* where it saw people: from now on the pieces lie there, and that is who the AIs are asked for */
static int people_found(spot *s, canvas *c, OrtValue *found) {
    const OrtApi *ort = s->ort;
    OrtTensorTypeAndShapeInfo *about = NULL;
    float *score = NULL;
    size_t d = 0;
    int64_t sides[4] = {0};
    int fine = !bad(s, ort->GetTensorMutableData(found, (void **)&score)) && !bad(s, ort->GetTensorTypeAndShape(found, &about))
        && !bad(s, ort->GetDimensionsCount(about, &d)) && d == 4 && !bad(s, ort->GetDimensions(about, sides, 4));
    if (about) ort->ReleaseTensorTypeAndShapeInfo(about);
    if (!fine || sides[2] < 1 || sides[3] < 1 || sides[2] > 256 || sides[3] > 256) return 0;
    int n = 0, all = (int)(sides[2] * sides[3]);
    for (int i = 0; i < all; i++) n += score[i] > 0;
    if (100 * n < all) return 0; /* next to nobody */
    c->gh = (int)sides[2]; c->gw = (int)sides[3]; c->all = n;
    for (int i = 0; i < all; i++) { c->who[i] = score[i] > 0; c->sure[i] = score[i]; }
    return 1;
}

/* One AI looks at one view of the photo; what it says is added to the pull, every look equally loud. guide: it is only asked
 * where the people are. Returns one of spot.h's numbers. */
static int one_look(spot *s, team *t, canvas *c, const eye *e, const view *v, int guide, uint64_t *seed) {
    const OrtApi *ort = s->ort;
    ways by;
    int answer = SPOT_NO_MEMORY, given = 0;
    OrtValue *in[6] = {NULL}, *out[1] = {NULL};
    if (v->sent && room_for_sent(v) > c->room_sent) {
        free(c->sent);
        c->room_sent = room_for_sent(v);
        c->sent = malloc(sizeof(float) * c->room_sent);
        if (!c->sent) { c->room_sent = 0; return SPOT_NO_MEMORY; }
    }
    if (!make_ways(&by, v)) goto out;
    size_t looked = v->moved ? 3 * (size_t)v->piece.h * v->piece.w : 0;
    if (2 * looked > c->room_moved) {
        free(c->moved);
        c->room_moved = 2 * looked;
        c->moved = malloc(sizeof(float) * c->room_moved);
        if (!c->moved) { c->room_moved = 0; goto out; }
    }
    region p = {.c = c, .v = v};
    each(t, now_unit, &p, v->from.h);
    const float *with = c->now, *without = c->was;
    if (v->moved) {
        moving a = {v, c->now, c->moved}, b = {v, c->was, c->moved + looked};
        each(t, move_unit, &a, v->piece.h);
        each(t, move_unit, &b, v->piece.h);
        with = c->moved; without = c->moved + looked;
    }
    if (e->clean || guide) show(t, c, v, &by, without, e->side, c->before);
    if (!guide) show(t, c, v, &by, with, e->side, c->seen);
    float *you = c->asked, *clicks = you + 2 * PLACES, *boxes = clicks + 2 * CLICKS;
    if (e->outline) {
        int people = outline(c, v, e->side, you, you + PLACES);
        if (e->asked && !questions(you, people, seed, clicks, boxes)) goto out;
    }
    const int64_t square[4] = {1, 3, e->side, e->side}, cells[4] = {1, 2, CELLS, CELLS}, points[2] = {CLICKS, 2}, corners[2] = {BOXES, 4}, two = 2;
    int64_t place[2] = {v->at[0], v->at[1]};
    const char *names[6], *wanted = guide ? "found" : "way";
    answer = SPOT_BROKEN;
    names[given] = "noised";
    if (!hand(s, &in[given++], guide ? c->before : c->seen, sizeof(float), 0, square, 4)) goto out;
    names[given] = "clean";
    if (e->clean && !hand(s, &in[given++], c->before, sizeof(float), 0, square, 4)) goto out;
    names[given] = "at";
    if (e->places && !hand(s, &in[given++], place, sizeof(int64_t), 1, &two, 1)) goto out;
    names[given] = "who";
    if (e->outline && !hand(s, &in[given++], you, sizeof(float), 0, cells, 4)) goto out;
    names[given] = "clicks";
    if (e->asked && !hand(s, &in[given++], clicks, sizeof(float), 0, points, 2)) goto out;
    if (given < 6) names[given] = "boxes";
    if (e->asked && !hand(s, &in[given++], boxes, sizeof(float), 0, corners, 2)) goto out;
    if (bad(s, ort->Run(e->net, NULL, names, (const OrtValue *const *)in, (size_t)given, &wanted, 1, out))) goto out;
    if (guide) { (void)people_found(s, c, out[0]); answer = SPOT_FINE; goto out; }
    float *way = NULL;
    if (bad(s, ort->GetTensorMutableData(out[0], (void **)&way))) goto out;
    size_t m = 3 * (size_t)v->from.h * v->from.w, told = m;
    if (v->moved) {
        trace_back(t, c, v, &by, way, e->side, c->moved);
        move_back(v, c->moved, c->was, c->touched);
        told = 0;
        for (size_t i = 0; i < m / 3; i++) told += c->touched[i];
        told *= 3;
    } else trace_back(t, c, v, &by, way, e->side, c->was);
    double sum = 0;
    for (size_t i = 0; i < m; i++) sum += fabsf(c->was[i]);
    if (isfinite(sum) && sum > 0) {
        p.in = c->was; p.size = (float)((double)told / sum);
        each(t, add_way_unit, &p, v->from.h);
    }
    answer = SPOT_FINE;
out:
    if (answer == SPOT_BROKEN && spot_short_of_memory(s)) answer = SPOT_NO_MEMORY;
    for (int i = 0; i < given; i++) if (in[i]) ort->ReleaseValue(in[i]);
    if (out[0]) ort->ReleaseValue(out[0]);
    drop_ways(&by);
    return answer;
}

/* ---- one step of the noise ---- */

typedef struct { canvas *c; const float *k; int reach; float *mid; double *sum; float call, first, second, step, root; } stride_;

static inline int mirrored_at(int i, int n) { i = i < 0 ? -i : i; return i >= n ? 2 * n - 2 - i : i; }

/* the average of the looks that saw a pixel, smoothed along the row */
static void smooth_across(void *what, int unit) {
    const stride_ *s = what;
    canvas *c = s->c;
    int y = unit % c->h, k = unit / c->h, w = c->w, r = s->reach;
    const float *votes = c->votes + (size_t)y * w;
    float *v = c->pull + ((size_t)k * c->h + y) * w, *to = s->mid + ((size_t)k * c->h + y) * w;
    for (int x = 0; x < w; x++) v[x] = votes[x] > 1 ? v[x] / votes[x] : v[x];
    for (int x = 0; x < w; x++) {
        float sum = 0;
        if (x >= r && x + r < w) for (int i = -r; i <= r; i++) sum += s->k[i + r] * v[x + i];
        else for (int i = -r; i <= r; i++) sum += s->k[i + r] * v[mirrored_at(x + i, w)];
        to[x] = sum;
    }
}
static void smooth_along(void *what, int unit) {
    const stride_ *s = what;
    canvas *c = s->c;
    int y = unit % c->h, k = unit / c->h, w = c->w, r = s->reach;
    float *to = c->pull + ((size_t)k * c->h + y) * w;
    memset(to, 0, sizeof(float) * (size_t)w);
    for (int i = -r; i <= r; i++) {
        const float *v = s->mid + ((size_t)k * c->h + mirrored_at(y + i, c->h)) * w, f = s->k[i + r];
        for (int x = 0; x < w; x++) to[x] += f * v[x];
    }
}

/* from "this pixel should go there" to "this number should go there": through the allowance, the share of colour, and the limits */
static void inward_unit(void *what, int y) {
    const stride_ *s = what;
    canvas *c = s->c;
    size_t n = (size_t)c->h * c->w, at = (size_t)y * c->w;
    static const float share[3] = {0.299f, 0.587f, 0.114f};
    double sum = 0;
    for (int x = 0; x < c->w; x++, at++) {
        float r = c->pull[at], g = c->pull[n + at], b = c->pull[2 * n + at];
        if (r == 0 && g == 0 && b == 0) continue;
        float grey = (r + g + b) * (1 - CHROMA), way[3] = {r, g, b};
        for (int k = 0; k < 3; k++) {
            float held = tanhf(c->raw[k * n + at]), slope = 1 - held * held, d = (CHROMA * way[k] + share[k] * grey) * c->room[at];
            if (d * held > 0 && slope < OPEN) slope = OPEN;
            d *= slope;
            c->pull[k * n + at] = d;
            sum += fabsf(d);
        }
    }
    s->sum[y] = sum;
}

static void adam_unit(void *what, int unit) {
    const stride_ *s = what;
    canvas *c = s->c;
    size_t from = (size_t)unit * c->w;
    float *raw = c->raw + from, *m = c->m + from, *v = c->v + from, *g = c->pull + from;
    for (int x = 0; x < c->w; x++) {
        float past = raw[x] > FAR ? raw[x] - FAR : raw[x] < -FAR ? raw[x] + FAR : 0, d = g[x] + s->call * past;
        float a = s->first * m[x] + (1 - s->first) * d;
        a = fabsf(a) < 1e-25f ? 0 : a; /* (numbers next to nothing are slow to work with) */
        m[x] = a;
        v[x] = s->second * v[x] + (1 - s->second) * d * d + 1e-30f;
        raw[x] -= s->step * a / (sqrtf(v[x]) * s->root + 1e-8f);
        g[x] = 0;
    }
}

static int step_on(team *t, canvas *c, const spot_recipe *how, int step, int steps) {
    size_t n = (size_t)c->h * c->w;
    float k[2 * MOST_BLUR + 1], all = 0, sigma = how->blur;
    int reach = sigma > 0.05f ? at_most((int)ceilf(3 * sigma), at_most(MOST_BLUR, at_most(c->h, c->w) - 1)) : 0;
    for (int i = -reach; i <= reach; i++) all += k[i + reach] = reach ? expf(-(float)(i * i) / (2 * sigma * sigma)) : 1;
    for (int i = 0; i <= 2 * reach; i++) k[i] /= all;
    double *sum = calloc((size_t)c->h, sizeof(double)), total = 0;
    if (!sum) return 0;
    const float second = 0.95f, rate = how->rate * (1 - (1 - how->slow) * (float)step / (float)steps);
    stride_ s = {.c = c, .k = k, .reach = reach, .mid = c->mid, .sum = sum, .first = how->keep, .second = second};
    each(t, smooth_across, &s, 3 * c->h);
    each(t, smooth_along, &s, 3 * c->h);
    each(t, inward_unit, &s, c->h);
    for (int y = 0; y < c->h; y++) total += sum[y];
    s.call = (float)(total / (3.0 * (double)n));
    s.step = rate / (1 - powf(how->keep, (float)(step + 1)));
    s.root = 1 / sqrtf(1 - powf(second, (float)(step + 1)));
    each(t, adam_unit, &s, 3 * c->h);
    memset(c->votes, 0, sizeof(float) * n);
    free(sum);
    return 1;
}

/* ---- the photo itself: smaller for the work, and its noise back at its own size ---- */

typedef struct { uint8_t *rgba; size_t stride; int H, W, h, w; taps across, down, across1, down1; float *half, *photo, *room, *noise, more; } picture;

static float squeezed(float v) { v = floorf(v + 0.5f); return v < 0 ? 0 : v > 255 ? 255 : v; }

static void narrow_unit(void *what, int y) {
    picture *p = what;
    const uint8_t *row = p->rgba + p->stride * (size_t)y;
    float *to = p->half + (size_t)y * p->w * 3;
    for (int x = 0; x < p->w; x++) {
        float r = 0, g = 0, b = 0;
        const float *w = p->across.w + (size_t)x * p->across.most;
        const uint8_t *px = row + (size_t)p->across.from[x] * 4;
        for (int k = 0; k < p->across.count[x]; k++, px += 4) { r += w[k] * px[0]; g += w[k] * px[1]; b += w[k] * px[2]; }
        to[x] = squeezed(r); to[p->w + x] = squeezed(g); to[2 * p->w + x] = squeezed(b);
    }
}

static void lower_unit(void *what, int unit) {
    picture *p = what;
    int y = unit % p->h, c = unit / p->h, w = p->w;
    float *to = p->photo + ((size_t)c * p->h + y) * w;
    memset(to, 0, sizeof(float) * (size_t)w);
    for (int k = 0; k < p->down.count[y]; k++) {
        const float *from = p->half + ((size_t)(p->down.from[y] + k) * 3 + c) * w, f = p->down.w[(size_t)y * p->down.most + k];
        for (int x = 0; x < w; x++) to[x] += f * from[x];
    }
    for (int x = 0; x < w; x++) to[x] = squeezed(to[x]) * (1.0f / 255.0f);
}

typedef struct { const float *in; float *out, *mid; int h, w, reach; const float *k; } smooth;

static void across_unit(void *what, int y) {
    const smooth *s = what;
    const float *in = s->in + (size_t)y * s->w;
    float *out = s->mid + (size_t)y * s->w;
    for (int x = 0; x < s->w; x++) {
        float v = 0;
        if (x >= s->reach && x + s->reach < s->w) for (int k = -s->reach; k <= s->reach; k++) v += s->k[k + s->reach] * in[x + k];
        else for (int k = -s->reach; k <= s->reach; k++) v += s->k[k + s->reach] * in[mirrored_at(x + k, s->w)];
        out[x] = v;
    }
}
static void along_unit(void *what, int y) {
    const smooth *s = what;
    float *out = s->out + (size_t)y * s->w;
    memset(out, 0, sizeof(float) * (size_t)s->w);
    for (int k = -s->reach; k <= s->reach; k++) {
        const float *in = s->mid + (size_t)mirrored_at(y + k, s->h) * s->w, f = s->k[k + s->reach];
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
        grey[i] = 0.299f * p->photo[i] + 0.587f * p->photo[n + i] + 0.114f * p->photo[2 * n + i];
        square[i] = grey[i] * grey[i];
    }
    blur(t, grey, mid, mean, p->h, p->w, flat, 4);
    blur(t, square, mid, square, p->h, p->w, flat, 4);
    for (size_t i = 0; i < n; i++) {
        float spread = square[i] - mean[i] * mean[i], busy = spread > 0 ? sqrtf(spread) / 0.08f : 0;
        grey[i] = busy < 1 ? busy : 1;
    }
    blur(t, grey, mid, p->room, p->h, p->w, bell, 8);
    for (size_t i = 0; i < n; i++) p->room[i] = (LOW / 255.0f + (HIGH - LOW) / 255.0f * within(p->room[i])) * p->more;
    free(grey);
    return 1;
}

/* one row of the big photo: the noise and its allowance are enlarged, and the noise is added */
static void add_unit(void *what, int y) {
    picture *p = what;
    float n[4 * CANVAS], *r = n + 3 * CANVAS;
    int w = p->w;
    memset(n, 0, sizeof n);
    for (int k = 0; k < p->down.count[y]; k++) {
        float f = p->down.w[(size_t)y * p->down.most + k];
        for (int c = 0; c < 3; c++) {
            const float *from = p->noise + ((size_t)c * p->h + p->down.from[y] + k) * w;
            float *to = n + c * CANVAS;
            for (int x = 0; x < w; x++) to[x] += f * from[x];
        }
    }
    for (int k = 0; k < p->down1.count[y]; k++) {
        const float *from = p->room + (size_t)(p->down1.from[y] + k) * w, f = p->down1.w[(size_t)y * p->down1.most + k];
        for (int x = 0; x < w; x++) r[x] += f * from[x];
    }
    uint8_t *row = p->rgba + p->stride * (size_t)y;
    for (int x = 0; x < p->W; x++) {
        float v[3] = {0, 0, 0}, top = 0;
        const float *f = p->across.w + (size_t)x * p->across.most, *from = n + p->across.from[x];
        for (int k = 0; k < p->across.count[x]; k++) { v[0] += f[k] * from[k]; v[1] += f[k] * from[CANVAS + k]; v[2] += f[k] * from[2 * CANVAS + k]; }
        f = p->across1.w + (size_t)x * p->across1.most;
        for (int k = 0; k < p->across1.count[x]; k++) top += f[k] * r[p->across1.from[x] + k];
        for (int c = 0; c < 3; c++) {
            float a = v[c] > top ? top : v[c] < -top ? -top : v[c], s = rintf((float)row[x * 4 + c] + a * 255.0f);
            row[x * 4 + c] = (uint8_t)(s < 0 ? 0 : s > 255 ? 255 : s);
        }
    }
}

static void noise_unit(void *what, int y) {
    canvas *c = what;
    size_t n = (size_t)c->h * c->w, at = (size_t)y * c->w;
    for (int x = 0; x < c->w; x++, at++) {
        float r = tanhf(c->raw[at]), g = tanhf(c->raw[n + at]), b = tanhf(c->raw[2 * n + at]), grey = grey_of(r, g, b), top = c->room[at];
        c->pull[at] = (grey + CHROMA * r) * top; c->pull[n + at] = (grey + CHROMA * g) * top; c->pull[2 * n + at] = (grey + CHROMA * b) * top;
    }
}

int spot_paint(spot *s, uint8_t *rgba, int width, int height, size_t stride, float more, uint64_t seed, const spot_recipe *how, spot_told told, void *who) {
    if (!s || !s->count || !rgba || width < 1 || height < 1 || stride < (size_t)width * 4 || !(more > 0) || more > 4) return SPOT_BAD_PHOTO;
    double scale = (double)CANVAS / (width > height ? width : height);
    picture d = {.rgba = rgba, .stride = stride, .H = height, .W = width, .more = more};
    d.w = (int)lrint(width * scale); d.h = (int)lrint(height * scale);
    if (d.w < 64 || d.h < 64) return SPOT_BAD_PHOTO; /* a thread, not a photo */
    int answer = SPOT_NO_MEMORY, largest = 0;
    for (int i = 0; i < s->count; i++) largest = at_least(largest, s->eyes[i].side);
    size_t n = (size_t)d.h * d.w, square = 3 * (size_t)largest * largest;
    team t;
    gather(&t, s->threads);
    canvas c = {.h = d.h, .w = d.w, .gh = GRID, .gw = GRID, .all = GRID * GRID};
    c.photo = d.photo = malloc(n * 3 * sizeof(float)); c.room = d.room = malloc(n * sizeof(float));
    c.raw = malloc(n * 3 * sizeof(float)); c.m = calloc(n * 3, sizeof(float)); c.v = calloc(n * 3, sizeof(float));
    c.pull = calloc(n * 3, sizeof(float)); c.votes = calloc(n, sizeof(float));
    c.now = malloc(n * 3 * sizeof(float)); c.was = malloc(n * 3 * sizeof(float));
    c.mid = malloc((SCRATCH + square) * sizeof(float));
    c.seen = malloc(square * sizeof(float)); c.before = malloc(square * sizeof(float));
    c.who = malloc(256 * 256); c.sure = malloc(256 * 256 * sizeof(float)); c.touched = malloc(n);
    c.asked = malloc((2 * PLACES + 2 * CLICKS + 4 * BOXES) * sizeof(float));
    d.half = malloc((size_t)height * d.w * 3 * sizeof(float));
    if (!c.photo || !c.room || !c.raw || !c.m || !c.v || !c.pull || !c.votes || !c.now || !c.was || !c.mid || !c.seen || !c.before || !c.who || !c.sure || !c.asked || !c.touched || !d.half
        || !make_taps(&d.across, width, d.w, 1, 0) || !make_taps(&d.down, height, d.h, 1, 0)) goto out;
    for (int i = 0; i < GRID * GRID; i++) c.who[i] = 1, c.sure[i] = 1;
    each(&t, narrow_unit, &d, height);
    each(&t, lower_unit, &d, 3 * d.h);
    free(d.half); d.half = NULL;
    drop_taps(&d.across); drop_taps(&d.down);
    if (!allow(&t, &d)) goto out;
    for (size_t i = 0; i < 3 * n; i += 2) { /* a normal spread of 0.1 (Box and Muller's way) */
        float far = 0.1f * sqrtf(-2.0f * logf(1.0f - chance(&seed))), turn = 6.2831853f * chance(&seed);
        c.raw[i] = far * cosf(turn);
        if (i + 1 < 3 * n) c.raw[i + 1] = far * sinf(turn);
    }
    if (s->eyes[0].finds) {
        view v = {.from = {0, 0, c.h, c.w}, .h = s->eyes[0].side, .w = s->eyes[0].side};
        answer = one_look(s, &t, &c, &s->eyes[0], &v, 1, &seed);
        if (answer != SPOT_FINE) goto out;
        if (told && told(who, 0, how->looks)) { answer = SPOT_STOPPED; goto out; }
    }
    /* the AIs that take turns making noise: not the guide, nor one that can only say where people are. A round is every
       cut-out AI `rare` times over, then every finder of people once */
    int painters[MOST_EYES], painting = 0, finders[MOST_EYES], finding = 0;
    for (int i = how->guide && s->count > 1; i < s->count; i++)
        if (s->eyes[i].paints) {
            if (s->eyes[i].finds) finders[finding++] = i;
            else painters[painting++] = i;
        }
    if (!painting && !finding) { snprintf(s->why, sizeof s->why, "no AI here makes noise"); answer = SPOT_BROKEN; goto out; }
    int cutting = painting * at_least(how->rare, 1), lap = cutting + finding;
    float wide = how->fit ? how->wide * larger_than_a_piece(&c) : how->wide;
    int together = at_most(how->together, how->looks), steps = how->looks / together;
    for (int step = 0; step < steps; step++) {
        for (int k = 0; k < together; k++) {
            int look = step * together + k;
            int turn = look % lap;
            const eye *e = &s->eyes[turn < cutting ? painters[turn % painting] : finders[turn - cutting]];
            view v = another_view(&c, e, how->plain, wide, how->moves, &seed);
            answer = one_look(s, &t, &c, e, &v, 0, &seed);
            if (answer != SPOT_FINE) goto out;
            if (told && told(who, look + 1, steps * together)) { answer = SPOT_STOPPED; goto out; }
        }
        if (!step_on(&t, &c, how, step, steps)) { answer = SPOT_NO_MEMORY; goto out; }
    }
    each(&t, noise_unit, &c, c.h);
    d.noise = c.pull;
    answer = SPOT_NO_MEMORY;
    if (make_taps(&d.across, d.w, width, 1, 0) && make_taps(&d.down, d.h, height, 1, 0) && make_taps(&d.across1, d.w, width, 0, 0) && make_taps(&d.down1, d.h, height, 0, 0)) {
        each(&t, add_unit, &d, height);
        answer = SPOT_FINE;
    }
out:
    send_home(&t);
    free(c.photo); free(c.room); free(c.raw); free(c.m); free(c.v); free(c.pull); free(c.votes); free(c.now); free(c.was);
    free(c.mid); free(c.seen); free(c.before); free(c.who); free(c.sure); free(c.asked); free(c.sent); free(c.moved); free(c.touched); free(d.half);
    drop_taps(&d.across); drop_taps(&d.down); drop_taps(&d.across1); drop_taps(&d.down1);
    return answer;
}

#ifdef SPOT_TEST
/* For the tests: one view (by the seed) of a picture and the way back through it, without any AI, and what one would be asked.
 * photo, seen, back, way: 3 x h x w, 3 x side x side, 3 x h x w, 3 x side x side. people: a map of GRID x GRID, above 0 where
 * somebody is; asked: 2 x CELLS x CELLS, the clicks, the boxes. Returns 1 when an app was on the way. */
int spot_try_view(const float *photo, int h, int w, int side, int kind, float plain, float wide, uint64_t seed, float *seen, const float *way, float *back, int *about, float *people, float *asked) {
    team t;
    gather(&t, 3);
    size_t n = (size_t)h * w;
    uint8_t who[GRID * GRID];
    eye e = {.side = side, .kind = kind};
    canvas c = {.h = h, .w = w, .gh = GRID, .gw = GRID, .who = who, .sure = people};
    for (int i = 0; i < GRID * GRID; i++) c.all += who[i] = people[i] > 0;
    c.mid = malloc((SCRATCH + 3 * (size_t)side * side) * sizeof(float));
    view v = another_view(&c, &e, plain, wide, 1, &seed);
    if (!questions(asked, outline(&c, &v, side, asked, asked + PLACES), &seed, asked + 2 * PLACES, asked + 2 * PLACES + 2 * CLICKS)) return -1;
    c.room_sent = v.sent ? room_for_sent(&v) : 0;
    c.sent = malloc(sizeof(float) * (c.room_sent + 1));
    size_t m = (size_t)v.from.h * v.from.w;
    float *in = malloc(3 * m * sizeof(float)), *out = malloc(3 * m * sizeof(float));
    for (int k = 0; k < 3; k++)
        for (int y = 0; y < v.from.h; y++) memcpy(in + (k * m) + (size_t)y * v.from.w, photo + k * n + (size_t)(v.from.top + y) * w + v.from.left, sizeof(float) * (size_t)v.from.w);
    ways by;
    make_ways(&by, &v);
    if (v.moved) {
        size_t looked = 3 * (size_t)v.piece.h * v.piece.w;
        float *piece = malloc(looked * sizeof(float));
        uint8_t *touched = malloc(m);
        moving a = {&v, in, piece};
        each(&t, move_unit, &a, v.piece.h);
        show(&t, &c, &v, &by, piece, side, seen);
        trace_back(&t, &c, &v, &by, way, side, piece);
        move_back(&v, piece, out, touched);
        for (size_t i = 0; i < 3 * m; i++) if (out[i] != 0 && !touched[i % m]) v.sent = -2; /* (every pixel told something is counted) */
        free(piece); free(touched);
    } else {
        show(&t, &c, &v, &by, in, side, seen);
        trace_back(&t, &c, &v, &by, way, side, out);
    }
    memset(back, 0, 3 * n * sizeof(float));
    for (int k = 0; k < 3; k++)
        for (int y = 0; y < v.from.h; y++) memcpy(back + k * n + (size_t)(v.from.top + y) * w + v.from.left, out + (k * m) + (size_t)y * v.from.w, sizeof(float) * (size_t)v.from.w);
    int all[] = {v.from.top, v.from.left, v.from.h, v.from.w, v.h, v.w, v.mirrored, v.sent, v.sh, v.sw, v.dy, v.dx, (int)(v.quality * 1000), (int)v.at[0], (int)v.at[1],
                 v.moved, (int)lrintf(v.angle * 1e6f), (int)v.corner, v.pad[0], v.pad[1], v.pad[2], v.pad[3], (int)lrintf(v.frame[0] * 1e6f), (int)lrintf(v.frame[1] * 1e6f),
                 (int)lrintf(v.frame[2] * 1e6f), v.piece.top, v.piece.left, v.piece.h, v.piece.w};
    memcpy(about, all, sizeof all);
    drop_ways(&by);
    free(in); free(out); free(c.mid); free(c.sent);
    send_home(&t);
    return v.sent; /* (-2: the way back went wrong) */
}
#endif
