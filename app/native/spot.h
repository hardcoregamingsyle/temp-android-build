/* Works out the protective noise for one photo, on the phone itself. See spot.c. */
#ifndef SPOT_H
#define SPOT_H

#include <stddef.h>
#include <stdint.h>

typedef struct spot spot;

enum { SPOT_FINE = 0, SPOT_BAD_PHOTO = 1, SPOT_NO_MEMORY = 2, SPOT_BROKEN = 3, SPOT_STOPPED = 4 };

/* What the words of a recipe mean ("looks=96;rate=0.4;..."); a word that is not there keeps the value given here. */
typedef struct {
    int looks;      /* 96: how many looks, all AIs together */
    int together;   /* 1: so many looks are taken before the noise goes a step */
    float rate;     /* 0.4: how far a step goes at first */
    float slow;     /* 0.3: and what is left of that at the end */
    float keep;     /* 0.8: how much of the last steps' direction is kept */
    float plain;    /* 0.2: the share of looks at the photo as it is; the others see it cropped, made smaller, saved again */
    float blur;     /* 1: the direction is smoothed so far, in pixels */
    float wide;     /* 0: the share of looks at which an AI that reads pieces is shown all of it at half the size instead */
    int guide;      /* 0; 1: the first AI only says where people are, and no look is spent on it */
    int fit;        /* 0; 1: wide counts only for people who are larger than a piece (half of the longer side), more the larger they are */
    int moves;      /* 1: of the looks at an edited photo some are turned a little or framed, as apps and screenshots do */
    int rare;       /* 1: the cut-out AIs take so many turns for each turn of a finder that takes turns (1: all alike) */
} spot_recipe;

/* Nothing learned here: the AIs come one by one, as the bytes of their files. */
spot *spot_open(int threads);
/* One AI: the bytes of a file of engine/tests/spot_export.py. Those that find people by themselves come first. 0: it cannot be read (spot_why). */
int spot_add(spot *s, const void *data, size_t size);
/* What went wrong last, in the words of ONNX Runtime. */
const char *spot_why(const spot *s);
/* Was it too little memory? */
int spot_short_of_memory(const spot *s);
void spot_close(spot *s);

/* Reads a recipe; 0: a word it does not know. (asked, scraps, drown: what the AIs are asked is part of their files. small:
 * which of them the app leaves out on a phone with little memory.) */
int spot_read(const char *words, spot_recipe *how);

/* Told after every look: so many of so many are done. Another answer than 0 stops the work, and the photo stays as it was. */
typedef int (*spot_told)(void *who, int done, int all);

/* Changes the photo where it lies: four bytes a pixel (red, green, blue, one left alone), `stride` bytes a row.
 * `more` is the strength, 1 = as tested. `seed` decides what the looks see: another secret one for every photo.
 * Returns one of the numbers above; only on SPOT_FINE is the photo changed. */
int spot_paint(spot *s, uint8_t *rgba, int width, int height, size_t stride, float more, uint64_t seed, const spot_recipe *how, spot_told told, void *who);

#endif
