/* The fast painter: adds the protective noise to one photo. See painter.c. */
#ifndef PAINTER_H
#define PAINTER_H

#include <stddef.h>
#include <stdint.h>

typedef struct painter painter;

enum { PAINTER_FINE = 0, PAINTER_BAD_PHOTO = 1, PAINTER_NO_MEMORY = 2 };

/* The network from the bytes of painter.bin (engine/tests/painter_export.py makes it). NULL: damaged, or no memory. */
painter *painter_open(const uint8_t *data, size_t size);
void painter_close(painter *p);

/* Changes the photo where it lies: four bytes a pixel (red, green, blue, one left alone), `stride` bytes a row.
 * `more` is the strength, 1 = as taught. `seed` decides where the fake patches lie: another secret one for every photo.
 * Returns one of the numbers above; only on PAINTER_FINE is the photo changed. */
int painter_paint(const painter *p, uint8_t *rgba, int width, int height, size_t stride, float more, uint64_t seed, int threads);

#endif
