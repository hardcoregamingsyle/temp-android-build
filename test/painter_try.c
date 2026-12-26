/* Runs the phone's painter over photos of many sizes, to be built with the compiler's memory and thread checks on:
 *     clang -g -O1 -fsanitize=address,undefined -Iapp/native test/painter_try.c app/native/painter.c -lm -o try && ./try painter.bin
 */
#include "painter.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int count, char **words) {
    FILE *f = count > 1 ? fopen(words[1], "rb") : NULL;
    if (!f) return 2;
    fseek(f, 0, SEEK_END);
    size_t size = (size_t)ftell(f);
    rewind(f);
    uint8_t *file = malloc(size);
    if (!file || fread(file, 1, size, f) != size) return 2;
    fclose(f);
    int sizes[][2] = {{1024, 768}, {577, 1024}, {1000, 1333}, {500, 700}, {33, 30}, {9, 9}, {2048, 20}, {3000, 400}, {1, 1}, {4000, 3}};
    for (size_t i = 0; i < sizeof sizes / sizeof *sizes; i++) {
        int w = sizes[i][0], h = sizes[i][1];
        size_t stride = (size_t)w * 4 + i % 3 * 4;
        uint8_t *photo = malloc(stride * (size_t)h); /* exactly as large as it must be: a step outside is noticed */
        for (size_t k = 0; k < stride * (size_t)h; k++) photo[k] = (uint8_t)(k * 7 + k / 97);
        painter *p = painter_open(file, size);
        int said = p ? painter_paint(p, photo, w, h, stride, 0.7f + 0.2f * (float)(i % 4), 0x9e3779b97f4a7c15u * i, 1 + (int)i % 5) : -1;
        printf("%d x %d: %d\n", w, h, said);
        if (said < 0 || said > 1) return 1;
        painter_close(p);
        free(photo);
    }
    for (size_t cut = 0; cut < size; cut += size / 40 + 1) { /* a file cut short anywhere is refused, and nothing is read past its end */
        uint8_t *part = malloc(cut ? cut : 1);
        memcpy(part, file, cut);
        painter *p = painter_open(part, cut);
        if (p) return 1;
        free(part);
    }
    free(file);
    puts("FINE");
    return 0;
}
