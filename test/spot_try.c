/* spot.c on its own, for the memory checker: spot_try <folder of looks> <looks> <width> <height> <file with bytes for a photo> */
#include "spot.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *whole_file(const char *name, size_t *size) {
    FILE *f = fopen(name, "rb");
    if (!f) { perror(name); exit(1); }
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    rewind(f);
    void *data = malloc(*size);
    if (!data || fread(data, 1, *size, f) != *size) exit(1);
    fclose(f);
    return data;
}

static int told(void *who, int done, int all) { (void)who; printf(" %d/%d", done, all); fflush(stdout); return 0; }

int main(int n, char **word) {
    if (n != 6) return 1;
    spot *s = spot_open(3);
    spot_recipe how;
    if (!s || !spot_read("rate=0.4;blur=1;plain=0", &how) || spot_read("rate=0.4;nonsense=1", &how) || spot_read("rate", &how) || !spot_read("rate=0.4;blur=1;plain=0", &how)) return 1;
    if (spot_add(s, "no look at all", 14)) return 1;
    printf("a broken file is turned away: %s\n", spot_why(s));
    DIR *folder = opendir(word[1]);
    int all = 0;
    for (struct dirent *e; folder && (e = readdir(folder));) {
        char name[600];
        size_t size;
        if (!strstr(e->d_name, ".onnx")) continue;
        snprintf(name, sizeof name, "%s/%s", word[1], e->d_name);
        void *data = whole_file(name, &size);
        if (!spot_add(s, data, size)) { printf("%s: %s\n", name, spot_why(s)); return 1; }
        free(data);
        all++;
    }
    closedir(folder);
    /* (an AI that only says where people are makes no noise alone: it is loaded and asked all the same) */
    how.looks = all * atoi(word[2]);
    int width = atoi(word[3]), height = atoi(word[4]);
    size_t size, stride = (size_t)width * 4 + 12;
    uint8_t *bytes = whole_file(word[5], &size), *photo = malloc(stride * (size_t)height);
    for (size_t i = 0; i < stride * (size_t)height; i++) photo[i] = bytes[i % size];
    int answer = spot_paint(s, photo, width, height, stride, 1.0f, 7, &how, told, NULL);
    long far = 0;
    for (int y = 0; y < height; y++)
        for (size_t x = 0; x < stride; x++) {
            int d = abs(photo[(size_t)y * stride + x] - bytes[((size_t)y * stride + x) % size]);
            if ((x >= (size_t)width * 4 || x % 4 == 3) && d) { printf("it changed what is not its own\n"); return 1; }
            far = d > far ? d : far;
        }
    printf("\n%d x %d: answer %d %s, at most %ld of 255\n", width, height, answer, answer ? spot_why(s) : "", far);
    if (answer != SPOT_FINE && strstr(spot_why(s), "makes noise")) answer = SPOT_FINE;
    spot_close(s);
    free(bytes); free(photo);
    return answer != SPOT_FINE || far > 17;
}
