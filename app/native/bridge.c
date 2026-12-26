/* The way from the app's Java (Painter.java) to painter.c. */
#include "painter.h"

#include <android/bitmap.h>
#include <jni.h>
#include <unistd.h>

JNIEXPORT jlong JNICALL Java_local_cloak_Painter_open(JNIEnv *env, jclass type, jbyteArray file) {
    (void)type;
    jsize size = (*env)->GetArrayLength(env, file);
    jbyte *bytes = (*env)->GetByteArrayElements(env, file, NULL);
    if (!bytes) return 0;
    painter *p = painter_open((const uint8_t *)bytes, (size_t)size);
    (*env)->ReleaseByteArrayElements(env, file, bytes, JNI_ABORT);
    return (jlong)(intptr_t)p;
}

JNIEXPORT void JNICALL Java_local_cloak_Painter_close(JNIEnv *env, jclass type, jlong p) {
    (void)env; (void)type;
    painter_close((painter *)(intptr_t)p);
}

JNIEXPORT jint JNICALL Java_local_cloak_Painter_paint(JNIEnv *env, jclass type, jlong p, jobject bitmap, jfloat more, jlong seed) {
    AndroidBitmapInfo about;
    void *pixels = NULL;
    (void)type;
    if (!p || AndroidBitmap_getInfo(env, bitmap, &about) != ANDROID_BITMAP_RESULT_SUCCESS || about.format != ANDROID_BITMAP_FORMAT_RGBA_8888) return PAINTER_BAD_PHOTO;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || !pixels) return PAINTER_NO_MEMORY;
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    int answer = painter_paint((const painter *)(intptr_t)p, pixels, (int)about.width, (int)about.height, about.stride, more, (uint64_t)seed, cores < 1 ? 1 : (int)cores);
    AndroidBitmap_unlockPixels(env, bitmap);
    return answer;
}
