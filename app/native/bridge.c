/* The way from the app's Java (Painter.java) to spot.c. */
#include "spot.h"

#include <android/asset_manager_jni.h>
#include <android/bitmap.h>
#include <jni.h>
#include <unistd.h>

#define SPOT(number) ((spot *)(intptr_t)(number))

JNIEXPORT jlong JNICALL Java_local_cloak_Painter_open(JNIEnv *env, jclass type) {
    (void)env; (void)type;
    long cores = sysconf(_SC_NPROCESSORS_CONF);
    return (jlong)(intptr_t)spot_open(cores < 1 ? 1 : cores > 64 ? 64 : (int)cores);
}

/* One AI, out of the app's own files; says one of the numbers of spot.h. */
JNIEXPORT jint JNICALL Java_local_cloak_Painter_add(JNIEnv *env, jclass type, jlong s, jobject assets, jstring name) {
    (void)type;
    const char *file = (*env)->GetStringUTFChars(env, name, NULL);
    if (!file) return SPOT_NO_MEMORY;
    AAsset *a = AAssetManager_open(AAssetManager_fromJava(env, assets), file, AASSET_MODE_BUFFER);
    (*env)->ReleaseStringUTFChars(env, name, file);
    if (!a) return SPOT_BROKEN;
    const void *bytes = AAsset_getBuffer(a);
    int said = !bytes ? SPOT_NO_MEMORY : spot_add(SPOT(s), bytes, (size_t)AAsset_getLength64(a)) ? SPOT_FINE
        : spot_short_of_memory(SPOT(s)) ? SPOT_NO_MEMORY : SPOT_BROKEN;
    AAsset_close(a);
    return said;
}

JNIEXPORT void JNICALL Java_local_cloak_Painter_close(JNIEnv *env, jclass type, jlong s) {
    (void)env; (void)type;
    spot_close(SPOT(s));
}

typedef struct { JNIEnv *env; jobject who; jmethodID stop; } listener;

static int told(void *who, int done, int all) {
    const listener *l = who;
    jboolean stop = (*l->env)->CallBooleanMethod(l->env, l->who, l->stop, (jint)done, (jint)all);
    return (*l->env)->ExceptionCheck(l->env) || stop;
}

JNIEXPORT jint JNICALL Java_local_cloak_Painter_paint(JNIEnv *env, jclass type, jlong s, jobject bitmap, jstring words, jfloat more, jlong seed, jobject progress) {
    (void)type;
    AndroidBitmapInfo about;
    spot_recipe how;
    void *pixels = NULL;
    const char *text = (*env)->GetStringUTFChars(env, words, NULL);
    if (!text) return SPOT_NO_MEMORY;
    int known = spot_read(text, &how);
    (*env)->ReleaseStringUTFChars(env, words, text);
    listener l = {env, progress, (*env)->GetMethodID(env, (*env)->GetObjectClass(env, progress), "stop", "(II)Z")};
    if (!known || !l.stop) return SPOT_BROKEN;
    if (AndroidBitmap_getInfo(env, bitmap, &about) != ANDROID_BITMAP_RESULT_SUCCESS || about.format != ANDROID_BITMAP_FORMAT_RGBA_8888) return SPOT_BAD_PHOTO;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || !pixels) return SPOT_NO_MEMORY;
    int answer = spot_paint(SPOT(s), pixels, (int)about.width, (int)about.height, about.stride, more, (uint64_t)seed, &how, told, &l);
    AndroidBitmap_unlockPixels(env, bitmap);
    return answer;
}
