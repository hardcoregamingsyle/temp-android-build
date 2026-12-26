# Cloak (phone app)
Works on the phone alone: photos go through one small network (native/painter.c, assets/painter.bin) and a
protected copy is saved. The app has no right to use the internet.

Build, in Git Bash, inside this folder (needs a JDK, the Android SDK with android-35 and the NDK):
    python ../engine/tests/painter_export.py <painter.pt> assets/painter.bin
    export JAVA_HOME="C:/path/to/jdk" ANDROID_SDK="C:/path/to/Android/Sdk" ANDROID_NDK="C:/path/to/ndk"
    bash build.sh
The app file is out/cloak.apk. Keep the keys folder: without it you must uninstall before updating.
Install: turn on USB debugging on the phone, plug it in, run  adb install -r out/cloak.apk
No cable: copy out/cloak.apk to the phone, open it, and allow installing from that app.
