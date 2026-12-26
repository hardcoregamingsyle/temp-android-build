# Cloak (phone app)
Works on the phone alone. A few small AIs that cut people out of photos (assets/looks) look at a photo again and
again; native/spot.c works out from that the faint noise that confuses them, and a protected copy is saved.
recipe.txt says which AIs, how many looks and how large the steps are. The app has no right to use the internet.

Build, in Git Bash (needs a JDK, the Android SDK with android-35, the NDK, and Python with PyTorch for the AIs):
    mkdir -p app/assets/looks && cp app/recipe.txt app/assets/looks/
    (cd engine && python tests/spot_export.py ../app/assets/looks <the AIs named in recipe.txt, with commas>)
    bash ci/ort_android.sh
    export JAVA_HOME="C:/path/to/jdk" ANDROID_SDK="C:/path/to/Android/Sdk" ANDROID_NDK="C:/path/to/ndk"
    bash app/build.sh
The app file is app/out/cloak.apk. Keep the keys folder: without it you must uninstall before updating.
Install: turn on USB debugging on the phone, plug it in, run  adb install -r app/out/cloak.apk
No cable: copy cloak.apk to the phone, open it, and allow installing from that app.
