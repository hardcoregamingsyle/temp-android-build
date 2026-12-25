# Cloak (phone app)
Build, in Git Bash, inside this folder (needs a JDK and the Android SDK with android-35):
    export JAVA_HOME="C:/path/to/jdk" ANDROID_SDK="C:/path/to/Android/Sdk"
    bash build.sh
The app file is out/cloak.apk. Keep the keys folder: without it you must uninstall before updating.
Install: turn on USB debugging on the phone, plug it in, run  adb install -r out/cloak.apk
No cable: copy out/cloak.apk to the phone, open it, and allow installing from that app.
Then start the helper on the laptop, open Cloak and type the address and code it shows.
