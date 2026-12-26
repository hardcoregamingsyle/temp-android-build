#!/usr/bin/env bash
# Builds out/cloak.apk with the Android SDK and NDK tools only. Needs JAVA_HOME, ANDROID_SDK (with
# build-tools 35 or newer) and ANDROID_NDK, and the network in assets/painter.bin
# (engine/tests/painter_export.py writes it).
set -euo pipefail

die() { echo "STOPPED: $*" >&2; exit 1; }
trap 'echo "STOPPED: a build step failed (see the lines above)." >&2' ERR

[ -n "${JAVA_HOME:-}" ] || die "Set JAVA_HOME to your Java (JDK) folder first."
[ -n "${ANDROID_SDK:-}" ] || die "Set ANDROID_SDK to your Android SDK folder first."
[ -n "${ANDROID_NDK:-}" ] || die "Set ANDROID_NDK to your Android NDK folder first."

unix() { if command -v cygpath >/dev/null 2>&1; then cygpath -u "$1"; else printf '%s\n' "$1"; fi; }
win() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s\n' "$1"; fi; }

JDK="$(unix "$JAVA_HOME")"
SDK="$(unix "$ANDROID_SDK")"
export JAVA_HOME="$(win "$JAVA_HOME")"

# Work inside the app folder with short relative paths, so spaces in folder names do no harm.
cd "$(dirname "$0")"

[ -f assets/painter.bin ] || die "assets/painter.bin is missing: the network that draws the noise."
[ -x "$JDK/bin/javac" ] || [ -f "$JDK/bin/javac.exe" ] || die "No javac found in JAVA_HOME."
[ -d "$SDK/build-tools" ] || die "No build-tools folder in ANDROID_SDK."
VERSION="$(ls -1 "$SDK/build-tools" | sort -V | tail -n 1)"
[ -n "$VERSION" ] || die "The build-tools folder is empty."
BT="$SDK/build-tools/$VERSION"
PLATFORM="$SDK/platforms/android-35/android.jar"
[ -f "$PLATFORM" ] || die "Android 35 is missing (platforms/android-35/android.jar)."
ANDROID_JAR="$(win "$PLATFORM")"

tool() {
    if [ -f "$BT/$1.exe" ]; then printf '%s\n' "$BT/$1.exe"
    elif [ -f "$BT/$1" ]; then printf '%s\n' "$BT/$1"
    else die "$1 is missing from build-tools $VERSION."; fi
}
CC="$(ls "$(unix "$ANDROID_NDK")"/toolchains/llvm/prebuilt/*/bin/clang* | grep -E "/clang(\.exe)?$" | head -n 1)"
[ -n "$CC" ] || die "No C compiler in ANDROID_NDK."
AAPT2="$(tool aapt2)"
ZIPALIGN="$(tool zipalign)"
[ -f "$BT/lib/d8.jar" ] || die "lib/d8.jar is missing from build-tools $VERSION."
[ -f "$BT/lib/apksigner.jar" ] || die "lib/apksigner.jar is missing from build-tools $VERSION."
# d8.bat and apksigner.bat only start these two files with Java; doing that here avoids
# the trouble Windows batch files have with quoted paths.
D8_JAR="$(win "$BT/lib/d8.jar")"
SIGNER_JAR="$(win "$BT/lib/apksigner.jar")"

echo "Using build-tools $VERSION"
rm -rf out
mkdir -p out/lib/arm64-v8a out/lib/armeabi-v7a out/lib/x86_64 out/gen out/classes out/dex keys

if [ ! -f keys/debug.keystore ]; then
    echo "Making a signing key (only the first time)..."
    head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \r\n' > keys/password.txt
    echo >> keys/password.txt
    "$JDK/bin/keytool" -genkeypair -keystore keys/debug.keystore -storetype PKCS12 \
        -storepass:file keys/password.txt -alias cloak -keyalg RSA -keysize 2048 \
        -validity 10000 -dname "CN=Cloak debug"
fi
[ -f keys/password.txt ] || die "keys/password.txt is gone. Delete keys/debug.keystore and build again."

echo "0/5 C"
native() {
    "$CC" --target="$2" -O3 -ffp-contract=fast -fvisibility=hidden -Wall -Wextra -Werror ${3:-} -shared -fPIC \
        -Wl,-soname,libpainter.so -Wl,-z,max-page-size=16384 -Wl,--build-id=none -Wl,--no-undefined -s \
        native/painter.c native/bridge.c -ljnigraphics -lm -o "out/lib/$1/libpainter.so"
}
native arm64-v8a aarch64-linux-android29
native armeabi-v7a armv7a-linux-androideabi29 -mfpu=neon-vfpv4
native x86_64 x86_64-linux-android29

echo "1/5 resources"
"$AAPT2" compile --dir res -o out/res.zip
"$AAPT2" link -o out/unsigned.apk -I "$ANDROID_JAR" --manifest AndroidManifest.xml \
    -A assets --java out/gen out/res.zip

echo "2/5 Java"
"$JDK/bin/javac" -Xlint:-options -encoding UTF-8 -source 8 -target 8 \
    -bootclasspath "$ANDROID_JAR" -d out/classes \
    src/local/cloak/*.java out/gen/local/cloak/R.java

echo "3/5 dex"
"$JDK/bin/jar" cf out/classes.jar -C out/classes .
"$JDK/bin/java" -cp "$D8_JAR" com.android.tools.r8.D8 --min-api 29 --lib "$ANDROID_JAR" \
    --output out/dex out/classes.jar
"$JDK/bin/jar" uf out/unsigned.apk -C out/dex classes.dex
"$JDK/bin/jar" u0f out/unsigned.apk -C out lib  # not squeezed: the phone reads the C code straight from the app file

echo "4/5 align"
"$ZIPALIGN" -f -P 16 4 out/unsigned.apk out/aligned.apk

echo "5/5 sign"
"$JDK/bin/java" -jar "$SIGNER_JAR" sign --ks keys/debug.keystore --ks-key-alias cloak \
    --ks-pass file:keys/password.txt --out out/cloak.apk out/aligned.apk
"$JDK/bin/java" -jar "$SIGNER_JAR" verify out/cloak.apk

echo "Done: $(pwd)/out/cloak.apk"
