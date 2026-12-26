#!/usr/bin/env bash
# Fetches ONNX Runtime for Android (MIT licence, by Microsoft, from Maven Central) into app/ort.
set -euo pipefail
version="${RUNNER_VERSION:-1.32.0}"
sha1=e66a7eab2d1ce3118eb0cfb75ef190c2f4a83024 # as published next to the file
cd "$(dirname "$0")/../app"
curl -sSfL -o ort.aar "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$version/onnxruntime-android-$version.aar"
echo "$sha1  ort.aar" | sha1sum -c
sha256sum ort.aar
rm -rf ort && mkdir ort && unzip -q ort.aar 'headers/*' 'jni/*' -d ort && rm ort.aar
ls -l ort/jni/*/libonnxruntime.so
