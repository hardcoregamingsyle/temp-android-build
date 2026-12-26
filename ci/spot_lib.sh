#!/usr/bin/env bash
# Fetches ONNX Runtime (checked against its published checksum) and builds app/native/spot.c with it into libspot.so.
# OUT=spot_try builds the little program test/spot_try.c instead. SANE: further settings, such as the memory checker.
set -euo pipefail
version="${RUNNER_VERSION:-1.32.0}"
case "$(uname -m)" in
  x86_64) kind=x64; sum=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503; more="-mavx2 -mfma";;
  aarch64) kind=aarch64; sum=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939; more="";;
  *) echo "no runner for this machine"; exit 1;;
esac
if [ ! -d ort ]; then
  curl -sSfL -o ort.tgz "https://github.com/microsoft/onnxruntime/releases/download/v$version/onnxruntime-linux-$kind-$version.tgz"
  echo "$sum  ort.tgz" | sha256sum -c
  mkdir ort && tar -xzf ort.tgz -C ort --strip-components=1 && rm ort.tgz
fi
out="${OUT:-libspot.so}"
if [ "$out" = libspot.so ]; then what="-shared -fPIC"; else what="test/spot_try.c"; fi
# shellcheck disable=SC2086
clang -std=gnu11 -O3 $more -ffp-contract=fast -fno-math-errno -Wall -Wextra -Werror ${SANE:-} "$@" -I ort/include -I app/native \
  app/native/spot.c $what -L ort/lib -lonnxruntime -lm -lpthread -Wl,-rpath,"$PWD/ort/lib" -o "$out"
ls -l "$out"
