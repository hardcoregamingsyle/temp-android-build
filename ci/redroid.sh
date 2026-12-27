#!/usr/bin/env bash
# Starts Android on this machine's own processor (redroid: Android in a container, no emulated processor), for an ARM
# runner, where the Android emulator cannot run. Afterwards adb talks to it (ANDROID_SERIAL is written for later steps).
set -euo pipefail
uname -srm; nproc; free -g | head -n 2
sudo apt-get -q update > /dev/null
sudo apt-get install -y -q adb > /dev/null
k="$(uname -r)" # Android needs the kernel's "binder" part; some kernels keep it in a package of extra parts, some do not
sudo apt-get install -y -q "linux-modules-extra-$k" > /dev/null 2>&1 || echo "no package of extra parts for kernel $k"
if ! sudo modprobe binder_linux devices=binder,hwbinder,vndbinder && ! grep -qw binder /proc/filesystems; then
  echo "--- this kernel cannot run Android; what it has:"
  find "/lib/modules/$k" -name '*binder*' 2>/dev/null || true
  grep -E "ANDROID|BINDER" "/boot/config-$k" || true
  apt-cache search "linux-modules.*$k" | head -n 5 || true
  exit 1
fi
docker run -d --name phone --privileged -p 127.0.0.1:5555:5555 redroid/redroid:14.0.0_64only-latest \
  androidboot.redroid_width=1080 androidboot.redroid_height=2400 androidboot.redroid_dpi=420 androidboot.redroid_gpu_mode=guest
export ANDROID_SERIAL=127.0.0.1:5555
echo "ANDROID_SERIAL=$ANDROID_SERIAL" >> "$GITHUB_ENV"
for _ in $(seq 1 150); do
  adb connect "$ANDROID_SERIAL" > /dev/null 2>&1 || true
  [ "$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ] && break
  sleep 2
done
adb shell getprop sys.boot_completed | grep -q 1 || { docker logs phone 2>&1 | tail -n 40; adb logcat -d 2>&1 | tail -n 60; exit 1; }
echo "processor: $(adb shell getprop ro.product.cpu.abilist), Android API $(adb shell getprop ro.build.version.sdk)"
sleep 20
