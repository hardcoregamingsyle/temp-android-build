"""Why can a phone not give the app a HEIC photo? Tries one, and prints what the phone says about it.

    python test/heic_probe.py <app.apk> <folder for pictures and results>

Uses phone_test.py's own steps (install, put the photo there, pick it), then prints the app's words,
the phone's log around the attempt and the video decoders the phone has (HEIC pictures need HEVC).
"""
import re
import sys
import time

import phone_test as t


def decoders():
    listing = t.sh("cat /system/etc/media_codecs*.xml /vendor/etc/media_codecs*.xml /apex/com.android.media.swcodec/etc/media_codecs.xml 2>/dev/null", check=False)
    return sorted(set(re.findall(r'MediaCodec name="([^"]*(?:hevc|avc)[^"]*)"', listing)))


def main():
    t.WORK.mkdir(parents=True, exist_ok=True)
    api = int(t.sh("getprop ro.build.version.sdk"))
    print(f"Android API {api}; decoders for HEVC/AVC in the phone's lists: {decoders() or 'none'}", flush=True)
    for setting in ("global window_animation_scale 0", "global transition_animation_scale 0", "global animator_duration_scale 0",
                    "global hide_error_dialogs 1"):
        t.sh(f"settings put {setting}", check=False)
    t.sh("svc power stayon true; input keyevent 82; wm dismiss-keyguard", check=False)
    t.check("the app installs", "Success" in t.adb("install", "-r", str(t.APK), timeout=300))
    import pillow_heif

    pillow_heif.register_heif_opener()
    t.scene(3000, 2000, 32).save(t.WORK / "photo.heic", quality=90)
    number = t.put_on_phone("photo.heic", "Pictures")
    print("the gallery's row:", t.sh(f"content query --uri content://media/external/images/media/{number} --projection width:height:mime_type:_size", check=False).strip(), flush=True)
    t.adb("logcat", "-G", "16M", check=False)
    t.adb("logcat", "-c", check=False)
    before = t.gallery()
    t.choose(["photo.heic"], api)
    if api >= 33:
        allow = t.look("^allow$")
        if allow:
            allow.tap()
    new = t.arrived(before, 1, 240)
    t.shot("heic_outcome")
    print("new copies:", new, "| the app's messages:", t.notices(), flush=True)
    print("on the screen:", [n.text for n in t.screen() if n.text and n.package == t.PKG][:8], flush=True)
    log = t.adb("logcat", "-d", "-v", "time", check=False, timeout=120)
    keep = re.compile(r"heif|heic|hevc|ImageDecoder|skia|MediaCodec|CCodec|Codec2|OMX|local\.cloak|cloak|Could not|libc|FATAL|AndroidRuntime", re.I)
    found = [line for line in log.splitlines() if keep.search(line) and "content command" not in line]
    print(f"--- {len(found)} of the phone's log lines since the pick:")
    for line in found[:160]:
        print(line[:400])
    t.check("a HEIC photo comes back", len(new) == 1, new)


if __name__ == "__main__":
    main()
