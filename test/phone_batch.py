"""Protects the exam's photos with the app itself on a virtual phone, for the judges to be asked about afterwards
(painter_exam.py, painters=<name>:given=<out folder>/phone;...). The photos are those painter_exam.py takes with the same
skip= and photos=, made as large as a camera's, as a_person in phone_test.py does. Nothing is photographed on the screen
and no photo leaves the machine.

    python phone_batch.py <apk> <out folder> <exam folder> <skip> <count>
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import phone_test as t  # (it reads the app file and the out folder from the command line; importing it runs nothing)

EXAM, SKIP, COUNT = Path(sys.argv[3]).resolve(), int(sys.argv[4]), int(sys.argv[5])
BATCH = 4  # few enough to be all in sight in the phone's picker


def small(path):
    return np.asarray(Image.open(path).convert("RGB").resize((96, 96), Image.BILINEAR), np.float32)


def messages():
    """The words of the app's own messages (no pictures)."""
    said = t.sh("dumpsys notification --noredact", check=False)
    return " | ".join(re.findall(r"android\.(?:title|text)=String \((.*?)\)\s*$", said, re.M))[:300]


def why_not():
    """What the phone knows about a photo that did not come."""
    print("--- the app's messages:", messages(), flush=True)
    print("--- is the app running:", t.sh(f"pidof {t.PKG}", check=False).strip() or "no", flush=True)
    print("--- why it ended, if it did:", t.sh(f"dumpsys activity exit-info {t.PKG} | head -n 30", check=False), flush=True)
    print(t.sh("logcat -d -v time | grep -iE 'cloak|onnx|libspot|lowmemory|lmkd|am_kill|am_proc_died|FATAL|Killing' | tail -n 60", check=False), flush=True)
    t.open_app()
    time.sleep(3)
    print("--- on the app's screen:", [n.text or n.desc for n in t.screen() if n.package == t.PKG and (n.text or n.desc)], flush=True)


def waited_for(before, count, seconds):
    """Like phone_test.arrived, saying how the app is getting on."""
    end, said, began = time.time() + seconds, "", time.time()
    while True:
        new = [n for n in t.gallery() if n not in before]
        if len(new) >= count or time.time() > end:
            time.sleep(1.5)
            return [n for n in t.gallery() if n not in before]
        now = messages()
        if now != said:
            print(f"   {time.time() - began:4.0f}s {len(new)} of {count} saved; {now}", flush=True)
            said = now
        time.sleep(10)


def main():
    t.WORK.mkdir(parents=True, exist_ok=True)
    done = t.OUT / "phone"
    done.mkdir(parents=True, exist_ok=True)
    t.shot = lambda name: None  # the photos are of people: nothing is photographed on the screen
    names = sorted(n for f in EXAM.glob("kept_*.json") for n in json.loads(f.read_text()))[SKIP : SKIP + COUNT]
    assert len(names) == COUNT, f"only {len(names)} photos there"
    api = int(t.sh("getprop ro.build.version.sdk"))
    folder = "Pictures" if api >= 33 else "Download"
    print(f"virtual phone: Android API {api}", flush=True)
    for setting in ("global window_animation_scale 0", "global transition_animation_scale 0",
                    "global animator_duration_scale 0", "global hide_error_dialogs 1"):
        t.sh(f"settings put {setting}", check=False)
    t.sh("svc power stayon true; settings put system screen_off_timeout 1800000", check=False)
    t.sh("input keyevent 82; wm dismiss-keyguard", check=False)
    assert "Success" in t.adb("install", "-r", str(t.APK), timeout=300), "the app does not install"
    asked, matched, began = False, [], time.time()
    for at in range(0, COUNT, BATCH):
        batch, inputs = names[at : at + BATCH], []
        for name in batch:
            img = Image.open(EXAM / f"{name}.jpg").convert("RGB")
            scale = 4000 / max(img.size)
            img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS).save(t.WORK / f"{name}.jpg", quality=95)
            t.put_on_phone(f"{name}.jpg", folder)
            inputs.append(f"{name}.jpg")
        before = t.gallery()
        t.choose(inputs, api)
        if api >= 33 and not asked:
            t.wait(r"^allow$", seconds=40).tap()  # the question about messages, asked once
            asked = True
        new = waited_for(before, len(batch), len(batch) * t.EACH)
        if len(new) != len(batch):
            why_not()
        assert len(new) == len(batch), f"{len(new)} of {len(batch)} protected"
        left = {name: small(t.WORK / f"{name}.jpg") for name in batch}
        for saved in new:
            got = t.pull(saved)
            seen = small(got)
            name, apart = min(((n, float(np.abs(seen - ref).mean())) for n, ref in left.items()), key=lambda p: p[1])
            assert apart < 12 and Image.open(got).size == Image.open(t.WORK / f"{name}.jpg").size, (name, apart)
            del left[name]
            (done / f"{name}.jpg").write_bytes(got.read_bytes())
            matched.append(name)
        print(f"{len(matched)} of {COUNT} protected, {time.time() - began:.0f}s", flush=True)
    assert sorted(matched) == names
    print("all protected", flush=True)


if __name__ == "__main__":
    main()
