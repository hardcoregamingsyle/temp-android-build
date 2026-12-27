"""Uses the app on a virtual phone the way a person would.

    python test/phone_test.py <app.apk> <folder for pictures and results>

Photos are picked, shared and "taken" on the phone; in every protected copy the noise must lie as
loud from place to place as the allowance says (engine/cloak/painter.py; whether it confuses AIs is
for painter_exam.py, which runs the same C code). With BEFORE=<file>, the version people have now,
it also checks that this app installs on top of that one; the old version worked through a laptop,
whose helper then runs on this machine (the virtual phone reaches it at 10.0.2.2). A photo of a
person (PERSON=<file>) is protected as well and kept, for the AIs to be asked about afterwards.
Every step is checked and the screens are saved. Exit code 0 = every check passed.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "engine" / "tests")]
from cloak import painter  # noqa: E402

APK, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WORK = OUT / "work"
PKG = "local.cloak"
PORT = 8443
BEFORE = os.environ.get("BEFORE", "")
RECIPE = dict(w.split("=", 1) for w in zipfile.ZipFile(APK).read("assets/looks/recipe.txt").decode().strip().split(";"))
EACH = 40 + 4 * int(RECIPE["looks"])  # seconds one photo may take here at the very most
checks = []
shots = 0


# ---------------------------------------------------------------- the phone

def adb(*args, check=True, timeout=90, binary=False):
    done = subprocess.run(["adb", *args], capture_output=True, timeout=timeout)
    if check and done.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)[:120]}: {done.stderr.decode('utf-8', 'replace')[:300]}")
    return done.stdout if binary else done.stdout.decode("utf-8", "replace").replace("\r\n", "\n")


def sh(command, **more):
    return adb("shell", command, **more)


class Node:
    def __init__(self, element):
        get = element.attrib.get
        self.text, self.desc = get("text", ""), get("content-desc", "")
        self.id, self.package = get("resource-id", ""), get("package", "")
        self.enabled, self.checked = get("enabled") == "true", get("checked") == "true"
        self.box = tuple(int(n) for n in re.findall(r"-?\d+", get("bounds", "[0,0][0,0]")))

    @property
    def size(self):
        return self.box[2] - self.box[0], self.box[3] - self.box[1]

    @property
    def middle(self):
        return (self.box[0] + self.box[2]) // 2, (self.box[1] + self.box[3]) // 2

    def tap(self):
        sh("input tap %d %d" % self.middle)
        time.sleep(0.7)

    def hold(self):
        sh("input swipe %d %d %d %d 1200" % (self.middle * 2))
        time.sleep(0.7)


def screen():
    """Everything on the screen now, as a list."""
    for _ in range(10):
        sh("rm -f /sdcard/ui.xml; uiautomator dump /sdcard/ui.xml", check=False)
        try:
            found = [Node(e) for e in ET.fromstring(adb("exec-out", "cat /sdcard/ui.xml", check=False)).iter("node")]
        except ET.ParseError:
            time.sleep(1)
            continue
        slow = [n for n in found if "isn't responding" in n.text]
        if slow:  # the virtual phone itself is slow, not the app
            print("   (the phone says:", slow[0].text, ")", flush=True)
            for n in found:
                if n.text.lower() == "wait":
                    n.tap()
            continue
        return found
    raise RuntimeError("the screen cannot be read")


def look(pattern=None, id=None, nodes=None):
    for n in nodes if nodes is not None else screen():
        if id is not None and not n.id.endswith("/" + id):
            continue
        if pattern is None or re.search(pattern, n.text, re.I) or re.search(pattern, n.desc, re.I):
            return n
    return None


def scroll(down=True):
    sh("input swipe 500 1500 500 700 300" if down else "input swipe 500 700 500 2100 200")


def to_top():
    """Up to the top of the first screen: below a long list of photos one swipe does not get there."""
    for _ in range(20):
        if look(id="pick"):
            return
        scroll(False)
        time.sleep(0.5)


def wait(pattern=None, seconds=45, id=None, scrolling=False):
    end, turn = time.time() + seconds, 0
    while True:
        found = look(pattern, id)
        if found:
            return found
        if time.time() > end:
            shot("missing")
            raise RuntimeError(f"not on the screen after {seconds}s: {pattern or id}")
        if scrolling:
            turn += 1
            scroll(turn % 4 != 0)
        time.sleep(1)


def shot(name):
    global shots
    shots += 1
    (OUT / f"{shots:02d}_{name}.png").write_bytes(adb("exec-out", "screencap -p", binary=True))


def clock_can_be_read():
    """Do the clock and the signs at the very top stand out from what is behind them?"""
    last = sorted(OUT.glob("[0-9]*.png"))[-1]
    top = Image.open(last).convert("L")
    top = top.crop((0, round(top.height * 0.012), top.width // 3, round(top.height * 0.034)))
    counts = top.histogram()
    behind = max(range(256), key=counts.__getitem__)
    apart = max((abs(v - behind) for v in range(256) if counts[v] >= 12), default=0)
    return apart >= 90, f"{apart} of 255 apart"


def check(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok), "detail": str(detail)[:300]})
    print(("ok      " if ok else "FAILED  ") + name + (f"  ({str(detail)[:200]})" if detail != "" else ""), flush=True)


def fill(id, text):
    wait(id=id).tap()
    sh("input keyevent 123 " + "67 " * 26)
    sh(f"input text '{text}'")
    if "mInputShown=true" in sh("dumpsys input_method", check=False):
        sh("input keyevent 4")  # closes the keyboard only
        time.sleep(0.7)
    now = look(id=id)
    if now is None or now.text != text:
        raise RuntimeError(f"typing into {id} gave {now.text if now else 'nothing'!r}")


def open_app():
    sh(f"am start -W -n {PKG}/.MainActivity")


def home():
    sh("input keyevent 3")
    time.sleep(1)


def close_app():
    """What the phone does with an app nobody looks at."""
    home()
    for _ in range(10):
        sh(f"am kill {PKG}")
        if sh(f"pidof {PKG}", check=False).strip() == "":
            return True
        time.sleep(1)
    return False


# ---------------------------------------------------------------- test photos

def scene(w, h, seed):
    """A made-up photo: soft ground, a few things, grain in one half."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 120 + 70 * np.sin(x / (w / (3 + seed % 4))) * np.cos(y / (h / 4)) + (x > w / 2) * rng.normal(0, 16, (h, w)).astype(np.float32)
    img = Image.fromarray(np.clip(base[..., None] + np.array([10 * (seed % 3), 0, -12], np.float32), 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, w // 6, h // 6), fill=(230, 40, 40))  # top left, to see that it is upright
    draw.ellipse((w // 3, h // 3, w // 3 + h // 3, h // 3 + h // 3), fill=(40, 60 + 20 * (seed % 5), 200))
    return img


def make_photo(name, w, h, seed, sideways=False):
    img, more = scene(w, h, seed), {}
    if sideways:  # as a phone's camera writes it, with a place and a camera hidden in it
        exif = Image.Exif()
        exif[0x0112] = 6  # "turn me a quarter to be upright"
        exif[0x010F] = "SecretCamera"
        exif.get_ifd(0x8825).update({1: "N", 2: (0.0, 0.0, 1.0), 3: "E", 4: (0.0, 0.0, 1.0)})
        img, more = img.rotate(90, expand=True), {"exif": exif}
    img.save(WORK / name, **({} if name.endswith(".png") else {"quality": 93}), **more)


def put_on_phone(name, folder):
    """Copies a photo to the phone and waits until its gallery knows it. Returns its number there."""
    path = f"/sdcard/{folder}/{name}"
    sh(f"mkdir -p /sdcard/{folder}")
    os.utime(WORK / name)  # the newest photo is the first one in the phone's picker
    adb("push", str(WORK / name), path, timeout=240)
    sh(f"am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d file://{path}", check=False)
    sh(f"content call --uri content://media/external/file --method scan_file --arg /storage/emulated/0/{folder}/{name}", check=False)
    for _ in range(40):
        rows = sh("content query --uri content://media/external/images/media --projection _id:_display_name", check=False)
        found = re.search(r"_id=(\d+), _display_name=" + re.escape(name), rows)
        if found:
            return int(found[1])
        time.sleep(1)
    raise RuntimeError(f"{name} never showed up in the phone's gallery: {rows[:200]}")


def gallery():
    """The protected photos in Pictures/Cloak."""
    listing = sh("ls /sdcard/Pictures/Cloak 2>/dev/null", check=False)
    return sorted(n for n in listing.split() if n.startswith("cloak_"))


def arrived(before, count, seconds):
    """Waits for `count` new protected photos and returns their names."""
    end = time.time() + seconds
    while True:
        new = [n for n in gallery() if n not in before]
        if len(new) >= count or time.time() > end:
            time.sleep(1.5)
            return [n for n in gallery() if n not in before]
        time.sleep(1)


def seconds_each(names):
    """From the times in their names: how long one photo took."""
    at = [int(n[15:17]) * 3600 + int(n[17:19]) * 60 + int(n[19:21]) + int(n[22:25]) / 1000 for n in sorted(names)]
    return (at[-1] - at[0]) / (len(at) - 1) if len(at) > 1 else 0.0


def pull(saved):
    local = WORK / saved
    if not local.exists():
        adb("pull", f"/sdcard/Pictures/Cloak/{saved}", str(local), timeout=240)
    return local


def noise_in(name, saved, more=1.0, own_colours=False):
    """(how much the noise's loudness from place to place is like the allowance, its average in steps of 255, the most it could be)
    own_colours: phones turn some files into colours a little differently; what a mere change of colours explains is not counted as noise."""
    got = np.asarray(Image.open(pull(saved)).convert("RGB"))
    sent = np.asarray(ImageOps.exif_transpose(Image.open(WORK / name)).convert("RGB"))
    if got.shape != sent.shape:
        return 0.0, 0.0, 1.0
    d = got.astype(np.float32) - sent
    if own_colours:
        plain = np.concatenate([sent.reshape(-1, 3).astype(np.float32) / 255, np.ones((sent.shape[0] * sent.shape[1], 1), np.float32)], 1)
        d = d.reshape(-1, 3) - plain @ np.linalg.lstsq(plain[::97], d.reshape(-1, 3)[::97], rcond=None)[0].astype(np.float32)
    h, w = (n // 64 * 64 for n in sent.shape[:2])
    loud = np.sqrt(np.square(d.reshape(sent.shape)[:h, :w]).reshape(h // 64, 64, w // 64, -1).mean((1, 3)))
    room = painter.allowance(painter.working_copy(sent)) * more * 255
    room = torch.nn.functional.interpolate(room, size=sent.shape[:2], mode="bilinear", align_corners=False)[0, 0].numpy()
    most = room[:h, :w].reshape(h // 64, 64, w // 64, 64).mean((1, 3))
    return float(np.corrcoef(loud.ravel(), most.ravel())[0, 1]), float(loud.mean()), float(most.mean())


def check_photo(name, saved, more=1.0, own_colours=False):
    alike, loud, most = noise_in(name, saved, more, own_colours)
    # (the noise follows what the AIs look at within what the photo can hide, so only roughly the latter)
    fine = alike > 0.5 and 0.3 * most < loud < 1.1 * most
    check(f"{name}: has the noise, louder where the photo hides it", fine, f"{100 * alike:.1f} in 100 alike, {loud:.1f} steps on average, at most {most:.1f}")
    if own_colours or not fine:  # to be looked at (the photos are made up)
        Image.open(pull(saved)).crop((0, 0, 1400, 1400)).save(OUT / f"copy_of_{name.split('.')[0]}.png")


def check_nothing_hidden(saved):
    got, raw = Image.open(pull(saved)), pull(saved).read_bytes()
    clean = b"SecretCamera" not in raw and b"eXIf" not in raw and b"Exif" not in raw and b"hdrgm" not in raw and not dict(got.getexif())
    check(f"{saved[-12:]}: a JPEG with no place, camera or date inside", clean and got.format == "JPEG", got.format)


def choose(names, api):
    """Pick photos -> the phone's own picker -> the newest photos (or the ones with these names)."""
    open_app()
    to_top()
    wait(id="pick", scrolling=True).tap()
    time.sleep(3)
    shot("picker")
    if api < 33:  # Android 10 to 12: the phone's file screen
        files = ["^" + re.escape(n) + "$" for n in names]
        end = time.time() + 8
        while look(files[0]) is None and time.time() < end:
            time.sleep(1)
        if any(look(f) is None for f in files):  # not among the recent ones: go through the folders
            wait("^Show roots$").tap()
            wait("^Downloads?$").tap()
            time.sleep(2)
            view = look("^List view$")  # it starts with bare pictures, without their names
            if view:
                view.tap()
                time.sleep(1)
            shot("picker_folder")
        first = wait(files[0], seconds=60, scrolling=True)
        if len(files) == 1:
            first.tap()
            return
        first.hold()
        for f in files[1:]:
            wait(f, seconds=30, scrolling=True).tap()
        shot("picker_many")
        wait("^(open|select)$", seconds=20).tap()
        return
    for attempt in (1, 2):
        spots = picker_spots(len(names))
        for n in spots:
            n.tap()
        end = time.time() + 10
        add = look(r"^(add|done|select)\b")
        while add is None and time.time() < end:
            time.sleep(1)
            add = look(r"^(add|done|select)\b")
        chosen = how_many(add)
        print(f"   the picker says {(add.text or add.desc) if add else 'nothing'}: {chosen} of {len(names)} chosen", flush=True)
        if add and chosen in (None, len(names)):
            break
        say_screen()
        if attempt == 2:
            shot("picker_wrong")
            raise RuntimeError(f"the picker did not take {len(names)} photos")
        sh("input keyevent 4")  # out of the picker and in again
        time.sleep(1)
        open_app()
        to_top()
        wait(id="pick", scrolling=True).tap()
        time.sleep(3)
    shot("picker_many")
    add.tap()


def picker_spots(count):
    """The first `count` photos in the picker, once nothing moves any more (its notes come late on a new phone)."""
    end, before = time.time() + 60, None
    while time.time() < end:
        note = look(r"^(dismiss|got it)$")
        if note and PKG not in note.package:
            note.tap()
            before = None
            continue
        found = [n for n in screen() if PKG not in n.package and min(n.size) > 150 and n.size[0] < 700
                 and (re.search(r"photo|media item|image", n.desc, re.I) or n.id.endswith("icon_thumbnail"))]
        spots = {}  # (some phones list a picture twice, itself and its frame: a second tap would take it out again)
        for n in sorted(found, key=lambda n: (n.box[1], n.box[0])):
            if all(abs(n.middle[0] - x) + abs(n.middle[1] - y) > 100 for x, y in spots):
                spots[n.middle] = n
        if len(spots) >= count and sorted(spots) == before:
            return list(spots.values())[:count]
        before = sorted(spots)
        time.sleep(1.5)
    shot("picker_empty")
    say_screen()
    raise RuntimeError("no photo in the picker")


def how_many(add):
    """How many photos the picker says are chosen; None where it does not say."""
    if add is None:
        return 0
    said = re.search(r"\((\d+)\)", add.text or add.desc)
    if said:  # "Add (3)"
        return int(said[1])
    for n in screen():  # newer phones: the number stands by itself, on the button's line
        if n.text.isdigit() and abs(n.middle[1] - add.middle[1]) < 80:
            return int(n.text)
    return None


def say_screen():
    print("   on the screen:", [(n.text or n.desc, n.box) for n in screen() if n.text or n.desc][:50], flush=True)


def in_front():
    """The screen on top, as the phone itself names it."""
    return sh("dumpsys activity activities | grep -iE 'ResumedActivity|mFocusedApp'", check=False)


def share_from_files(names):
    """Share -> Cloak out of the phone's own file app, as a person does it: only these photos are handed over."""
    sh("am start -W -a android.intent.action.VIEW_DOWNLOADS", check=False)
    time.sleep(3)
    view = look("^List view$")
    if view:
        view.tap()
        time.sleep(1)
    wait("^" + re.escape(names[0]) + "$", seconds=60, scrolling=True).hold()
    for name in names[1:]:
        wait("^" + re.escape(name) + "$", seconds=30, scrolling=True).tap()
    shot("files_chosen")
    wait("^share$", seconds=20).tap()
    time.sleep(3)
    shot("share_screen")
    if PKG + "/" in in_front():  # the app is the only one here that takes them: Android opens it without asking
        print("   (only this app takes them on this phone: Android opened it without asking)", flush=True)
        return
    end = time.time() + 40
    while look("^Cloak$") is None and time.time() < end:
        sh("input swipe 500 1900 500 900 300")  # the app may be further down
        time.sleep(1.5)
    wait("^Cloak$", seconds=5).tap()
    time.sleep(1)
    once = look("^just once$")
    if once:
        once.tap()


def share_into_app(number):
    """Share -> Cloak without handing over the right to read the photo."""
    sh(f"am start -W -a android.intent.action.SEND -t image/jpeg --eu android.intent.extra.STREAM content://media/external/images/media/{number} -n {PKG}/.MainActivity")


# ---------------------------------------------------------------- the visit

def first_look(api):
    found = sh(f"dumpsys package {PKG}", check=False)
    check("it may not use the internet at all", "android.permission.INTERNET" not in found and "requested permissions" in found)
    open_app()
    wait(id="pick")
    time.sleep(1)
    shot("first_screen")
    now = screen()
    check("the first screen opens and is ready to go", look(id="pick", nodes=now) is not None and look(id="status", nodes=now) is None)
    check("the clock at the top can be read", *clock_can_be_read())
    check("normal strength is picked", look(id="normal", nodes=now).checked and not look(id="strong", nodes=now).checked)
    check("it says what it cannot promise", look("does not stop deepfakes", nodes=now))
    wait(id="safer", scrolling=True).tap()
    check("and which steps help more", wait("Sharing and reuse", seconds=15))
    shot("what_helps")
    wait("^OK$").tap()


def one_photo(api, folder):
    make_photo("photo_a.jpg", 3000, 4000, 1, sideways=True)
    put_on_phone("photo_a.jpg", folder)
    before, began = gallery(), time.time()
    choose(["photo_a.jpg"], api)
    if api >= 33:
        ask = wait(r"send you notifications", seconds=30)
        check("asks once whether it may send messages", ask)
        wait("^allow$").tap()
    # How long it still takes is only said after some seconds of work: with very few looks the photo is done first.
    if int(RECIPE["looks"]) >= 24:
        wait(r"\bleft\b", seconds=EACH, id="status")
        shot("one_working")
    new = arrived(before, 1, EACH)
    check("a picked 12-megapixel photo is saved in Pictures/Cloak", len(new) == 1, f"{time.time() - began:.0f} s with all the tapping")
    wait("^Share the protected photo$", seconds=30)
    shot("one_done")
    got = Image.open(pull(new[0]))
    check("photo_a.jpg: upright and at full size", got.size == (3000, 4000), got.size)
    check_photo("photo_a.jpg", new[0])
    check_nothing_hidden(new[0])


def many_photos(api, folder):
    sizes = {"many_1.jpg": (4000, 3000), "many_2.jpg": (3000, 4000), "many_3.jpg": (3840, 2160)}
    for i, (name, (w, h)) in enumerate(sizes.items()):
        make_photo(name, w, h, 10 + i)
        put_on_phone(name, folder)
    before = gallery()
    choose(list(sizes), api)
    time.sleep(1.0)
    shot("working")
    home()  # people do not wait: the app is left while it works
    time.sleep(6)
    note = notices()
    check("the message says how far it is", "Photo 1 of 3" in note, note)
    new = arrived(before, len(sizes), EACH * len(sizes))
    check("three photos at once, with the app left behind: all are there", len(new) == len(sizes), new)
    time.sleep(2)
    note = notices()
    print(f"   {seconds_each(new):.1f} s for one 12-megapixel photo on this virtual phone", flush=True)
    for name, size in sizes.items():
        mine = [n for n in new if Image.open(pull(n)).size == size]
        check(f"{name} came back once", len(mine) == 1, mine)
        if mine:
            check_photo(name, mine[0])
    check("and a message says so", "3 photos are protected" in note, note)
    open_app()
    wait("^Share the 3 protected photos$", seconds=30)
    shot("many_done")
    sh(f"rm /sdcard/Pictures/Cloak/{new[0]}")  # thrown away in the gallery
    sh(f"content call --uri content://media/external/file --method scan_file --arg /storage/emulated/0/Pictures/Cloak/{new[0]}", check=False)
    home()
    open_app()
    check("one of them deleted: the app still opens", wait(id="pick", scrolling=True))


def shared_from_another_app(api):
    """Before the app may see any photo by itself: exactly the ones handed over must be readable."""
    found = sh(f"cmd package query-activities --brief -a android.intent.action.SEND -t image/heic", check=False) + sh(f"cmd package query-activities --brief -a android.intent.action.SEND_MULTIPLE -t image/jpeg", check=False)
    check("it offers itself for one photo and for several", found.count(PKG + "/.MainActivity") == 2, found.strip()[-160:])
    make_photo("share_1.jpg", 2200, 1700, 20)
    make_photo("share_2.jpg", 1700, 2300, 21)
    for name in ("share_1.jpg", "share_2.jpg"):
        put_on_phone(name, "Download")
    before = gallery()
    share_from_files(["share_1.jpg", "share_2.jpg"])
    new = arrived(before, 2, EACH * 2)
    sizes = sorted(Image.open(pull(n)).size for n in new)
    check("two photos shared from the phone's file app are protected", sizes == [(1700, 2300), (2200, 1700)], sizes)


def odd_photos(api, folder):
    make_photo("tiny.png", 500, 400, 30)
    see_through = Image.open(WORK / "tiny.png").convert("RGBA")
    see_through.putalpha(Image.linear_gradient("L").resize(see_through.size))
    see_through.save(WORK / "tiny.png")
    put_on_phone("tiny.png", folder)
    before = gallery()
    choose(["tiny.png"], api)
    new = arrived(before, 1, EACH)
    check("a tiny see-through picture comes back larger", len(new) == 1 and Image.open(pull(new[0])).size == (1024, 819), Image.open(pull(new[0])).size if new else "nothing")
    try:  # as many phones save their photos today
        import pillow_heif

        pillow_heif.register_heif_opener()
        scene(3000, 2000, 32).save(WORK / "photo.heic", quality=90)
        put_on_phone("photo.heic", folder)
        before = gallery()
        choose(["photo.heic"], api)
        new = arrived(before, 1, EACH)
        if not new and "videoFrame is a nullptr" in adb("logcat", "-d", "-s", "HeifDecoderImpl", check=False):
            # (the phone's own decoder gives no picture at all, as on the ARM container, whose gallery fails on the file too)
            check("a HEIC photo that this phone itself cannot open is said so", wait("Could not read that photo", seconds=40, scrolling=True))
        else:
            check("a HEIC photo comes back as a JPEG", len(new) == 1 and Image.open(pull(new[0])).size == (3000, 2000), new)
            if new:
                check_photo("photo.heic", new[0], own_colours=True)
    except ImportError:
        print("   (HEIC not tried: this machine cannot write it)")
    make_photo("huge.jpg", 8000, 6000, 31)
    put_on_phone("huge.jpg", folder)
    before = gallery()
    choose(["huge.jpg"], api)
    new = arrived(before, 1, EACH + 60)
    check("a 48-megapixel photo comes back at 4096", len(new) == 1 and Image.open(pull(new[0])).size == (4096, 3072), Image.open(pull(new[0])).size if new else "nothing")
    share_into_app(999999)
    to_top()
    check("a shared photo it may not read is explained", wait("Could not read that photo", seconds=40, scrolling=True))
    shot("cannot_read")


def strength(api, folder):
    open_app()
    to_top()
    found, took = {}, {}
    try:
        for name, more in (("strong", 1.0), ("gentle", 0.7), ("normal", 1.0)):
            wait(id=name, scrolling=True).tap()
            make_photo("again.jpg", 1600, 1200, 40)
            put_on_phone("again.jpg", folder)
            before = gallery()
            choose(["again.jpg"], api)
            began = time.time()
            new = arrived(before, 1, EACH * 5)
            found[name], took[name] = noise_in("again.jpg", new[0], more) if new else (0, 0, 0), time.time() - began
    finally:  # what comes after counts on the normal strength
        open_app()
        to_top()
        wait(id="normal", scrolling=True).tap()
    said = {k: f"{100 * a:.0f} alike, {m:.1f} steps, {took[k]:.0f} s" for k, (a, m, _) in found.items()}
    check("gentle is softer, strong works longer", all(a > 0.5 for a, _, _ in found.values()) and found["gentle"][1] < 0.85 * found["normal"][1] and took["strong"] > 1.7 * took["normal"], said)


def enough(api, folder):
    """Stop: what is left stays undone, and afterwards everything works as before."""
    for i in (1, 2):
        make_photo(f"stop_{i}.jpg", 2400, 1800, 80 + i)
        put_on_phone(f"stop_{i}.jpg", folder)
    before = gallery()
    choose(["stop_1.jpg", "stop_2.jpg"], api)
    to_top()
    wait("^Stop$", seconds=40).tap()
    check("the Stop button leaves the rest undone and says so", wait(r"Stopped\. 2 photos not protected", seconds=40))
    shot("stopped")
    time.sleep(3)
    check("nothing half-done is left behind", gallery() == before)
    clear_notices()  # newer phones fold two messages into one, and the button away with them
    choose(["stop_1.jpg", "stop_2.jpg"], api)
    time.sleep(4)
    home()
    sh("cmd statusbar expand-notifications", check=False)
    time.sleep(2)
    shot("message")
    button = look("^Stop$")
    for _ in range(2):  # (the message may be folded up, maybe inside a folded pile)
        if button is not None:
            break
        for n in screen():
            if re.search("Protecting your photos", n.text):
                sh(f"input swipe {n.middle[0]} {n.middle[1]} {n.middle[0]} {n.middle[1] + 500} 300")
                time.sleep(1.5)
                break
        button = look("^Stop$")
    if button:
        button.tap()
        time.sleep(12)
    sh("cmd statusbar collapse", check=False)
    # With few looks the first photo may be done before anybody can press: then only the second is left undone.
    done = len([n for n in gallery() if n not in before])
    check("so does the one in the message", button is not None and done < 2 and "Protecting your photos" not in notices(), (done, notices()))


def covered(api, folder):
    """The work ends while the photo picker lies over the app (Android 13 on): a photo that failed is still said."""
    # Before 13 the picker is a screen of its own, and the app counts as left, as with any other app in front.
    # With very few looks the photos are done before the picker is up.
    if api < 33 or int(RECIPE["looks"]) < 24:
        return
    make_photo("cov_1.jpg", 1600, 1200, 90)
    (WORK / "cov_broken.jpg").write_bytes((WORK / "cov_1.jpg").read_bytes()[:3000])
    put_on_phone("cov_1.jpg", folder)
    time.sleep(2)  # the broken one is to be the newest
    put_on_phone("cov_broken.jpg", folder)
    open_app()
    clear_notices()
    before = gallery()
    choose(["cov_1.jpg", "cov_broken.jpg"], api)  # the two newest
    to_top()
    wait(id="pick", scrolling=True).tap()  # the picker, over the app
    time.sleep(3)
    new = arrived(before, 1, EACH)
    time.sleep(5)
    shot("covered")
    note = notices()
    check("the one that could be done was", len(new) == 1, new)
    check("a photo that failed while the picker lay over the app is said in a message", "could not be protected" in note, note)
    # Picking on from there: the failure nobody has seen on the screen is counted on with the next ones.
    # The two newest: the broken one and, as the picker may show it by now or not, the new copy or the good one.
    before = gallery()
    for n in picker_spots(2):
        n.tap()
    wait(r"^(add|done|select)\b", seconds=20).tap()
    to_top()  # (it is said there; a wait that scrolls would walk away from it)
    check("and picking on from there does not wipe it", wait("2 photos could not be protected", seconds=EACH))
    arrived(before, 1, EACH)  # (nothing of this is to be at work when the next part counts)


def a_person(api, folder):
    """A real photo of somebody, protected on this phone: the AIs are asked about it afterwards (painter_exam.py, given=).
    It is made as large as there, and no picture is taken of the screen from here on: the photo stays on this machine."""
    global shot
    photo = os.environ.get("PERSON", "")
    if not photo:
        return
    shot = lambda name: None  # noqa: E731
    img = Image.open(photo).convert("RGB")
    scale = 4000 / max(img.size)
    img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS).save(WORK / "person.jpg", quality=95)
    put_on_phone("person.jpg", folder)
    before = gallery()
    choose(["person.jpg"], api)
    new = arrived(before, 1, EACH)
    check("a photo of a person is protected", len(new) == 1, new)
    if new:
        check_photo("person.jpg", new[0])
        (OUT / "person").mkdir(exist_ok=True)
        (OUT / "person" / "after.jpg").write_bytes(pull(new[0]).read_bytes())


def notices():
    """The titles and texts of this app's messages at the top of the phone's screen."""
    lines, mine, found = sh("dumpsys notification --noredact", check=False).splitlines(), False, []
    for line in lines:
        if "NotificationRecord(" in line:
            mine = f"pkg={PKG}" in line
        elif mine and re.search(r"android\.(title|text)=", line):
            found.append(re.sub(r"^.*?=\w*\s*\(?|\)$", "", line.strip()))
    return " | ".join(found)


def charger(on):
    """Puts the charger in or pulls it out. (Nearly full: only then a phone counts as charging at once.)"""
    sh("dumpsys battery set level 95")
    sh("dumpsys battery set ac 1; dumpsys battery set status 2" if on else "dumpsys battery unplug; dumpsys battery set status 3")
    time.sleep(2)


def clear_notices():
    sh("cmd statusbar expand-notifications", check=False)
    time.sleep(1.5)
    end = time.time() + 15
    while time.time() < end:
        button = look("^clear( all)?$")
        if button:
            button.tap()
            break
        sh("input swipe 500 1500 500 900 200")
    sh("cmd statusbar collapse", check=False)
    time.sleep(1)


def by_itself(api):
    yes = r"^(allow|allow all|while using the app|always allow all)$"
    open_app()
    scroll(True)
    wait(id="by_itself", scrolling=True).tap()
    wait(r"^(don.t allow|deny)$", seconds=30).tap()
    shot("not_allowed")
    check("without the right to see photos it says what to do", wait("Cloak has to see your photos"))
    wait("^not now$").tap()
    check("and the switch stays off", not wait(id="by_itself", scrolling=True).checked)
    look(id="by_itself").tap()
    wait(yes, seconds=30).tap()
    time.sleep(2)
    if api >= 30:  # said once: phones pause apps nobody opens
        note = look("Phones pause apps")
        check("it says how to keep this working when the app is not opened for months", note)
        if note:
            shot("keep_running")
            wait("^not now$").tap()
    shot("by_itself")
    check("with the right it is on", wait(id="by_itself", scrolling=True).checked)
    charger(False)
    make_photo("cam_1.jpg", 4000, 3000, 50, sideways=False)
    before = gallery()
    put_on_phone("cam_1.jpg", "DCIM/Camera")
    first = digest("DCIM/Camera/cam_1.jpg")
    check("without the charger new camera photos wait", arrived(before, 1, 45) == [])
    charger(True)
    new = arrived(before, 1, 60 + EACH)
    check("a new camera photo is protected by itself", len(new) == 1, new)
    if new:
        check_photo("cam_1.jpg", new[0])
    check("the photo itself is untouched", digest("DCIM/Camera/cam_1.jpg") == first)
    check("the app is closed", close_app())
    clear_notices()
    check("(the old message is gone)", "protected" not in notices(), notices())
    before = gallery()
    for i in (2, 3):
        make_photo(f"cam_{i}.jpg", 3000 + 100 * i, 2400, 50 + i)
        put_on_phone(f"cam_{i}.jpg", "DCIM/Camera")
    make_photo("not_camera.jpg", 1500, 1100, 60)
    put_on_phone("not_camera.jpg", "Pictures")
    new = arrived(before, 2, 60 + 2 * EACH)
    time.sleep(8)
    new = [n for n in gallery() if n not in before]
    sizes = sorted(Image.open(pull(n)).size[0] for n in new)
    check("with the app closed, two more are protected too, each once, and nothing else", sizes == [3200, 3300], sizes)
    note = notices()
    check("a message says so", re.search(r"[12] photos? (is|are) protected", note), note)
    # the charger is pulled in the middle of a photo: it stops at once, and goes on when the charger is back
    before = gallery()
    make_photo("cam_4.jpg", 3400, 2400, 54)
    put_on_phone("cam_4.jpg", "DCIM/Camera")
    time.sleep(8)
    charger(False)
    check("without the charger it stops", arrived(before, 1, 40) == [])
    charger(True)
    new = arrived(before, 1, 120 + EACH)
    check("and goes on when it is back", [Image.open(pull(n)).size[0] for n in new] == [3400], new)
    # a photo that cannot be read: tried again a few times, then said in words; the ones after it are not held up
    (WORK / "cam_broken.jpg").write_bytes((WORK / "cam_2.jpg").read_bytes()[:3000])
    put_on_phone("cam_broken.jpg", "DCIM/Camera")
    before = gallery()
    for i in (7, 8, 9):
        time.sleep(12)
        make_photo(f"cam_{i}.jpg", 1000 + 100 * i, 1300, 60 + i)
        put_on_phone(f"cam_{i}.jpg", "DCIM/Camera")
        arrived(before, i - 6, EACH)
    new = [n for n in gallery() if n not in before]
    note = notices()
    sizes = sorted(Image.open(pull(n)).size[0] for n in new)
    check("a broken photo holds nobody up", sizes == [1700, 1800, 1900], sizes)
    check("and after three tries it is said", "1 photo could not be protected" in note, note)
    check("beside the message about those that worked", re.search(r"1 photo is protected", note), note)


def bin_and_back(api):
    """A photo that is thrown away and brought back has its copy already."""
    if api < 30:  # (no bin)
        return
    photos = "content://media/external/images/media"
    rows = sh(f"content query --uri {photos} --projection _id:_display_name", check=False)
    number = re.search(r"_id=(\d+), _display_name=cam_9\.jpg", rows)[1]
    sh(f"content update --uri {photos}/{number} --bind is_trashed:i:1", check=False)
    if "cam_9.jpg" in sh(f"content query --uri {photos} --projection _id:_display_name", check=False):
        print("   (this phone does not let the test throw a photo away: not tried)")
        return
    before = gallery()
    make_photo("cam_10.jpg", 2010, 1300, 71)
    put_on_phone("cam_10.jpg", "DCIM/Camera")
    arrived(before, 1, EACH)
    sh(f"content update --uri {photos}/{number} --bind is_trashed:i:0", check=False)
    time.sleep(12)
    make_photo("cam_11.jpg", 2110, 1300, 72)
    put_on_phone("cam_11.jpg", "DCIM/Camera")
    arrived(before, 2, EACH)
    time.sleep(8)
    sizes = sorted(Image.open(pull(n)).size[0] for n in gallery() if n not in before)
    check("a photo brought back from the bin is not done twice", sizes == [2010, 2110], sizes)


def full_phone(api):
    """No room left: it says so, tries again, and nothing is lost."""
    check("(the app is closed again)", close_app())
    clear_notices()
    before = gallery()
    make_photo("cam_full.jpg", 4000, 3000, 73)
    size = (WORK / "cam_full.jpg").stat().st_size // 1024
    free = int(sh("df -k /data | tail -1").split()[3])
    try:
        sh(f"fallocate -l {(free - size - 1500) * 1024} /data/local/tmp/fill", timeout=240)
        put_on_phone("cam_full.jpg", "DCIM/Camera")
        time.sleep(25)
        note, now = notices(), [n for n in gallery() if n not in before]
        print("   free before:", free, "KB, now:", sh("df -k /data | tail -1").split()[3], "KB")
        if now:
            print("   (the phone made room for the copy: not tried)")
            return
        check("without room it says that new photos wait", "New photos are not protected yet" in note, note)
    finally:
        sh("rm -f /data/local/tmp/fill", check=False)
    open_app()
    new = arrived(before, 1, 30 + EACH)
    check("with room again the photo is protected", [Image.open(pull(n)).size for n in new] == [(4000, 3000)], new)
    time.sleep(3)
    check("and the message is gone", "New photos are not protected yet" not in notices())


def digest(path):
    return hashlib.sha256(adb("exec-out", f"cat /sdcard/{path}", binary=True, timeout=240)).hexdigest()


def after_restart(api):
    again = os.environ.get("RESTART", "")  # a phone in a container stops for good on "reboot": it is started again from outside
    if again:
        subprocess.run(again.split(), check=True, timeout=240, capture_output=True)
    else:
        adb("reboot", check=False)
        time.sleep(10)
        adb("wait-for-device", timeout=240)
    end = time.time() + 300
    while sh("getprop sys.boot_completed", check=False).strip() != "1" and time.time() < end:
        if again:  # the connection does not outlive the restart
            adb("disconnect", os.environ["ANDROID_SERIAL"], check=False)
            adb("connect", os.environ["ANDROID_SERIAL"], check=False)
        time.sleep(3)
    time.sleep(40)  # the phone tells its apps one after the other
    sh("input keyevent 82; wm dismiss-keyguard", check=False)
    print("   the battery after the restart:", " ".join(sh("dumpsys battery", check=False).split())[:300], flush=True)
    charger(True)  # (what this test had set is gone with the restart; a phone in a container has no charger of its own)
    before = gallery()
    make_photo("cam_5.jpg", 2800, 2100, 55)
    put_on_phone("cam_5.jpg", "DCIM/Camera")
    new = arrived(before, 1, 180 + EACH)
    check("after the phone was restarted, camera photos are still protected", [Image.open(pull(n)).size for n in new] == [(2800, 2100)], new)
    open_app()
    scroll(True)
    wait(id="by_itself", scrolling=True).tap()
    time.sleep(1)
    before = gallery()
    make_photo("cam_6.jpg", 2600, 2100, 56)
    put_on_phone("cam_6.jpg", "DCIM/Camera")
    check("switched off, it leaves them alone", arrived(before, 1, 25) == [])


def buttons(api):
    number = put_on_phone("cam_1.jpg", "DCIM/Camera")
    before = gallery()
    share_into_app(number)
    new = arrived(before, 1, EACH)
    check("Share -> Cloak protects the photo", len(new) == 1, new)
    to_top()
    wait("^Share the protected photo$", seconds=30, scrolling=True).tap()
    time.sleep(3)
    shot("share")
    top = in_front()
    takers = set(re.findall(r"^\s*([\w.]+)/[\w.$]+\s*$", sh("cmd package query-activities --brief -a android.intent.action.SEND -t image/jpeg", check=False), re.M)) - {PKG}
    # (with only one other app that takes a photo, as Android's printing on a bare test phone, Android opens that one without
    # asking; printing then hands on to a screen of another package)
    direct = len(takers) == 1 and PKG not in top
    check("its share button opens the phone's share screen", re.search(r"chooser|resolver|sharesheet", top, re.I) or direct, top.strip()[:150])
    sh("input keyevent 4")
    open_app()
    wait("^Look$", scrolling=True).tap()
    time.sleep(4)
    shot("look")
    top = in_front()
    check("Look opens the photo in the gallery", PKG not in top.splitlines()[0] or look("open your gallery"), top.strip()[:150])
    sh("input keyevent 4")
    sh("cmd uimode night yes", check=False)
    time.sleep(3)
    open_app()
    to_top()
    wait(id="pick", scrolling=True)
    shot("dark")
    check("also on the dark page the clock can be read", *clock_can_be_read())
    sh("cmd uimode night no", check=False)
    time.sleep(3)


def never_crashed(name, file):
    """Reads the phone's log since the last time this was asked."""
    log = adb("logcat", "-d", "-b", "crash,main,system", check=False, timeout=120)
    (OUT / file).write_text(log[-400000:], encoding="utf-8")
    crashes = [line for line in log.splitlines() if f"Process: {PKG}" in line or ("Fatal signal" in line and "cloak" in line) or f"ANR in {PKG}" in line]
    # also ended by the phone itself for want of memory, while it was doing something (a sleeping app may be)
    for line in log.splitlines():
        ended = re.search(r"lowmemorykiller: Kill '%s' .*?oom_(?:score_)?adj (-?\d+)" % re.escape(PKG), line)  # (Android 10 writes oom_adj)
        if ended and int(ended[1]) <= 250:
            crashes.append(line)
    check(name, not crashes, crashes[:2])
    adb("logcat", "-c", "-b", "crash,main,system", check=False)


# ---------------------------------------------------------------- from version 0.2, which had a laptop behind it

class Helper:
    def __init__(self):
        self.lines = []
        env = dict(os.environ, CLOAK_FAKE_LEVELS="strong", CLOAK_FAKE_SECONDS="5", PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "server" / "cloak_server.py"), "--host", "127.0.0.1", "--port", str(PORT),
             "--worker", str(ROOT / "server" / "fake_worker.py"), "--python", sys.executable,
             "--state", str(WORK / "state"), "--jobs", str(WORK / "jobs")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.append(line.rstrip("\n"))

    def last(self, pattern, seconds=100):
        end = time.time() + seconds
        while time.time() < end:
            for line in reversed(list(self.lines)):
                found = re.search(pattern, line)
                if found:
                    return found[1]
            time.sleep(0.5)
        raise RuntimeError(f"the helper never said {pattern}")


def version():
    found = re.search(r"versionName=(\S+)", sh(f"dumpsys package {PKG}", check=False))
    return found[1] if found else "none"


def update(api, folder):
    """The version people have now, connected to a laptop; then this app on top of it."""
    adb("uninstall", PKG, check=False)
    check("the earlier version installs", "Success" in adb("install", str(ROOT / BEFORE), timeout=300))
    old, helper = version(), Helper()
    try:
        code = helper.last(r"Pairing code: (\d{6})")
        open_app()
        wait("^Connect to your laptop$")
        fill("address", f"10.0.2.2:{PORT}")
        fill("code", code)
        wait(id="connect", scrolling=True).tap()
        wait("same four groups", seconds=60)
        wait("^yes$").tap()
        wait(id="pick", seconds=60)
        jobs = sh(f"dumpsys jobscheduler | grep -c 'JOB.*{PKG}'", check=False).strip()
        check("this app installs on top of it", "Success" in adb("install", "-r", str(APK), timeout=300))
        check("and it is a newer version", version() not in (old, "none"), f"{old} -> {version()}")
        open_app()
        check("it opens on the new screen", wait(id="by_itself", seconds=60, scrolling=True))
        shot("after_update")
        time.sleep(3)
        left = sh(f"dumpsys jobscheduler | grep 'JOB #.*{PKG}'", check=False).strip()
        check("nothing is left of the old checks with the laptop", f"{PKG}/.FetchService" not in left, f"{jobs} before; now: {left[:120]}")
        before = gallery()
        make_photo("updated.jpg", 1800, 1300, 70)
        put_on_phone("updated.jpg", folder)
        choose(["updated.jpg"], api)
        end = time.time() + EACH
        while not [n for n in gallery() if n not in before] and time.time() < end:
            if look("^allow$"):  # it asks about messages once more after a fresh install
                look("^allow$").tap()
            time.sleep(2)
        new = arrived(before, 1, 20)
        check("and a photo is protected", len(new) == 1, new)
        if new:
            check_photo("updated.jpg", new[0])
    finally:
        helper.proc.kill()


# ----------------------------------------------------------------

def part(function, *with_these):
    """One part of the visit; when it stops, the next one still gets its turn."""
    print(f"-- {function.__name__.replace('_', ' ')}", flush=True)
    try:
        function(*with_these)
    except Exception as error:
        traceback.print_exc()
        check(f"'{function.__name__}' ran to its end", False, error)
        try:
            shot("stopped_" + function.__name__)
            sh("input keyevent 4; input keyevent 3", check=False)
        except Exception:
            pass


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    api = int(sh("getprop ro.build.version.sdk"))
    folder = "Pictures" if api >= 33 else "Download"  # the bare Android 10 to 12 phones list only "Recent" and "Downloads"
    print(f"virtual phone: Android {sh('getprop ro.build.version.release').strip()} (API {api}), {sh('wm size').strip()}", flush=True)
    for setting in ("global window_animation_scale 0", "global transition_animation_scale 0",
                    "global animator_duration_scale 0", "global hide_error_dialogs 1"):
        sh(f"settings put {setting}", check=False)
    sh("svc power stayon true; settings put system screen_off_timeout 1800000", check=False)
    sh("input keyevent 82; wm dismiss-keyguard", check=False)
    adb("logcat", "-c", check=False)
    adb("logcat", "-G", "8M", check=False)
    check("the app installs", "Success" in adb("install", "-r", str(APK), timeout=300))
    part(first_look, api)
    part(one_photo, api, folder)
    if os.environ.get("QUICK"):  # a short look, at a file that differs only in its words from one that had the whole visit
        part(never_crashed, "the app never crashed", "phone_log.txt")
    else:
        part(many_photos, api, folder)
        part(shared_from_another_app, api)
        part(odd_photos, api, folder)
        part(strength, api, folder)
        part(enough, api, folder)
        part(covered, api, folder)
        part(by_itself, api)
        part(bin_and_back, api)
        part(full_phone, api)
        part(buttons, api)
        part(never_crashed, "the app never crashed", "phone_log.txt")
        part(after_restart, api)
        part(never_crashed, "nor did it after the restart", "phone_log_restart.txt")
        if BEFORE:
            part(update, api, folder)
            part(never_crashed, "nor after the update", "phone_log_update.txt")
        part(a_person, api, folder)
    good = sum(c["ok"] for c in checks)
    (OUT / "results.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    print(f"\n{good} of {len(checks)} checks passed")
    return 0 if good == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
