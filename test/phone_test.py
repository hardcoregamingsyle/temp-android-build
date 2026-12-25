"""Uses the app on a virtual phone the way a person would.

    python test/phone_test.py <app.apk> <folder for pictures and results>

The real laptop helper runs on this machine with a pretend worker, which hands every
photo back unchanged (with REAL_WORKER=1: with the real noise tool, cut down to a few steps,
and one photo). With BEFORE=<file>, the version people have now, it also checks that this app installs
on top of that one and stays connected. The virtual phone reaches this machine at 10.0.2.2. Every step is
checked and the screens are saved as pictures. Exit code 0 = every check passed.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageOps, ImageStat

ROOT = Path(__file__).resolve().parents[1]
APK, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WORK = OUT / "work"
PKG = "local.cloak"
PORT = 8443
FAKE_SECONDS = 25  # how long the pretend worker takes for a photo
REAL = os.environ.get("REAL_WORKER") == "1"
BEFORE = os.environ.get("BEFORE", "")
SAMPLE = ROOT / "models" / "code" / "U-2-Net" / "test_data" / "test_human_images" / "photo-1552374196-c4e7ffc6e126.jpeg"
PARTS = ROOT / "models" / "weights" / "google" / "selfie_multiclass_256x256.tflite"  # the body-parts model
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

    def tap(self):
        sh(f"input tap {(self.box[0] + self.box[2]) // 2} {(self.box[1] + self.box[3]) // 2}")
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


def wait(pattern=None, seconds=45, id=None, scroll=False):
    end, turn = time.time() + seconds, 0
    while True:
        found = look(pattern, id)
        if found:
            return found
        if time.time() > end:
            shot("missing")
            raise RuntimeError(f"not on the screen after {seconds}s: {pattern or id}")
        if scroll:
            turn += 1
            sh("input swipe 500 1500 500 700 300" if turn % 4 else "input swipe 500 700 500 2100 200")
        time.sleep(1)


def shot(name):
    global shots
    shots += 1
    (OUT / f"{shots:02d}_{name}.png").write_bytes(adb("exec-out", "screencap -p", binary=True))


def clock_can_be_read():
    """Do the clock and the signs at the very top stand out from what is behind them?"""
    last = sorted(OUT.glob("*.png"))[-1]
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


# ---------------------------------------------------------------- the laptop helper

class Helper:
    def __init__(self):
        self.lines = []
        env = dict(os.environ, CLOAK_FAKE_LEVELS="strong", CLOAK_FAKE_SECONDS=str(FAKE_SECONDS), PYTHONUNBUFFERED="1")
        self.jobs = WORK / "jobs"
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "server" / "cloak_server.py"), "--host", "127.0.0.1", "--port", str(PORT),
             "--worker", str(ROOT / ("test/short_worker.py" if REAL else "server/fake_worker.py")), "--python", sys.executable,
             "--state", str(WORK / "state"), "--jobs", str(self.jobs)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        with open(OUT / "helper.txt", "w", encoding="utf-8") as log:
            for line in self.proc.stdout:
                self.lines.append(line.rstrip("\n"))
                log.write(re.sub(r"code: \d{6}", "code: ......", line))
                log.flush()

    def say(self, words):
        self.proc.stdin.write(words + "\n")
        self.proc.stdin.flush()

    def last(self, pattern, seconds=100):
        end = time.time() + seconds
        while time.time() < end:
            for line in reversed(list(self.lines)):
                found = re.search(pattern, line)
                if found:
                    return found[1]
            time.sleep(0.5)
        raise RuntimeError(f"the helper never said {pattern}")

    def count(self, text):
        return sum(text in line for line in list(self.lines))

    def waiting(self):
        return [p.name for p in self.jobs.iterdir()] if self.jobs.exists() else []


# ---------------------------------------------------------------- test photos

def make_photos():
    """A sideways camera photo with a place and a date hidden in it, and a big one."""
    def scene(size, seed):
        w, h = size
        ramp = Image.linear_gradient("L")
        img = Image.merge("RGB", (ramp.resize(size), ramp.rotate(90).resize(size), ramp.rotate(180).resize(size)))
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, w // 6, h // 6), fill=(230, 40, 40))  # top left, to see that it is upright
        draw.ellipse((w // 3, h // 3, w // 3 + h // 3, h // 3 + h // 3), fill=(40, 60, 200 - seed * 60))
        return img

    side = scene((2000, 3000), 0)
    if REAL:  # the real tool needs a person in the photo: a public sample photo
        side = Image.open(SAMPLE).convert("RGB")
        side = side.resize((1500, round(1500 * side.height / side.width)), Image.LANCZOS)
    exif = Image.Exif()
    exif[0x0112] = 6  # "turn me a quarter to be upright"
    exif[0x010F] = "SecretCamera"
    exif.get_ifd(0x8825).update({1: "N", 2: (0.0, 0.0, 1.0), 3: "E", 4: (0.0, 0.0, 1.0)})
    side.rotate(90, expand=True).save(WORK / "photo_a.jpg", quality=93, exif=exif)
    if REAL:
        return {"photo_a.jpg": side.size}
    grain = Image.merge("RGB", [Image.effect_noise((4000, 3000), 30) for _ in range(3)])
    big = Image.blend(scene((4000, 3000), 1), grain, 0.35)
    big.save(WORK / "photo_b.jpg", quality=93)
    return {"photo_a.jpg": (2000, 3000), "photo_b.jpg": (4000, 3000)}


def put_on_phone(name, api):
    # the bare Android 10 to 12 phones list only "Recent" and "Downloads" in their file screen
    folder = "Pictures" if api >= 33 else "Download"
    path = f"/sdcard/{folder}/{name}"
    sh(f"mkdir -p /sdcard/{folder}")
    os.utime(WORK / name)  # the newest photo is the first one in the phone's picker
    adb("push", str(WORK / name), path)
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


def same_photo(name, saved, size):
    """Pulls a saved photo and compares it with the one that was sent."""
    local = WORK / saved
    adb("pull", f"/sdcard/Pictures/Cloak/{saved}", str(local))
    got, sent = Image.open(local), ImageOps.exif_transpose(Image.open(WORK / name)).convert("RGB")
    check(f"{name}: came back upright and at full size", got.size == size == sent.size, got.size)
    if got.size == sent.size:
        gap = max(ImageStat.Stat(ImageChops.difference(got.convert("RGB"), sent)).mean)
        if REAL:
            check(f"{name}: is the photo that was sent, with noise in it", 0.05 < gap < 8.0, f"average difference {gap:.2f} of 255")
            check(f"{name}: is a JPEG, as the real tool makes it", got.format == "JPEG" and saved.endswith(".jpg"), got.format)
        else:
            check(f"{name}: is the photo that was sent", gap < 2.0, f"average difference {gap:.2f} of 255")
    raw = local.read_bytes()
    clean = b"SecretCamera" not in raw and b"eXIf" not in raw and not dict(got.getexif())
    check(f"{name}: no place, camera or date left inside", clean)


def choose_photo(name, api):
    """Pick photos -> the phone's own picker -> the newest photo (or the one with this name)."""
    wait(id="pick", scroll=True).tap()
    time.sleep(3)
    shot("picker")
    if api < 33:  # Android 10 to 12: the phone's file screen
        file = "^" + re.escape(name) + "$"
        end = time.time() + 8
        while look(file) is None and time.time() < end:
            time.sleep(1)
        if look(file) is None:  # not among the recent ones: go through the folders
            wait("^Show roots$").tap()
            wait("^Downloads?$").tap()
            time.sleep(2)
            names = look("^List view$")  # it starts with bare pictures, without their names
            if names:
                names.tap()
                time.sleep(1)
            shot("picker_folder")
        wait(file, seconds=60).tap()
        return
    end = time.time() + 60
    while time.time() < end:
        found = [n for n in screen() if PKG not in n.package and min(n.size) > 150 and n.size[0] < 700
                 and (re.search(r"photo|media item|image", n.desc, re.I) or n.id.endswith("icon_thumbnail"))]
        if found:
            min(found, key=lambda n: (n.box[1], n.box[0])).tap()
            break
        time.sleep(2)
    else:
        shot("picker_empty")
        raise RuntimeError("no photo in the picker")
    wait(r"^(add|done|select)\b", seconds=20).tap()


# ---------------------------------------------------------------- the visit

def run():
    api = int(sh("getprop ro.build.version.sdk"))
    print(f"virtual phone: Android {sh('getprop ro.build.version.release').strip()} (API {api}), {sh('wm size').strip()}", flush=True)
    for setting in ("global window_animation_scale 0", "global transition_animation_scale 0",
                    "global animator_duration_scale 0", "global hide_error_dialogs 1"):
        sh(f"settings put {setting}", check=False)
    sh("svc power stayon true; settings put system screen_off_timeout 1800000", check=False)  # the real tool takes minutes
    sh("input keyevent 82; wm dismiss-keyguard", check=False)
    sizes = make_photos()
    helper = Helper()
    code = helper.last(r"Pairing code: (\d{6})")
    groups = helper.last(r"must show the same\):  ([0-9A-F ]{19})")

    adb("logcat", "-c", check=False)
    check("the app installs", "Success" in adb("install", "-r", str(APK), timeout=300))
    open_app()
    wait("^Connect to your laptop$")
    shot("connect")
    check("first screen opens", True)

    # ---- mistakes first
    fill("address", "10.0.2.2:9")
    fill("code", "123")
    wait(id="connect", scroll=True).tap()
    check("a short code is refused in plain words", wait("^The code has 6 digits"))
    fill("code", code)
    wait(id="connect", scroll=True).tap()
    check("a wrong address is explained", wait("Can't reach your laptop", seconds=60))
    shot("wrong_address")
    fill("address", f"10.0.2.2:{PORT}")
    fill("code", "000000" if code != "000000" else "111111")
    wait(id="connect", scroll=True).tap()
    dialog = wait("same four groups", seconds=60)
    shot("check_groups")
    check("phone and laptop show the same four groups", re.sub(r"\s+", " ", dialog.text).startswith(groups), "")
    wait("^yes$").tap()
    check("a wrong code is explained", wait("That code is wrong or too old", seconds=60))

    # ---- the right way
    fill("code", code)
    wait(id="connect", scroll=True).tap()
    wait("same four groups", seconds=60)
    wait("^yes$").tap()
    wait(id="pick", seconds=60)
    time.sleep(2)
    now = screen()
    shot("main")
    check("connected, main screen opens", True)
    check("the clock at the top can be read", *clock_can_be_read())
    levels = {k: look(id="level_" + k, nodes=now) for k in ("clean", "balanced", "strong")}
    check("strengths the laptop cannot do are grey", not levels["clean"].enabled and not levels["balanced"].enabled and levels["strong"].enabled)
    check("the strength it can do is picked", levels["strong"].checked and not levels["clean"].checked)
    check("and the app says why", look("cannot do the grey ones", nodes=now))
    check("it says what it cannot promise", look("does not stop deepfakes", nodes=now))

    # ---- first photo, app open
    put_on_phone("photo_a.jpg", api)
    choose_photo("photo_a.jpg", api)
    if api >= 33:
        ask = wait(r"send you notifications", seconds=30)
        shot("may_notify")
        check("asks once whether it may send messages", ask)
        wait("^allow$").tap()
    wait(r"^Photo ", seconds=60, scroll=True)
    shot("sent")
    wait("Saved to your gallery", seconds=1200 if REAL else 120, scroll=not REAL)
    shot("saved")
    saved = gallery()
    check("the photo is saved in Pictures/Cloak", len(saved) == 1, saved)
    if saved:
        same_photo("photo_a.jpg", saved[0], sizes["photo_a.jpg"])
    time.sleep(2)
    check("and it is gone from the laptop", helper.waiting() == [], helper.waiting())
    if REAL:
        helper.say("quit")
        return

    # ---- second photo, app closed while the laptop works
    put_on_phone("photo_b.jpg", api)
    open_app()
    done_before = helper.count("POST /jobs  201")
    choose_photo("photo_b.jpg", api)
    end = time.time() + 180
    while helper.count("POST /jobs  201") == done_before and time.time() < end:
        time.sleep(1)
    check("a 12-megapixel photo is sent", helper.count("POST /jobs  201") == done_before + 1)
    sh("input keyevent 3")
    for _ in range(10):  # the phone only closes an app that has nothing left to do
        time.sleep(1)
        sh(f"am kill {PKG}")
        if sh(f"pidof {PKG}", check=False).strip() == "":
            break
    check("the app is closed, and the laptop is still working", sh(f"pidof {PKG}", check=False).strip() == "" and len(gallery()) == 1)
    time.sleep(FAKE_SECONDS + 5)
    sh(f"cmd jobscheduler run -f {PKG} 1", check=False)
    end = time.time() + 90
    while len(gallery()) < 2 and time.time() < end:
        time.sleep(2)
    second = [n for n in gallery() if n not in saved]
    check("with the app closed, the finished photo still arrives", len(second) == 1, gallery())
    if second:
        time.sleep(2)
        same_photo("photo_b.jpg", second[0], sizes["photo_b.jpg"])
    check("and a message says so", "Your protected photo is ready" in sh("dumpsys notification --noredact", check=False))
    open_app()
    wait("Saved to your gallery", seconds=60, scroll=True)
    shot("both_saved")

    # ---- odd cases
    sh(f"am start -W -a android.intent.action.SEND -t image/jpeg --eu android.intent.extra.STREAM content://media/external/images/media/999999 -n {PKG}/.MainActivity")
    sh("input swipe 500 700 500 2100 200")
    check("a shared photo it may not read is explained", wait("Could not read", seconds=40, scroll=True))
    sh("cmd uimode night yes", check=False)
    time.sleep(3)
    open_app()
    wait(id="pick", scroll=True)
    shot("dark")
    check("also on the dark page", *clock_can_be_read())
    sh("cmd uimode night no", check=False)
    time.sleep(3)

    # ---- the other buttons
    open_app()
    wait("^Look at it$", scroll=True).tap()
    time.sleep(4)
    shot("look_at_it")
    sh("input keyevent 4")
    open_app()
    put_on_phone("photo_a.jpg", api)
    before = helper.count("POST /jobs  201")
    choose_photo("photo_a.jpg", api)
    wait("^Stop and remove$", seconds=60, scroll=True).tap()
    wait("^stop it$").tap()
    end = time.time() + 40
    while (helper.waiting() or helper.count("POST /jobs  201") == before) and time.time() < end:
        time.sleep(1)
    check("stop and remove clears the photo from the laptop", helper.count("POST /jobs  201") == before + 1 and helper.waiting() == [], helper.waiting())
    check("and nothing new was saved", len(gallery()) == 2, gallery())
    wait("^Change laptop or address$", scroll=True).tap()
    wait("^Change laptop$").tap()
    check("the phone can let go of the laptop", wait("^Connect to your laptop$"))
    shot("let_go")
    never_crashed("the app never crashed", "phone_log.txt")
    if BEFORE:
        update(helper, api)
        never_crashed("nor did it crash after the update", "phone_log_update.txt")
    helper.say("quit")


def never_crashed(name, file):
    """Reads the phone's log since the last time this was asked."""
    log = adb("logcat", "-d", "-b", "crash,main", check=False, timeout=120)
    (OUT / file).write_text(log[-400000:], encoding="utf-8")
    crashes = [line for line in log.splitlines() if "FATAL EXCEPTION" in line or f"Process: {PKG}" in line]
    check(name, not any(PKG in line for line in crashes), crashes[:2])
    adb("logcat", "-c", "-b", "crash,main", check=False)


def version():
    found = re.search(r"versionName=(\S+)", sh(f"dumpsys package {PKG}", check=False))
    return found[1] if found else "none"


def update(helper, api):
    """The version people have now, connected to the laptop; then this app on top of it."""
    adb("uninstall", PKG, check=False)
    check("the earlier version installs", "Success" in adb("install", str(ROOT / BEFORE), timeout=300))
    old, codes = version(), helper.count("Pairing code:")
    helper.say("code")
    end = time.time() + 30
    while helper.count("Pairing code:") == codes and time.time() < end:
        time.sleep(0.5)
    open_app()
    wait("^Connect to your laptop$")
    fill("address", f"10.0.2.2:{PORT}")
    fill("code", helper.last(r"Pairing code: (\d{6})"))
    wait(id="connect", scroll=True).tap()
    wait("same four groups", seconds=60)
    wait("^yes$").tap()
    wait(id="pick", seconds=60)
    check("this app installs on top of it", "Success" in adb("install", "-r", str(APK), timeout=300))
    check("and it is a newer version", version() not in (old, "none"), f"{old} -> {version()}")
    open_app()
    check("it is still connected after the update", wait(id="pick", seconds=60))
    time.sleep(2)
    shot("after_update")
    had = gallery()
    put_on_phone("photo_a.jpg", api)
    choose_photo("photo_a.jpg", api)
    end = time.time() + 120
    while len(gallery()) == len(had) and time.time() < end:
        time.sleep(2)
        if look("^allow$"):  # it asks about messages once more after a fresh install
            look("^allow$").tap()
    check("and a photo still comes back protected", len(gallery()) == len(had) + 1, gallery())


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    # People's laptops do not come with the body-parts model, and without it two of the three
    # strengths must be grey. This machine may have it, so it is put aside for the visit.
    aside = PARTS.with_suffix(".aside")
    if REAL and PARTS.is_file():
        PARTS.rename(aside)
    try:
        run()
    except Exception as error:
        traceback.print_exc()
        check("the visit ran to its end", False, error)
        try:
            shot("stopped_here")
            (OUT / "phone_log.txt").write_text(adb("logcat", "-d", check=False, timeout=120)[-400000:], encoding="utf-8")
        except Exception:
            pass
    finally:
        if aside.is_file():
            aside.rename(PARTS)
    good = sum(c["ok"] for c in checks)
    (OUT / "results.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    print(f"\n{good} of {len(checks)} checks passed")
    sys.exit(0 if good == len(checks) else 1)


if __name__ == "__main__":
    main()
