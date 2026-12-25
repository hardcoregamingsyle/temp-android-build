"""A pretend photo worker for tests: waits a little, then copies the photo unchanged."""
import argparse
import json
import os
import shutil
import sys
import time


def say(path, progress, eta, message):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"progress": progress, "eta_seconds": eta, "message": message}, f)
    for _ in range(50):
        try:
            os.replace(path + ".tmp", path)
            return
        except PermissionError:  # Windows: the server is reading it right now
            time.sleep(0.02)


def main():
    if "--levels" in sys.argv[1:]:
        print(json.dumps(os.environ.get("CLOAK_FAKE_LEVELS", "clean,balanced,strong").split(",")))
        return 0
    parser = argparse.ArgumentParser()
    for name in ("--in", "--out", "--level", "--progress"):
        parser.add_argument(name, required=True, dest=name[2:])
    parser.add_argument("--seconds", type=float,
                        default=float(os.environ.get("CLOAK_FAKE_SECONDS", "2")))
    args = parser.parse_args()
    if os.environ.get("CLOAK_FAKE_PIDFILE"):
        with open(os.environ["CLOAK_FAKE_PIDFILE"], "w") as f:
            f.write(str(os.getpid()))
    if os.environ.get("CLOAK_FAKE_FAIL") == "1":
        print("The pretend worker was told to fail.", file=sys.stderr)
        return 3
    steps = 4
    for step in range(steps):
        say(args.progress, step / steps, args.seconds * (steps - step) / steps, "Pretending to work.")
        time.sleep(args.seconds / steps)
    source = getattr(args, "in")
    with open(source, "rb") as f:
        ext = ".png" if f.read(4) == b"\x89PNG" else ".jpg"
    shutil.copyfile(source, args.out + ext)
    say(args.progress, 1.0, 0, "Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
