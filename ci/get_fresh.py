"""Fetches a few openly licensed photos that no recipe was ever tuned on, for the last, fair check of the tool.

    python3 -I ci/get_fresh.py <folder> <how many>

Each shows one grown-up (marked as a man or a woman; no photo with a boy or a girl) with a visible face,
large enough to be cut out. Same source as ci/get_photos.py: the validation part of Open Images (photos
CC BY 2.0, boxes CC BY 4.0). Their order is fixed by their names, so photo number N is the same on every
machine; one that cannot be fetched stops the job. Runs on GitHub's machines only: no photo is put in
the repository.
"""
import base64
import csv
import hashlib
import importlib.util
import io
import sys
from collections import defaultdict
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_photos_help", Path(__file__).with_name("get_photos.py"))
help_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(help_)

MAN_WOMAN, FACE = {"/m/04yx4", "/m/03bt1vf"}, "/m/0dzct"


def choose(count):
    data = help_.get.fetch(help_.BOXES[0])
    if base64.b64encode(hashlib.md5(data).digest()).decode() != help_.BOXES[1]:
        raise SystemExit("the list of boxes is not the one expected: not used")
    grown, faces, skip = defaultdict(list), defaultdict(int), set()
    for row in csv.DictReader(io.StringIO(data.decode())):
        name, label = row["ImageID"], row["LabelName"]
        if label in help_.CHILD:
            skip.add(name)
        if label == FACE:
            faces[name] += 1
        if label in help_.GROWN_UP:
            left, right, top, bottom = (float(row[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
            plain = all(row[k] == "0" for k in ("IsGroupOf", "IsDepiction", "IsInside"))
            grown[name].append((label in MAN_WOMAN and plain and bottom - top >= 0.45 and 0.12 <= (bottom - top) * (right - left) <= 0.85))
    fit = [name for name, people in grown.items() if people == [True] and faces[name] == 1 and name not in skip]
    print(f"{len(fit)} photos with one grown-up and one face; taking {count}", flush=True)
    return sorted(fit, key=lambda name: hashlib.sha1(("fresh " + name).encode()).hexdigest())[:count]


def main():
    folder, count = Path(sys.argv[1]), int(sys.argv[2])
    for number, name in enumerate(choose(count), 1):
        data = help_.get.fetch(help_.PHOTO.format(name))
        if not data.startswith(b"\xff\xd8") or len(data) > 6_000_000:
            raise SystemExit(f"photo {number} is not a photo")
        (folder / f"fresh_{number:02d}.jpg").write_bytes(data)
        print(f"fresh_{number:02d}.jpg: {len(data) // 1000} KB, {hashlib.sha256(data).hexdigest()[:12]}", flush=True)


if __name__ == "__main__":
    main()
