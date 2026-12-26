"""Fetches openly licensed photos to toughen the practice AIs with (engine/tests/harden.py).

    python3 -I ci/get_photos.py <folder> [how many]

They come from the validation part of Open Images (photos CC BY 2.0, boxes CC BY 4.0,
storage.googleapis.com/openimages). Three in four show a grown-up person large enough to be cut
out; pictures marked as showing boys or girls are left out. Runs on GitHub's machines only: no
photo is put in the repository or handed on. The first 40 are the ones never trained on.
"""
import base64
import concurrent.futures
import csv
import hashlib
import http.client
import importlib.util
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_far_help", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

BOXES = ("https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv", "xeggDfEp6mhn6RPosh/KuQ==")
PHOTO = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
GROWN_UP = {"/m/01g317", "/m/04yx4", "/m/03bt1vf"}  # person, man, woman
CHILD = {"/m/01bl7v", "/m/05r655"}  # boy, girl


def choose(count):
    data = get.fetch(BOXES[0])
    if base64.b64encode(hashlib.md5(data).digest()).decode() != BOXES[1]:
        raise SystemExit("the list of boxes is not the one expected: not used")
    people, skip, every = defaultdict(list), set(), set()
    for row in csv.DictReader(io.StringIO(data.decode())):
        name = row["ImageID"]
        every.add(name)
        if row["LabelName"] in CHILD:
            skip.add(name)
        if row["LabelName"] in GROWN_UP and row["IsGroupOf"] != "1" and row["IsDepiction"] != "1":
            left, right, top, bottom = (float(row[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
            if bottom - top >= 0.35 and (bottom - top) * (right - left) >= 0.05:
                people[name].append(((bottom - top) * (right - left), [left, top, right, bottom]))
    order = lambda names: sorted(names, key=lambda n: hashlib.sha1(n.encode()).hexdigest())
    those = order(set(people) - skip)
    others = order(every - skip - set(people))
    first, rest = those[:40], those[40:40 + (count - 40) * 3 // 4] + others[:(count - 40) // 4]
    random.Random(1).shuffle(rest)
    print(f"{len(every)} photos listed, {len(those)} with a grown-up to cut out; taking {len(first) + len(rest)}", flush=True)
    return [(name, [box for _, box in sorted(people.get(name, []), reverse=True)]) for name in first + rest]


def main():
    folder, count = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1600
    folder.mkdir(parents=True, exist_ok=True)

    def one(item):
        name, boxes = item
        try:
            data = get.fetch(PHOTO.format(name))
        except (SystemExit, http.client.HTTPException):  # gone, or cut short: one photo less
            return None
        if not data.startswith(b"\xff\xd8") or len(data) > 6_000_000:
            return None
        (folder / f"{name}.jpg").write_bytes(data)
        return {"file": f"{name}.jpg", "boxes": boxes}

    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        got = [g for g in pool.map(one, choose(count)) if g]
    (folder / "list.json").write_text(json.dumps(got))
    size = sum(f.stat().st_size for f in folder.iterdir())
    print(f"{len(got)} photos, {size / 1e6:.0f} MB", flush=True)
    if len(got) < 0.9 * count:
        raise SystemExit("too many are missing")


if __name__ == "__main__":
    main()
