"""Fetches openly licensed photos for the painter to learn on (engine/tests/painter_train.py).

    python3 -I ci/get_practice.py <folder> <part> <of how many parts> [at most this many]
    python3 -I ci/get_practice.py <folder> exam [how many]

Same source as ci/get_photos.py: the validation part of Open Images (photos CC BY 2.0, boxes
CC BY 4.0). Only photos with a grown-up large enough to be cut out, none marked as showing
children in any of the lists. The first HELD_OUT of them are for the exam (engine/tests/painter_exam.py) and never
practised on, nor is any photo of the last, fair check (ci/get_fresh.py). Each machine takes
its own part. Runs on GitHub's machines only: no photo is put in the repository or handed on.
"""
import base64
import concurrent.futures
import csv
import hashlib
import http.client
import importlib.util
import io
import json
import sys
from pathlib import Path


def help_from(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


photos, fresh = help_from("get_photos"), help_from("get_fresh")
HELD_OUT = 100
LABELS = ("https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv", "hyDnL7h7iaxLrSd+B2vR7A==")
# child, baby, boy, girl, adolescent; laughing baby, child actor, child model; kindergarten, nursery, playground, school uniform;
# infant baptism, infant bed, baby carriage, baby carrier, clothing for babies and toddlers
CHILDREN = {"/m/0ytgt", "/m/0jnvp", "/m/01bl7v", "/m/05r655", "/m/0ldpy", "/m/04q6pb5", "/m/0mbx4", "/m/0bgmt1", "/m/01ft5b", "/m/02pv0pf",
            "/m/01h_1n", "/m/0fg3h", "/m/0611r", "/m/061hd_", "/m/03ylns", "/m/0h8npdz", "/m/0h8q07j"}


def with_children():
    """The photos somebody marked as showing children, over and above the boxes (photos.choose leaves out those)."""
    data = photos.get.fetch(LABELS[0])
    if base64.b64encode(hashlib.md5(data).digest()).decode() != LABELS[1]:
        raise SystemExit("the list of labels is not the one expected: not used")
    return {row["ImageID"] for row in csv.DictReader(io.StringIO(data.decode())) if row["LabelName"] in CHILDREN and float(row["Confidence"]) > 0}


def split():
    """(the photos of the exam, those to practise on), each with the boxes round its grown-ups"""
    last, children = set(fresh.choose(12)), with_children()
    listed = [(name, boxes) for name, boxes in photos.choose(10**9) if boxes and name not in last]
    # divided first and thinned out afterwards, so that a photo never changes sides
    exam, practice = ([item for item in side if item[0] not in children] for side in (listed[:HELD_OUT], listed[HELD_OUT:]))
    print(f"{len(listed)} photos, {len(listed) - len(exam) - len(practice)} left out for showing children; {len(exam)} for the exam, {len(practice)} to practise on", flush=True)
    return exam, sorted(practice)


def main():
    folder, part = Path(sys.argv[1]), sys.argv[2]
    folder.mkdir(parents=True, exist_ok=True)
    exam, practice = split()
    if part == "exam":
        mine = exam[: int(sys.argv[3]) if len(sys.argv) > 3 else None]
    else:
        mine = practice[int(part) :: int(sys.argv[3])][: int(sys.argv[4]) if len(sys.argv) > 4 else None]

    def one(item):
        name, boxes = item
        path = folder / f"{name}.jpg"
        for _ in range(3):
            try:
                data = photos.get.fetch(photos.PHOTO.format(name))
                if not data.startswith(b"\xff\xd8") or len(data) > 6_000_000:
                    return None
                path.write_bytes(data)
                return {"file": path.name, "boxes": boxes}
            except (SystemExit, http.client.HTTPException, OSError):  # cut short: once more
                continue
        return "missing"

    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        got = [g for g in pool.map(one, mine) if g]
    missing = got.count("missing")
    if missing > (0 if part == "exam" else 0.1 * len(mine)):  # two exams on different photos could not be compared
        raise SystemExit(f"{missing} of {len(mine)} photos could not be fetched")
    got = [g for g in got if g != "missing"]
    (folder / "list.json").write_text(json.dumps(got))
    print(f"part {part}: {len(got)} of {len(mine)} photos, {sum(f.stat().st_size for f in folder.glob('*.jpg')) / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
