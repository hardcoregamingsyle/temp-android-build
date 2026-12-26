"""Fetches openly licensed photos for the painter to learn on (engine/tests/painter_train.py).

    python3 -I ci/get_practice.py <folder> <part> <of how many parts> [at most this many]
    python3 -I ci/get_practice.py <folder> exam [how many]

Same source as ci/get_photos.py: the validation part of Open Images (photos CC BY 2.0, boxes
CC BY 4.0). Only photos with a grown-up large enough to be cut out, none marked as showing boys
or girls. The first HELD_OUT of them are for the exam (engine/tests/painter_exam.py) and never
practised on, nor is any photo of the last, fair check (ci/get_fresh.py). Each machine takes
its own part. Runs on GitHub's machines only: no photo is put in the repository or handed on.
"""
import concurrent.futures
import http.client
import importlib.util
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


def split():
    """(the photos of the exam, those to practise on), each with the boxes round its grown-ups"""
    last = set(fresh.choose(12))
    listed = [(name, boxes) for name, boxes in photos.choose(10**9) if boxes and name not in last]
    return listed[:HELD_OUT], sorted(listed[HELD_OUT:])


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
        return None

    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        got = [g for g in pool.map(one, mine) if g]
    (folder / "list.json").write_text(json.dumps(got))
    print(f"part {part}: {len(got)} of {len(mine)} photos, {sum(f.stat().st_size for f in folder.glob('*.jpg')) / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
