"""Are Google's phone AIs, rebuilt in cloak/real/lite.py, the same as in Google's own runner?

    python lite_check.py <out folder> [files=selfie_segmenter.tflite,...] [practise=1] [threads=4]

For every .tflite file in models/weights/google and models/weights/people (also those inside a .task bundle):

    1. what is in it: its steps, sizes and colour scaling (<out>/<file>.txt has every step)
    2. the same picture through Google's plain runner (pip package ai-edge-litert) and through
       the rebuilt one, compared after EVERY step; the first step that differs is named
    3. for the three "where is the person" models: the rebuilt one, asked the way Google's
       MediaPipe asks it, against MediaPipe's own final answer on sample photos; which colour
       scaling and which way of shrinking the photo fits best
    4. practise=1: a short practice of faint noise on the rebuilt model, judged by MediaPipe.
       If Google's own copy loses the person, the slopes are right as well

Two of them cannot be compared step by step, and that is not counted as trouble: one has a step of
Google's own that the plain runner does not know (its final answers are compared, part 3), and the
newer tap-to-cut model is stored in whole numbers (it only judges, always in Google's own runner).

Ends with an error if a part failed; the other parts are still done.
"""
from __future__ import annotations

import collections
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
from cloak import finder_pass  # noqa: E402
from cloak.real.judges import PHONE, PHONE_FINDERS, PHONE_TAP, PhoneFinder, practised_answer  # noqa: E402
from cloak.real.lite import KINDS, Lite, pick  # noqa: E402
from cloak.real.people import FOLDER as PEOPLE  # noqa: E402
from cloak.real.people import KINDS as FINDERS  # noqa: E402
from cloak.verify import edit  # noqa: E402

CLOSE = 1e-3  # a step is the same if no number is further off than this share of its largest one
PHOTOS = (2, 5)


def files():
    """{name: contents} of every model file, bundles unpacked"""
    out = {}
    for path in sorted([*PHONE.iterdir(), *(PEOPLE.iterdir() if PEOPLE.is_dir() else [])]):
        if path.suffix == ".tflite":
            out[path.name] = path.read_bytes()
        elif zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as pack:
                for item in pack.infolist():
                    data = pack.read(item)
                    print(f"{path.name} holds {item.filename}, {len(data) / 1e6:.2f} MB, begins {data[:12]!r}", flush=True)
                    if data[4:8] == b"TFL3":
                        out[f"{path.stem}__{Path(item.filename).name}"] = data
    return out


def inventory(name, net, out):
    file = net.file
    say = lambda i: "-" if i < 0 else f"{i}:{'x'.join(map(str, file.shapes[i]))}{'*' if i in file.fixed else ''}"  # noqa: E731
    lines = [f"{n:4d} {s.name:26s} {' '.join(map(say, s.inputs))} -> {' '.join(map(say, s.outputs))} {s.how or ''}{' raw ' + s.custom.hex() if s.custom else ''}"
             for n, s in enumerate(file.steps)]
    (out / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n=== {name}: {len(file.steps)} steps, {sum(v.size for v in file.fixed.values()) / 1e6:.2f} million numbers, colour scaling {file.scaling}", flush=True)
    for word, places in (("in ", file.inputs), ("out", file.outputs)):
        for i in places:
            print(f"    {word} {i}: {file.names[i]} {file.shapes[i]} {KINDS.get(file.kinds[i], file.kinds[i]).__name__}", flush=True)
    print("    " + ", ".join(f"{k} {v}" for k, v in collections.Counter(s.name for s in file.steps).most_common()), flush=True)
    for i in range(len(file.outputs)):
        print(f"    answer {i} is squashed by {net.before_squashing(i)[1]}", flush=True)
    if net.unknown():
        print(f"    UNKNOWN STEPS: {net.unknown()}", flush=True)
        for step in [s for s in file.steps if s.name in net.unknown()][:12]:
            print(f"        {step.name}: {' '.join(map(say, step.inputs))} -> {' '.join(map(say, step.outputs))} raw {step.custom.hex()}", flush=True)


def beyond_the_plain_runner(name, net, asked):
    """Why this file cannot be compared step by step, or None"""
    own = sorted({s.name for s in net.file.steps if s.custom})
    if own and name in asked:
        return f"it has a step of Google's own ({', '.join(own)}); its final answers are compared below"
    return "it is stored in whole numbers and only judges, in Google's own runner" if name.startswith(PHONE_TAP.stem) else None


def pictures(net, photo):
    """Something for every entry of the model: the photo where the size fits, else quiet noise."""
    rng, out = np.random.default_rng(0), []
    for i in net.file.inputs:
        shape, kind = net.file.shapes[i], KINDS[net.file.kinds[i]]
        if len(shape) == 4 and shape[3] in (3, 4) and min(shape[1:3]) > 32:
            small = np.asarray(Image.fromarray(photo).resize((shape[2], shape[1]), Image.BILINEAR), np.float32) / 255.0
            if shape[3] == 4:  # a fourth layer: a blob in the middle, like a tap
                tap = np.zeros((*shape[1:3], 1), np.float32)
                tap[shape[1] * 2 // 5 : shape[1] * 3 // 5, shape[2] * 2 // 5 : shape[2] * 3 // 5] = 1
                small = np.concatenate([small, tap], 2)
            out.append(small[None])
        elif issubclass(kind, np.floating):
            out.append(rng.random(shape, np.float32))
        else:
            out.append(np.zeros(shape, kind))
    return out


def step_by_step(name, data, net, photo):
    """The rebuilt model against Google's plain runner, after every step. True if all are the same."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    theirs = Interpreter(model_content=data, experimental_preserve_all_tensors=True, num_threads=2,
                         experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    theirs.allocate_tensors()
    entries = pictures(net, photo)
    for i, value in zip(net.file.inputs, entries):
        theirs.set_tensor(i, value)
    theirs.invoke()
    with torch.no_grad():
        ours = net.run([torch.from_numpy(v) for v in entries], keep=True)
    names = [d["op_name"] for d in theirs._get_ops_details()]
    named = [(n, s.name, names[n]) for n, s in enumerate(net.file.steps) if n < len(names) and s.name != names[n]]
    print(f"    names of the steps: {'all as in the runner' if not named else named[:5]}", flush=True)
    off = []
    for n, step in enumerate(net.file.steps):
        for i in step.outputs:
            if i not in ours:
                continue
            a, b = ours[i].detach().float().numpy(), np.asarray(theirs.get_tensor(i), np.float32)
            gap = np.inf if a.shape != b.shape else float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-6)) if b.size else 0.0
            off.append((gap, n, step.name, a.shape, b.shape))
    first = next((o for o in off if not o[0] <= CLOSE), None)  # "not a number" is a difference too
    worst = max(off, key=lambda o: np.inf if np.isnan(o[0]) else o[0])
    print(f"    step by step: {sum(o[0] <= CLOSE for o in off)} of {len(off)} the same, worst {worst[0]:.2g} at step {worst[1]} ({worst[2]})", flush=True)
    if first:
        print(f"    FIRST STEP THAT DIFFERS: {first[1]} {first[2]}: off by {first[0]:.3g}, ours {first[3]}, theirs {first[4]}, set {net.file.steps[first[1]].how}", flush=True)
    return first is None


SHRINKS = {
    "picking from the corner": pick,
    "picking from the middle": lambda t, size: F.interpolate(t, size=size, mode="bilinear", align_corners=False),
    "averaging": lambda t, size: F.interpolate(t, size=size, mode="bilinear", align_corners=False, antialias=True),
}


def as_mediapipe(name, practise):
    """The rebuilt model against MediaPipe's final answers. True if they agree."""
    finder, mine, good = R.Finder(), FINDERS[name](), True
    settled = mine.low
    for number in PHOTOS:
        img = R.load_photo(R.SAMPLES / R.PHOTOS[number - 1])
        x, *_, valid = edit(img, "nothing", R.BATTERY["nothing"], np.ones(img.shape[:2], bool), None, R.TEST_SIZE, R.DEVICE)
        you = (practised_answer(finder, x) > 0.5) & valid
        google = PhoneFinder(name, x, you)
        theirs = google.answer(x)
        h, w = int(valid.any(1).sum()), int(valid.any(0).sum())
        rows = []
        for low in (0.0, -1.0):
            for shrink in SHRINKS:
                mine.low = low
                with torch.no_grad():
                    score = mine.score_at(SHRINKS[shrink](x[..., :h, :w], (mine.side, mine.side)))
                    ours = F.interpolate(torch.sigmoid(score), size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
                a, b = ours > 0.5, theirs[:h, :w] > 0.5
                rows.append((float(np.abs(ours - theirs[:h, :w]).mean()), float((a & b).sum() / max(1, (a | b).sum())), low, shrink))
        rows.sort(key=lambda r: r[0])
        print(f"    photo {number}: Google's layer {google.layer}{' turned' if google.turned else ''}, match with the outline {google.found:.2f}; rebuilt, best way first:", flush=True)
        for gap, same, low, shrink in rows:
            print(f"        colours {low:g}..1, shrunk by {shrink}: average gap {gap:.4f}, same outline {same:.3f}", flush=True)
        mine.low = settled
        used = next(r for r in rows if r[2] == settled and r[3] == "picking from the corner")  # what the practice does
        good &= used[1] > 0.97 and used[0] < rows[0][0] + 0.01
        if practise:
            real = you[:h, :w]
            whole = np.asarray(Image.fromarray(real).resize(img.shape[1::-1], Image.NEAREST))
            begin = time.time()
            for limit in (2.0, 4.0):
                out = finder_pass.practise(img, img, whole, mine, steps=80, limit=limit, plain=limit / 2)
                y, *_ = edit(out, "nothing", R.BATTERY["nothing"], whole, None, R.TEST_SIZE, R.DEVICE)
                before, after = (float(((google.answer(t) > 0.5) & you).sum() / you.sum()) for t in (x, y))
                print(f"        noise of {limit:g} steps practised on the rebuilt one: Google's own copy finds {100 * before:.0f}% -> {100 * after:.0f}% of the person, {time.time() - begin:.0f}s", flush=True)
    return good


def main():
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    places = [a for a in sys.argv[1:] if "=" not in a]
    if len(places) != 1 or set(extra) - {"files", "practise", "threads"}:
        raise SystemExit(__doc__)
    out = Path(places[0])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(extra.get("threads", 4)))
    photo = R.load_photo(R.SAMPLES / R.PHOTOS[PHOTOS[0] - 1])
    asked = {file: name for name, file in PHONE_FINDERS.items()}
    trouble = [f"{name}: no file" for name, kind in FINDERS.items() if kind.file.suffix == ".tflite" and not kind.file.is_file()]

    def part(label, work, *args):
        try:
            if work(*args) is False:
                trouble.append(label)
        except Exception:  # noqa: BLE001  the other parts are still worth doing
            trouble.append(label)
            traceback.print_exc(limit=4)
            sys.stderr.flush()

    for name, data in files().items():
        if "files" in extra and name not in extra["files"].split(","):
            continue
        try:
            net = Lite(data)
        except Exception:  # noqa: BLE001
            trouble.append(f"{name}: reading")
            traceback.print_exc(limit=4)
            continue
        part(f"{name}: inventory", inventory, name, net, out)
        if net.unknown():
            trouble.append(f"{name}: unknown steps")
            continue
        why = beyond_the_plain_runner(name, net, asked)
        if why:
            print(f"    not compared step by step: {why}", flush=True)
        else:
            part(f"{name}: step by step", step_by_step, name, data, net, photo)
        if name in asked:
            part(f"{name}: against MediaPipe", as_mediapipe, asked[name], extra.get("practise", "1") == "1")
    print("\nall parts went well" if not trouble else f"\nTROUBLE: {trouble}", flush=True)
    sys.exit(1 if trouble else 0)


if __name__ == "__main__":
    main()
