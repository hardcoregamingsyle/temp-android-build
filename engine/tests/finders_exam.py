"""Do "main subject" AIs that were NEVER practised on still find the person?

    python finders_exam.py <run folder> [<run folder> ...] [threads=2] [finders=isnet,g_selfie]

Each run folder holds photoN_protected.png and results.json. Every finder whose file is
there (cloak/real/judges.py: five of a popular background remover, three of Google's for phones,
two small finders of people, five of other builds) looks at the protected picture and at the untouched photo after each of the battery's 33 travels, and its outline is compared
with the true one. Two ways of reading an answer are both kept:

    plain      where the finder itself is more than half sure
    stretched  its answer first stretched so that its surest spot counts as fully sure, as
               the usual background removers do: a finder that has only become unsure still
               gives a clean outline this way, so this is the harder test

Writes finders.json into each run folder (and once per photo, next to the run folders,
the same for the untouched photo), and prints after how many travels each finder still
gives a good outline (match 0.6 or more), out of those where it did for the untouched photo.
Google's tap-to-cut model is asked too, with five taps on the person after each travel
(phone_tap.json: [travel, tap number, match]).
A finder that breaks down is named at the end and the program ends red; the others are still asked.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
from cloak.memory import held  # noqa: E402
from cloak.real.judges import PHONE_FINDERS, PhoneTap, finders_here, judge, known_finders, phone_judges_here  # noqa: E402
from cloak.verify import edit  # noqa: E402

GOOD = 0.6


def match(mask, real):
    return float((mask & real).sum() / max(1, (mask | real).sum()))


def travelled(picture, you):
    """[(travel, canvas, outline, valid)]: the picture after every travel that leaves something of the person"""
    out = []
    for travel, remover in R.BATTERY.items():
        x, real, _, valid = edit(picture, travel, remover, you, None, R.TEST_SIZE, R.DEVICE)
        if real.any():
            out.append((travel, x, real, valid))
    return out


def exam(looks, name, answer):
    """[travel, finder, share of the person (plain), match (plain), match (stretched)]"""
    rows = []
    for travel, x, real, valid in looks:
        sure = np.where(valid, answer(x), 0.0)
        plain = sure > 0.5
        low, high = float(sure[valid].min()), float(sure[valid].max())
        wide = valid & ((sure - low) / max(high - low, 1e-6) > 0.5)
        rows.append([travel, name, float((plain & real).sum() / real.sum()), match(plain, real), match(wide, real)])
    return rows


# Which finders have something in common: their makers, or the ready-made reader they start from. "Never met" is only
# said of one that shares neither with a practised one: silueta is a shrunken copy of u2net and falls with it, which
# made an earlier "never met" number look too good.
MAKERS = {name: maker for maker, names in {
    "U-2-Net and its successors": ("u2netp", "u2net", "silueta", "u2net_human", "isnet", "ormbg"),
    "Google": ("g_selfie", "g_parts", "g_deeplab", "g_touch", "google tap"),
    "torchvision": ("lraspp", "deeplab_mobile", "deeplab_r50"),
    "start from Swin": ("inspyrenet", "ben2", "birefnet"),
    "start from DINOv2": ("eomt", "rfdetr"),
}.items() for name in names}
MARKS = {"met": "", "related": "~", "never met": "*"}


def standing(name, practised):
    """How a finder stands to those a picture was practised on: "met", "related" (see MAKERS) or "never met"."""
    if name in practised:
        return "met"
    return "related" if name in MAKERS and MAKERS[name] in {MAKERS.get(p) for p in practised} else "never met"


def met_finders(notes):
    """The finders a picture was practised on, from its results.json (the oldest ones only knew u2netp)."""
    if notes.get("random") and "finder layer" not in notes:  # (random noise, but a layer on top of it is practised)
        return []
    return notes.get("finders practised", ["u2netp"]) if notes.get("finder practised", True) else []


def bare(rows):
    """Older files called the small finder "u2netp (practised)", whether it was or not."""
    return [[r[0], r[1].replace(" (practised)", ""), *r[2:]] for r in rows]


def tally(before, after):
    """{finder: {"plain": (still good, were good), "stretched": ...}}, travel by travel."""
    was = {(r[0], r[1]): r for r in bare(before)}
    out = {}
    for row in bare(after):
        old = was.get((row[0], row[1]))
        if old is None:
            continue
        counts = out.setdefault(row[1], {"plain": [0, 0], "stretched": [0, 0]})
        for kind, col in (("plain", 3), ("stretched", 4)):
            if old[col] >= GOOD:
                counts[kind][1] += 1
                counts[kind][0] += row[col] >= GOOD
    return out


def tap_exam(looks, cutter):
    rows = []
    for travel, x, real, valid in looks:
        taps = [clicks[0] for clicks, _ in R.pointing(real)["tap"]]
        rows += [[travel, i, match(mask & valid, real)] for i, mask in enumerate(cutter.cut(x, taps))]
    return rows


def tap_tally(before, after):
    was = {(r[0], r[1]): r[2] for r in before}
    asked = [r for r in after if was.get((r[0], r[1]), 0.0) >= GOOD]
    return sum(r[2] >= GOOD for r in asked), len(asked)


def outline(photo, img, folder):
    """The true outline of the person (what most of the four cut-out AIs agree on), made once per photo."""
    file = folder / f"_person_photo{photo}.png"
    if not file.exists():
        finder = R.Finder()
        ref = R.consensus(img, [R.MODELS[n](finder=finder) for n in R.REFEREES], finder)
        Image.fromarray((ref * 255).astype(np.uint8)).save(file)
    return np.asarray(Image.open(file).convert("L").resize(img.shape[1::-1], Image.NEAREST)) > 0


def main():
    runs = [Path(a) for a in sys.argv[1:] if "=" not in a]
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if not runs or set(extra) - {"threads", "finders"}:
        raise SystemExit(__doc__)
    threads = int(extra.get("threads", 2))
    torch.set_num_threads(threads)
    phone, can_tap = phone_judges_here()
    names = extra["finders"].split(",") if "finders" in extra else finders_here() + phone
    if not names or set(names) - set(known_finders()) - set(PHONE_FINDERS):
        raise SystemExit(f"no finder to judge with; known: {', '.join([*known_finders(), *PHONE_FINDERS])}")
    names = ["u2netp", *(n for n in names if n not in PHONE_FINDERS), *(n for n in names if n in PHONE_FINDERS)]
    start, trouble = time.time(), []
    for run in runs:
        notes = json.loads((run / "results.json").read_text())
        photo = int(notes.get("photo", 1))
        img = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
        you = outline(photo, img, run.parent)
        picture = np.array(Image.open(run / f"photo{photo}_protected.png").convert("RGB"))
        if picture.shape != img.shape:
            raise SystemExit(f"{run}: the picture {picture.shape} does not fit the photo {img.shape}")
        x, real, *_ = edit(img, "nothing", R.BATTERY["nothing"], you, None, R.TEST_SIZE, R.DEVICE)
        untouched, protected = travelled(img, you), travelled(picture, you)
        kept = run.parent / f"_finders_unprotected_photo{photo}.json"
        before = bare(json.loads(kept.read_text())) if kept.exists() else []
        known, after = {r[1] for r in before}, []
        for name in names:
            try:
                with closing(judge(name, x, real, threads)) as eye:
                    if name not in known:
                        before += exam(untouched, name, eye.answer)
                        kept.write_text(json.dumps(before))
                    after += exam(protected, name, eye.answer)
                    about = f": its layer {eye.layer}{' (turned)' if eye.turned else ''} is the person, match {eye.found:.2f} on the untouched photo" if name in PHONE_FINDERS else " asked"
            except Exception:  # noqa: BLE001  hours of practice hang on the other answers
                trouble.append(name)
                about = " DOES NOT ANSWER"
                traceback.print_exc(limit=5, file=sys.stdout)
            print(f"    {name}{about}, {time.time() - start:.0f}s{held()}", flush=True)
        (run / "finders.json").write_text(json.dumps(after))
        print(f"{run.name}, photo {photo}: good outlines still made / made from the untouched photo, {len(R.BATTERY)} travels, {time.time() - start:.0f}s", flush=True)
        for name, counts in tally(before, after).items():
            name += {"met": " (practised)", "related": " (related)", "never met": ""}[standing(name, met_finders(notes))]
            print(f"    {name:26s} plain {counts['plain'][0]:2d} / {counts['plain'][1]:2d}    stretched {counts['stretched'][0]:2d} / {counts['stretched'][1]:2d}", flush=True)
        if can_tap:
            old = run.parent / f"_phone_tap_unprotected_photo{photo}.json"
            with closing(PhoneTap(x, real, R.inner_point(real))) as cutter:
                if not old.exists():
                    old.write_text(json.dumps(tap_exam(untouched, cutter)))
                taps = tap_exam(protected, cutter)
            (run / "phone_tap.json").write_text(json.dumps(taps))
            good, were = tap_tally(json.loads(old.read_text()), taps)
            print(f"    Google's tap-to-cut  good stickers {good} / {were}, {time.time() - start:.0f}s", flush=True)
    if trouble:
        raise SystemExit(f"TROUBLE: no answer from {', '.join(sorted(set(trouble)))}")


if __name__ == "__main__":
    main()
