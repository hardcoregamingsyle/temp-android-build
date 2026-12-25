"""Recipes side by side: how many in 100 of the good stickers are still made.

    python compare_runs.py <folder holding the runs> [<part of a name> ...] [bar=0.6] [each=1]

Runs are called <recipe>_p<photo>_<layer>. Every line is one recipe with one finder layer, over
all the photos it was judged on (each=1: every photo on a line of its own). A star marks an AI
the noise never met. Columns: the six cut-out AIs (clicks, taps, boxes after 16 travels), all the
AIs it met and all it never met, the sticker button, the face-less "main subject" finders it never
met (33 travels, the hardest reading), Google's tap-to-cut (never met by any recipe), and, if it
was asked (rejudge.py panel=far), the far panel: three AIs nothing is ever practised on ("!" = not
asked about every photo or every travel of that line), and (panel=meta) SAM 2.1 in all four sizes,
the AI Meta names for the cut-outs of its Edits app ("!" as above).
Lower is better protection everywhere. "of" is how many stickers that number stands on.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_judged import RATED, baseline  # noqa: E402
from finders_exam import MARKS, met_finders, standing, tally, tap_tally  # noqa: E402
from tally_runs import POINTED, pairs, unpaired  # noqa: E402

AIS = ("mobilesam", "efficientsam", "sam2", "efficientvit", "sam_vit_b", "sam2_base")
FAR = ("sam_vit_l", "sam2_large", "repvit_sam")
META = {"sam2": "2.1 tiny", "sam2_small": "2.1 small", "sam2_base": "2.1 base", "sam2_large": "2.1 large"}


def counts(folder, run, bar):
    """{column: [still good, were good]} of one run, what it practised on, its photo, its dB, and for every extra
    panel that was asked whether it was asked about every travel."""
    done = json.loads((run / "judged.json").read_text())
    photo, met = done["photo"], done["practised"]
    before, _ = baseline(folder / f"_judged_unprotected_photo{photo}.json")
    count = defaultdict(lambda: [0, 0])
    asked, whole = [(before, done["rows"], "never met", "button", {})], {}
    for panel, columns in (("far", {}), ("meta", META)):
        if (run / f"judged_{panel}.json").exists():
            old, _ = baseline(folder / f"_judged_{panel}_unprotected_photo{photo}.json")
            answers = json.loads((run / f"judged_{panel}.json").read_text())
            asked.append((old, answers["rows"], f"{panel} panel", f"{panel} button", columns))
            whole[panel] = answers.get("travels") == done.get("travels")
    for old, rows, group, button, columns in asked:
        gone = unpaired(old, rows)
        if gone:
            print(f"{run.name}: NOT COUNTED, the untouched photo's answers are missing: {', '.join(sorted(gone))}")
        for (_, model, mode), b, a in pairs(old, rows):
            if b[RATED] < bar:
                continue
            # the meta panel has columns of its own: two of its AIs are asked by the usual exam as well
            who = "met" if model in met and not columns else group
            names = (columns.get(model, model), who) if mode in POINTED else (button,) if mode == "button" else ()
            for name in names:
                count[name][1] += 1
                count[name][0] += a[RATED] >= bar
    known = met_finders(json.loads((run / "results.json").read_text()))
    eyes, kept = run / "finders.json", folder / f"_finders_unprotected_photo{photo}.json"
    if eyes.exists() and kept.exists():
        for name, c in tally(json.loads(kept.read_text()), json.loads(eyes.read_text())).items():
            # the harder reading; one that never gave a good outline of the untouched photo says nothing
            worst = max(c["plain"], c["stretched"], key=lambda v: (v[1] > 0, v[0] / max(1, v[1]), v[1]))
            into = count["finders " + standing(name, known)]
            into[0] += worst[0]
            into[1] += worst[1]
    taps, old = run / "phone_tap.json", folder / f"_phone_tap_unprotected_photo{photo}.json"
    if taps.exists() and old.exists():
        good, were = tap_tally(json.loads(old.read_text()), json.loads(taps.read_text()))
        count["google tap"] = [good, were]
    return count, met, photo, done.get("psnr") or 0.0, whole, MARKS[standing("google tap", known)]


def main():
    args = [a for a in sys.argv[1:] if "=" not in a]
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if not args or set(extra) - {"bar", "each"}:
        raise SystemExit(__doc__)
    folder, bar = Path(args[0]), float(extra.get("bar", 0.6))
    lines = defaultdict(lambda: {"count": defaultdict(lambda: [0, 0]), "photos": [], "met": (), "db": [], "whole": [], "tap": ""})
    for judged in sorted(folder.glob("*/judged.json")):
        name = judged.parent.name
        shape = re.fullmatch(r"(.+)_p(\d+)_(\w+)", name)
        if not shape or (args[1:] and not any(part in name for part in args[1:])):
            continue
        count, met, photo, db, whole, tap = counts(folder, judged.parent, bar)
        line = lines[name if extra.get("each") == "1" else f"{shape[1]} {shape[3]}"]
        for column, (a, b) in count.items():
            line["count"][column][0] += a
            line["count"][column][1] += b
        line["photos"].append(photo)
        line["met"] = met
        line["db"].append(db)
        line["whole"].append(whole)
        line["tap"] = tap
    columns = [*AIS, "met", "never met", "button", "finders met", "finders related", "finders never met", "google tap"]
    if any("far panel" in line["count"] for line in lines.values()):
        columns += [*FAR, "far panel", "far button"]
    if any("meta panel" in line["count"] for line in lines.values()):
        columns += [*META.values(), "meta panel", "meta button"]
    ais = {**{name: name for name in (*AIS, *FAR)}, **{column: name for name, column in META.items()}}
    print(f"good stickers still made, in 100 (match {bar:g} or better; * = never met, ~ = same makers as one that was practised on)")
    print(f"{'recipe and layer':22s} {'photos':12s} {'dB':>5s} " + " ".join(f"{c.replace('finders', 'find.')[:12]:>12s}" for c in columns))
    for name, line in lines.items():
        cells = []
        for c in columns:
            a, b = line["count"].get(c, (0, 0))
            star = line["tap"] if c == "google tap" else "*" if c in ais and ais[c] not in line["met"] else ""
            panel = "far" if c in FAR or c.startswith("far ") else "meta" if c in META.values() or c.startswith("meta ") else ""
            gap = "!" if panel and not all(whole.get(panel) for whole in line["whole"]) else ""
            cells.append(f"{gap}{star}{100 * a / b:.0f} of {b}" if b else "-")
        print(f"{name:22s} {','.join(map(str, sorted(line['photos']))):12s} {sum(line['db']) / len(line['db']):5.1f} " + " ".join(f"{c:>12s}" for c in cells))


if __name__ == "__main__":
    main()
