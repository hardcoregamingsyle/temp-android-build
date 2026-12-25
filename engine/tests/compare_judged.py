"""Side-by-side reading of runs judged by rejudge.py.

The number that matters: out of the attempts that made a good sticker of you
from the UNPROTECTED photo, how many still make one from the protected photo.
"Good sticker" = the cut-out matches your outline to 60% or more (all of you
with little else). Lower is better for you.

    python compare_judged.py <folder holding the runs> <run> [<run> ...]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

GOOD = 0.6  # match with your outline that still counts as a usable sticker of you
GROUPS = {
    "untouched": ["nothing"],
    "uploaded": ["app upload", "jpeg 70", "jpeg 50", "jpeg 30", "repost", "webp 60"],
    "shrunk": ["half size", "third size", "screenshot"],
    "cropped": ["crop 15%", "tight crop", "very tight crop"],
    "filtered": ["heavy denoise", "art smoothing", "caption"],
}
GROUP_OF = {t: g for g, ts in GROUPS.items() for t in ts}
MODES = ["clicks on you", "box", "tap", "button", "finder alone"]


def paired(before, after):
    """{(travel, model, mode): [(unprotected row, protected row), ...]} in asking order."""
    def by_key(rows):
        out = defaultdict(list)
        for r in rows:
            out[(r[0], r[1], r[2])].append(r)
        return out
    b, a = by_key(before), by_key(after)
    return {k: list(zip(b[k], a[k])) for k in a if k in b and len(a[k]) == len(b[k])}


RATED, STRICT = 6, 8  # which stored match counts (see rejudge.py): the AI's own choice, or the worst case for you
READING = 2  # the strict column means the same only in files of this reading (see rejudge.py)


def baseline(file):
    """(rows, reading) of a judged unprotected photo: a bare list of rows in old files."""
    d = json.loads(file.read_text())
    return (d["rows"], d.get("reading", 0)) if isinstance(d, dict) else (d, 0)


def tally(pairs, models, mode, group=None, col=RATED):
    """(still good, were good, mean share of you left) over the attempts that worked unprotected."""
    good = was = 0
    shares = []
    for (travel, model, m), rows in pairs.items():
        if m != mode or model not in models or (group and GROUP_OF.get(travel) != group):
            continue
        for before, after in rows:
            if before[col] >= GOOD:
                was += 1
                good += after[col] >= GOOD
                shares.append(after[5 if col == STRICT else 4])
    return good, was, (100.0 * sum(shares) / len(shares) if shares else float("nan"))


def line(pairs, models, mode, col=RATED):
    parts = []
    for group in GROUPS:
        good, was, _ = tally(pairs, models, mode, group, col)
        parts.append(f"{group} {good}/{was}" if was else f"{group} -")
    good, was, share = tally(pairs, models, mode, col=col)
    total = f"ALL {good}/{was} = {100 * good / was:3.0f}%, {share:3.0f}% of you left" if was else "ALL -"
    return f"{total:42s} | " + ", ".join(parts)


def main():
    root, names = Path(sys.argv[1]), sys.argv[2:]
    table, strict_table = [], []
    for name in names:
        f = root / name / "judged.json"
        if not f.exists():
            print(f"{name}: not judged yet")
            continue
        d = json.loads(f.read_text())
        before, reading = baseline(root / f"_judged_unprotected_photo{d['photo']}.json")
        pairs = paired(before, d["rows"])
        if d.get("travels") and set(d["travels"]) != {r[0] for r in before}:
            print(f"  (quick look: only the travels {', '.join(d['travels'])})")
        models = sorted({k[1] for k in pairs if k[2] != "finder alone"})
        team = d["practised"] if isinstance(d["practised"], list) else [d["practised"]]
        practised = [m for m in models if m in team]
        unseen = [m for m in models if m not in team]
        finders = sorted({k[1] for k in pairs if k[2] == "finder alone"})
        print(f"\n{name}  (photo {d['photo']}, level {d['level']}, PSNR {d['psnr']:.1f} dB, practised on {', '.join(team)})")
        print("  good stickers of you that are STILL good after protection (still good / were good), by how the photo travelled")
        for who, group in (("never-met AIs", unseen), ("practised AI", practised)):
            for mode in ("clicks on you", "box", "tap", "button"):
                note = "" if mode != "button" or d.get("finder practised") else "  (finder not practised in this run)"
                print(f"    {who:13s} {mode:13s}: {line(pairs, group, mode)}{note}")
        print(f"    {'finder alone':27s}: {line(pairs, finders, 'finder alone')}")
        row = [name, d["psnr"]]
        for group in (unseen, practised):
            for mode in ("clicks on you", "box", "tap"):
                good, was, share = tally(pairs, group, mode)
                row.append((good, was, share))
        table.append(row)
        if reading >= READING and d.get("reading", 0) >= READING:
            print("  STRICT reading (any cut-out the AI offers, whole, or only the piece under the finger, or only its biggest piece, is a good sticker of you):")
            for who, group in (("never-met AIs", unseen), ("practised AI", practised)):
                for mode in ("clicks on you", "box", "tap", "button"):
                    print(f"    {who:13s} {mode:13s}: {line(pairs, group, mode, STRICT)}")
            print(f"    {'finder alone':27s}: {line(pairs, finders, 'finder alone', STRICT)}")
            row = [name, d["psnr"]]
            for group in (unseen, practised):
                for mode in ("clicks on you", "box", "tap"):
                    row.append(tally(pairs, group, mode, col=STRICT))
            strict_table.append(row)
        else:
            print("  (judged before the present strict reading existed: judge it again with rejudge.py to get it)")
    print("\nSIDE BY SIDE: good stickers still good (percent; lower is better), all travels together")
    print(f"   {'run':34s} {'PSNR':>5s} | never-met: {'5 clicks':>9s} {'box':>9s} {'tap':>9s} | practised: {'5 clicks':>9s} {'box':>9s} {'tap':>9s}")
    for title, rows in (("", table), ("\nSIDE BY SIDE, STRICT reading (any offered cut-out: whole, the piece under the finger, or its biggest piece)", strict_table)):
        if title and rows:
            print(title)
            print(f"   {'run':34s} {'PSNR':>5s} | never-met: {'5 clicks':>9s} {'box':>9s} {'tap':>9s} | practised: {'5 clicks':>9s} {'box':>9s} {'tap':>9s}")
        for name, psnr, *cells in rows:
            text = [f"{100 * g / w:3.0f}% ({w:3d})" if w else "    -    " for g, w, _ in cells]
            print(f"   {name:34s} {psnr:5.1f} |            {text[0]:>9s} {text[1]:>9s} {text[2]:>9s} |            {text[3]:>9s} {text[4]:>9s} {text[5]:>9s}")


if __name__ == "__main__":
    main()
