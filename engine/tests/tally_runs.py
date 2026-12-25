"""One line per judged run: how many good stickers of the person are still made, out of
those that were good before the noise.

    python tally_runs.py <folder holding the runs> [<run> ...] [bar=0.6] [strict=1]

For each run, every cut-out AI is counted on its own over the pointed asks (clicks, taps,
boxes) after 16 travels, first the AIs that were practised on, then (marked *) the ones the
noise never met; then the sticker button and the finders. "bar" is the match with the
person's outline that counts as a good sticker. strict=1 lets every AI choose the best of
all its offers for every ask (the worst case for the person).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_judged import RATED, STRICT, baseline  # noqa: E402

POINTED = ("clicks on you", "tap", "box")


def pairs(before, after):
    old, new = defaultdict(list), defaultdict(list)
    for rows, into in ((before, old), (after, new)):
        for r in rows:
            into[tuple(r[:3])].append(r)
    for key, rows in new.items():
        if len(old.get(key, ())) == len(rows):
            yield from ((key, b, a) for b, a in zip(old[key], rows))


def unpaired(before, after):
    """{AI: how many of its answers cannot be counted, because the untouched photo's answers for them are missing}"""
    old, new = Counter(tuple(r[:3]) for r in before), Counter(tuple(r[:3]) for r in after)
    gone = Counter()
    for key, count in new.items():
        if old[key] != count:
            gone[key[1]] += count
    return dict(gone)


def main():
    args = [a for a in sys.argv[1:] if "=" not in a]
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if not args or set(extra) - {"bar", "strict"}:
        raise SystemExit(__doc__)
    folder, bar, col = Path(args[0]), float(extra.get("bar", 0.6)), STRICT if extra.get("strict") == "1" else RATED
    runs = [folder / name for name in args[1:]] or sorted(p.parent for p in folder.glob("*/judged.json"))
    total = defaultdict(lambda: [0, 0])
    for run in runs:
        done = json.loads((run / "judged.json").read_text())
        before, _ = baseline(folder / f"_judged_unprotected_photo{done['photo']}.json")
        count = defaultdict(lambda: [0, 0])
        for (_, model, mode), b, a in pairs(before, done["rows"]):
            name = model if mode in POINTED else "button" if mode == "button" else "finder"
            if b[col] >= bar:
                count[name][1] += 1
                count[name][0] += a[col] >= bar
        practised = [m for m in done["practised"] if m in count]
        never = sorted(m for m in count if m not in practised and m not in ("button", "finder"))
        text = [f"{m} {count[m][0]}/{count[m][1]}" for m in practised] + [f"*{m} {count[m][0]}/{count[m][1]}" for m in never]
        for group, names in (("practised", practised), ("never met", never)):
            for m in names:
                total[group][0] += count[m][0]
                total[group][1] += count[m][1]
        for name in ("button", "finder"):
            text.append(f"{name} {count[name][0]}/{count[name][1]}")
            total[name][0] += count[name][0]
            total[name][1] += count[name][1]
        print(f"{run.name}: photo {done['photo']}, {done.get('psnr') or 0:.1f} dB | " + ", ".join(text))
        gone = unpaired(before, done["rows"])
        if gone:
            print(f"      NOT COUNTED, the untouched photo's answers are missing: {', '.join(f'{m} ({n} answers)' for m, n in sorted(gone.items()))}")
        eyes = run / "finders.json"
        kept = folder / f"_finders_unprotected_photo{done['photo']}.json"
        if eyes.exists() and kept.exists():
            from finders_exam import MARKS, met_finders, standing, tally

            found = tally(json.loads(kept.read_text()), json.loads(eyes.read_text()))
            met = met_finders(json.loads((run / "results.json").read_text()))
            print("      finders (33 travels, * never met, ~ same makers as one that was), plain | stretched: " + ", ".join(
                f"{MARKS[standing(name, met)]}{name} {c['plain'][0]}/{c['plain'][1]} | {c['stretched'][0]}/{c['stretched'][1]}" for name, c in found.items()))
        taps, old = run / "phone_tap.json", folder / f"_phone_tap_unprotected_photo{done['photo']}.json"
        if taps.exists() and old.exists():
            from finders_exam import MARKS, met_finders, standing, tap_tally

            good, were = tap_tally(json.loads(old.read_text()), json.loads(taps.read_text()))
            mark = MARKS[standing("google tap", met_finders(json.loads((run / "results.json").read_text())))]
            print(f"      {mark}Google's tap-to-cut (33 travels, 5 taps): {good}/{were}")
    print(f"together at {bar:g}: " + ", ".join(f"{name} {a}/{b} ({100 * a / max(1, b):.0f} in 100)" for name, (a, b) in total.items()))


if __name__ == "__main__":
    main()
