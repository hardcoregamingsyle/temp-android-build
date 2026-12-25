"""Can faint noise be practised on the finders of PEOPLE, and which other AIs does it carry over to?

    python people_check.py <out folder> [photo=2] [teams=g_selfie;lraspp;u2netp,u2net,isnet;all] [steps=80] [limit=4] [threads=4]
                           [plain=limit/2] [even=1] [reframe=1 busiest=8 looks=2]

First every finder of people.py and crowd.py (cloak/real) looks at the untouched photo:
does it find the person, and how long does one practice look take? Then each team (teams are split
by ";", "all" = every one of them together) practises a faint layer of its own, `steps` looks per
member, and EVERY judge says what it still finds. That gives one table: a line per team, a column per
judge, in each cell how well the judge's outline still fits the person (100 = perfectly, 60 = still a
good sticker), averaged over the picture as it is, saved as a middling JPEG and shrunk to half. Every
answer is read as it is and stretched (see finders_exam.py), and the reading that finds you better counts.
The judges come last and one at a time: all of them open together need more memory than there is.
"*" = practised on. Google's models are judged by Google's own runner, its tap-to-cut with five taps.
No noise from the cut-out AIs is in these pictures; it is a quick look at what carries over.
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
from cloak import finder_pass  # noqa: E402
from cloak.memory import give_back, held  # noqa: E402
from cloak.real import crowd, people  # noqa: E402
from cloak.real.hard import FINDERS, finder_team  # noqa: E402
from cloak.real.judges import PhoneTap, finders_here, judge, phone_judges_here, practised_answer  # noqa: E402
from cloak.verify import edit  # noqa: E402
from finders_exam import exam  # noqa: E402

TRAVELS = ("nothing", "jpeg 50", "half size")
PARTNERS = {**people.KINDS, **crowd.KINDS}  # to practise on, next to u2netp, u2net and isnet
ONLY_JUDGES = ("modnet", "pphumanseg", "ben2", "rfdetr")


def match(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def shown(picture, you, travel):
    x, real, _, valid = edit(picture, travel, R.BATTERY[travel], you, None, R.TEST_SIZE, R.DEVICE)
    return x, real, valid


def ask(name, looks, threads):
    """{picture: [(how well this judge's outline fits, the same with its answer stretched), travel by travel]}; `looks` is
    {picture: [(canvas, outline, valid)]}. Many removers stretch an unsure answer until its surest spot counts as sure, so
    both are kept, as in finders_exam.py, and the harder one is what the table shows."""
    x, real, _ = looks["untouched"][0]
    if name == "google tap":
        with closing(PhoneTap(x, real, R.inner_point(real))) as eye:
            def fits(c, r, v):
                return (float(np.mean([match(m & v, r) for m in eye.cut(c, [t[0][0] for t in R.pointing(r)["tap"]])])),) * 2
            return {of: [fits(*look) for look in travels] for of, travels in looks.items()}
    with closing(judge(name, x, real, threads)) as eye:
        return {of: [tuple(row[3:5]) for row in exam([("", *look) for look in travels], name, eye.answer)] for of, travels in looks.items()}


def harder(fits):
    """The average over the travels of the reading that finds the person better."""
    return float(np.mean([max(both) for both in fits]))


def first_look(name, x, real, valid):
    """The practice version on the untouched photo: (does it work, one line about it)"""
    eye = finder_team([name])[0]
    h, w = int(valid.any(1).sum()), int(valid.any(0).sum())
    photo, person = x[..., :h, :w], real[:h, :w]
    if eye.tapped:
        across, down = R.inner_point(person)
        eye.tap = (across, down)
    leaf = photo.clone().requires_grad_(True)
    begin = time.time()
    score = eye.score(leaf)
    score.sum().backward()
    took = time.time() - begin
    found = torch.nn.functional.interpolate(score.detach(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy() > 0
    fits, slope = match(found, person), float(leaf.grad.abs().max())
    return fits > 0.6 and 0 < slope < np.inf, f"fits {fits:.2f}, answer {tuple(score.shape)} from {float(score.detach().min()):.1f} to {float(score.detach().max()):.1f}, one practice look {took:.2f}s, slope {'reaches the photo' if 0 < slope < np.inf else 'IS LOST'}"


def main():
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    places = [a for a in sys.argv[1:] if "=" not in a]
    if len(places) != 1 or set(extra) - {"photo", "teams", "steps", "limit", "threads", "plain", "even", "reframe", "busiest", "looks"}:
        raise SystemExit(__doc__)
    out, photo = Path(places[0]), int(extra.get("photo", 2))
    out.mkdir(parents=True, exist_ok=True)
    threads, steps, limit = int(extra.get("threads", 4)), int(extra.get("steps", 80)), float(extra.get("limit", 4))
    more = dict(plain=float(extra.get("plain", limit / 2)), even=extra.get("even") == "1", looks=int(extra.get("looks", 1)))
    if extra.get("reframe") == "1":
        more.update(reframe=True, busiest=float(extra.get("busiest", 8)))
    torch.set_num_threads(threads)
    img = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
    x, _, valid = shown(img, np.ones(img.shape[:2], bool), "nothing")
    seen = (practised_answer(R.Finder(), x) > 0.5) & valid
    h, w = int(valid.any(1).sum()), int(valid.any(0).sum())
    you = np.asarray(Image.fromarray(seen[:h, :w]).resize(img.shape[1::-1], Image.NEAREST))
    x, real, valid = shown(img, you, "nothing")
    print(f"photo {photo}: the person is {100 * you.mean():.0f}% of it (as the small finder sees it)", flush=True)

    asked = extra.get("teams", "g_selfie;lraspp;u2netp,u2net,isnet;all").split(";")
    odd = {n for team in asked if team != "all" for n in team.split(",")} - set(FINDERS)
    if odd:
        raise SystemExit(f"unknown: {', '.join(sorted(odd))}; known: {', '.join(FINDERS)}")
    # every file has to be here, or the table would quietly be a smaller one
    partners = people.here() + crowd.here(crowd.KINDS)
    usable, trouble = [], [f"{n} (no file)" for n in [*PARTNERS, *ONLY_JUDGES] if n not in partners + finders_here()]
    for name in partners:
        try:
            works, line = first_look(name, x, real, valid)
            print(f"    {name:15s} {line}", flush=True)
            (usable if works else trouble).append(name)
        except Exception:  # noqa: BLE001  the others are still worth a look
            trouble.append(name)
            print(f"    {name:15s} does not run:", flush=True)
            traceback.print_exc(limit=3, file=sys.stdout)
        give_back()
    print(f"practising{held()}", flush=True)

    looks, about = {"untouched": [shown(img, you, t) for t in TRAVELS]}, {}
    for team in asked:
        names = usable if team == "all" else team.split(",")
        if not names or any(n in PARTNERS and n not in usable for n in names):
            print(f"{team}: left out, not all of it runs here", flush=True)
            continue
        begin = time.time()
        crew = finder_team(names)
        picture = finder_pass.practise(img, img, you, crew if len(crew) > 1 else crew[0], steps=steps * len(crew), limit=limit, **more)
        del crew
        give_back()
        Image.fromarray(picture).save(out / f"photo{photo}_{team.replace(',', '+')}.png")
        looks[team] = [shown(picture, you, t) for t in TRAVELS]
        gap = np.abs(picture.astype(int) - img.astype(int)).max(2).mean()
        about[team] = names, f"{time.time() - begin:.0f}s, average change {gap:.2f}"
        print(f"    {team}: {about[team][1]}{held()}", flush=True)

    table, begin = {of: {} for of in looks}, time.time()
    phone, can_tap = phone_judges_here()
    print("judging: untouched photo, then each team's picture", flush=True)
    for name in ["u2netp", *finders_here(), *phone, *(["google tap"] if can_tap else [])]:
        try:
            for of, fits in ask(name, looks, threads).items():
                table[of][name] = fits
        except Exception:  # noqa: BLE001  the other judges are still worth hearing
            trouble.append(f"{name} (as a judge)")
            traceback.print_exc(limit=3, file=sys.stdout)
            continue
        print(f"    {name:15s} {' '.join(f'{100 * harder(row[name]):3.0f}' for row in table.values())}   {time.time() - begin:.0f}s{held()}", flush=True)
        (out / f"photo{photo}.json").write_text(json.dumps(dict(photo=photo, steps=steps, limit=limit, how=more, travels=TRAVELS, table=table, usable=usable, trouble=trouble)))
    good = {n for n, v in table["untouched"].items() if harder(v) >= 0.6}
    print("\njudges on the untouched photo: " + ", ".join(f"{n} {harder(v):.2f}" for n, v in table["untouched"].items()), flush=True)
    for team, (names, line) in about.items():
        cells = "  ".join(f"{n}{'*' if n in names else ''} {100 * harder(v):.0f}" for n, v in table[team].items() if n in good)
        print(f"{team} ({line}):\n        {cells}", flush=True)
    print("\nall of them run" if not trouble else f"\nTROUBLE: {trouble}", flush=True)
    sys.exit(1 if trouble else 0)


if __name__ == "__main__":
    main()
