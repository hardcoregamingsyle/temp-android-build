"""A measuring run, not part of the product.

Question: other people meet your photo after an app has resized and recompressed
it. Can noise this faint still keep ONE cut-out model from returning you when
someone points at you, if nearly all of its practice looks went through such an
upload?

    python screen.py <engine folder> <model[,model...]> <level> <steps> <out folder> [name=value ...]

Several models can be practised on together; the others are then the never-seen
ones. Settings: views=spectrum,local_crop share=0.5 picture=1.0 finest=4
threads=4 pna=1 chroma=0.25 photo=2 (which sample photo, counted from 1).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ENGINE = Path(sys.argv[1])
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "tests"))

import run_real as R  # noqa: E402
from cloak.engine import Cloaker, Config  # noqa: E402
from cloak.real import hard  # noqa: E402
from cloak.real.u2netp import Crew, InTurn  # noqa: E402
from cloak.removers import CHECKS, EXAM  # noqa: E402
from cloak.verify import edit  # noqa: E402
from cloak.transforms import EDITS as T_EDITS  # noqa: E402

PRACTISED, LEVEL, STEPS, OUT = sys.argv[2], sys.argv[3], int(sys.argv[4]), Path(sys.argv[5])
EXTRA_ARGS = dict(a.split("=", 1) for a in sys.argv[6:])
KNOWN = {"crew", "margin", "views", "share", "picture", "finest", "threads", "pna", "chroma", "photo", "focus", "random", "decay", "skip", "smooth", "seed", "match", "busy", "clicks", "band", "lr", "blotch", "edges", "cap", "soften", "dark", "bandtex", "yardstick", "person", "eye", "wall", "blue", "settle", "shift", "lone", "shiftmatch", "skin", "skinshift", "texture", "organic", "base", "shade", "skintexture", "cloud", "seam", "youpicture", "face", "body", "finder", "zones", "faceasks", "facegoal", "hair", "hairlight", "asks", "hairlift", "hairchroma", "edits", "alone", "highpass", "facegrain", "ghost", "counter", "finders", "rotate", "samples"}
if set(EXTRA_ARGS) - KNOWN:
    raise SystemExit(f"unknown settings: {sorted(set(EXTRA_ARGS) - KNOWN)}")
TEAM = [n for n in PRACTISED.split(",") if n]  # may hold toughened AIs ("mobilesam_h", see cloak/real/hard.py)
PRACTISED = hard.plain_names(TEAM)  # the AIs behind them: those count as practised when the originals judge
def switch(name):
    """An on/off setting: only 0/1, no/yes, off/on are taken, so a slip is not read as "on"."""
    value = EXTRA_ARGS.get(name, "0").lower()
    if value not in ("0", "1", "no", "yes", "off", "on"):
        raise SystemExit(f"{name} must be 0 or 1")
    return value in ("1", "yes", "on")


PNA = switch("pna")  # "pay no attention" gradients
CHROMA = float(EXTRA_ARGS.get("chroma", 1.0))  # share of the noise's colour that is kept
PHOTO = int(EXTRA_ARGS.get("photo", 1)) - 1
FOCUS = float(EXTRA_ARGS.get("focus", 1.0))  # share of the allowance kept far from you (1 = same everywhere)
# A control, not a protection: noise of the same kind (the same grids, colour
# share and allowance map) that was never practised at all. What it "achieves" is
# how easily the models are upset by any noise. match=3.6 scales it to that
# average change (of 255), the size of a practised run; without it, it is as
# large as the allowance lets random grids be.
RANDOM = switch("random")
MATCH = float(EXTRA_ARGS.get("match", 0.0))
DECAY = float(EXTRA_ARGS.get("decay", 1.0))  # ILPD: share of the early effect shown to the rest of the model
SKIP = float(EXTRA_ARGS.get("skip", 1.0))  # SGM: share of the pull passed back through side branches
SMOOTH = float(EXTRA_ARGS.get("smooth", 1.0))  # blur of the wanted change, in pixels
GHOST = float(EXTRA_ARGS.get("ghost", 0.0))  # ghost networks: the practice AIs' side branches turned up or down at random by up to this share, anew for each look
COUNTER = float(EXTRA_ARGS.get("counter", 0.0))  # each look first pushed back toward you by up to this share of the allowance, the way the AI asked before wanted it
if not 0.0 <= GHOST < 1.0 or not 0.0 <= COUNTER < 1.0:
    raise SystemExit("ghost= and counter= are shares, 0 up to 1")
SAMPLES = int(EXTRA_ARGS.get("samples", 1))  # practice looks averaged in every step (each takes as long as a step with one)
if SAMPLES < 1:
    raise SystemExit("samples= is a whole number from 1 on")
SEED = int(EXTRA_ARGS.get("seed", 900))
if EXTRA_ARGS.get("clicks", "random") not in ("random", "app"):
    raise SystemExit("clicks must be random or app")
MIDDLE = EXTRA_ARGS.get("clicks", "random") == "app"  # also practise clicks placed the way an app places them
BAND = float(EXTRA_ARGS.get("band", 1.0))  # times the allowance in a thin band along your outline
LR = float(EXTRA_ARGS.get("lr", 0.08))  # size of the practice steps
BLOTCH = float(EXTRA_ARGS.get("blotch", 1.0))  # share of the coarse noise kept where the photo is smooth
EDGES = float(EXTRA_ARGS.get("edges", 1.0))  # how busy a lone sharp edge counts (0 = not at all)
CAP = float(EXTRA_ARGS.get("cap", 255.0))  # no pixel moves more than this many steps
SOFTEN = float(EXTRA_ARGS.get("soften", 0.0))  # pull toward noise the eye cannot see
DARK = float(EXTRA_ARGS.get("dark", 0.0))  # how much a very dark area counts as a hiding place
BANDTEX = float(EXTRA_ARGS.get("bandtex", 0.0))  # 1 = the outline band's extra allowance only where the photo is busy
YARDSTICK = EXTRA_ARGS.get("yardstick", "hides")  # which visibility map the soften pull uses: hides or classic
if YARDSTICK not in ("hides", "classic"):
    raise SystemExit("yardstick must be hides or classic")
PERSON = float(EXTRA_ARGS.get("person", 1.0))  # the soften pull is this many times stronger on the person
EYE = float(EXTRA_ARGS.get("eye", 0.0))  # eye model in the loop: how hard it pulls (1 = calibrated; 0 = off)
WALL = float(EXTRA_ARGS.get("wall", 0.5))  # past this visibility (1 = just noticed) that pull grows much faster
BLUE = float(EXTRA_ARGS.get("blue", 1.0))  # the blue channel's allowance, times the others'
SETTLE = float(EXTRA_ARGS.get("settle", 0.3))  # share of the step size left at the end (lower = the noise settles)
SHIFT = float(EXTRA_ARGS.get("shift", 0.0))  # tiny shifts of the photo's own detail: the furthest a pixel moves (0 = off)
LONE = float(EXTRA_ARGS.get("lone", 1.0))  # share of that shift allowed on a lone sharp edge
SKIN = float(EXTRA_ARGS.get("skin", -1.0))  # skin shield: the most the noise may change your skin, in steps (0 = untouched; below 0 = no shield)
SKINTEXTURE = float(EXTRA_ARGS.get("skintexture", 1.0))  # share of the texture match allowed on shielded skin
SEAM = float(EXTRA_ARGS.get("seam", 0.0))  # least allowance along the seams between shielded skin and hair or clothes
CLOUD = float(EXTRA_ARGS.get("cloud", 0.0))  # grid-free noise layers (1 is right; 0 = square cells)
FACE = tuple(float(v) for v in EXTRA_ARGS["face"].split(",")) if "face" in EXTRA_ARGS else None  # left,top,right,bottom of the face as shares of the photo
FACEASKS = switch("faceasks")  # also practise someone going for the FACE (a tap on it, a box round it); needs zones=
ASKS = EXTRA_ARGS.get("asks", "all")  # which ways of pointing are practised: all = five clicks, taps and boxes alike; app = what a sticker app does (its own clicks, lone taps, one sloppy box); hard = what still works on never-met AIs (three sets of five clicks, two boxes, one tap)
if ASKS not in ("all", "app", "hard"):
    raise SystemExit("asks= is all, app or hard")
MARGIN = float(EXTRA_ARGS.get("margin", 2.0))  # how clearly every pixel of you must read "no" (an AI's raw score; 0 = undecided) before the practice is content
if MARGIN < 0:
    raise SystemExit("margin= is a number from 0 up")
FACEGOAL = EXTRA_ARGS.get("facegoal", "hide")  # with faceasks=1: hide = the face must be out of the answer; spoil = or the answer is half not-you
if FACEGOAL not in ("hide", "spoil"):
    raise SystemExit("facegoal must be hide or spoil")
ZONES = EXTRA_ARGS.get("zones", "")  # a parts map (tests/parts.py): the shield is then exactly face + bare skin; auto = the photo's own map, made with the body-parts model when there is none yet
if FACEASKS and not ZONES:
    raise SystemExit("faceasks=1 does nothing without a parts map: give zones= as well")
FINDERS = [n for n in EXTRA_ARGS.get("finders", "").split(",") if n]  # several finders, handed out to the practised AIs in turn: finders=u2netp,u2net,isnet (or u2net_h ..., see cloak/real/hard.py)
ROTATE = switch("rotate")  # with finders=: every practised AI asks all of them in turn, one per look, so there may be more finders than AIs
CREW = [n for n in EXTRA_ARGS.get("crew", "").split(",") if n]  # these finders are a practice partner of their own beside the team, one of them per look (cloak/real/u2netp.py Crew); it takes looks away from the team, so give more steps
FINDER = bool(FINDERS) or switch("finder")  # also practise on the "main subject" finder, which a sticker button asks first (off: only pointing at you is practised)
HAIR = float(EXTRA_ARGS.get("hair", -1.0))  # with zones=: the most the noise may change your hair, in steps (below 0 = no limit of its own)
HAIRLIFT = float(EXTRA_ARGS.get("hairlift", -1.0))  # with zones=: the noise may lighten a hair pixel by at most this share of its own brightness (darkening stays free); below 0 = off
HAIRCHROMA = float(EXTRA_ARGS.get("hairchroma", -1.0))  # with zones=: share of the noise's colour kept in the hair (0 = brightness only there); below 0 = as everywhere
HAIRLIGHT = float(EXTRA_ARGS.get("hairlight", 0.0))  # with zones=: 1 = dark hair keeps only a share of its allowance (no pale haze)
BODY = float(EXTRA_ARGS.get("body", -1.0))  # with face=: the limit for the shielded parts outside the face box (skin= then holds for the face alone)
SHADE = float(EXTRA_ARGS.get("shade", 0.0))  # 1 = the noise scales with local brightness and keeps the local colour, as a change of light does
ORGANIC = float(EXTRA_ARGS.get("organic", 0.0))  # noise layers read through turned, softly bent grids (bend in cells; 0 = square grids)
TEXTURE = float(EXTRA_ARGS.get("texture", 0.0))  # each noise layer at most this many times the photo's own detail of its scale (0 = off)
BASE = tuple(float(v) for v in EXTRA_ARGS["base"].split(",")) if EXTRA_ARGS.get("base") else ()  # what each layer may do on a plain surface, in steps, coarse to fine
if (TEXTURE > 0 or BASE) and ("blotch" in EXTRA_ARGS or "blue" in EXTRA_ARGS):
    raise SystemExit("blotch and blue do nothing under texture/base (every layer has its own share there): leave them out")
SKINSHIFT = float(EXTRA_ARGS.get("skinshift", 0.3))  # share of the shift allowed inside the shield
SHIFTMATCH = float(EXTRA_ARGS.get("shiftmatch", 0.0))  # random=1 only: the average shift (pixels) the random shifts are scaled to
BUSY = float(EXTRA_ARGS.get("busy", 1.0))  # above 1: the big allowance only where the photo is really busy
VIEWS = tuple(v for v in EXTRA_ARGS.get("views", "").split(",") if v)
# Which edits the practice shows the noise (names from cloak/transforms.py EDITS). "upload" alone is what every
# screen run before 24 Dec 22:00 used; edits=upload,smooth,median adds two smoothing filters. Every edited look
# passes through an upload (travel=1); one edit is picked, and when it is not the upload itself it is dropped
# again `alone` of the time (default 0.6), so a filter is seen in (share of picks that are filters) x (1 - alone)
# of the edited looks. alone=0.25 shows the filters much more often.
PRACTICE_EDITS = tuple(e for e in EXTRA_ARGS.get("edits", "upload").split(",") if e)
if not PRACTICE_EDITS or set(PRACTICE_EDITS) - set(T_EDITS) or "identity" in PRACTICE_EDITS:
    raise SystemExit(f"edits= takes names from {sorted(set(T_EDITS) - {'identity'})}, got {PRACTICE_EDITS}")
HIGHPASS = float(EXTRA_ARGS.get("highpass", 0.0))  # no soft shape in the noise broader than this many pixels (0 = off)
if HIGHPASS < 0:
    raise SystemExit("highpass= is a width in pixels (0 = off)")
FACEGRAIN = float(EXTRA_ARGS.get("facegrain", 0.0))  # with zones=: on the face nothing broader than this many pixels (0 = off); its limit is skin=
if FACEGRAIN < 0 or (FACEGRAIN and not ZONES):
    raise SystemExit("facegrain= is a width in pixels (0 = off) and needs zones=")
ALONE = float(EXTRA_ARGS.get("alone", 0.6))  # share of the uploads that come with no other edit
if not 0.0 <= ALONE <= 1.0:
    raise SystemExit("alone= is a share between 0 and 1")
VIEW_SHARE = float(EXTRA_ARGS.get("share", 0.5))
PICTURE = float(EXTRA_ARGS.get("picture", 0.0))  # say of the "inner picture" aim (0 = off)
YOUPICTURE = switch("youpicture")  # that aim counts only the cells that lie on you, against the photo with you painted out, also on moved looks
if YOUPICTURE and PICTURE <= 0:
    raise SystemExit("youpicture=1 does nothing by itself: give the picture aim a say as well (picture=1)")
FINEST = int(EXTRA_ARGS.get("finest", 1))  # finest noise grid: canvas // this
THREADS = int(EXTRA_ARGS.get("threads", 8))
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(THREADS)
torch.manual_seed(0)

# how the photo travels before somebody tries to cut you out of it
TRAVEL = {"nothing": lambda im: im, "app upload": EXAM["app upload"], "jpeg 70": CHECKS["jpeg 70"], "jpeg 50": EXAM["jpeg 50"]}
EXTRA = {"half size": CHECKS["half size"], "screenshot": CHECKS["screenshot"]}  # practised model only

t0 = time.time()
finder = R.Finder()
R.with_extra(PRACTISED)
sams = {name: cls(finder=finder) for name, cls in R.MODELS.items()}
teachers = {**sams, **{name: cls(finder=finder) for name, cls in hard.here().items() if name in TEAM}}
if any(n not in teachers for n in TEAM):
    raise SystemExit(f"models must be some of {list(sams)}, or toughened ones: {list(hard.here())}")
img = R.load_photo(R.SAMPLES / R.PHOTOS[PHOTO])
ref = R.consensus(img, [sams[n] for n in R.REFEREES], finder)
students = [teachers[n] for n in TEAM]
if len(FINDERS) > len(TEAM) and not ROTATE:
    raise SystemExit(f"{len(FINDERS)} finders for {len(TEAM)} practised AIs: each AI takes one, the last ones would never be practised on (rotate=1 lets them take turns)")
finder_crew = hard.finder_team(FINDERS)
if any(f.tapped for f in finder_crew):
    raise SystemExit("a tap-to-cut model cannot stand in for the finder here; it belongs in the finder layer (finder_layer.py)")
seen_you = R.consensus(img, [sams[n] for n in PRACTISED], finder)  # (the originals, so a toughened team is made for the same outline)
if ZONES == "auto":
    ZONES = str(R.parts_map_of(PHOTO + 1, img, ref))


def look(picture):
    """{edit: {model: {mode: share of you inside the cut-out}}}"""
    out = {}
    for name, remover in {**TRAVEL, **EXTRA}.items():
        x, real, _, valid = edit(picture, name, remover, ref, None, R.TEST_SIZE)
        out[name] = {}
        for model, sam in sams.items():
            if name in EXTRA and model not in PRACTISED:
                continue
            made = R.cutouts(sam, finder, x, real, valid)
            out[name][model] = {
                mode: 0.0 if mask is None else float((mask & real & valid).sum() / max(1, real.sum()))
                for mode, mask in made.items() if mode in R.POINTED
            }
    return out


def show(title, table):
    print(title, flush=True)
    for name, models in table.items():
        for model, modes in models.items():
            if name in EXTRA and model not in PRACTISED:
                continue  # kept from an earlier run that practised on another model
            tag = "practised" if model in PRACTISED else "never seen"
            print(f"  after {name:10s} {model:13s} ({tag:10s}): " + ", ".join(f"{m} {100 * s:.0f}%" for m, s in modes.items()), flush=True)


# The unprotected photo scores the same in every run, so it is judged once and kept.
KEPT = OUT.parent / f"_unprotected_photo{PHOTO + 1}.json"
if KEPT.exists():
    before = json.loads(KEPT.read_text())
    if any(m not in before.get(t, {}) for t in EXTRA for m in PRACTISED) or any(m not in before.get(t, {}) for t in TRAVEL for m in sams):
        # the kept file was made by a run that practised on other models
        for name, models in look(img).items():
            before.setdefault(name, {}).update(models)
        KEPT.write_text(json.dumps(before))
else:
    before = look(img)
    KEPT.write_text(json.dumps(before))
show("UNPROTECTED photo: share of you inside the cut-out", before)

quiet = 0
for student in students:
    if not FINDER:
        student.finder = None  # only "someone points at you" is practised
    elif FINDERS:
        student.finder = InTurn(finder_crew, students.index(student)) if ROTATE else finder_crew[students.index(student) % len(finder_crew)]
    student.feature_weight = PICTURE
    student.picture_on_you = YOUPICTURE
    student.middle_clicks = MIDDLE
    student.face_questions = FACEASKS
    student.face_goal = FACEGOAL
    student.ask_mix = ASKS
    student.sure_no = MARGIN
    quiet += student.pay_no_attention(PNA)
    wired = student.tricks(decay=DECAY, skip=SKIP)
    if DECAY < 1.0 or SKIP < 1.0:
        print(f"    {student.name}: early-layer decay {'%.2f' % DECAY if wired[0] else 'off'}, {wired[1]} side branches at {SKIP:.2f}", flush=True)
crew = hard.finder_team(CREW)
if any(f.tapped for f in crew):
    raise SystemExit("crew= takes finders, not a tap-to-cut model")
partners = students + ([Crew(crew)] if crew else [])
start = time.time()
cfg = Config(
    canvas=1024, strength=LEVEL, steps=STEPS, samples=SAMPLES, max_chain=1, mix="clip", fine_colour=True,
    objective="hide", warmup=0.1, plain_share=0.15, travel=1.0, decoy="natural", edits=PRACTICE_EDITS, alone=ALONE, high_pass=HIGHPASS, face_grain=FACEGRAIN,
    views=VIEWS, view_share=VIEW_SHARE, finest=FINEST, chroma=CHROMA, focus=FOCUS, smooth_sigma=SMOOTH, busy_power=BUSY, band_gain=BAND, lr=LR, blotch=BLOTCH, lone_edges=EDGES, cap=CAP, soften=SOFTEN, dark=DARK, band_texture=BANDTEX, soften_yardstick=YARDSTICK, soften_person=PERSON, eye=EYE, eye_wall=WALL, blue=BLUE, lr_end=SETTLE, shift=SHIFT, shift_lone=LONE, skin=SKIN, skin_shift=SKINSHIFT, texture=TEXTURE, organic=ORGANIC, base=BASE, shade=SHADE, skin_texture=SKINTEXTURE, cloud=CLOUD, seam=SEAM, face=FACE, body=BODY, zones=ZONES, hair=HAIR, hair_light=HAIRLIGHT, hair_lift=HAIRLIFT, hair_chroma=HAIRCHROMA, jitter=GHOST, counter=COUNTER,
)
cloaker = Cloaker(img, partners, cfg, seed=SEED + PHOTO, real_mask=seen_you)
print(f"photo {PHOTO + 1} ({R.PHOTOS[PHOTO][:24]}), level {LEVEL}, practising on {', '.join(TEAM)}, extra views {VIEWS or 'none'} on {VIEW_SHARE:.0%} of edited looks, "
      f"picture aim {PICTURE}, finest grid 1/{FINEST}, colour kept {CHROMA:.0%}, allowance far from you {FOCUS:.0%}, pay-no-attention {'ON for ' + str(quiet) + ' layers' if PNA else 'off'}: "
      f"before any noise, pointed " + ", ".join(f"{np.mean(list(b.values())):.2f}" for b in cloaker.base_bare) + f"; set-up took {time.time() - t0:.0f}s", flush=True)
if PICTURE and "local_crop" in VIEWS and not YOUPICTURE:
    print("    note: looks moved by local_crop are practised WITHOUT the picture aim (re-reading the targets is too slow)", flush=True)
seen = {"plain": [], "upload": []}
face_seen = []  # the face-aimed part of "pointed" (faceasks=1), for every step whose look showed the face


def progress(step, total, loss, start=start):
    seen["plain" if cloaker.looks[-1] == "plain" else "upload"].append(float(np.mean([s.last["pointed"] for s in students if getattr(s, "last", None)])))
    asked = [s.last["face"] for s in students if getattr(s, "last", None) and s.last.get("face asked")]
    if asked:  # (a look cropped so that the face is gone has no face questions: not a 0)
        face_seen.append(float(np.mean(asked)))
    if step % 10 == 0:
        parts = ", ".join(f"{kind} {np.mean(v[-5:]):.2f} (of {len(v)})" for kind, v in seen.items() if v)
        if FACEASKS and face_seen:
            parts += f"; of which aimed at the face {np.mean(face_seen[-10:]):.2f} (over the last looks that showed the face)"
        print(f"    step {step}/{total}, {time.time() - start:.0f}s, pointed lately: {parts}", flush=True)


if RANDOM:
    from cloak.perturbation import LAYER_LIMIT

    gen = torch.Generator().manual_seed(4242 + SEED + PHOTO)
    drawn = [torch.rand(layer.shape, generator=gen) * 2 - 1 for layer in cloaker.layers]
    if SHIFT > 0:
        # random shifts as well, never practised, inside the same limits; scaled so
        # that the average shift equals `shiftmatch` (a practised run's) when given
        moved = [torch.rand(layer.shape, generator=gen) * 2 - 1 for layer in cloaker.flow_layers]

        def shift_by(scale):
            with torch.no_grad():
                for layer, values in zip(cloaker.flow_layers, moved):
                    layer.copy_((values * scale * LAYER_LIMIT).to(layer.device))
            return cloaker.shift_size()["photo"]

        reached = shift_by(32.0)
        if SHIFTMATCH and reached > SHIFTMATCH:
            low, high = 0.0, 32.0
            for _ in range(24):
                mid = 0.5 * (low + high)
                low, high = (low, mid) if shift_by(mid) > SHIFTMATCH else (mid, high)
            reached = shift_by(0.5 * (low + high))
        print(f"    CONTROL: random shifts on the same {len(moved)} shift grids, never practised; average shift {reached:.3f} px"
              + (f" (asked for {SHIFTMATCH})" if SHIFTMATCH else " (the most random grids reach)"), flush=True)

    def made(scale):
        with torch.no_grad():
            for layer, values in zip(cloaker.layers, drawn):
                grown = values * scale * LAYER_LIMIT
                if cloaker.keeps is not None:  # the per-layer shares count on every layer keeping to its own limit, as practised noise does
                    grown = grown.clamp(-LAYER_LIMIT, LAYER_LIMIT)
                layer.copy_(grown.to(layer.device))
        out = cloaker.image()
        return out, float(np.abs(out.astype(int) - img.astype(int)).mean())

    # Random grids rarely agree, so they fill less of the allowance than practised
    # ones do. Turning them up (the limit per pixel still holds) evens that out.
    TOP = 32.0
    picture, size = made(TOP)
    if MATCH and size > MATCH:
        low, high = 0.0, TOP
        for _ in range(18):
            mid = 0.5 * (low + high)
            low, high = (low, mid) if made(mid)[1] > MATCH else (mid, high)
        picture, size = made(0.5 * (low + high))
    print(f"    CONTROL: random values on the same {len(drawn)} noise grids, never practised; average change {size:.2f} of 255"
          + (f" (asked for {MATCH})" if MATCH else " (the most random grids reach)"), flush=True)
else:
    cloaker.run(progress=progress)
    picture = cloaker.image()
Image.fromarray(picture).save(OUT / f"photo{PHOTO + 1}_protected.png")
if SHIFT > 0:
    # the photo with only the tiny shifts, no added noise: what the added noise is
    # judged against, and what to look at to see whether the shifts show
    Image.fromarray(cloaker.shifted()).save(OUT / f"photo{PHOTO + 1}_shift_only.png")
    moved_by = cloaker.shift_size()
    print(f"    shifts: average {moved_by['photo']:.3f} px over the photo, {moved_by['you']:.3f} px on you, largest {moved_by['largest']:.3f} px", flush=True)
psnr, ssim = R.likeness(img, picture)
change = float(np.abs(picture.astype(int) - img.astype(int)).mean())
after = look(picture)
show(f"PROTECTED, level {LEVEL}: PSNR {psnr:.1f} dB, SSIM {ssim:.3f}, average change {change:.1f} of 255, {time.time() - start:.0f}s", after)
(OUT / "results.json").write_text(json.dumps({
    "practised": PRACTISED, "team": TEAM, "crew": CREW, "level": LEVEL, "steps": STEPS, "psnr": psnr, "ssim": ssim, "change": change,
    "views": None if RANDOM else VIEWS, "view_share": None if RANDOM else VIEW_SHARE, "picture": None if RANDOM else PICTURE,
    "finest": FINEST, "pna": None if RANDOM else PNA, "chroma": CHROMA, "focus": FOCUS, "random": RANDOM, "match": MATCH,
    "decay": None if RANDOM else DECAY, "skip": None if RANDOM else SKIP, "smooth": None if RANDOM else SMOOTH, "ghost": None if RANDOM else GHOST, "counter": None if RANDOM else COUNTER, "samples": SAMPLES, "seed": SEED,
    "edits": None if RANDOM else list(PRACTICE_EDITS), "alone": None if RANDOM else ALONE, "highpass": HIGHPASS, "facegrain": FACEGRAIN, "photo": PHOTO + 1, "file": R.PHOTOS[PHOTO], "busy": BUSY, "clicks": "app" if MIDDLE else "random", "band": BAND, "lr": LR, "blotch": BLOTCH, "edges": EDGES, "cap": CAP, "soften": SOFTEN, "dark": DARK, "bandtex": BANDTEX, "yardstick": YARDSTICK, "person": PERSON, "eye": EYE, "wall": WALL, "blue": BLUE, "settle": SETTLE, "shift": SHIFT, "lone": LONE, "skin": SKIN, "skinshift": SKINSHIFT, "shiftmatch": SHIFTMATCH, "texture": TEXTURE, "organic": ORGANIC, "base": list(BASE), "shade": SHADE, "skintexture": SKINTEXTURE, "cloud": CLOUD, "seam": SEAM, "youpicture": YOUPICTURE, "face": FACE, "body": BODY, "zones": ZONES, "asks": ASKS, "margin": MARGIN, "hair": HAIR, "hairlight": HAIRLIGHT, "hairlift": HAIRLIFT, "hairchroma": HAIRCHROMA, "face questions practised": bool(FACEASKS) and not RANDOM, "face goal": FACEGOAL if FACEASKS else "", "finder practised": bool(FINDER or CREW) and not RANDOM, "finders take turns": ROTATE and not RANDOM, "finders practised": [] if RANDOM else hard.plain_names([*((FINDERS or ["u2netp"]) if FINDER else []), *CREW]),
    "shift_size": cloaker.shift_size(), "before": before, "after": after, "pointed": seen, "pointed at the face": face_seen,
}))
print(f"done in {time.time() - t0:.0f}s", flush=True)
