"""Does an AI that describes pictures still see a person in the protected photo? AI editors read a photo this way first.

    python reader_exam.py <photos folder> <out folder> painters=<name>:<file>,... [photos=12] [more=1.0] [travels=a_b,c]
                          [readers=florence,smolvlm] [camera=4000] [threads=4]

Instead of a file a recipe for noise worked out on the spot can be given, as for painter_exam.py (c=... runs the phone's
own code).

The same photos, noise and edits as in painter_exam.py. Two openly licensed AIs that no painter practised on:

    florence   Microsoft's Florence-2 (MIT): one line about the picture, and the things it finds in it, with their places
    smolvlm    Hugging Face's SmolVLM (Apache 2.0): "What is the main thing in this photo?" (its eye is a SigLIP)

Counted: the line speaks of a person; a person is found where the person is (match of the boxes at least a half).
Nothing is edited or drawn. This says nothing about the exact copy of the photo that editors keep besides
(cloak/real/editors.py): in that copy the face is still there.
"""
from __future__ import annotations

import json
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import painter_exam as E  # noqa: E402
import painter_train as P  # noqa: E402
import run_real as R  # noqa: E402
from cloak import painter  # noqa: E402
from cloak.verify import edit  # noqa: E402

PERSON = re.compile(r"\b(person|people|man|men|woman|women|girls?|boys?|guys?|lad(?:y|ies)|gentlem[ae]n|child|children|kids?|bab(?:y|ies)|face|faces|human|humans|he|she|his|her|him|couple|bride|groom|player|players|model|teen(?:ager)?s?|selfie)\b", re.I)
FOLDERS = {"florence": "models/readers_exam/florence", "smolvlm": "models/readers_exam/smolvlm"}


class Florence:
    def __init__(self, folder):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self.ready, self.net = AutoProcessor.from_pretrained(folder, local_files_only=True), Florence2ForConditionalGeneration.from_pretrained(folder, local_files_only=True, dtype=torch.float32).eval()

    def ask(self, picture, task):
        given = self.ready(text=task, images=picture, return_tensors="pt")
        words = self.net.generate(**given, max_new_tokens=200, num_beams=1, do_sample=False)
        said = self.ready.batch_decode(words, skip_special_tokens=False)[0]
        return self.ready.post_process_generation(said, task=task, image_size=picture.size)[task]

    def look(self, picture):
        found = self.ask(picture, "<OD>")
        return self.ask(picture, "<CAPTION>").strip(), [(n, b) for n, b in zip(found["labels"], found["bboxes"])]


class SmolVlm:
    def __init__(self, folder):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.ready, self.net = AutoProcessor.from_pretrained(folder, local_files_only=True), AutoModelForImageTextToText.from_pretrained(folder, local_files_only=True, dtype=torch.float32).eval()

    def look(self, picture):
        talk = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is the main thing in this photo? Answer in one short sentence."}]}]
        given = self.ready(text=self.ready.apply_chat_template(talk, add_generation_prompt=True), images=[picture], return_tensors="pt")
        words = self.net.generate(**given, max_new_tokens=40, do_sample=False)
        return self.ready.batch_decode(words[:, given["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip(), None


KINDS = {"florence": Florence, "smolvlm": SmolVlm}


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    return both / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    how = {"painters": "", "photos": "12", "more": "1.0", "travels": "nothing,app upload", "readers": "florence,smolvlm", "camera": "4000", "threads": "4"}
    given = dict(a.split("=", 1) for a in sys.argv[3:])
    if set(given) - set(how):
        raise SystemExit(__doc__)
    how.update(given)
    torch.set_num_threads(int(how["threads"]))
    nets = {}
    for name, file in (word.split(":", 1) for word in how["painters"].split(",")):
        if "ais=" in file:
            net = E.Engine(file, int(how["threads"])) if file.startswith("c=") else E.Spot(file)
            nets[name] = net, {"practised": net.met, "spot": file}
        else:
            nets[name] = painter.load(file)
    names = sorted(n for f in folder.glob("kept_*.json") for n in json.loads(f.read_text()))[: int(how["photos"])]
    readers = {n: KINDS[n](HERE.parent.parent / FOLDERS[n]) for n in how["readers"].split(",")}
    rows, began = [], time.time()
    for number, name in enumerate(names, 1):
        rgb = R.load_photo(folder / f"{name}.jpg")
        who = np.asarray(Image.open(folder / f"{name}.png").convert("L")) & P.PEOPLE
        ys, xs = np.nonzero(who > 0)
        pictures = {}
        for n, (net, _) in nets.items():
            pictures["untouched"], pictures[n], _ = E.on_the_phone(net, rgb, float(how["more"]), int(how["camera"]), zlib.crc32(name.encode()))
        for travel in how["travels"].replace("_", " ").split(","):
            for version, picture in pictures.items():
                x, real, _, valid = edit(picture, travel, R.BATTERY[travel], who == 1, who > 0, R.TEST_SIZE, R.DEVICE)
                h, w = np.nonzero(valid.any(1))[0].max() + 1, np.nonzero(valid.any(0))[0].max() + 1
                seen = Image.fromarray((x[0, :, :h, :w].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
                ys, xs = np.nonzero(real[:h, :w])
                if not len(ys):
                    continue
                box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
                for r, reader in readers.items():
                    with torch.no_grad():
                        line, things = reader.look(seen)
                    there = None if things is None else any(PERSON.search(n) and overlap(b, box) >= 0.5 for n, b in things)
                    rows.append([name, travel, r, version, bool(PERSON.search(line)), there, line, None if things is None else sorted({n for n, _ in things})])
        print(f"photo {number} of {len(names)}, {time.time() - began:.0f}s: " + " | ".join(f"{r[3]}/{r[2]}: {r[6][:90]}" for r in rows if r[0] == name and r[1] == "nothing"), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "readers.json").write_text(json.dumps({"photos": names, "more": float(how["more"]), "rows": rows}))
    for r in readers:
        for version in ("untouched", *nets):
            mine = [x for x in rows if x[2] == r and x[3] == version]
            found = [x[5] for x in mine if x[5] is not None]
            print(f"{r} on {version}: speaks of a person in {100 * np.mean([x[4] for x in mine]):.0f} in 100" + (f", finds the person in {100 * np.mean(found):.0f} in 100" if found else "") + f" ({len(mine)} looks)")


if __name__ == "__main__":
    main()
