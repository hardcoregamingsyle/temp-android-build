"""The app's own noise tool on a sample photo, start to finish, started the way the laptop server starts it.

    python tool_run.py <photo number> <clean|balanced|strong> <run folder> [further arguments of protect_photo.py]

The photo file goes in as it is, at its own size; the finished .jpg is what the phone would get back.
While it works, the progress file is read like the server reads it: it must never go back and never pass 1.
The best finder layer this machine has the files for must be the one that ran, not one that stepped in for it.
For the judges the .jpg is then shrunk to the bench's size, as an app does with a phone photo
(photoN_protected.png, results.json in the run folder; rejudge.py, finders_exam.py and facecut.py take it from there).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS), str(TESTS.parent)]

import protect_photo  # noqa: E402
import run_real as R  # noqa: E402


def most_memory(process):
    """The most memory it has used so far, in GB (Linux only; 0 elsewhere)."""
    try:
        lines = Path(f"/proc/{process.pid}/status").read_text().splitlines()
        return next(int(line.split()[1]) / 2**20 for line in lines if line.startswith("VmHWM"))
    except (OSError, StopIteration, ValueError):
        return 0.0


def main():
    photo, level, run, more = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
    run.mkdir(parents=True, exist_ok=True)
    source = R.SAMPLES / R.PHOTOS[photo - 1]
    seen, memory, began, said = [], 0.0, time.time(), 0.0
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        note = folder / "progress.json"
        command = [sys.executable, str(TESTS.parent / "protect_photo.py"), "--in", str(source), "--out", str(folder / "result"), "--level", level, "--progress", str(note), *more]
        with (folder / "said.txt").open("w+", encoding="utf-8") as out:
            process = subprocess.Popen(command, stdout=out)
            while process.poll() is None:
                time.sleep(1.0)
                memory = max(memory, most_memory(process))
                try:
                    now = json.loads(note.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not seen or now != seen[-1]:
                    seen.append(now)
                if time.time() - said > 120:
                    said = time.time()
                    print(f"{said - began:7.0f}s  {100 * now['progress']:5.1f}%  {now['message']}, {now['eta_seconds']} s left, memory at most {memory:.1f} GB", flush=True)
            out.seek(0)
            lines = out.read().splitlines()
        if process.returncode:
            raise SystemExit(f"the tool stopped with code {process.returncode}")
        report = json.loads(lines[-1])
        (run / f"photo{photo}_full.jpg").write_bytes((folder / "result.jpg").read_bytes())
        full = Image.open(run / f"photo{photo}_full.jpg")
        Image.fromarray(R.load_photo(run / f"photo{photo}_full.jpg")).save(run / f"photo{photo}_protected.png")
    shares = [s["progress"] for s in seen]
    steady = shares == sorted(shares) and max(shares) <= 1
    a, b = (np.asarray(R.load_photo(f), np.float64) for f in (source, run / f"photo{photo}_full.jpg"))
    noise = 10 * np.log10(255**2 / np.mean((a - b) ** 2)) if a.shape == b.shape else float("nan")
    layer = report.get("finder_layer", "")
    met = layer.split("practised on ", 1)[1].split(", ") if "practised on " in layer else []
    best = list(protect_photo.layers_now()[0].finders + protect_photo.layers_now()[0].pointed)
    cutters = [name for name in met if name in R.MODELS or name in R.EXTRA]  # the cut-out AIs that took part in the layer
    notes = {"photo": photo, "practised": list(dict.fromkeys([*protect_photo.TEAM, *cutters])), "finders practised": [name for name in met if name not in cutters], "level": level, "psnr": round(float(noise), 2),
             "seconds": round(time.time() - began), "memory GB": round(memory, 1), "progress never goes back": steady, "size": list(full.size), "tool": report}
    (run / "results.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")
    print(json.dumps(notes, indent=1))
    if not steady:
        raise SystemExit("the progress bar went back or passed 1")
    if met != best and layer != "left out":
        raise SystemExit(f"another finder layer stepped in ({layer or 'none'}); this machine has the files for: {', '.join(best)}")


if __name__ == "__main__":
    main()
