"""Brings together what many practising machines learned (painter_train.py, shelf=<number>).

    python painter_mix.py <shelf number> <out folder> workers=18 minutes=300 [every=100] [start=...] [width=.. depths=..]

Every few minutes each machine puts what it CHANGED in its painter on a shelf: a draft release of
this repository, which only the repository's own jobs can see. This program adds all those changes
up, each once and each divided by the number of machines, and puts the result on the shelf as
mix_0001.pt, mix_0002.pt, ...; the machines go on from the newest of those. A machine that is
silent for long no longer counts. When every machine has sent its last change (or the time is
up) the finished painter is saved as <out folder>/painter.pt.
Needs the gh program and GH_TOKEN; REPO is owner/name.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

SILENT = 2400  # seconds after which a machine no longer counts


class Shelf:
    """Files passed round between the jobs of one run, on a draft release."""

    def __init__(self, number):
        self.release = f"repos/{os.environ['REPO']}/releases/{int(number)}"
        self.asset = f"repos/{os.environ['REPO']}/releases/assets"

    @staticmethod
    def _gh(*words):
        done = subprocess.run(["gh", "api", *words], capture_output=True, timeout=300)
        if done.returncode:
            raise OSError(done.stderr.decode(errors="replace").strip()[:200] or f"gh ended with {done.returncode}")
        return done.stdout

    def files(self):
        """{name: number} of everything that lies there."""
        lines = self._gh("--paginate", f"{self.release}/assets?per_page=100", "--jq", '.[] | select(.state=="uploaded") | [.name, .id] | @tsv')
        return {name: int(number) for name, number in (line.split("\t") for line in lines.decode().splitlines())}

    def put(self, path):
        self._gh("--method", "POST", f"https://uploads.github.com/{self.release}/assets?name={Path(path).name}", "-H", "Content-Type: application/octet-stream", "--input", str(path), "--jq", ".id")

    def take(self, number, path):
        Path(path).write_bytes(self._gh(f"{self.asset}/{number}", "-H", "Accept: application/octet-stream"))
        return path

    def drop(self, number):
        self._gh("--method", "DELETE", f"{self.asset}/{number}")


def main():
    import torch

    import painter_train as P
    from cloak import painter

    shelf, out, rest = Shelf(sys.argv[1]), Path(sys.argv[2]), []
    mine = {"workers": 2, "minutes": 60.0, "every": 100.0}
    for word in sys.argv[3:]:
        k, v = word.split("=", 1)
        if k in mine:
            mine[k] = type(mine[k])(v)
        else:
            rest.append(word)
    out.mkdir(parents=True, exist_ok=True)
    net = P.beginning(P.settings(rest))
    sums = {k: v.detach().clone() for k, v in net.state_dict().items()}
    began, count, over, used = time.time(), 0, set(), set()
    end, heard = began + 60 * mine["minutes"], {w: began for w in range(mine["workers"])}
    while time.time() < end and len(over) < sum(time.time() - t < SILENT for t in heard.values()):
        time.sleep(mine["every"])
        try:
            there = shelf.files()
            fresh = sorted(n for n in there if n.startswith("change_") and n not in used)
            for name in fresh:
                change = torch.load(shelf.take(there[name], out / "change.pt"), map_location="cpu", weights_only=True)
                worker = int(change["worker"])
                heard[worker] = time.time()
                counted = max(1, sum(time.time() - t < SILENT for t in heard.values()))
                if all(bool(torch.isfinite(v).all()) for v in change["weights"].values()):
                    for k, v in change["weights"].items():
                        sums[k] += v / counted
                else:
                    print(f"    machine {worker} sent numbers that are none: left out", flush=True)
                used.add(name)
                if change["last"]:
                    over.add(worker)
            if not fresh:
                continue
            count += 1
            path = out / f"mix_{count:04d}.pt"
            torch.save(sums, path)
            shelf.put(path)
            path.unlink()
            print(f"{time.strftime('%H:%M:%S')} mix {count}: {len(fresh)} changes, {len(over)} of {mine['workers']} machines are through", flush=True)
            for name in fresh:
                shelf.drop(there[name])
            for name in sorted(n for n in there if n.startswith("mix_"))[:-1]:  # (somebody may be fetching the newest but one)
                shelf.drop(there[name])
        except (OSError, subprocess.SubprocessError, KeyError, RuntimeError) as e:  # a hiccup of the network: next time
            print(f"{time.strftime('%H:%M:%S')} not everything worked this time ({type(e).__name__}: {str(e)[:160]})", flush=True)
    net.load_state_dict(sums)
    painter.save(net, out / "painter.pt", machines=mine["workers"], through=len(over), mixes=count)
    print(f"saved after {count} mixes, {(time.time() - began) / 60:.0f} minutes", flush=True)


if __name__ == "__main__":
    main()
