"""Brings together what many practising machines learned (painter_train.py, shelf=<number>).

    python painter_mix.py <shelf number> <out folder> workers=18 minutes=300 [until=<time>] [every=100] [swing=0.5] [start=...] [width=.. depths=.. skin=..]

Every machine first says that it is there; then, every few minutes, it puts what it CHANGED in its
painter on a shelf: a draft release of this repository, which only the repository's own jobs can
see. This program adds all those changes
up, each once and each divided by the number of machines at work, and puts the result on the shelf
as mix_0001.pt, mix_0002.pt, ...; the machines go on from the newest of those. A machine that is
silent for long no longer counts. The painter as it stands is saved
as <out folder>/painter.pt after every round; the program ends when every machine has sent its
last change, or when the time is up (until=: in seconds since 1970).
The mean of what 18 machines learned moves no faster than one machine, it only errs less. With swing= above 0 the
painter goes on in the direction the machines kept agreeing on: the pace of the last rounds, times swing, is added
once more (momentum of the outer steps, as in Douillard et al., "DiLoCo", 2023).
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
LATE = 6000  # the same for a machine that was never heard of: it may still be setting up, or waiting for its turn


def title(name):
    """What a file is, whichever try brought it: change_w03_0004.pt and change_w03_0004.r2.pt are the same change."""
    return name.removesuffix(".pt").split(".r")[0]


class Shelf:
    """Files passed round between the jobs of one run, on a draft release."""

    def __init__(self, number):
        self.release = f"repos/{os.environ['REPO']}/releases/{int(number)}"
        self.asset = f"repos/{os.environ['REPO']}/releases/assets"

    @staticmethod
    def _gh(*words):
        done = subprocess.run(["gh", "api", *words], capture_output=True, timeout=300)
        if done.returncode:
            raise OSError(done.stderr.decode(errors="replace").strip()[:200] or f"gh ended with {done.returncode}")  # (never the sign-in: gh does not print it)
        return done.stdout

    def files(self):
        """{name: number} of everything that lies there."""
        lines = self._gh("--paginate", f"{self.release}/assets?per_page=100", "--jq", '.[] | select(.state=="uploaded") | [.name, .id] | @tsv')
        return {name: int(number) for name, number in (line.split("\t") for line in lines.decode().splitlines())}

    def put(self, path):
        self._gh("--method", "POST", f"https://uploads.github.com/{self.release}/assets?name={Path(path).name}", "-H", "Content-Type: application/octet-stream", "--input", str(path), "--jq", ".id")

    def hand_in(self, path, tries=5, pause=20):
        """Puts a file there, with longer and longer pauses between the tries. One that arrived although an error was reported
        may lie there twice under two names (half a file can block the first): title() tells that they are the same."""
        for turn in range(1, tries + 1):
            try:
                return self.put(path)
            except (OSError, subprocess.SubprocessError):
                time.sleep(pause * turn)
                try:
                    if title(Path(path).name) in {title(n) for n in self.files()}:
                        return None
                except (OSError, subprocess.SubprocessError):
                    pass
                if turn == tries:
                    raise
                path = Path(path).rename(Path(path).with_name(f"{title(Path(path).name)}.r{turn}.pt"))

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
    mine = {"workers": 2, "minutes": 60.0, "until": 0.0, "every": 100.0, "swing": 0.0}
    for word in sys.argv[3:]:
        k, v = word.split("=", 1)
        if k in mine:
            mine[k] = type(mine[k])(v)
        else:
            rest.append(word)
    out.mkdir(parents=True, exist_ok=True)
    how = P.settings(rest)
    net = P.beginning(how)
    sums = {k: v.detach().clone() for k, v in net.state_dict().items()}
    pace = {k: torch.zeros_like(v) for k, v in sums.items()}
    began, count, over, used, heard, practised = time.time(), 0, set(), set(), {}, set(P.met_before(how))
    end = mine["until"] or began + 60 * mine["minutes"]

    def awaited():
        """The machines that may still send something."""
        return [w for w in range(mine["workers"]) if w not in over and (time.time() - heard[w] < SILENT if w in heard else time.time() - began < LATE)]

    def keep():
        net.load_state_dict(sums)
        painter.save(net, out / "painter.pt", machines=mine["workers"], through=len(over), mixes=count, practised=sorted(practised))

    while time.time() < end and awaited():
        time.sleep(mine["every"])
        try:
            there = shelf.files()
            for name in there:
                if name.startswith("here_w"):  # at work, though it has nothing to hand in yet
                    heard.setdefault(int(name[6:8]), time.time())
            twice = [n for n in there if n.startswith("change_") and title(n) in used]  # (it came again, though it had arrived: not added again)
            fresh = list({title(n): n for n in sorted(there, reverse=True) if n.startswith("change_") and title(n) not in used}.values())
            changes = [(name, torch.load(shelf.take(there[name], out / "change.pt"), map_location="cpu", weights_only=True)) for name in fresh]
            heard.update({int(change["worker"]): time.time() for _, change in changes})
            # the machines at work; those that are through count as well: all stop at the same moment, and the last hand-ins come one after the other
            counted = max(1, sum(time.time() - t < SILENT for t in heard.values()))
            moved, good = {k: torch.zeros_like(v) for k, v in sums.items()}, 0
            for name, change in changes:
                worker = int(change["worker"])
                if all(bool(torch.isfinite(v).all()) for v in change["weights"].values()):
                    good += 1
                    for k, v in change["weights"].items():
                        moved[k] += v / counted
                    practised.update(change.get("practised", []))
                else:
                    print(f"    machine {worker} sent numbers that are none: left out", flush=True)
                used.add(title(name))
                if change["last"]:
                    over.add(worker)
            for k, v in moved.items():  # (a round is one change from every machine; these are good / counted of a round)
                pace[k] = mine["swing"] ** (good / counted) * pace[k] + v
                sums[k] += v + mine["swing"] * good / counted * pace[k]
            if not fresh:
                for name in twice:
                    shelf.drop(there[name])
                continue
            count += 1
            keep()
            path = out / f"mix_{count:04d}.pt"
            torch.save(sums, path)
            shelf.put(path)
            path.unlink()
            print(f"{time.strftime('%H:%M:%S')} mix {count}: {len(fresh)} changes, {len(over)} of {mine['workers']} machines are through", flush=True)
            for name in fresh + twice:
                shelf.drop(there[name])
            for name in sorted(n for n in there if n.startswith("mix_"))[:-1]:  # (somebody may be fetching the newest but one)
                shelf.drop(there[name])
        except Exception as e:  # a hiccup of the network, a file cut short: next time
            print(f"{time.strftime('%H:%M:%S')} not everything worked this time ({type(e).__name__}: {str(e)[:160]})", flush=True)
    if not count:
        raise SystemExit("no machine ever sent anything: there is no painter")
    keep()
    print(f"saved after {count} mixes, {(time.time() - began) / 60:.0f} minutes", flush=True)


if __name__ == "__main__":
    main()
