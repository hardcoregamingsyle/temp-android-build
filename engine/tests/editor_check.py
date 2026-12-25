"""Do our photo readers (cloak/real/editors.py) say what the makers' own program says?

    python editor_check.py [photo=2] [threads=4]

Needs the package diffusers, so it only runs on GitHub's machines. One piece of a photo, 256 x 256,
goes through both: the inner copy and the picture painted back from it are compared. It also says
how good that picture is, whether a slope reaches the photo, and how long a look takes.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
from cloak.real import editors  # noqa: E402


def theirs(name, x):
    """The makers' own program, loading its files its own way"""
    import diffusers

    folder = editors.FOLDER / name
    with tempfile.TemporaryDirectory() as there:
        for mine, their in (("config.json", "config.json"), ("model.safetensors", "diffusion_pytorch_model.safetensors")):
            os.symlink((folder / mine).resolve(), Path(there) / their)
        net = getattr(diffusers, json.loads((folder / "config.json").read_text(encoding="utf-8"))["_class_name"]).from_pretrained(there, torch_dtype=torch.float32).eval()
    film = "z_dim" in net.config
    with torch.no_grad():
        code = net.encode((x * 2 - 1).unsqueeze(2) if film else x * 2 - 1).latent_dist.mode()
        back = net.decode(code).sample
    return (code[:, :, 0], back[:, :, 0]) if film else (code, back)


def same_reader(one, two):
    """How many numbers two files' readers (not their painters) share, and the largest difference as a share of the largest number"""
    from safetensors.torch import load_file

    a, b = (load_file(str(editors.FOLDER / n / "model.safetensors")) for n in (one, two))
    names = [k for k in a if k.startswith(("encoder.", "quant_conv."))]
    if set(names) != {k for k in b if k.startswith(("encoder.", "quant_conv."))}:
        return "their readers are built differently"
    apart = max(float((a[k].float() - b[k].float()).abs().max() / a[k].float().abs().max().clamp_min(1e-9)) for k in names)
    return f"{len(names)} parts, the largest difference is {apart:.5f} of a part's largest number"


def main():
    extra = dict(a.split("=", 1) for a in sys.argv[1:])
    torch.set_num_threads(int(extra.get("threads", 4)))
    img = R.load_photo(R.SAMPLES / R.PHOTOS[int(extra.get("photo", 2)) - 1])
    h, w = img.shape[:2]
    top, left = max(0, h // 2 - 228), max(0, w // 2 - 128)
    x = torch.from_numpy(img[top : top + 256, left : left + 256].copy()).permute(2, 0, 1)[None].float() / 255.0
    good, there = True, editors.here()
    print(f"readers here: {', '.join(there)}", flush=True)
    for name in there:
        net = editors.reader(name)
        want, painted = theirs(name, x)
        with torch.no_grad():
            code = net.code(x)
            back = net.back(code)
        off = float((code - want).abs().max() / want.abs().max())
        drawn = float((back - (painted * 0.5 + 0.5).clamp(0, 1)).abs().max()) * 255
        psnr = float(-10 * torch.log10((back - x).square().mean()))
        begin = time.time()
        look = x.clone().requires_grad_(True)
        net.code(look).square().mean().backward()
        fine = off < 1e-3 and drawn < 1.0 and bool(look.grad.abs().sum() > 0)
        good &= fine
        print(f"    {name}: inner copy {tuple(code.shape[1:])}, differs from the makers' by {off:.6f} of its largest number, the picture painted back by {drawn:.3f} steps; "
              f"that picture against the photo {psnr:.1f} dB; a slope reaches the photo: {bool(look.grad.abs().sum() > 0)}; one look with slopes {time.time() - begin:.1f}s  {'fine' if fine else 'NOT THE SAME'}", flush=True)
    if (editors.FOLDER / "wan" / "model.safetensors").is_file():
        print("    is Wan's reader the same as Qwen's? " + same_reader("qwen", "wan"), flush=True)
    raise SystemExit(0 if good and there else 1)


if __name__ == "__main__":
    main()
