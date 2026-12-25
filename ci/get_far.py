"""Fetches the far panel: three cut-out AIs that nothing is ever practised on, for judging only.

    python3 -I ci/get_far.py <folder>

Each comes from its makers' own page and must match its checksum. Runs on GitHub's machines
only; nothing fetched here is put in the repository.
"""
import hashlib
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

get.INSIDE = []
get.CODE = {"RepViT": ("THU-MIG/RepViT", "298f42075eda5d2e6102559fad260c970769d34e", ("sam/repvit_sam/", "LICENSE"))}
get.WEIGHTS = {
    "far/sam_vit_l_0b3195.pth": ("https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth", "md5:0b3195"),
    "far/sam2.1_hiera_large.pt": (f"{get.HF}/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.pt",
                                  "sha256:2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"),
    # its makers publish no checksum: what came first is printed below, to be written here
    "far/repvit_sam.pt": ("https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_sam.pt", "sha256:"),
}
get.main()
for name in get.WEIGHTS:
    print(f'  "{name}": sha256:{hashlib.sha256((get.ROOT / "weights" / name).read_bytes()).hexdigest()}')
