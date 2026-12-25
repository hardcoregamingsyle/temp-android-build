"""Fetches finders of still other builds: three to practise on, two that only judge.

    python3 -I ci/get_crowd.py <folder>

Each comes from its makers' own page at a fixed version and must match its checksum. Runs on
GitHub's machines only; nothing fetched here is put in the repository.
"""
import hashlib
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

EOMT = f"{get.HF}/tue-mps/coco_panoptic_eomt_small_640_2x/resolve/10f5326794a8ce7e0e975791033ae1c13aec3767"
RFDETR = f"{get.HF}/Roboflow/rf-detr-seg-small/resolve/f4dbd7b1421861b638a68ceb50dbde7d64395307"
BEN2 = f"{get.HF}/PramaLLC/BEN2/resolve/e48a20765fb421d19dcdb0bf3cc61e802ca5ec8f"
get.INSIDE = []
get.CODE = {
    "TRACER": ("Karel911/TRACER", "8daceccc94b81e9a78cac3a973e123ca72d8208c", ("model/", "modules/", "util/", "LICENSE")),
    "InSPyReNet": ("plemeri/transparent-background", "6860e05c4c57db8e29127aa78323b77c31b1188b",
                   ("transparent_background/InSPyReNet.py", "transparent_background/modules/", "transparent_background/backbones/", "LICENSE")),
}
get.WEIGHTS = {
    "crowd/eomt/config.json": (f"{EOMT}/config.json", "sha256:de222958bcd41d63e57059ffb42bfedbe6dddc6f8ac61529af8558e86667d2cc"),
    "crowd/eomt/model.safetensors": (f"{EOMT}/model.safetensors", "sha256:516b0b23acace639cc27739593881dda1c0010b3bec06aae138b615717fb8855"),
    # its makers publish no checksum: this is what came first, so later runs get the same file
    "crowd/TRACER-Efficient-0.pth": ("https://github.com/Karel911/TRACER/releases/download/v1.0/TRACER-Efficient-0.pth",
                                     "sha256:1b5b222bc242fc59e77fae2464d5cf23e112d5b77b1fe6a6700c2a68d473dec6"),
    "crowd/inspyrenet_fast.pth": ("https://github.com/plemeri/transparent-background/releases/download/1.2.12/ckpt_fast.pth",
                                  "md5:9efdbfbcc49b79ef0f7891c83d2fd52f"),
    # these two only judge
    "crowd/ben2.safetensors": (f"{BEN2}/model.safetensors", "sha256:ea8b7907176a09667c86343dc7d00de6a6d871076cb90bb5f753618fd6fb3ebb"),
    "crowd/rfdetr/config.json": (f"{RFDETR}/config.json", "sha256:ed122e9233d559ab8b8552e192cda5e57a87d2ccb30d7f926ead280f0ee819aa"),
    "crowd/rfdetr/model.safetensors": (f"{RFDETR}/model.safetensors", "sha256:1cfe10da7c4f13453d4ebb061f73e856fbbf563ca2e09d9035e0826d7c982a5b"),
}
get.main()
code = get.ROOT / "code" / "BEN2" / "BEN2.py"
code.parent.mkdir(parents=True, exist_ok=True)
code.write_bytes(get.checked("BEN2.py", get.fetch(f"{BEN2}/BEN2.py"), "sha256:16e6132faefc112ea97072b93df40c847a33aad7c04a2e578b417e9ebb6094a7"))
for name in get.WEIGHTS:
    print(f'  "{name}": sha256:{hashlib.sha256((get.ROOT / "weights" / name).read_bytes()).hexdigest()}')
