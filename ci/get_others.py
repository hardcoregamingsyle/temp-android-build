"""Fetches BiRefNet's lite version with its makers' own code, to practise on (its .onnx copy is among the judges).

    python3 -I ci/get_others.py <folder>

From its makers' own page (MIT) at a fixed version; every file must match its checksum. Runs on
GitHub's machines only; nothing fetched here is put in the repository.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

BIREFNET = f"{get.HF}/ZhengPeng7/BiRefNet_lite/resolve/2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc"
get.INSIDE = []
get.CODE = {}
get.WEIGHTS = {
    "others/birefnet_lite.safetensors": (f"{BIREFNET}/model.safetensors", "sha256:4417d89795250e698c3cb0ae8df15743810065f646f48a694fdfa7ca052d0815"),
}
get.main()
folder = get.ROOT / "code" / "BiRefNet" / "birefnet_lite"
folder.mkdir(parents=True, exist_ok=True)
(folder / "__init__.py").write_bytes(b"")
for name, want in (("birefnet.py", "af8568b5be406bf4d2a68a7ed6d72e40f73b37a1fb6fc9ebd71b5b3cbcd069c9"),
                   ("BiRefNet_config.py", "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52")):
    (folder / name).write_bytes(get.checked(name, get.fetch(f"{BIREFNET}/{name}"), f"sha256:{want}"))
