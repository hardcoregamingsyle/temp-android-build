"""Fetches the one size of SAM 2.1 that is not in the other sets, for judging only.

    python3 -I ci/get_meta.py <folder>

From its makers' own page (Apache-2.0), checked against its checksum. Runs on GitHub's machines
only; nothing fetched here is put in the repository.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

get.INSIDE = []
get.CODE = {}
get.WEIGHTS = {
    "meta/sam2.1_hiera_small.pt": (f"{get.HF}/facebook/sam2.1-hiera-small/resolve/main/sam2.1_hiera_small.pt",
                                   "sha256:6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"),
}
get.main()
