"""Fetches three judges that share nothing with the AIs the noise is practised on (engine/cloak/real/strangers.py).

    python3 -I ci/get_strangers.py <folder>

From their makers' pages on Hugging Face (Apache-2.0, MIT, Apache-2.0), each at a fixed version. Every file must match the
name its content has in that version (big files: SHA-256, small ones: git's own way), or nothing is used. Runs on GitHub's machines only.
"""
import concurrent.futures
import hashlib
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

FILES = {
    ("detr", "facebook/detr-resnet-50-panoptic", "d53b52a799403a8867920f82c869e40732b47037"): {
        "config.json": "82d56380774526e6d8d7021e921c2a75f465247f",
        "preprocessor_config.json": "0f708623a9ef7d1630bddc4258fa7fc5cc402dcc",
        "pytorch_model.bin": "3f8024c4744402adf5ebba3be495c91e5af388d73fb32f1e0a93c053767abeca",
    },
    ("convnext", "openmmlab/upernet-convnext-tiny", "876ffc56b819a829448f7e81e9f8606deef6fb65"): {
        "config.json": "98743ebb182170bda4ffec002151f6aa7e100f60",
        "preprocessor_config.json": "b2340cf4e53b37fda4f5b92d28f11c0f33c3d0fd",
        "model.safetensors": "cd55b1d36c6602d34f8cd300d7f788ea0fa5c3ed928e9ac98f353ecb31c7fa1d",
    },
    ("clipseg", "CIDAS/clipseg-rd64-refined", "999e0328d9e10b484360c477313983f9afdd7050"): {
        "config.json": "9c1a3a8693f29070857102aea691cadcb7e8a806",
        "preprocessor_config.json": "30fe86be4cc83725316cbc68ed8c78f9d1483642",
        "model.safetensors": "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
        "merges.txt": "76e821f1b6f0a9709293c3b6b51ed90980b3166b",
        "special_tokens_map.json": "2c2130b544c0c5a72d5d00da071ba130a9800fb2",
        "tokenizer_config.json": "446c39016ef7112b9ace812c98641502da0193d1",
        "vocab.json": "469be27c5c010538f845f518c4f5e8574c78f7c8",
    },
}


def one(job):
    (name, repository, version), file, want = job
    data = get.fetch(f"{get.HF}/{repository}/resolve/{version}/{file}")
    got = hashlib.sha256(data).hexdigest() if len(want) == 64 else hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if got != want:
        raise SystemExit(f"{repository}/{file} is not the file expected: not used")
    path = get.ROOT / "weights" / "strangers" / name / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return f"{name}/{file} {len(data) / 1e6:.1f} MB"


with concurrent.futures.ThreadPoolExecutor(6) as pool:
    for line in pool.map(one, [(which, file, want) for which, files in FILES.items() for file, want in files.items()]):
        print(line, flush=True)
