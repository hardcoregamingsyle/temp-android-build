"""Fetches two openly licensed AIs that describe pictures in words; they only judge (engine/tests/reader_exam.py).

    python3 ci/get_describers.py <folder>

Microsoft's Florence-2 (MIT) and Hugging Face's SmolVLM (Apache 2.0), at one fixed version each; the weights must
match their published checksums. Runs on GitHub's machines only.
"""
import hashlib
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(sys.argv[1]).resolve() / "readers_exam"
for name, where, version, numbers in (
    ("florence", "florence-community/Florence-2-base-ft", "0b03b6f15a4a211370fb204aee4e7dd48887ea37", "ab06dea66b16d5e54513256d64854be2194443452fd0d84353b40a278bf87d42"),
    ("smolvlm", "HuggingFaceTB/SmolVLM-500M-Instruct", "753c1752602b5e739af7a7fa6947a635051897a3", "d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2"),
):
    folder = Path(snapshot_download(where, revision=version, local_dir=ROOT / name, allow_patterns=["*.json", "*.txt", "*.jinja", "model.safetensors"], token=False))
    got = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    if got != numbers:
        raise SystemExit(f"{name}: the checksum is {got}, not {numbers}: not used")
    print(f"  {name}: checksum right", flush=True)
