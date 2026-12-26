"""The files the app's noise tool still lacks on this laptop, and what each would bring.

    python fetch_for_app.py                 only lists them (nothing is fetched)
    python fetch_for_app.py --get natural   the levels that leave your face alone (16 MB)
    python fetch_for_app.py --get small     that, and practice against eight more small finders of people (115 MB)
    python fetch_for_app.py --get finders   that, and six big ones as well (1.2 GB)

Fetching is done on the owner's say-so only. Every file comes from its makers' own page at a fixed
version and must match its checksum, or it is thrown away. Two files that lie on Google Drive have
other addresses as well, for when Drive is busy: public copies of exactly the same bytes (the
checksum is the proof). Files that are already here stay as they are. Weights are read later as plain
numbers, never as code; the code files are listed as such. The one package goes into the Python this
is started with, which must be the project's own (.venv).
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
import urllib.request
from http.client import HTTPException
from importlib.util import find_spec
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
AGENT = "model-fetch/1.0"
PAUSES = (3, 15, 60)  # seconds before a file is tried again: busy servers and dropped lines are common
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
GOOGLE = "https://storage.googleapis.com/mediapipe-models/image_segmenter"
VISION = "https://download.pytorch.org/models"
FACE = "https://huggingface.co"
RAW = "https://raw.githubusercontent.com"
DIS = f"{RAW}/xuebinqin/DIS/b6764e20381f6f42a70f83fa3324181529ed1403"
EOMT = f"{FACE}/tue-mps/coco_panoptic_eomt_small_640_2x/resolve/10f5326794a8ce7e0e975791033ae1c13aec3767"
TRACER = f"{RAW}/Karel911/TRACER/8daceccc94b81e9a78cac3a973e123ca72d8208c"
INSPYRENET = f"{RAW}/plemeri/transparent-background/6860e05c4c57db8e29127aa78323b77c31b1188b"


def code(folder, home, what, files):
    """The entries for a finder's own code files."""
    return [(f"code/{folder}/{place}", f"{home}/{place}", 0.02, f"sha256:{check}", f"{what} ({place.rsplit('/', 1)[-1]})") for place, check in files.items()]


PARTS = ("weights/google/selfie_multiclass_256x256.tflite",
         "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
         16.4, "md5:6ca6a40d84bcb910420a1a43a295100a", "Google's body-parts model for phones (Apache-2.0)")

SMALL = [
    PARTS,
    ("weights/people/magic_touch.tflite", "https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite",
     6.2, "md5:3b1295f91561c13956cb422f714e2d07", "Google's tap-to-cut model for phones (Apache-2.0)"),
    ("weights/people/modnet.onnx", f"{FACE}/Xenova/modnet/resolve/main/onnx/model.onnx", 25.9,
     "sha256:07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9", "MODNet, a portrait cutter (Apache-2.0)"),
    ("weights/people/human_segmentation_pphumanseg_2023mar.onnx",
     (f"{FACE}/opencv/human_segmentation_pphumanseg/resolve/main/human_segmentation_pphumanseg_2023mar.onnx",
      "https://github.com/opencv/opencv_zoo/raw/main/models/human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx"), 6.2,
     "sha256:552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24", "Baidu's finder of people in video calls (Apache-2.0)"),
    ("weights/google/selfie_segmenter.tflite", f"{GOOGLE}/selfie_segmenter/float16/1/selfie_segmenter.tflite", 0.2,
     "md5:3b2e3e1cfc7d31538caf00ff4e0fba8c", "Google's selfie finder for phones (Apache-2.0)"),
    ("weights/google/deeplab_v3.tflite", f"{GOOGLE}/deeplab_v3/float32/1/deeplab_v3.tflite", 2.8,
     "md5:89cbf585278bae20ce7606c07d7071dd", "Google's DeepLab for phones (Apache-2.0)"),
    ("weights/people/lraspp_mobilenet_v3_large-d234d4ea.pth", f"{VISION}/lraspp_mobilenet_v3_large-d234d4ea.pth", 13.1,
     "sha256:d234d4eae9d55d5f76de18b77cf0dc62c66fe5c5482758209d00f950c92bb280", "torchvision's LR-ASPP (BSD)"),
    ("weights/people/deeplabv3_mobilenet_v3_large-fc3c493d.pth", f"{VISION}/deeplabv3_mobilenet_v3_large-fc3c493d.pth", 44.4,
     "sha256:fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70", "torchvision's small DeepLab (BSD)"),
]

# group: what it brings, [(where it goes in models/, address, MB, checksum, what it is)]
GROUPS = {
    "natural": ("the levels that leave your face alone: the tool must know where face, skin, hair and clothes are", [PARTS]),
    "small": ("those levels, and a last layer that also practises on eight small finders of people", SMALL),
    "finders": ("those levels, and a last layer that practises on fifteen finders of people and main subjects, big ones as well", [
        *SMALL,
        ("weights/people/ormbg.pth", f"{FACE}/schirrmacher/ormbg/resolve/6253b318240ef7a8670017b88d242f9f87f5abeb/models/ormbg.pth", 176.7,
         "sha256:a82310f5504d71b020efdf317c5df6ec40aabfba0caee39a8cfc8a9e07a46de8", "Open RMBG, a background remover (Apache-2.0)"),
        ("weights/finders/u2net.pth", (DRIVE + "1ao1ovG1Qtx4b7EoskHXmi2E9rp5CHLcZ", f"{FACE}/Carve/u2net-universal/resolve/main/full_weights.pth",
                                       f"{FACE}/netradrishti/u2net-saliency/resolve/main/models/u2net.pth"), 176.3,
         "sha256:10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58", "U2-Net (Apache-2.0, the link in its makers' own notes)"),
        ("weights/finders/isnet-general-use.pth", (DRIVE + "1XHIzgTzY5BQHw140EDIgwIb53K659ENH",
                                                   f"{FACE}/NimaBoscarino/IS-Net_DIS-general-use/resolve/main/isnet-general-use.pth",
                                                   f"{FACE}/ClockZinc/IS-NET_pth/resolve/main/isnet-general-use.pth"), 176.6,
         "sha256:9e1aafea58f0b55d0c35077e0ceade6ba1ba2bce372fd4f8f77215391f3fac13", "IS-Net (Apache-2.0, the link in its makers' own notes)"),
        ("weights/crowd/eomt/config.json", f"{EOMT}/config.json", 0.01,
         "sha256:de222958bcd41d63e57059ffb42bfedbe6dddc6f8ac61529af8558e86667d2cc", "EoMT's description"),
        ("weights/crowd/eomt/model.safetensors", f"{EOMT}/model.safetensors", 95.9,
         "sha256:516b0b23acace639cc27739593881dda1c0010b3bec06aae138b615717fb8855", "EoMT (MIT)"),
        ("weights/crowd/TRACER-Efficient-0.pth", "https://github.com/Karel911/TRACER/releases/download/v1.0/TRACER-Efficient-0.pth", 30.4,
         "sha256:1b5b222bc242fc59e77fae2464d5cf23e112d5b77b1fe6a6700c2a68d473dec6", "TRACER (Apache-2.0)"),
        ("weights/crowd/inspyrenet_fast.pth", "https://github.com/plemeri/transparent-background/releases/download/1.2.12/ckpt_fast.pth", 367.5,
         "md5:9efdbfbcc49b79ef0f7891c83d2fd52f", "InSPyReNet (MIT)"),
        *code("DIS", DIS, "IS-Net's own model code, which is run", {
            "IS-Net/models/isnet.py": "83505426387792a3cb9357254a5e21547cd074710d120485960aa8cc9d0b39bb"}),
        *code("TRACER", TRACER, "TRACER's own model code, which is run", {
            "model/EfficientNet.py": "ddb69b755ba6c2518d423bc989c0401f2f0dbdb1fb39f3649a3c2278c5867b33",
            "model/TRACER.py": "20cb52399ee7cbaf2dd0e0737832cb8a0a1ee5bb35f70e7dd456a607e4d8b9ae",
            "modules/att_modules.py": "44e2f0dca5e68351441054bb25cd99e5a3672d98e3ef311b1b90f412d8571dfc",
            "modules/conv_modules.py": "3713311211a471bc6dca1714826cbac08047ad4c87909bbee79a3c0848c4d9c4",
            "util/effi_utils.py": "a9db9a3e66a5715d8135e6dec7b5dc62087a58e4a57ba1e05073b61f3b2d9561",
            "util/utils.py": "5665af1ee876cd9f4deca528769a64019c352d98132a749715325f6e905b51ac"}),
        *code("InSPyReNet", INSPYRENET, "InSPyReNet's own model code, which is run", {
            "transparent_background/InSPyReNet.py": "9bf8c73a361200888e48677c1df55b81bb1bdb669cfd91d73a01c01d24efbef4",
            "transparent_background/backbones/SwinTransformer.py": "c6f8311a8d94237bd00015ed9a58593fbfbad3b59ddfa890c39ee79ca6a9783e",
            "transparent_background/modules/attention_module.py": "7f34d941393fb9dfc69f14ff02f731e5e1487f55cde9e79a7195d328922db2fb",
            "transparent_background/modules/context_module.py": "b5b612e4d86848a3e69b66d89effcc8698e434d6f50270595605c1d42cb844d4",
            "transparent_background/modules/decoder_module.py": "a6c99bfdfed9cefd4184662b4a093d179e6a0c805d92ad21122ebaf95e05ee20",
            "transparent_background/modules/layers.py": "e57eedd05bece9f14cf6b2798e0c2ed09382e60d200ed6352895a979f80ed5e8"}),
    ]),
}

# group: [(import name, what pip installs, MB, what it is)]
PACKAGES = {"finders": [("transformers", "transformers==5.27.1", 14.0, "Hugging Face's model library, which runs EoMT (Apache-2.0; pip adds its few small helpers)")]}


def install(package):
    """The package into the project's own Python; never into another one."""
    if Path(sys.prefix).resolve() != (MODELS.parent / ".venv").resolve():
        raise OSError("start this with the project's own Python (.venv) to add a package")
    if subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", package]).returncode:
        raise OSError("pip could not install it")


def fetch(target, addresses, want):
    """The file at its place, from the first address that has it, after a few tries if need be; or an error and nothing kept."""
    addresses = (addresses,) if isinstance(addresses, str) else addresses
    for pause in (*PAUSES, None):
        for address in addresses:
            try:
                return fetch_once(target, address, want)
            except (OSError, HTTPException) as error:
                why = f"{address.split('/')[2]}: {str(error) or type(error).__name__}"
                print(f"               {why}", flush=True)
        if pause is None:
            raise OSError("no address had it; the last one said " + why)
        print(f"               trying again in {pause} s", flush=True)
        time.sleep(pause)


def fetch_once(target, address, want):
    kind, right = want.split(":")
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(address, headers={"User-Agent": AGENT}), timeout=60) as reply, open(part, "wb") as out:
            while chunk := reply.read(1 << 20):
                out.write(chunk)
        with open(part, "rb") as file:  # what really lies on the disk (should this program have been started twice)
            got = hashlib.file_digest(file, kind).hexdigest()
        if got != right:
            raise OSError(f"the checksum is {got}, not {right}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--get", nargs="+", metavar="GROUP", choices=list(GROUPS), default=[])
    wanted = ap.parse_args().get
    trouble = False
    for name, (why, files) in GROUPS.items():
        print(f"{name}: {why}")
        for place, address, size, want, what in files:
            target = MODELS / place
            if target.is_file():
                print(f"    {size:6.1f} MB  {what}: already here")
            elif name not in wanted:
                print(f"    {size:6.1f} MB  {what}: not here")
            else:
                print(f"    {size:6.1f} MB  {what}: fetching", flush=True)
                try:
                    fetch(target, address, want)
                    print(f"               here now, checksum right: {target}")
                except OSError as error:
                    print(f"               NOT fetched, nothing kept: {error}")
                    trouble = True
        for module, package, size, what in PACKAGES.get(name, ()):
            here = find_spec(module) is not None
            print(f"    {size:6.1f} MB  {what}: {'already here' if here else 'installing' if name in wanted else 'not here'}", flush=True)
            if name in wanted and not here:
                try:
                    install(package)
                    print("               installed")
                except OSError as error:
                    print(f"               NOT installed: {error}")
                    trouble = True
    raise SystemExit(1 if trouble else 0)


if __name__ == "__main__":
    main()
