"""Fetches the public AIs and sample photos the noise is practised on and judged with.

    python3 -I ci/get_models.py <folder>

Everything comes from its makers' own pages (the five ONNX finders from the rembg tool's
release page) at a fixed version, and every weights file must match its checksum, or
nothing is used. Runs on GitHub's machines only; nothing fetched here is put in the repository.
"""
import concurrent.futures
import hashlib
import io
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
HF, REMBG = "https://huggingface.co", "https://github.com/danielgatis/rembg/releases/download/v0.0.0"
GOOGLE = "https://storage.googleapis.com/mediapipe-models/image_segmenter"
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="

# folder: (repository, commit, the parts that are needed)
CODE = {
    "MobileSAM": ("ChaoningZhang/MobileSAM", "f706ad9c4eb7f219c00d9050e46328518ffb65d2", ("mobile_sam/", "weights/mobile_sam.pt", "LICENSE")),
    "EfficientSAM": ("yformer/EfficientSAM", "d525f622e6f640acf5a0fc37c7ca1f243da5bde0", ("efficient_sam/", "weights/efficient_sam_vitt.pt", "LICENSE")),
    "efficientvit": ("mit-han-lab/efficientvit", "de7d7733cc0329f391b33f1f459271562ec27bd5", ("efficientvit/", "LICENSE")),
    "sam2": ("facebookresearch/sam2", "2b90b9f5ceec907a1c18123530e92e794ad901a4", ("sam2/", "LICENSE")),
    "U-2-Net": ("xuebinqin/U-2-Net", "ac7e1c817ecab7c7dff5ce6b1abba61cd213ff29",
                ("model/", "test_data/test_human_images/", "LICENSE")),
    "DIS": ("xuebinqin/DIS", "b6764e20381f6f42a70f83fa3324181529ed1403", ("IS-Net/models/isnet.py", "LICENSE")),
}
# weights that come inside those repositories: where they are, where they go, checksum
INSIDE = [
    ("code/EfficientSAM/weights/efficient_sam_vitt.pt", "weights/efficient_sam/efficient_sam_vitt.pt",
     "sha256:dff858b19600a46461cbb7de98f796b23a7a888d9f5e34c0b033f7d6eb9e4e6a"),
    ("code/MobileSAM/weights/mobile_sam.pt", None, "sha256:6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"),
]
# file: (address, checksum)
WEIGHTS = {
    # the links in the makers' own READMEs
    "u2netp/u2netp.pth": (DRIVE + "1rbSTGKAE-MTxBYHd-51l2hMOQPT_7EPy", "sha256:e7567cde013fb64813973ce6e1ecc25a80c05c3ca7adbc5a54f3c3d90991b854"),
    "finders/u2net.pth": (DRIVE + "1ao1ovG1Qtx4b7EoskHXmi2E9rp5CHLcZ", "sha256:10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58"),
    "finders/isnet-general-use.pth": (DRIVE + "1XHIzgTzY5BQHw140EDIgwIb53K659ENH", "sha256:9e1aafea58f0b55d0c35077e0ceade6ba1ba2bce372fd4f8f77215391f3fac13"),
    "efficientvit_sam/efficientvit_sam_l0.pt": (f"{HF}/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt",
                                                "sha256:c4f994b01a16d48bcf2fbbb089448cfbf58fae5811edfa8113c953b8b8cc64b8"),
    "sam2/sam2.1_hiera_tiny.pt": (f"{HF}/facebook/sam2.1-hiera-tiny/resolve/main/sam2.1_hiera_tiny.pt",
                                  "sha256:7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"),
    "sam2/sam2.1_hiera_base_plus.pt": (f"{HF}/facebook/sam2.1-hiera-base-plus/resolve/main/sam2.1_hiera_base_plus.pt",
                                       "sha256:a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5"),
    "sam/sam_vit_b_01ec64.pth": ("https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
                                 "sha256:ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"),
    "finders_onnx/u2net.onnx": (f"{REMBG}/u2net.onnx", "md5:60024c5c889badc19c04ad937298a77b"),
    "finders_onnx/u2net_human_seg.onnx": (f"{REMBG}/u2net_human_seg.onnx", "md5:c09ddc2e0104f800e3e1bb4652583d1f"),
    "finders_onnx/silueta.onnx": (f"{REMBG}/silueta.onnx", "md5:55e59e0d8062d2f5d013f4725ee84782"),
    "finders_onnx/isnet-general-use.onnx": (f"{REMBG}/isnet-general-use.onnx", "md5:fc16ebd8b0c10d971d3513d564d01e29"),
    "finders_onnx/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx": (f"{REMBG}/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
                                                                     "md5:4fab47adc4ff364be1713e97b7e66334"),
    # Google's models for phones
    "google/selfie_segmenter.tflite": (f"{GOOGLE}/selfie_segmenter/float16/1/selfie_segmenter.tflite", "md5:3b2e3e1cfc7d31538caf00ff4e0fba8c"),
    "google/selfie_multiclass_256x256.tflite": (f"{GOOGLE}/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
                                                "md5:6ca6a40d84bcb910420a1a43a295100a"),
    "google/deeplab_v3.tflite": (f"{GOOGLE}/deeplab_v3/float32/1/deeplab_v3.tflite", "md5:89cbf585278bae20ce7606c07d7071dd"),
    "google/interactive_segmentation.task": (
        "https://storage.googleapis.com/mediapipe-assets/models/interactive_segmentation/interactive_segmentation.task?generation=1782323915989673",
        "sha256:38431bc66b883404e8397f74c3579404315b9b52b04a46c6346fe906a7309b03"),
}


def fetch(address):
    for turn in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(address, headers={"User-Agent": "model-fetch/1.0"}), timeout=120) as page:
                return page.read()
        except OSError as error:
            if turn == 3:
                raise SystemExit(f"{address}: {error}")
            time.sleep(5 * (turn + 1))


def checked(name, data, want):
    kind, start = want.split(":")
    got = hashlib.new(kind, data).hexdigest()
    if not got.startswith(start):
        raise SystemExit(f"{name}: the checksum is {got}, not {want}: not used")
    print(f"  {name}: {len(data) / 1e6:.1f} MB, checksum right", flush=True)
    return data


def code(folder):
    repository, commit, parts = CODE[folder]
    kept = 0
    with tarfile.open(fileobj=io.BytesIO(fetch(f"https://codeload.github.com/{repository}/tar.gz/{commit}")), mode="r:gz") as pack:
        for item in pack:
            name = item.name.split("/", 1)[1] if "/" in item.name else ""
            if item.isfile() and name.startswith(parts):
                item.name = name
                pack.extract(item, ROOT / "code" / folder, filter="data")
                kept += 1
    print(f"  {repository} at {commit[:10]}: {kept} files", flush=True)


def weights(name):
    address, want = WEIGHTS[name]
    target = ROOT / "weights" / name
    data = checked(name, fetch(address), want)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def main():
    begin = time.time()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for work in [pool.submit(code, f) for f in CODE] + [pool.submit(weights, w) for w in WEIGHTS]:
            work.result()
    for source, target, want in INSIDE:
        data = checked(source, (ROOT / source).read_bytes(), want)
        if target:
            (ROOT / target).parent.mkdir(parents=True, exist_ok=True)
            (ROOT / target).write_bytes(data)
    size = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
    print(f"all here: {size / 1e9:.2f} GB in {time.time() - begin:.0f}s", flush=True)


if __name__ == "__main__":
    main()
