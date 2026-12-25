"""Fetches the openly licensed face recognisers (MIT and Apache-2.0) the face layer is tested with.

    python3 -I ci/get_faces.py <folder>

Same rules as get_models.py: makers' own pages, fixed versions, checksums. Runs on GitHub's
machines only; nothing fetched here is put in the repository.
"""
import hashlib
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

ARC = "https://github.com/yakhyo/face-recognition/releases/download/v0.0.1"
NET = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9"
get.INSIDE = []
get.CODE = {
    "face-recognition": ("yakhyo/face-recognition", "4f75f081b10f91ee7b57189a438279e584f375b2", ("models/", "utils/", "LICENSE")),
    "facenet-pytorch": ("timesler/facenet-pytorch", "787da06156087cd6b616fe6608213722bddc30cd",
                        ("models/inception_resnet_v1.py", "models/utils/", "LICENSE.md")),
}
get.WEIGHTS = {  # an empty checksum: its makers publish none; what came is printed below, to be written here
    "faces/sphere20_mcp.pth": (f"{ARC}/sphere20_mcp.pth", "sha256:"),
    "faces/sphere36_mcp.pth": (f"{ARC}/sphere36_mcp.pth", "sha256:"),
    "faces/mobilenetv2_mcp.pth": (f"{ARC}/mobilenetv2_mcp.pth", "sha256:"),
    "faces/mobilenetv3_small_mcp.pth": (f"{ARC}/mobilenetv3_small_mcp.pth", "sha256:"),
    "faces/mobilenetv3_large_mcp.pth": (f"{ARC}/mobilenetv3_large_mcp.pth", "sha256:"),
    "faces/20180402-114759-vggface2.pt": (f"{NET}/20180402-114759-vggface2.pt", "sha256:"),
    "faces/20180408-102900-casia-webface.pt": (f"{NET}/20180408-102900-casia-webface.pt", "sha256:"),
    "faces/face_recognition_sface_2021dec.onnx": (
        f"{get.HF}/opencv/face_recognition_sface/resolve/3d7082438a6e4551e840c9b2bb60b71e8da4b524/face_recognition_sface_2021dec.onnx",
        "sha256:0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
    "faces/face_detection_yunet_2023mar.onnx": (
        f"{get.HF}/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
        "sha256:8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
}
get.main()
for name in get.WEIGHTS:
    print(f'  "{name}": sha256:{hashlib.sha256((get.ROOT / "weights" / name).read_bytes()).hexdigest()}')
