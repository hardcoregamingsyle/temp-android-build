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
get.WEIGHTS = {  # the makers of the .pth and .pt files publish no checksums: these are what came first, so later runs get the same files
    "faces/sphere20_mcp.pth": (f"{ARC}/sphere20_mcp.pth", "sha256:34ba1500bbf72b4950b9b72b8b8a5fbb4bea92bfb654c30601f2689c85633536"),
    "faces/sphere36_mcp.pth": (f"{ARC}/sphere36_mcp.pth", "sha256:13d520818b3ef4c09d0b91db08473e83fe519ecd3aaa937de9586ccfb093ae74"),
    "faces/mobilenetv2_mcp.pth": (f"{ARC}/mobilenetv2_mcp.pth", "sha256:db28c761e016c277c20940f31e238337e8599dfb43b54ce6b43e4cd66f10b1e8"),
    "faces/mobilenetv3_small_mcp.pth": (f"{ARC}/mobilenetv3_small_mcp.pth", "sha256:12356d54288208ce85f926c3db7c66821ea5aa84b855419c75bdf86908b28782"),
    "faces/mobilenetv3_large_mcp.pth": (f"{ARC}/mobilenetv3_large_mcp.pth", "sha256:1746604284a0cb31f9db4bc2c9c70aa496d1b43c8029d5812b12cfefea32febb"),
    "faces/20180402-114759-vggface2.pt": (f"{NET}/20180402-114759-vggface2.pt", "sha256:281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"),
    "faces/20180408-102900-casia-webface.pt": (f"{NET}/20180408-102900-casia-webface.pt", "sha256:7a67afdbbc995fce5e10128675e318799a70698c2f433ba75dd7eb9a2f096e7d"),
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
