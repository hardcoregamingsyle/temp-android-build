"""Fetches openly licensed AIs that find a face in a photo (the first step of every face-swap tool).

    python3 -I ci/get_face_finders.py <folder>

Same rules as get_models.py: makers' own pages, fixed versions, checksums. Runs on GitHub's
machines only; nothing fetched here is put in the repository.
"""
import hashlib
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

RETINA = "https://github.com/yakhyo/retinaface-pytorch/releases/download/v0.0.1"
get.INSIDE = []
get.CODE = {
    "retinaface-pytorch": ("yakhyo/retinaface-pytorch", "e833c578bb0e5e198326c5f75e864457c5a2d89d", ("models/", "config.py", "LICENSE")),
    "facenet-pytorch": ("timesler/facenet-pytorch", "787da06156087cd6b616fe6608213722bddc30cd",
                        ("models/mtcnn.py", "models/utils/", "data/pnet.pt", "data/rnet.pt", "data/onet.pt", "LICENSE.md")),
    "face-alignment": ("1adrianb/face-alignment", "608505febb47082eb83c2e54254294b3044d976f", ("face_alignment/detection/sfd/net_s3fd.py", "LICENSE")),
}
get.WEIGHTS = {
    # its maker publishes no checksums: these are what came first, so later runs get the same files
    "face_finders/retinaface_mv2.pth": (f"{RETINA}/retinaface_mv2.pth", "sha256:35546dc3fa22261670a24c575b9a3d111b06c2574a01fb64205c88d1a3dabe56"),
    "face_finders/retinaface_r34.pth": (f"{RETINA}/retinaface_r34.pth", "sha256:c07f9d81c81c8f62dc92cf2ccef75bcf96df38fc50f25940b3a908fc506dbd62"),
    # the start of this checksum is in the name its maker gave the file
    "face_finders/s3fd-619a316812.pth": ("https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth", "sha256:619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543"),
    "face_finders/yoloface_8n.onnx": (f"{get.HF}/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/yoloface_8n.onnx",
                                      "sha256:821cdbb1e65fbbabdde7dd0933f754797a343e56fd962729c61ffcefcd135929"),
    "face_finders/face_detection_yunet_2023mar.onnx": (
        f"{get.HF}/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
        "sha256:8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_finders/blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "md5:a3dd6ec31725290770b97cec0cbf94c9"),
}
get.main()
for name in [*(get.ROOT / "weights" / n for n in get.WEIGHTS), *sorted((get.ROOT / "code/facenet-pytorch/data").glob("*.pt"))]:
    print(f"  {name.name}: sha256:{hashlib.sha256(name.read_bytes()).hexdigest()}")
